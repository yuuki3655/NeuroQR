/* eslint-disable no-restricted-globals */
/**
 * Background Web Worker running OpenCV.js + ONNX Runtime Web (WASM).
 * Keeps the main UI thread 100% responsive (60fps spinner & smooth camera preview).
 */

const OPENCV_CDN =
  "https://cdn.jsdelivr.net/npm/@techstark/opencv-js@4.10.0-release.1/dist/opencv.js";
const ORT_VERSION = "1.20.1";
const ORT_BASE = `https://cdn.jsdelivr.net/npm/onnxruntime-web@${ORT_VERSION}/dist/`;

const MODEL_INFO = {
  encoder: { url: "../models/neuroqr_vq_encoder_int8.onnx", bytes: 26663272 },
  decoder: { url: "../models/neuroqr_vq_decoder_int8.onnx", bytes: 38655022 },
};

const SPEC = {
  gridSize: 231,
  meshN: 7,
  meshStep: 36,
  finderSize: 15,
  finderMargin: 2,
  finderCenterOffset: 7,
  alignSize: 5,
  alignMargin: 1,
  capacityBits: 50000,
  payloadBits: 49152,
  bitsPerToken: 12,
};

let cvInstance = null;
let cvLoadingPromise = null;
let ortLoaded = false;
let encoderSession = null;
let decoderSession = null;
let specTables = null;
let cachedDataIndices = null;
let accumulatedSoftFrames = [];

// ============================================================
// SPEC_V1_231 Helpers
// ============================================================
function getAnchorCoords1D() {
  const coords = [];
  for (let i = 0; i < SPEC.meshN; i++) {
    coords.push(SPEC.finderCenterOffset + i * SPEC.meshStep);
  }
  return coords;
}

function getCornerCenters() {
  const c0 = SPEC.finderCenterOffset;
  const c1 = SPEC.gridSize - 1 - c0;
  return [
    [c0, c0],
    [c1, c0],
    [c1, c1],
    [c0, c1],
  ];
}

function makeFinderPattern(whiteCenterHole = false) {
  const f = SPEC.finderSize;
  const pat = new Uint8Array(f * f);
  pat.fill(1);
  for (let y = 2; y < 13; y++) {
    for (let x = 2; x < 13; x++) pat[y * f + x] = 0;
  }
  for (let y = 4; y < 11; y++) {
    for (let x = 4; x < 11; x++) pat[y * f + x] = 1;
  }
  if (whiteCenterHole) {
    for (let y = 6; y < 9; y++) {
      for (let x = 6; x < 9; x++) pat[y * f + x] = 0;
    }
  }
  return pat;
}

function makeAlignmentPattern() {
  const a = SPEC.alignSize;
  const pat = new Uint8Array(a * a);
  pat.fill(1);
  for (let y = 1; y < 4; y++) {
    for (let x = 1; x < 4; x++) pat[y * a + x] = 0;
  }
  pat[2 * a + 2] = 1;
  return pat;
}

function getDataIndices() {
  if (cachedDataIndices) return cachedDataIndices;
  const s = SPEC.gridSize;
  const dataMask = new Uint8Array(s * s);
  dataMask.fill(1);

  const box = SPEC.finderSize + SPEC.finderMargin;
  const boxes = [
    [0, box, 0, box],
    [0, box, s - box, s],
    [s - box, s, s - box, s],
    [s - box, s, 0, box],
  ];
  for (const [y0, y1, x0, x1] of boxes) {
    for (let y = y0; y < y1; y++) {
      for (let x = x0; x < x1; x++) dataMask[y * s + x] = 0;
    }
  }

  const halfRes = Math.floor(SPEC.alignSize / 2) + SPEC.alignMargin;
  const coords = getAnchorCoords1D();
  for (let iy = 0; iy < SPEC.meshN; iy++) {
    for (let ix = 0; ix < SPEC.meshN; ix++) {
      if ((iy === 0 || iy === SPEC.meshN - 1) && (ix === 0 || ix === SPEC.meshN - 1)) continue;
      const cy = coords[iy];
      const cx = coords[ix];
      for (let y = cy - halfRes; y <= cy + halfRes; y++) {
        for (let x = cx - halfRes; x <= cx + halfRes; x++) dataMask[y * s + x] = 0;
      }
    }
  }

  const indices = new Int32Array(SPEC.capacityBits);
  let k = 0;
  for (let i = 0; i < s * s; i++) {
    if (dataMask[i] === 1) indices[k++] = i;
  }
  cachedDataIndices = indices;
  return indices;
}

function bitsToTokens(bits) {
  const bpt = SPEC.bitsPerToken;
  const n = Math.floor(bits.length / bpt);
  const tokens = new Int32Array(n);
  for (let i = 0; i < n; i++) {
    const base = i * bpt;
    let val = 0;
    for (let b = 0; b < bpt; b++) val = (val << 1) | (bits[base + b] & 1);
    tokens[i] = val;
  }
  return tokens;
}

function fuseSoftBits(softFrames) {
  const n = softFrames[0].length;
  const fused = new Float32Array(n);
  for (const frame of softFrames) {
    for (let i = 0; i < n; i++) fused[i] += frame[i];
  }
  const inv = 1 / softFrames.length;
  const bits = new Uint8Array(n);
  for (let i = 0; i < n; i++) {
    fused[i] *= inv;
    bits[i] = fused[i] > 0 ? 1 : 0;
  }
  return bits;
}

// ============================================================
// Runtime Loaders (OpenCV.js + ONNX Runtime Web + Spec Tables)
// ============================================================
async function ensureSpecTables() {
  if (specTables) return specTables;
  const resp = await fetch("../assets/spec_v1_231.bin");
  if (!resp.ok) throw new Error(`Failed to fetch spec tables: ${resp.status}`);
  const buf = await resp.arrayBuffer();
  const cap = SPEC.capacityBits;
  specTables = {
    perm: new Uint16Array(buf, 0, cap),
    whitening: new Uint8Array(buf, cap * 2, cap),
  };
  return specTables;
}

function ensureOpenCV() {
  if (cvInstance) return Promise.resolve(cvInstance);
  if (cvLoadingPromise) return cvLoadingPromise;

  cvLoadingPromise = new Promise((resolve, reject) => {
    try {
      importScripts(OPENCV_CDN);
      const finish = (inst) => {
        if (inst && typeof inst.then === "function") {
          try {
            delete inst.then;
          } catch {}
        }
        cvInstance = inst;
        resolve(inst);
      };
      if (self.cv && typeof self.cv.Mat === "function") {
        finish(self.cv);
      } else if (self.cv && typeof self.cv.then === "function") {
        self.cv.then((inst) => finish(inst), reject);
      } else if (self.cv) {
        self.cv.onRuntimeInitialized = () => finish(self.cv);
      } else {
        reject(new Error("OpenCV.js did not initialize self.cv"));
      }
    } catch (err) {
      reject(err);
    }
  });
  return cvLoadingPromise;
}

function ensureOrt() {
  if (ortLoaded) return self.ort;
  importScripts(`${ORT_BASE}ort.min.js`);
  self.ort.env.wasm.wasmPaths = ORT_BASE;
  self.ort.env.wasm.numThreads = 1;
  self.ort.env.wasm.simd = true;
  ortLoaded = true;
  return self.ort;
}

async function fetchWithProgress(url, reqId, label, expectedBytes = 0) {
  const resp = await fetch(url);
  if (!resp.ok) throw new Error(`Failed to fetch ${label}: HTTP ${resp.status}`);

  // GitHub Pages serves .onnx with `content-encoding: gzip` and omits `content-length`,
  // while `resp.body.getReader()` yields decompressed bytes -> fall back to exact uncompressed size.
  const hasEncoding = Boolean(resp.headers.get("content-encoding"));
  const headerLen = hasEncoding ? 0 : Number(resp.headers.get("content-length") || 0);
  const total = headerLen > 0 ? headerLen : expectedBytes;

  if (!resp.body) {
    const buf = new Uint8Array(await resp.arrayBuffer());
    self.postMessage({ type: "progress", reqId, label, loaded: buf.byteLength, total: buf.byteLength });
    return buf;
  }

  const reader = resp.body.getReader();
  const chunks = [];
  let loaded = 0;
  let lastEmit = 0;
  while (true) {
    const { done, value } = await reader.read();
    if (done) break;
    chunks.push(value);
    loaded += value.byteLength;
    const now = performance.now();
    const denom = Math.max(total, loaded);
    if (now - lastEmit > 80 || (total > 0 && loaded >= total)) {
      lastEmit = now;
      self.postMessage({ type: "progress", reqId, label, loaded, total: denom });
    }
  }
  const merged = new Uint8Array(loaded);
  let offset = 0;
  for (const chunk of chunks) {
    merged.set(chunk, offset);
    offset += chunk.byteLength;
  }
  self.postMessage({ type: "progress", reqId, label, loaded, total: loaded });
  return merged;
}

async function ensureDecoder(reqId) {
  if (decoderSession) return decoderSession;
  const ort = ensureOrt();
  const bytes = await fetchWithProgress(
    MODEL_INFO.decoder.url,
    reqId,
    "VQ-f8 Decoder",
    MODEL_INFO.decoder.bytes
  );
  self.postMessage({ type: "stage", reqId, stage: "init_decoder" });
  decoderSession = await ort.InferenceSession.create(bytes, {
    executionProviders: ["wasm"],
    graphOptimizationLevel: "all",
  });
  return decoderSession;
}

async function ensureEncoder(reqId) {
  if (encoderSession) return encoderSession;
  const ort = ensureOrt();
  const bytes = await fetchWithProgress(
    MODEL_INFO.encoder.url,
    reqId,
    "VQ-f8 Encoder",
    MODEL_INFO.encoder.bytes
  );
  self.postMessage({ type: "stage", reqId, stage: "init_encoder" });
  encoderSession = await ort.InferenceSession.create(bytes, {
    executionProviders: ["wasm"],
    graphOptimizationLevel: "all",
  });
  return encoderSession;
}

// ============================================================
// Linear Algebra / TPS / OpenCV Detection & Rectification
// ============================================================
function solveLinearSystem(A, b) {
  const n = b.length;
  const M = A.map((row, i) => [...row, b[i]]);
  for (let col = 0; col < n; col++) {
    let pivot = col;
    let maxAbs = Math.abs(M[col][col]);
    for (let r = col + 1; r < n; r++) {
      const v = Math.abs(M[r][col]);
      if (v > maxAbs) {
        maxAbs = v;
        pivot = r;
      }
    }
    if (maxAbs < 1e-12) {
      M[col][col] = 1e-12;
    } else if (pivot !== col) {
      const tmp = M[col];
      M[col] = M[pivot];
      M[pivot] = tmp;
    }
    const diag = M[col][col];
    for (let r = col + 1; r < n; r++) {
      const f = M[r][col] / diag;
      if (f === 0) continue;
      for (let c = col; c <= n; c++) M[r][c] -= f * M[col][c];
    }
  }
  const x = new Float64Array(n);
  for (let r = n - 1; r >= 0; r--) {
    let s = M[r][n];
    for (let c = r + 1; c < n; c++) s -= M[r][c] * x[c];
    x[r] = s / M[r][r];
  }
  return x;
}

function fitTpsWeights(pts, vals, smoothing = 0.05) {
  const n = pts.length;
  const dim = n + 3;
  const A = Array.from({ length: dim }, () => new Float64Array(dim));
  const rhs = new Float64Array(dim);
  for (let i = 0; i < n; i++) {
    rhs[i] = vals[i];
    A[i][i] = smoothing;
    const xi = pts[i][0];
    const yi = pts[i][1];
    for (let j = i + 1; j < n; j++) {
      const dx = xi - pts[j][0];
      const dy = yi - pts[j][1];
      const r2 = dx * dx + dy * dy;
      const k = r2 > 1e-12 ? 0.5 * r2 * Math.log(r2) : 0.0;
      A[i][j] = k;
      A[j][i] = k;
    }
    A[i][n] = 1.0;
    A[i][n + 1] = xi;
    A[i][n + 2] = yi;
    A[n][i] = 1.0;
    A[n + 1][i] = xi;
    A[n + 2][i] = yi;
  }
  return solveLinearSystem(A, rhs);
}

function evalTps(pts, w, qx, qy) {
  const n = pts.length;
  let sum = w[n] + w[n + 1] * qx + w[n + 2] * qy;
  for (let i = 0; i < n; i++) {
    const dx = qx - pts[i][0];
    const dy = qy - pts[i][1];
    const r2 = dx * dx + dy * dy;
    if (r2 > 1e-12) sum += w[i] * 0.5 * r2 * Math.log(r2);
  }
  return sum;
}

function rejectOutliers(pts, dxy, maxResidPx) {
  const n = pts.length;
  if (n < 12) return new Array(n).fill(true);
  let mx = 0;
  let my = 0;
  for (const p of pts) {
    mx += p[0];
    my += p[1];
  }
  mx /= n;
  my /= n;
  let varSum = 0;
  for (const p of pts) varSum += (p[0] - mx) ** 2 + (p[1] - my) ** 2;
  const scale = Math.max(Math.sqrt(varSum / (2 * n)), 1.0);

  const feats = pts.map(([x, y]) => {
    const xn = (x - mx) / scale;
    const yn = (y - my) / scale;
    return [1, xn, yn, xn * xn, xn * yn, yn * yn, xn ** 3, xn * xn * yn, xn * yn * yn, yn ** 3];
  });

  let inliers = new Array(n).fill(true);
  for (let iter = 0; iter < 2; iter++) {
    const active = [];
    for (let i = 0; i < n; i++) if (inliers[i]) active.push(i);
    if (active.length < 11) break;
    const p = 10;
    const ATA = Array.from({ length: p }, () => new Float64Array(p));
    const ATx = new Float64Array(p);
    const ATy = new Float64Array(p);
    for (const idx of active) {
      const f = feats[idx];
      const dx = dxy[idx][0];
      const dy = dxy[idx][1];
      for (let r = 0; r < p; r++) {
        ATx[r] += f[r] * dx;
        ATy[r] += f[r] * dy;
        for (let c = 0; c < p; c++) ATA[r][c] += f[r] * f[c];
      }
    }
    for (let r = 0; r < p; r++) ATA[r][r] += 1e-6;
    const cx = solveLinearSystem(ATA, ATx);
    const cy = solveLinearSystem(ATA, ATy);
    inliers = feats.map((f, i) => {
      let px = 0;
      let py = 0;
      for (let k = 0; k < p; k++) {
        px += f[k] * cx[k];
        py += f[k] * cy[k];
      }
      return Math.hypot(dxy[i][0] - px, dxy[i][1] - py) <= maxResidPx;
    });
  }
  return inliers;
}

function renderIdealTemplateMat(cv, pat, side, cellPx, padWhite = 1) {
  const paddedSide = side + 2 * padWhite;
  const dim = paddedSide * cellPx;
  const mat = new cv.Mat(dim, dim, cv.CV_32FC1);
  const data = mat.data32F;
  data.fill(255.0);
  for (let y = 0; y < side; y++) {
    for (let x = 0; x < side; x++) {
      if (pat[y * side + x] === 1) {
        const py0 = (y + padWhite) * cellPx;
        const px0 = (x + padWhite) * cellPx;
        for (let dy = 0; dy < cellPx; dy++) {
          const rowOff = (py0 + dy) * dim + px0;
          for (let dx = 0; dx < cellPx; dx++) data[rowOff + dx] = 0.0;
        }
      }
    }
  }
  return mat;
}

function subpixelPeak(cv, resMat) {
  const mm = cv.minMaxLoc(resMat);
  const ix = mm.maxLoc.x;
  const iy = mm.maxLoc.y;
  let px = ix;
  let py = iy;
  const w = resMat.cols;
  const h = resMat.rows;
  const d = resMat.data32F;
  if (ix > 0 && ix < w - 1) {
    const l = d[iy * w + ix - 1];
    const c = d[iy * w + ix];
    const r = d[iy * w + ix + 1];
    const denom = l - 2 * c + r;
    if (Math.abs(denom) > 1e-6) px += Math.max(-0.5, Math.min(0.5, (0.5 * (l - r)) / denom));
  }
  if (iy > 0 && iy < h - 1) {
    const u = d[(iy - 1) * w + ix];
    const c = d[iy * w + ix];
    const b = d[(iy + 1) * w + ix];
    const denom = u - 2 * c + b;
    if (Math.abs(denom) > 1e-6) py += Math.max(-0.5, Math.min(0.5, (0.5 * (u - b)) / denom));
  }
  return { px, py, corr: mm.maxVal };
}

function contourCenterAndArea(cv, cnt) {
  const area = cv.contourArea(cnt);
  if (area < 14) return null;
  const m = cv.moments(cnt);
  if (Math.abs(m.m00) < 1e-6) return null;
  return { cx: m.m10 / m.m00, cy: m.m01 / m.m00, area };
}

function detectFinderCandidates(cv, gray, { fast = false } = {}) {
  const h = gray.rows;
  const w = gray.cols;
  const minDim = Math.min(h, w);
  const fracs = fast ? [0.05, 0.11] : [0.03, 0.07, 0.14];
  const blockSizes = [...new Set(fracs.map((f) => Math.max(15, Math.floor(minDim * f) | 1)))];
  const minOuterArea = fast ? 36 : 60;
  const rawPts = [];

  for (const bsize of blockSizes) {
    const bw = new cv.Mat();
    const contours = new cv.MatVector();
    const hierarchy = new cv.Mat();
    try {
      cv.adaptiveThreshold(gray, bw, 255, cv.ADAPTIVE_THRESH_GAUSSIAN_C, cv.THRESH_BINARY_INV, bsize, 5);
      cv.findContours(bw, contours, hierarchy, cv.RETR_TREE, cv.CHAIN_APPROX_SIMPLE);
      const n = contours.size();
      if (n === 0) continue;
      const hier = hierarchy.data32S;

      for (let i = 0; i < n; i++) {
        const child1 = hier[i * 4 + 2];
        if (child1 < 0) continue;
        const cnt0 = contours.get(i);
        const info0 = contourCenterAndArea(cv, cnt0);
        const rect0 = cv.boundingRect(cnt0);
        cnt0.delete();
        if (!info0 || rect0.width === 0 || rect0.height === 0) continue;

        const aspect = Math.max(rect0.width, rect0.height) / Math.min(rect0.width, rect0.height);
        if (aspect > 1.7 || info0.area < minOuterArea || info0.area > h * w * 0.08) continue;

        let c1 = child1;
        while (c1 >= 0) {
          const child2 = hier[c1 * 4 + 2];
          if (child2 >= 0) {
            const cnt1 = contours.get(c1);
            const info1 = contourCenterAndArea(cv, cnt1);
            cnt1.delete();
            if (info1) {
              const r1 = info1.area / info0.area;
              if (r1 >= 0.25 && r1 <= 0.78) {
                let c2 = child2;
                while (c2 >= 0) {
                  const cnt2 = contours.get(c2);
                  const info2 = contourCenterAndArea(cv, cnt2);
                  cnt2.delete();
                  if (info2) {
                    const r2 = info2.area / info0.area;
                    if (r2 >= 0.08 && r2 <= 0.45) {
                      const rad = Math.sqrt(info0.area);
                      const d1 = Math.hypot(info0.cx - info1.cx, info0.cy - info1.cy) / rad;
                      const d2 = Math.hypot(info0.cx - info2.cx, info0.cy - info2.cy) / rad;
                      if (d1 < 0.18 && d2 < 0.18) {
                        const score =
                          Math.abs(r1 - 0.538) + Math.abs(r2 - 0.218) + d1 + d2 + 0.3 * (aspect - 1);
                        rawPts.push({
                          cx: (info0.cx + info1.cx + info2.cx) / 3,
                          cy: (info0.cy + info1.cy + info2.cy) / 3,
                          area: info0.area,
                          score,
                        });
                      }
                    }
                  }
                  c2 = hier[c2 * 4 + 0];
                }
              }
            }
          }
          c1 = hier[c1 * 4 + 0];
        }
      }
    } finally {
      bw.delete();
      contours.delete();
      hierarchy.delete();
    }
  }

  if (rawPts.length === 0) return [];
  rawPts.sort((a, b) => a.score - b.score);

  const clusters = [];
  for (const pt of rawPts) {
    const rad = Math.max(8, Math.sqrt(pt.area) * 0.45);
    let matched = false;
    for (const cl of clusters) {
      let mx = 0;
      let my = 0;
      for (const p of cl) {
        mx += p.cx;
        my += p.cy;
      }
      mx /= cl.length;
      my /= cl.length;
      if (Math.hypot(pt.cx - mx, pt.cy - my) < rad) {
        cl.push(pt);
        matched = true;
        break;
      }
    }
    if (!matched) clusters.push([pt]);
  }

  clusters.sort((a, b) => b.length - a.length || a[0].score - b[0].score);
  const median = (arr) => {
    const s = [...arr].sort((x, y) => x - y);
    return s[Math.floor(s.length / 2)];
  };
  return clusters.map((cl) => ({
    cx: median(cl.map((p) => p.cx)),
    cy: median(cl.map((p) => p.cy)),
    area: median(cl.map((p) => p.area)),
  }));
}

function quadArea(pts) {
  let s = 0;
  for (let i = 0; i < 4; i++) {
    const j = (i + 1) % 4;
    s += pts[i].cx * pts[j].cy - pts[j].cx * pts[i].cy;
  }
  return Math.abs(s) * 0.5;
}

function orderAndOrientCorners(gray, candidates) {
  if (candidates.length < 4) return null;
  const pool = candidates.slice(0, Math.min(candidates.length, 8));
  let chosen = pool.slice(0, 4);
  if (pool.length > 4) {
    let bestArea = -1;
    for (let a = 0; a < pool.length; a++) {
      for (let b = a + 1; b < pool.length; b++) {
        for (let c = b + 1; c < pool.length; c++) {
          for (let d = c + 1; d < pool.length; d++) {
            const quad = [pool[a], pool[b], pool[c], pool[d]];
            const areas = quad.map((p) => p.area);
            if (Math.max(...areas) / Math.max(Math.min(...areas), 1) > 3.5) continue;
            const mx = quad.reduce((acc, p) => acc + p.cx, 0) / 4;
            const my = quad.reduce((acc, p) => acc + p.cy, 0) / 4;
            quad.sort((p1, p2) => Math.atan2(p1.cy - my, p1.cx - mx) - Math.atan2(p2.cy - my, p2.cx - mx));
            const qa = quadArea(quad);
            if (qa > bestArea) {
              bestArea = qa;
              chosen = quad;
            }
          }
        }
      }
    }
  }

  const mx = chosen.reduce((acc, p) => acc + p.cx, 0) / 4;
  const my = chosen.reduce((acc, p) => acc + p.cy, 0) / 4;
  chosen.sort((p1, p2) => Math.atan2(p1.cy - my, p1.cx - mx) - Math.atan2(p2.cy - my, p2.cx - mx));

  // Basic geometric sanity check: quad must span a reasonable size
  const minEdge = Math.min(
    Math.hypot(chosen[1].cx - chosen[0].cx, chosen[1].cy - chosen[0].cy),
    Math.hypot(chosen[2].cx - chosen[1].cx, chosen[2].cy - chosen[1].cy),
    Math.hypot(chosen[3].cx - chosen[2].cx, chosen[3].cy - chosen[2].cy),
    Math.hypot(chosen[0].cx - chosen[3].cx, chosen[0].cy - chosen[3].cy)
  );
  if (minEdge < Math.min(gray.rows, gray.cols) * 0.22) return null;

  const h = gray.rows;
  const w = gray.cols;
  const gdata = gray.data;
  const scores = chosen.map(({ cx, cy, area }) => {
    const side = Math.sqrt(area);
    const rIn = Math.max(1, Math.round(side * 0.08));
    const rOut = Math.max(rIn + 2, Math.round(side * 0.22));
    const y0 = Math.max(0, Math.round(cy) - rOut);
    const y1 = Math.min(h - 1, Math.round(cy) + rOut);
    const x0 = Math.max(0, Math.round(cx) - rOut);
    const x1 = Math.min(w - 1, Math.round(cx) + rOut);
    let inSum = 0;
    let inN = 0;
    let ringSum = 0;
    let ringN = 0;
    for (let y = y0; y <= y1; y++) {
      for (let x = x0; x <= x1; x++) {
        const dist = Math.hypot(x - cx, y - cy);
        const v = gdata[y * w + x];
        if (dist <= rIn) {
          inSum += v;
          inN++;
        } else if (dist > rIn * 1.4 && dist <= rOut) {
          ringSum += v;
          ringN++;
        }
      }
    }
    return inN > 0 && ringN > 0 ? inSum / inN - ringSum / ringN : -1e9;
  });

  let tlIdx = 0;
  for (let i = 1; i < 4; i++) if (scores[i] > scores[tlIdx]) tlIdx = i;

  const ordered = [];
  for (let i = 0; i < 4; i++) {
    const p = chosen[(tlIdx + i) % 4];
    ordered.push([p.cx, p.cy]);
  }
  return ordered;
}

function matchMeshAnchors(cv, canvasFloat, { cellPx, padCells, searchCells, minCorr, cornerSearch = 3.0, minCorrCorner = 0.3 }) {
  const m = SPEC.meshN;
  const coords = getAnchorCoords1D();
  const tmplTL = renderIdealTemplateMat(cv, makeFinderPattern(true), SPEC.finderSize, cellPx, 1);
  const tmplCorner = renderIdealTemplateMat(cv, makeFinderPattern(false), SPEC.finderSize, cellPx, 1);
  const tmplAlign = renderIdealTemplateMat(cv, makeAlignmentPattern(), SPEC.alignSize, cellPx, 1);
  const wh = canvasFloat.rows;
  const ww = canvasFloat.cols;
  const srAlign = Math.round(searchCells * cellPx);
  const srCorner = Math.round(cornerSearch * cellPx);

  const pts = [];
  const dxy = [];
  const corrs = [];

  try {
    for (let iy = 0; iy < m; iy++) {
      for (let ix = 0; ix < m; ix++) {
        const isCorner = (iy === 0 || iy === m - 1) && (ix === 0 || ix === m - 1);
        const tmpl = isCorner ? (iy === 0 && ix === 0 ? tmplTL : tmplCorner) : tmplAlign;
        const sr = isCorner ? srCorner : srAlign;
        const thresh = isCorner ? minCorrCorner : minCorr;

        const th = tmpl.rows;
        const tw = tmpl.cols;
        const outX = (coords[ix] + 0.5) * cellPx;
        const outY = (coords[iy] + 0.5) * cellPx;
        const expX = padCells * cellPx + outX;
        const expY = padCells * cellPx + outY;

        const x0 = Math.max(0, Math.round(expX - tw / 2) - sr);
        const y0 = Math.max(0, Math.round(expY - th / 2) - sr);
        const x1 = Math.min(ww, Math.round(expX + tw / 2) + sr);
        const y1 = Math.min(wh, Math.round(expY + th / 2) + sr);
        if (y1 - y0 < th || x1 - x0 < tw) continue;

        const roi = canvasFloat.roi(new cv.Rect(x0, y0, x1 - x0, y1 - y0));
        const res = new cv.Mat();
        try {
          cv.matchTemplate(roi, tmpl, res, cv.TM_CCOEFF_NORMED);
          const { px, py, corr } = subpixelPeak(cv, res);
          if (corr >= thresh) {
            pts.push([outX, outY]);
            dxy.push([x0 + px + tw / 2 - expX, y0 + py + th / 2 - expY]);
            corrs.push(corr);
          }
        } finally {
          roi.delete();
          res.delete();
        }
      }
    }
  } finally {
    tmplTL.delete();
    tmplCorner.delete();
    tmplAlign.delete();
  }
  return { pts, dxy, corrs };
}

function buildTpsRemapMats(cv, pts, dxy, outSize, srcPadPx, dstPadPx = 0, gridRes = 65) {
  const wx = fitTpsWeights(pts, dxy.map((d) => d[0]), 0.05);
  const wy = fitTpsWeights(pts, dxy.map((d) => d[1]), 0.05);
  const canvasSize = Math.round(outSize + 2 * dstPadPx);
  const dxCoarse = new cv.Mat(gridRes, gridRes, cv.CV_32FC1);
  const dyCoarse = new cv.Mat(gridRes, gridRes, cv.CV_32FC1);
  const dxDense = new cv.Mat();
  const dyDense = new cv.Mat();

  try {
    const start = -dstPadPx;
    const span = outSize - 1 + 2 * dstPadPx;
    for (let gy = 0; gy < gridRes; gy++) {
      const qy = start + (gy / (gridRes - 1)) * span;
      for (let gx = 0; gx < gridRes; gx++) {
        const qx = start + (gx / (gridRes - 1)) * span;
        const idx = gy * gridRes + gx;
        dxCoarse.data32F[idx] = evalTps(pts, wx, qx, qy);
        dyCoarse.data32F[idx] = evalTps(pts, wy, qx, qy);
      }
    }
    const dsize = new cv.Size(canvasSize, canvasSize);
    cv.resize(dxCoarse, dxDense, dsize, 0, 0, cv.INTER_LINEAR);
    cv.resize(dyCoarse, dyDense, dsize, 0, 0, cv.INTER_LINEAR);

    const mapX = new cv.Mat(canvasSize, canvasSize, cv.CV_32FC1);
    const mapY = new cv.Mat(canvasSize, canvasSize, cv.CV_32FC1);
    const mx = mapX.data32F;
    const my = mapY.data32F;
    const dxd = dxDense.data32F;
    const dyd = dyDense.data32F;
    const offset = srcPadPx - dstPadPx;

    for (let y = 0; y < canvasSize; y++) {
      const baseY = y + offset;
      const rowOff = y * canvasSize;
      for (let x = 0; x < canvasSize; x++) {
        const idx = rowOff + x;
        mx[idx] = x + offset + dxd[idx];
        my[idx] = baseY + dyd[idx];
      }
    }
    return { mapX, mapY };
  } finally {
    dxCoarse.delete();
    dyCoarse.delete();
    dxDense.delete();
    dyDense.delete();
  }
}

function sampleSoftBitsFromRectified(cv, rectifiedGray, cellPx) {
  const s = SPEC.gridSize;
  const img = new cv.Mat();
  const localBg = new cv.Mat();
  const diff = new cv.Mat();
  const sq = new cv.Mat();
  const localVar = new cv.Mat();
  try {
    rectifiedGray.convertTo(img, cv.CV_32FC1);
    const sigma = 6.0 * cellPx;
    cv.GaussianBlur(img, localBg, new cv.Size(0, 0), sigma, sigma, cv.BORDER_DEFAULT);
    cv.subtract(img, localBg, diff);
    cv.multiply(diff, diff, sq);
    cv.GaussianBlur(sq, localVar, new cv.Size(0, 0), sigma, sigma, cv.BORDER_DEFAULT);

    const d = diff.data32F;
    const v = localVar.data32F;
    const width = s * cellPx;
    const margin = Math.max(1, Math.floor(cellPx / 4));
    const coreLen = cellPx - 2 * margin;
    const coreArea = coreLen * coreLen;

    const scores = new Float32Array(s * s);
    for (let gy = 0; gy < s; gy++) {
      const py0 = gy * cellPx + margin;
      for (let gx = 0; gx < s; gx++) {
        const px0 = gx * cellPx + margin;
        let acc = 0;
        for (let dy = 0; dy < coreLen; dy++) {
          const rowOff = (py0 + dy) * width + px0;
          for (let dx = 0; dx < coreLen; dx++) {
            const idx = rowOff + dx;
            acc += -d[idx] / Math.sqrt(Math.max(v[idx], 16.0));
          }
        }
        scores[gy * s + gx] = Math.max(-3.0, Math.min(3.0, acc / coreArea));
      }
    }
    return scores;
  } finally {
    img.delete();
    localBg.delete();
    diff.delete();
    sq.delete();
    localVar.delete();
  }
}

function expandFinderCornersToOuterBorder(cornersPx) {
  const c0 = SPEC.finderCenterOffset;
  const span = SPEC.gridSize - 1 - 2 * c0;
  const ratio = (c0 + 0.5) / span;
  const [tl, tr, br, bl] = cornersPx;
  const topVec = [tr[0] - tl[0], tr[1] - tl[1]];
  const botVec = [br[0] - bl[0], br[1] - bl[1]];
  const leftVec = [bl[0] - tl[0], bl[1] - tl[1]];
  const rightVec = [br[0] - tr[0], br[1] - tr[1]];
  return [
    [tl[0] - topVec[0] * ratio - leftVec[0] * ratio, tl[1] - topVec[1] * ratio - leftVec[1] * ratio],
    [tr[0] + topVec[0] * ratio - rightVec[0] * ratio, tr[1] + topVec[1] * ratio - rightVec[1] * ratio],
    [br[0] + botVec[0] * ratio + rightVec[0] * ratio, br[1] + botVec[1] * ratio + rightVec[1] * ratio],
    [bl[0] - botVec[0] * ratio + leftVec[0] * ratio, bl[1] - botVec[1] * ratio + leftVec[1] * ratio],
  ];
}

function warpReconOntoOverlayRgba(cv, reconRgba512, outW, outH, cornersPx) {
  const outerQuad = expandFinderCornersToOuterBorder(cornersPx);
  const src = new cv.Mat(512, 512, cv.CV_8UC4);
  src.data.set(reconRgba512);
  const dst = new cv.Mat(outH, outW, cv.CV_8UC4, new cv.Scalar(0, 0, 0, 0));
  const srcPts = cv.matFromArray(4, 1, cv.CV_32FC2, [0, 0, 512, 0, 512, 512, 0, 512]);
  const dstPts = cv.matFromArray(4, 1, cv.CV_32FC2, outerQuad.flat());
  const H = cv.getPerspectiveTransform(srcPts, dstPts);
  try {
    cv.warpPerspective(
      src,
      dst,
      H,
      new cv.Size(outW, outH),
      cv.INTER_LINEAR,
      cv.BORDER_CONSTANT,
      new cv.Scalar(0, 0, 0, 0)
    );
    return { overlayRgba: new Uint8ClampedArray(dst.data), outerQuad };
  } finally {
    src.delete();
    dst.delete();
    srcPts.delete();
    dstPts.delete();
    H.delete();
  }
}

async function runVqDecode(tokensInt32, reqId) {
  const sess = await ensureDecoder(reqId);
  const ort = ensureOrt();
  const clamped = new Int32Array(4096);
  for (let i = 0; i < 4096; i++) clamped[i] = Math.max(0, Math.min(4095, tokensInt32[i]));
  const inputTensor = new ort.Tensor("int32", clamped, [1, 64, 64]);
  const t0 = performance.now();
  const outputs = await sess.run({ tokens: inputTensor });
  const vqMs = performance.now() - t0;

  const chw = outputs.image.data;
  const hw = 512 * 512;
  const rgba = new Uint8ClampedArray(hw * 4);
  for (let i = 0; i < hw; i++) {
    const p = i * 4;
    rgba[p] = Math.max(0, Math.min(255, Math.round(chw[i] * 255)));
    rgba[p + 1] = Math.max(0, Math.min(255, Math.round(chw[hw + i] * 255)));
    rgba[p + 2] = Math.max(0, Math.min(255, Math.round(chw[2 * hw + i] * 255)));
    rgba[p + 3] = 255;
  }
  return { rgba, vqMs };
}

function runOpenCvExtract(
  cv,
  rgbaData,
  width,
  height,
  tables,
  { cellPx = 8, presetCorners = null, onStep = null } = {}
) {
  const t0 = performance.now();
  const rgba = new cv.Mat(height, width, cv.CV_8UC4);
  rgba.data.set(rgbaData);
  const gray = new cv.Mat();
  let warped = null;
  let warpedFloat = null;
  let rectified = null;

  try {
    cv.cvtColor(rgba, gray, cv.COLOR_RGBA2GRAY);
    let cornersPx = presetCorners;
    if (!cornersPx) {
      const candidates = detectFinderCandidates(cv, gray, { fast: false });
      cornersPx = orderAndOrientCorners(gray, candidates);
      if (!cornersPx) {
        throw new Error(`Expected 4 corner finders, detected ${candidates.length}`);
      }
    }
    onStep?.("corners_locked", { cornersPx, pct: 0.1 });

    const padCells = 18;
    const canvasCells = SPEC.gridSize + 2 * padCells;
    const canvasPx = canvasCells * cellPx;
    const idealCorners = getCornerCenters();

    const srcMat = cv.matFromArray(4, 1, cv.CV_32FC2, cornersPx.flat());
    const dstMat = cv.matFromArray(
      4,
      1,
      cv.CV_32FC2,
      idealCorners.flatMap(([x, y]) => [(x + padCells + 0.5) * cellPx, (y + padCells + 0.5) * cellPx])
    );
    const H = cv.getPerspectiveTransform(srcMat, dstMat);
    warped = new cv.Mat();
    try {
      cv.warpPerspective(
        gray,
        warped,
        H,
        new cv.Size(canvasPx, canvasPx),
        cv.INTER_LINEAR,
        cv.BORDER_REPLICATE,
        new cv.Scalar()
      );
    } finally {
      srcMat.delete();
      dstMat.delete();
      H.delete();
    }

    warpedFloat = new cv.Mat();
    warped.convertTo(warpedFloat, cv.CV_32FC1);
    const outSize = SPEC.gridSize * cellPx;
    const padPx = padCells * cellPx;

    let p1 = matchMeshAnchors(cv, warpedFloat, { cellPx, padCells, searchCells: 15.0, minCorr: 0.52 });
    if (p1.pts.length >= 12) {
      const keep = rejectOutliers(p1.pts, p1.dxy, 4.0 * cellPx);
      p1 = {
        pts: p1.pts.filter((_, i) => keep[i]),
        dxy: p1.dxy.filter((_, i) => keep[i]),
        corrs: p1.corrs.filter((_, i) => keep[i]),
      };
    }

    let anchorsFound = p1.pts.length;
    let corrsFinal = p1.corrs;

    if (p1.pts.length < 4) {
      rectified = warped.roi(new cv.Rect(padPx, padPx, outSize, outSize)).clone();
    } else {
      onStep?.("mesh_pass1", { cornersPx, pct: 0.18 });
      const pad2Cells = 5;
      const pad2Px = pad2Cells * cellPx;
      const { mapX: mapX1, mapY: mapY1 } = buildTpsRemapMats(cv, p1.pts, p1.dxy, outSize, padPx, pad2Px);
      const pass1 = new cv.Mat();
      const pass1Float = new cv.Mat();
      try {
        cv.remap(warped, pass1, mapX1, mapY1, cv.INTER_LINEAR, cv.BORDER_REPLICATE, new cv.Scalar());
        pass1.convertTo(pass1Float, cv.CV_32FC1);

        let p2 = matchMeshAnchors(cv, pass1Float, { cellPx, padCells: pad2Cells, searchCells: 3.0, minCorr: 0.45 });
        if (p2.pts.length >= 12) {
          const keep2 = rejectOutliers(p2.pts, p2.dxy, 1.5 * cellPx);
          p2 = {
            pts: p2.pts.filter((_, i) => keep2[i]),
            dxy: p2.dxy.filter((_, i) => keep2[i]),
            corrs: p2.corrs.filter((_, i) => keep2[i]),
          };
        }
        if (p2.pts.length < 4) {
          rectified = pass1.roi(new cv.Rect(pad2Px, pad2Px, outSize, outSize)).clone();
        } else {
          anchorsFound = p2.pts.length;
          corrsFinal = p2.corrs;
          const { mapX: mapX2, mapY: mapY2 } = buildTpsRemapMats(cv, p2.pts, p2.dxy, outSize, pad2Px, 0);
          const finalMapX = new cv.Mat();
          const finalMapY = new cv.Mat();
          rectified = new cv.Mat();
          try {
            cv.remap(mapX1, finalMapX, mapX2, mapY2, cv.INTER_LINEAR, cv.BORDER_REPLICATE, new cv.Scalar());
            cv.remap(mapY1, finalMapY, mapX2, mapY2, cv.INTER_LINEAR, cv.BORDER_REPLICATE, new cv.Scalar());
            cv.remap(warped, rectified, finalMapX, finalMapY, cv.INTER_LINEAR, cv.BORDER_REPLICATE, new cv.Scalar());
          } finally {
            mapX2.delete();
            mapY2.delete();
            finalMapX.delete();
            finalMapY.delete();
          }
        }
      } finally {
        mapX1.delete();
        mapY1.delete();
        pass1.delete();
        pass1Float.delete();
      }
    }

    onStep?.("sampling_bits", { cornersPx, pct: 0.24 });
    const cellScores = sampleSoftBitsFromRectified(cv, rectified, cellPx);
    const dataIndices = getDataIndices();
    const cap = SPEC.capacityBits;
    const rawSoft = new Float32Array(cap);
    const wMask = tables.whitening;
    for (let i = 0; i < cap; i++) {
      const v = cellScores[dataIndices[i]];
      rawSoft[i] = wMask[i] === 1 ? -v : v;
    }
    const unshuffled = new Float32Array(cap);
    const perm = tables.perm;
    for (let i = 0; i < cap; i++) unshuffled[perm[i]] = rawSoft[i];

    const softBits = unshuffled.slice(0, SPEC.payloadBits);
    const meanAnchorCorr =
      corrsFinal.length > 0 ? corrsFinal.reduce((a, b) => a + b, 0) / corrsFinal.length : 0;

    return {
      softBits,
      cornersPx,
      anchorsFound,
      meanAnchorCorr,
      cvMs: performance.now() - t0,
    };
  } finally {
    rgba.delete();
    gray.delete();
    if (warped) warped.delete();
    if (warpedFloat) warpedFloat.delete();
    if (rectified) rectified.delete();
  }
}

// ============================================================
// Message Dispatcher
// ============================================================
self.onmessage = async (ev) => {
  const msg = ev.data;
  const { type, reqId } = msg;

  try {
    if (type === "prepare_scanner") {
      self.postMessage({ type: "stage", reqId, stage: "loading_opencv" });
      await Promise.all([ensureSpecTables(), ensureOpenCV()]);
      await ensureDecoder(reqId);
      self.postMessage({ type: "result", reqId, ok: true });
      return;
    }

    if (type === "reset_fusion") {
      accumulatedSoftFrames = [];
      self.postMessage({ type: "result", reqId, ok: true });
      return;
    }

    if (type === "detect_fast") {
      const cv = await ensureOpenCV();
      const { rgbaBuffer, width, height } = msg;
      const rgba = new cv.Mat(height, width, cv.CV_8UC4);
      rgba.data.set(new Uint8ClampedArray(rgbaBuffer));
      const gray = new cv.Mat();
      try {
        cv.cvtColor(rgba, gray, cv.COLOR_RGBA2GRAY);
        const candidates = detectFinderCandidates(cv, gray, { fast: true });
        const corners = orderAndOrientCorners(gray, candidates);
        if (corners) {
          const cornersNorm = corners.map(([x, y]) => [x / width, y / height]);
          self.postMessage({ type: "result", reqId, found: true, cornersNorm });
        } else {
          self.postMessage({ type: "result", reqId, found: false });
        }
      } finally {
        rgba.delete();
        gray.delete();
      }
      return;
    }

    if (type === "decode_frame") {
      const { rgbaBuffer, width, height, accumulate = true, presetCorners = null } = msg;
      const tables = await ensureSpecTables();
      const cv = await ensureOpenCV();

      self.postMessage({ type: "stage", reqId, stage: "aligning", pct: 0.06 });
      const extracted = runOpenCvExtract(cv, new Uint8ClampedArray(rgbaBuffer), width, height, tables, {
        cellPx: 8,
        presetCorners,
        onStep: (substage, info) => {
          self.postMessage({ type: "stage", reqId, stage: substage, ...info });
        },
      });

      if (accumulate) {
        accumulatedSoftFrames.push(extracted.softBits);
      } else {
        accumulatedSoftFrames = [extracted.softBits];
      }
      const bits = fuseSoftBits(accumulatedSoftFrames);
      const tokens = bitsToTokens(bits);

      self.postMessage({
        type: "stage",
        reqId,
        stage: "decoding",
        anchorsFound: extracted.anchorsFound,
        fusedCount: accumulatedSoftFrames.length,
        cornersPx: extracted.cornersPx,
      });

      const { rgba: reconRgba, vqMs } = await runVqDecode(tokens, reqId);
      const { overlayRgba, outerQuad } = warpReconOntoOverlayRgba(
        cv,
        reconRgba,
        width,
        height,
        extracted.cornersPx
      );

      self.postMessage(
        {
          type: "result",
          reqId,
          reconBuffer: reconRgba.buffer,
          overlayBuffer: overlayRgba.buffer,
          width,
          height,
          cornersPx: extracted.cornersPx,
          outerQuad,
          anchorsFound: extracted.anchorsFound,
          meanAnchorCorr: extracted.meanAnchorCorr,
          fusedCount: accumulatedSoftFrames.length,
          cvMs: extracted.cvMs,
          vqMs,
        },
        [reconRgba.buffer, overlayRgba.buffer]
      );
      return;
    }

    if (type === "decode_tokens") {
      const tokens = new Int32Array(msg.tokensBuffer);
      const { rgba, vqMs } = await runVqDecode(tokens, reqId);
      self.postMessage(
        { type: "result", reqId, reconBuffer: rgba.buffer, vqMs },
        [rgba.buffer]
      );
      return;
    }

    if (type === "encode_image") {
      const sess = await ensureEncoder(reqId);
      const ort = ensureOrt();
      const rgba = new Uint8ClampedArray(msg.rgbaBuffer);
      const hw = 512 * 512;
      const chw = new Float32Array(3 * hw);
      for (let i = 0; i < hw; i++) {
        const p = i * 4;
        chw[i] = rgba[p] / 255.0;
        chw[hw + i] = rgba[p + 1] / 255.0;
        chw[2 * hw + i] = rgba[p + 2] / 255.0;
      }
      self.postMessage({ type: "stage", reqId, stage: "encoding" });
      const inputTensor = new ort.Tensor("float32", chw, [1, 3, 512, 512]);
      const t0 = performance.now();
      const outputs = await sess.run({ image: inputTensor });
      const encMs = performance.now() - t0;
      const tokens = new Int32Array(outputs.tokens.data);
      self.postMessage(
        { type: "result", reqId, tokensBuffer: tokens.buffer, encMs },
        [tokens.buffer]
      );
      return;
    }

    throw new Error(`Unknown worker message type: ${type}`);
  } catch (err) {
    self.postMessage({ type: "error", reqId, message: err?.message || String(err) });
  }
};
