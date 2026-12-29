/**
 * NeuroQR v1 (SPEC_V1_231) 2D code layout, bit packing, interleaving, whitening, and canvas render.
 * Bit-for-bit compatible with Python `neuroqr.code2d.SPEC_V1_231`.
 */

export const SPEC = Object.freeze({
  name: "v1_231",
  gridSize: 231,
  meshN: 7,
  meshStep: 36,
  finderSize: 15,
  finderMargin: 2,
  finderCenterOffset: 7,
  alignSize: 5,
  alignMargin: 1,
  quietZone: 8,
  capacityBits: 50000,
  payloadBits: 49152, // 64 * 64 * 12
  tokenGridSize: 64,
  bitsPerToken: 12,
});

export function getAnchorCoords1D() {
  const coords = [];
  for (let i = 0; i < SPEC.meshN; i++) {
    coords.push(SPEC.finderCenterOffset + i * SPEC.meshStep);
  }
  return coords;
}

export function getCornerCenters() {
  const c0 = SPEC.finderCenterOffset;
  const c1 = SPEC.gridSize - 1 - c0;
  return [
    [c0, c0],
    [c1, c0],
    [c1, c1],
    [c0, c1],
  ];
}

export function makeFinderPattern(whiteCenterHole = false) {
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

export function makeAlignmentPattern() {
  const a = SPEC.alignSize;
  const pat = new Uint8Array(a * a);
  pat.fill(1);
  for (let y = 1; y < 4; y++) {
    for (let x = 1; x < 4; x++) pat[y * a + x] = 0;
  }
  pat[2 * a + 2] = 1;
  return pat;
}

let _cachedTemplate = null;

export function getTemplateAndDataIndices() {
  if (_cachedTemplate) return _cachedTemplate;

  const s = SPEC.gridSize;
  const fixed = new Uint8Array(s * s);
  const dataMask = new Uint8Array(s * s);
  dataMask.fill(1);

  const f = SPEC.finderSize;
  const box = f + SPEC.finderMargin;

  // Reserve 4 corner boxes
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

  // Draw 4 corner finders
  const finderTL = makeFinderPattern(true);
  const finderStd = makeFinderPattern(false);
  const corners = [
    [0, 0, finderTL],
    [0, s - f, finderStd],
    [s - f, s - f, finderStd],
    [s - f, 0, finderStd],
  ];
  for (const [y0, x0, pat] of corners) {
    for (let dy = 0; dy < f; dy++) {
      for (let dx = 0; dx < f; dx++) {
        fixed[(y0 + dy) * s + (x0 + dx)] = pat[dy * f + dx];
      }
    }
  }

  // Reserve and draw interior alignment bullseyes
  const a = SPEC.alignSize;
  const halfA = Math.floor(a / 2);
  const halfRes = halfA + SPEC.alignMargin;
  const bullseye = makeAlignmentPattern();
  const coords = getAnchorCoords1D();

  for (let iy = 0; iy < SPEC.meshN; iy++) {
    for (let ix = 0; ix < SPEC.meshN; ix++) {
      if ((iy === 0 || iy === SPEC.meshN - 1) && (ix === 0 || ix === SPEC.meshN - 1)) {
        continue;
      }
      const cy = coords[iy];
      const cx = coords[ix];
      for (let y = cy - halfRes; y <= cy + halfRes; y++) {
        for (let x = cx - halfRes; x <= cx + halfRes; x++) {
          dataMask[y * s + x] = 0;
        }
      }
      for (let dy = -halfA; dy <= halfA; dy++) {
        for (let dx = -halfA; dx <= halfA; dx++) {
          fixed[(cy + dy) * s + (cx + dx)] = bullseye[(dy + halfA) * a + (dx + halfA)];
        }
      }
    }
  }

  const dataIndices = new Int32Array(SPEC.capacityBits);
  let k = 0;
  for (let i = 0; i < s * s; i++) {
    if (dataMask[i] === 1) dataIndices[k++] = i;
  }
  if (k !== SPEC.capacityBits) {
    throw new Error(`Unexpected data capacity: ${k} !== ${SPEC.capacityBits}`);
  }

  _cachedTemplate = { fixed, dataMask, dataIndices };
  return _cachedTemplate;
}

export async function loadSpecTables(url = "./assets/spec_v1_231.bin") {
  const resp = await fetch(url);
  if (!resp.ok) throw new Error(`Failed to fetch ${url}: ${resp.status}`);
  const buf = await resp.arrayBuffer();
  const cap = SPEC.capacityBits;
  if (buf.byteLength !== cap * 2 + cap) {
    throw new Error(`Invalid spec_v1_231.bin size: ${buf.byteLength}`);
  }
  const perm = new Uint16Array(buf, 0, cap);
  const whitening = new Uint8Array(buf, cap * 2, cap);
  return { perm, whitening };
}

/** Pack int32 tokens `[4096]` (0..4095) into MSB-first Uint8Array `{0, 1}` of length 49,152. */
export function tokensToBits(tokens) {
  const n = tokens.length;
  const bpt = SPEC.bitsPerToken;
  const bits = new Uint8Array(n * bpt);
  for (let i = 0; i < n; i++) {
    const val = tokens[i] & 0xfff;
    const base = i * bpt;
    for (let b = 0; b < bpt; b++) {
      bits[base + b] = (val >>> (bpt - 1 - b)) & 1;
    }
  }
  return bits;
}

/** Unpack MSB-first Uint8Array `{0, 1}` of length 49,152 back into Int32Array `[4096]`. */
export function bitsToTokens(bits) {
  const bpt = SPEC.bitsPerToken;
  const n = Math.floor(bits.length / bpt);
  const tokens = new Int32Array(n);
  for (let i = 0; i < n; i++) {
    const base = i * bpt;
    let val = 0;
    for (let b = 0; b < bpt; b++) {
      val = (val << 1) | (bits[base + b] & 1);
    }
    tokens[i] = val;
  }
  return tokens;
}

/** Encode payload bits into a 231x231 cell grid (`1` = black, `0` = white). */
export function encodeBitsToGrid(
  payloadBits,
  tables,
  { useInterleave = true, useWhitening = true } = {}
) {
  const cap = SPEC.capacityBits;
  const full = new Uint8Array(cap);
  full.set(payloadBits.subarray(0, Math.min(payloadBits.length, cap)));

  let mapped = full;
  if (useInterleave) {
    mapped = new Uint8Array(cap);
    const perm = tables.perm;
    for (let i = 0; i < cap; i++) {
      mapped[i] = full[perm[i]];
    }
  }
  if (useWhitening) {
    const out = new Uint8Array(cap);
    const w = tables.whitening;
    for (let i = 0; i < cap; i++) {
      out[i] = mapped[i] ^ w[i];
    }
    mapped = out;
  }

  const { fixed, dataIndices } = getTemplateAndDataIndices();
  const grid = new Uint8Array(fixed);
  for (let i = 0; i < cap; i++) {
    grid[dataIndices[i]] = mapped[i];
  }
  return grid;
}

/** Extract payload bits directly from a 231x231 cell grid (used in Noise Lab). */
export function extractBitsFromGrid(
  grid,
  tables,
  { useInterleave = true, useWhitening = true } = {}
) {
  const cap = SPEC.capacityBits;
  const { dataIndices } = getTemplateAndDataIndices();
  let mapped = new Uint8Array(cap);
  for (let i = 0; i < cap; i++) {
    mapped[i] = grid[dataIndices[i]] & 1;
  }
  if (useWhitening) {
    const w = tables.whitening;
    for (let i = 0; i < cap; i++) {
      mapped[i] ^= w[i];
    }
  }
  if (useInterleave) {
    const restored = new Uint8Array(cap);
    const perm = tables.perm;
    for (let i = 0; i < cap; i++) {
      restored[perm[i]] = mapped[i];
    }
    mapped = restored;
  }
  return mapped.subarray(0, SPEC.payloadBits);
}

/** Render a 231x231 grid onto an HTMLCanvasElement with white quiet zone. */
export function renderGridToCanvas(grid, canvas, cellPx = 4) {
  const s = SPEC.gridSize;
  const qz = SPEC.quietZone;
  const totalCells = s + 2 * qz;
  const dim = totalCells * cellPx;
  canvas.width = dim;
  canvas.height = dim;

  const ctx = canvas.getContext("2d");
  const imgData = ctx.createImageData(dim, dim);
  const px = imgData.data;
  px.fill(255); // White background & alpha=255

  for (let gy = 0; gy < s; gy++) {
    const py0 = (gy + qz) * cellPx;
    for (let gx = 0; gx < s; gx++) {
      if (grid[gy * s + gx] === 1) {
        const px0 = (gx + qz) * cellPx;
        for (let dy = 0; dy < cellPx; dy++) {
          let idx = ((py0 + dy) * dim + px0) * 4;
          for (let dx = 0; dx < cellPx; dx++) {
            px[idx] = 0;
            px[idx + 1] = 0;
            px[idx + 2] = 0;
            idx += 4;
          }
        }
      }
    }
  }
  ctx.putImageData(imgData, 0, 0);
}

/** Compute PSNR (dB) between two RGBA ImageData buffers of identical dimensions. */
export function computePsnrRgba(refData, recData) {
  const n = refData.length;
  let mse = 0;
  let count = 0;
  for (let i = 0; i < n; i += 4) {
    const dr = refData[i] - recData[i];
    const dg = refData[i + 1] - recData[i + 1];
    const db = refData[i + 2] - recData[i + 2];
    mse += dr * dr + dg * dg + db * db;
    count += 3;
  }
  mse /= count;
  if (mse < 1e-9) return Infinity;
  return 10 * Math.log10((255 * 255) / mse);
}

export function computeBer(a, b) {
  let diff = 0;
  for (let i = 0; i < a.length; i++) {
    if (a[i] !== b[i]) diff++;
  }
  return diff / a.length;
}
