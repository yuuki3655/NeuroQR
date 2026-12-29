/**
 * NeuroQR Static Web Demo UI Controller (Web Worker backed — zero main-thread freezes!)
 *  Tab 1: Encode (Photo -> VQ-f8 -> NeuroQR v1 PNG)
 *  Tab 2: Noise Lab (Interactive BER slider + Smudge/Glare brush + Live VQ-f8 Decode)
 *  Tab 3: Decode & Fullscreen Auto-Scan AR Camera (QR-style auto recognition + on-code 60fps spinner + AR overlay)
 */

import {
  SPEC,
  bitsToTokens,
  computeBer,
  computePsnrRgba,
  encodeBitsToGrid,
  extractBitsFromGrid,
  loadSpecTables,
  renderGridToCanvas,
  tokensToBits,
} from "./spec_v1.js";

const OVERLAY_OPACITY_STEPS = [1.0, 0.72, 0.0];
const STORAGE_VQ_MS_KEY = "neuroqr_est_vq_ms";
const STORAGE_ENC_MS_KEY = "neuroqr_est_enc_ms";

function getEstimatedVqMs() {
  try {
    const saved = Number(localStorage.getItem(STORAGE_VQ_MS_KEY));
    if (Number.isFinite(saved) && saved >= 1500 && saved <= 240000) return saved;
  } catch {}
  return isMobileViewport() ? 55000 : 18000;
}

function saveMeasuredVqMs(ms) {
  try {
    if (Number.isFinite(ms) && ms >= 1000 && ms <= 240000) {
      localStorage.setItem(STORAGE_VQ_MS_KEY, String(Math.round(ms)));
    }
  } catch {}
}

function getEstimatedEncMs() {
  try {
    const saved = Number(localStorage.getItem(STORAGE_ENC_MS_KEY));
    if (Number.isFinite(saved) && saved >= 1000 && saved <= 240000) return saved;
  } catch {}
  return isMobileViewport() ? 28000 : 9000;
}

function saveMeasuredEncMs(ms) {
  try {
    if (Number.isFinite(ms) && ms >= 500 && ms <= 240000) {
      localStorage.setItem(STORAGE_ENC_MS_KEY, String(Math.round(ms)));
    }
  } catch {}
}

// ============================================================
// Background Web Worker RPC Client
// ============================================================
class NeuroWorkerClient {
  constructor() {
    this.worker = new Worker("./js/decode_worker.js");
    this.nextId = 1;
    this.pending = new Map();
    this.worker.onmessage = (ev) => {
      const msg = ev.data;
      const entry = this.pending.get(msg.reqId);
      if (!entry) return;
      if (msg.type === "progress") {
        entry.onProgress?.(msg.loaded, msg.total, msg.label);
      } else if (msg.type === "stage") {
        entry.onStage?.(msg);
      } else if (msg.type === "result") {
        this.pending.delete(msg.reqId);
        entry.resolve(msg);
      } else if (msg.type === "error") {
        this.pending.delete(msg.reqId);
        entry.reject(new Error(msg.message));
      }
    };
    this.worker.onerror = (err) => {
      for (const entry of this.pending.values()) {
        entry.reject(new Error(err.message || "Worker crashed"));
      }
      this.pending.clear();
    };
  }

  call(type, payload = {}, { transfer = [], onProgress = null, onStage = null } = {}) {
    return new Promise((resolve, reject) => {
      const reqId = this.nextId++;
      this.pending.set(reqId, { resolve, reject, onProgress, onStage });
      this.worker.postMessage({ type, reqId, ...payload }, transfer);
    });
  }
}

const workerClient = new NeuroWorkerClient();

const state = {
  tables: null,
  refCanvas: document.createElement("canvas"),
  cleanTokens: null,
  cleanBits: null,
  // Noise Lab state
  labCleanGrid: null,
  labNoisyGrid: null,
  labBrushMode: "glare",
  labDrawing: false,
  labBer: 0.03,
  // Camera & Auto-Scan AR state
  stream: null,
  isFullscreenAr: false,
  isFrozenFrame: false,
  scannerReady: false,
  decodingActive: false,
  autoScanTimer: null,
  autoScanBusy: false,
  lastDetectedNorm: null,
  stableHitCount: 0,
  fusedCount: 0,
  overlayStepIdx: 0,
  hasArResult: false,
  detectCanvas: document.createElement("canvas"),
  vqProgressTimer: null,
  encProgressTimer: null,
  encodeRunId: 0,
  encodingActive: false,
};

state.refCanvas.width = 512;
state.refCanvas.height = 512;

const $ = (id) => document.getElementById(id);
const isMobileViewport = () => window.matchMedia("(max-width: 768px)").matches;

function setStatus(msg, progress = null) {
  $("statusText").textContent = msg;
  const bar = $("progressWrap");
  const fill = $("progressFill");
  if (progress === null) {
    bar.classList.add("hidden");
  } else {
    bar.classList.remove("hidden");
    fill.style.width = `${Math.max(0, Math.min(100, progress * 100)).toFixed(1)}%`;
  }
}

function setCameraHud(visible, { title = "", detail = "", progress = null, spinner = true } = {}) {
  const hud = $("cameraHud");
  if (!visible) {
    hud.classList.add("hidden");
    return;
  }
  // Never show both centered download HUD and on-code spinner at the same time
  $("codeSpinner").classList.add("hidden");
  hud.classList.remove("hidden");
  $("cameraHudTitle").textContent = title;
  $("cameraHudDetail").textContent = detail;
  $("cameraHudSpinner").classList.toggle("hidden", !spinner);

  const barWrap = $("cameraHudBarWrap");
  const barFill = $("cameraHudBarFill");
  if (progress === null) {
    barWrap.classList.add("hidden");
  } else {
    barWrap.classList.remove("hidden");
    barFill.style.width = `${Math.max(0, Math.min(100, progress * 100)).toFixed(1)}%`;
  }
}

function stopVqProgressTimer() {
  if (state.vqProgressTimer) {
    clearInterval(state.vqProgressTimer);
    state.vqProgressTimer = null;
  }
}

/**
 * Position and display the 60fps processing spinner + progress bar directly at the center
 * of the detected 2D code, accounting for `object-fit: cover` (fullscreen) or `contain`.
 */
function setCodeSpinner(
  visible,
  { label = "復元中...", note = "", detail = "", progress = 0, cornersPx = null, frameW = 0, frameH = 0 } = {}
) {
  const el = $("codeSpinner");
  if (!visible) {
    stopVqProgressTimer();
    el.classList.add("hidden");
    return;
  }
  $("codeSpinnerLabel").textContent = label;
  const noteEl = $("codeSpinnerNote");
  if (note) {
    noteEl.textContent = note;
    noteEl.classList.remove("hidden");
  } else {
    noteEl.classList.add("hidden");
  }
  const pct = Math.max(0, Math.min(100, Math.round(progress * 100)));
  $("codeSpinnerDetail").textContent = detail || `${pct}%`;
  $("codeSpinnerBarFill").style.width = `${pct}%`;

  let leftPx = null;
  let topPx = null;
  if (cornersPx && frameW > 0 && frameH > 0) {
    const cx = (cornersPx[0][0] + cornersPx[1][0] + cornersPx[2][0] + cornersPx[3][0]) / 4;
    const cy = (cornersPx[0][1] + cornersPx[1][1] + cornersPx[2][1] + cornersPx[3][1]) / 4;
    const stage = $("cameraStage");
    const cw = stage.clientWidth;
    const ch = stage.clientHeight;
    if (cw > 0 && ch > 0) {
      const isCover = stage.classList.contains("fullscreen");
      const scale = isCover ? Math.max(cw / frameW, ch / frameH) : Math.min(cw / frameW, ch / frameH);
      const offX = (cw - frameW * scale) / 2;
      const offY = (ch - frameH * scale) / 2;
      leftPx = Math.max(115, Math.min(cw - 115, offX + cx * scale));
      topPx = Math.max(90, Math.min(ch - 120, offY + cy * scale));
    }
  }

  el.style.left = leftPx !== null ? `${leftPx.toFixed(1)}px` : "50%";
  el.style.top = topPx !== null ? `${topPx.toFixed(1)}px` : "50%";
  el.classList.remove("hidden");
}

function startVqEstimatedProgress({ label, cornersPx, frameW, frameH }) {
  stopVqProgressTimer();
  const estMs = getEstimatedVqMs();
  const t0 = performance.now();
  const startFrac = 0.28;
  const maxFrac = 0.95;

  const tick = () => {
    const elapsed = performance.now() - t0;
    const ratio = elapsed / estMs;
    // Linear up to ~85% of estimate, then smooth asymptotic ease toward 95% if slower than expected
    const curved = ratio <= 0.85 ? ratio : 0.85 + 0.15 * (1 - Math.exp(-(ratio - 0.85) * 2.5));
    const frac = startFrac + (maxFrac - startFrac) * Math.min(1, curved);
    const pct = Math.round(frac * 100);
    setCodeSpinner(true, {
      label,
      note: "この処理は1分前後かかります",
      detail: `${pct}% • ${(elapsed / 1000).toFixed(1)}s / 約${(estMs / 1000).toFixed(0)}s`,
      progress: frac,
      cornersPx,
      frameW,
      frameH,
    });
  };
  tick();
  state.vqProgressTimer = setInterval(tick, 120);
}

function modelProgressCb(label, { showInCameraHud = false } = {}) {
  return (loaded, total) => {
    const mb = (loaded / (1024 * 1024)).toFixed(1);
    const tot = (total / (1024 * 1024)).toFixed(1);
    const frac = total > 0 ? loaded / total : 0;
    const pct = Math.round(frac * 100);
    setStatus(`Downloading ${label} (${mb} / ${tot} MB, ${pct}%)...`, frac);
    if (showInCameraHud) {
      setCameraHud(true, {
        title: "オフラインAIモデルをダウンロード中...",
        detail: `${mb} / ${tot} MB (${pct}%)`,
        progress: frac,
        spinner: true,
      });
    }
  };
}

function drawCenterCrop512(img, targetCanvas) {
  targetCanvas.width = 512;
  targetCanvas.height = 512;
  const ctx = targetCanvas.getContext("2d");
  const side = Math.min(img.naturalWidth || img.width, img.naturalHeight || img.height);
  const sx = Math.floor(((img.naturalWidth || img.width) - side) / 2);
  const sy = Math.floor(((img.naturalHeight || img.height) - side) / 2);
  ctx.imageSmoothingEnabled = true;
  ctx.imageSmoothingQuality = "high";
  ctx.drawImage(img, sx, sy, side, side, 0, 0, 512, 512);
}

function loadImageElement(src) {
  return new Promise((resolve, reject) => {
    const img = new Image();
    img.crossOrigin = "anonymous";
    img.onload = () => resolve(img);
    img.onerror = () => reject(new Error(`Failed to load image: ${src}`));
    img.src = src;
  });
}

function paintRgbaOnCanvas(rgbaBuffer, width, height, canvas) {
  canvas.width = width;
  canvas.height = height;
  const ctx = canvas.getContext("2d");
  const imgData = new ImageData(new Uint8ClampedArray(rgbaBuffer), width, height);
  ctx.putImageData(imgData, 0, 0);
  return imgData;
}

// ============================================================
// Tab Navigation
// ============================================================
function switchTab(target) {
  document.querySelectorAll(".tab-btn").forEach((b) => b.classList.toggle("active", b.dataset.tab === target));
  document
    .querySelectorAll(".tab-panel")
    .forEach((p) => p.classList.toggle("active", p.id === `tab-${target}`));
  if (target !== "decode") stopCamera();
}

function initTabs() {
  document.querySelectorAll(".tab-btn").forEach((btn) => {
    btn.addEventListener("click", () => switchTab(btn.dataset.tab));
  });
}

// ============================================================
// Tab 1: Encode (Photo -> NeuroQR v1 PNG, in Web Worker)
// ============================================================
function syncReferenceAndLab(tokens) {
  state.cleanTokens = new Int32Array(tokens);
  state.cleanBits = tokensToBits(state.cleanTokens);

  const grid = encodeBitsToGrid(state.cleanBits, state.tables, {
    useInterleave: true,
    useWhitening: true,
  });
  renderGridToCanvas(grid, $("encodeQrCanvas"), 4);

  const labRef = $("labRefCanvas");
  labRef.width = 512;
  labRef.height = 512;
  labRef.getContext("2d").drawImage(state.refCanvas, 0, 0);
  rebuildLabGrid();
}

function stopEncProgressTimer() {
  if (state.encProgressTimer) {
    clearInterval(state.encProgressTimer);
    state.encProgressTimer = null;
  }
}

function setEncodeHud(visible, { title = "", detail = "", progress = 0 } = {}) {
  const hud = $("encodeHud");
  if (!visible) {
    stopEncProgressTimer();
    hud.classList.add("hidden");
    return;
  }
  hud.classList.remove("hidden");
  $("encodeHudTitle").textContent = title;
  const pct = Math.max(0, Math.min(100, Math.round(progress * 100)));
  $("encodeHudDetail").textContent = detail || `${pct}%`;
  $("encodeHudBarFill").style.width = `${pct}%`;
}

function startEncEstimatedProgress() {
  stopEncProgressTimer();
  const estMs = getEstimatedEncMs();
  const t0 = performance.now();
  const tick = () => {
    const elapsed = performance.now() - t0;
    const ratio = elapsed / estMs;
    const curved = ratio <= 0.85 ? ratio : 0.85 + 0.15 * (1 - Math.exp(-(ratio - 0.85) * 2.5));
    const frac = 0.08 + 0.87 * Math.min(1, curved);
    const pct = Math.round(frac * 100);
    setEncodeHud(true, {
      title: "NeuroQR を生成中...",
      detail: `${pct}% • ${(elapsed / 1000).toFixed(1)}s / 約${(estMs / 1000).toFixed(0)}s`,
      progress: frac,
    });
  };
  tick();
  state.encProgressTimer = setInterval(tick, 120);
}

function clearEncodeQrCanvas() {
  const canvas = $("encodeQrCanvas");
  const ctx = canvas.getContext("2d");
  ctx.fillStyle = "#070b14";
  ctx.fillRect(0, 0, canvas.width, canvas.height);
}

async function handleEncodeFile(file) {
  const url = URL.createObjectURL(file);
  try {
    const img = await loadImageElement(url);
    drawCenterCrop512(img, state.refCanvas);
    drawCenterCrop512(img, $("encodeInputCanvas"));
    // Immediately clear stale QR code & disable download button until new encode completes
    clearEncodeQrCanvas();
    $("btnDownloadQr").disabled = true;
    $("encodeMeta").textContent = `Loaded ${file.name} -> encoding automatically...`;
  } finally {
    URL.revokeObjectURL(url);
  }
  await runEncode();
}

async function runEncode() {
  const runId = ++state.encodeRunId;
  state.encodingActive = true;
  $("btnEncode").disabled = true;
  $("btnDownloadQr").disabled = true;
  clearEncodeQrCanvas();

  try {
    setStatus("Loading VQ-f8 INT8 Encoder (25.4 MB, runs in background worker)...", 0);
    setEncodeHud(true, {
      title: "オフラインAIモデルを準備中...",
      detail: "VQ-f8 Encoder (25.4 MB)",
      progress: 0,
    });

    const imgData = state.refCanvas.getContext("2d").getImageData(0, 0, 512, 512);
    const copyBuf = new Uint8ClampedArray(imgData.data).buffer;
    const res = await workerClient.call(
      "encode_image",
      { rgbaBuffer: copyBuf },
      {
        transfer: [copyBuf],
        onProgress: (loaded, total) => {
          if (runId !== state.encodeRunId) return;
          const mb = (loaded / (1024 * 1024)).toFixed(1);
          const tot = (total / (1024 * 1024)).toFixed(1);
          const frac = total > 0 ? loaded / total : 0;
          const pct = Math.round(frac * 100);
          setStatus(`Downloading VQ-f8 Encoder (${mb} / ${tot} MB, ${pct}%)...`, frac);
          setEncodeHud(true, {
            title: "オフラインAIモデルをダウンロード中...",
            detail: `${mb} / ${tot} MB (${pct}%)`,
            progress: frac,
          });
        },
        onStage: (s) => {
          if (runId !== state.encodeRunId) return;
          if (s.stage === "init_encoder") {
            setStatus("Initializing VQ-f8 Encoder...", 1);
            setEncodeHud(true, {
              title: "AIモデルを初期化中...",
              detail: "セッション準備中...",
              progress: 0.05,
            });
          } else if (s.stage === "encoding") {
            setStatus("Encoding photo in background Web Worker...");
            startEncEstimatedProgress();
          }
        },
      }
    );

    if (runId !== state.encodeRunId) return;
    saveMeasuredEncMs(res.encMs);
    setEncodeHud(false);

    const tokens = new Int32Array(res.tokensBuffer);
    syncReferenceAndLab(tokens);
    $("encodeMeta").textContent =
      `Encoded in ${(res.encMs / 1000).toFixed(2)}s • 64×64×12 = 49,152 bits (6.00 KB) • 231×231 grid (7×7 anchors)`;
    $("btnDownloadQr").disabled = false;
    setStatus(`Encode complete (${(res.encMs / 1000).toFixed(2)}s, 100% in-browser).`);
  } catch (err) {
    if (runId !== state.encodeRunId) return;
    console.error(err);
    setEncodeHud(false);
    setStatus(`Error: ${err.message}`);
  } finally {
    if (runId === state.encodeRunId) {
      state.encodingActive = false;
      $("btnEncode").disabled = false;
    }
  }
}

function downloadNeuroQrPng() {
  const off = document.createElement("canvas");
  const grid = encodeBitsToGrid(state.cleanBits, state.tables, {
    useInterleave: true,
    useWhitening: true,
  });
  renderGridToCanvas(grid, off, 6);
  const a = document.createElement("a");
  a.download = "neuroqr_v1_code.png";
  a.href = off.toDataURL("image/png");
  a.click();
}

// ============================================================
// Tab 2: Interactive Noise Lab (in Web Worker)
// ============================================================
function rebuildLabGrid() {
  if (!state.cleanBits || !state.tables) return;
  const useInterleave = $("labInterleave").checked;
  state.labCleanGrid = encodeBitsToGrid(state.cleanBits, state.tables, {
    useInterleave,
    useWhitening: true,
  });
  applyBerToLabGrid();
}

function applyBerToLabGrid() {
  if (!state.labCleanGrid) return;
  const ber = state.labBer;
  const grid = new Uint8Array(state.labCleanGrid);
  if (ber > 0) {
    for (let i = 0; i < grid.length; i++) {
      if (Math.random() < ber) grid[i] ^= 1;
    }
  }
  state.labNoisyGrid = grid;
  renderGridToCanvas(grid, $("labQrCanvas"), 2);
  updateLabStatsPreview();
}

function paintSmudgeOnLab(evt) {
  if (!state.labNoisyGrid) return;
  const canvas = $("labQrCanvas");
  const rect = canvas.getBoundingClientRect();
  const scaleX = canvas.width / rect.width;
  const scaleY = canvas.height / rect.height;
  const px = (evt.clientX - rect.left) * scaleX;
  const py = (evt.clientY - rect.top) * scaleY;

  const cellPx = 2;
  const gx = Math.floor(px / cellPx) - SPEC.quietZone;
  const gy = Math.floor(py / cellPx) - SPEC.quietZone;
  const radius = Number($("labBrushRadius").value);
  const val = state.labBrushMode === "glare" ? 0 : 1;
  const s = SPEC.gridSize;

  for (let dy = -radius; dy <= radius; dy++) {
    for (let dx = -radius; dx <= radius; dx++) {
      if (dx * dx + dy * dy > radius * radius) continue;
      const x = gx + dx;
      const y = gy + dy;
      if (x >= 0 && x < s && y >= 0 && y < s) state.labNoisyGrid[y * s + x] = val;
    }
  }
  renderGridToCanvas(state.labNoisyGrid, canvas, 2);
  updateLabStatsPreview();
}

function updateLabStatsPreview() {
  if (!state.labNoisyGrid || !state.cleanBits) return;
  const useInterleave = $("labInterleave").checked;
  const rxBits = extractBitsFromGrid(state.labNoisyGrid, state.tables, {
    useInterleave,
    useWhitening: true,
  });
  const ber = computeBer(state.cleanBits, rxBits);
  const flipped = Math.round(ber * state.cleanBits.length);
  $("labStats").textContent =
    `Effective BER: ${(ber * 100).toFixed(2)}% (${flipped.toLocaleString()} / 49,152 bits flipped) — Zero ECC`;
}

async function runLabDecode() {
  const btn = $("btnLabDecode");
  btn.disabled = true;
  try {
    setStatus("Loading VQ-f8 INT8 Decoder (36.9 MB, runs in background worker)...", 0);
    const useInterleave = $("labInterleave").checked;
    const rxBits = extractBitsFromGrid(state.labNoisyGrid, state.tables, {
      useInterleave,
      useWhitening: true,
    });
    const ber = computeBer(state.cleanBits, rxBits);
    const rxTokens = bitsToTokens(rxBits);
    const tokBuf = rxTokens.buffer;

    const res = await workerClient.call(
      "decode_tokens",
      { tokensBuffer: tokBuf },
      {
        transfer: [tokBuf],
        onProgress: modelProgressCb("VQ-f8 Decoder"),
        onStage: (s) => {
          if (s.stage === "init_decoder") setStatus("Initializing VQ-f8 Decoder...", 1);
        },
      }
    );
    const imgData = paintRgbaOnCanvas(res.reconBuffer, 512, 512, $("labOutCanvas"));
    const refData = state.refCanvas.getContext("2d").getImageData(0, 0, 512, 512).data;
    const psnr = computePsnrRgba(refData, imgData.data);
    $("labStats").textContent =
      `BER: ${(ber * 100).toFixed(2)}% • PSNR: ${psnr.toFixed(2)} dB • Decoded in ${(res.vqMs / 1000).toFixed(2)}s (0% ECC)`;
    setStatus(`Noise Lab decoded in ${(res.vqMs / 1000).toFixed(2)}s (BER ${(ber * 100).toFixed(2)}%).`);
  } catch (err) {
    console.error(err);
    setStatus(`Decode error: ${err.message}`);
  } finally {
    btn.disabled = false;
  }
}

// ============================================================
// Tab 3: Auto-Scan AR Camera & Uploaded Image Decode (in Web Worker)
// ============================================================
function setFullscreenAr(enabled) {
  state.isFullscreenAr = enabled;
  $("cameraStage").classList.toggle("fullscreen", enabled);
  document.body.classList.toggle("ar-fullscreen-active", enabled);
  $("arTopBar").classList.toggle("hidden", !enabled && !state.stream);
  $("arBottomBar").classList.toggle("hidden", !enabled && !state.stream);
  $("btnToggleFullscreen").textContent = enabled ? "Exit Fullscreen" : "Fullscreen";
}

function updateArButtons() {
  const op = OVERLAY_OPACITY_STEPS[state.overlayStepIdx];
  $("arOverlayCanvas").style.opacity = String(op);
  $("btnArToggleOverlay").textContent = op === 0 ? "Overlay: Off" : `Overlay: ${Math.round(op * 100)}%`;

  const showResultActions = state.hasArResult && !state.decodingActive;
  $("btnArToggleOverlay").classList.toggle("hidden", !showResultActions);
  $("btnArSave").classList.toggle("hidden", !showResultActions);
  $("btnArRefine").classList.toggle("hidden", !(showResultActions && state.stream));
  $("btnArShutter").classList.toggle("hidden", state.isFrozenFrame || !state.stream);
  $("btnArShutter").disabled = !state.scannerReady || state.decodingActive;
}

function drawQuadOutline(canvas, cornersPx, { color = "#22e568", clearFirst = false } = {}) {
  const ctx = canvas.getContext("2d");
  if (clearFirst) ctx.clearRect(0, 0, canvas.width, canvas.height);
  ctx.save();
  ctx.strokeStyle = color;
  ctx.lineWidth = Math.max(4, canvas.width / 180);
  ctx.beginPath();
  ctx.moveTo(cornersPx[0][0], cornersPx[0][1]);
  for (let i = 1; i < 4; i++) ctx.lineTo(cornersPx[i][0], cornersPx[i][1]);
  ctx.closePath();
  ctx.stroke();

  ctx.strokeStyle = "#38bdf8";
  ctx.beginPath();
  ctx.arc(cornersPx[0][0], cornersPx[0][1], Math.max(10, canvas.width / 55), 0, Math.PI * 2);
  ctx.stroke();
  ctx.restore();
}

function drawOuterGlowBorder(canvas, outerQuad) {
  const ctx = canvas.getContext("2d");
  ctx.save();
  ctx.strokeStyle = "rgba(56, 189, 248, 0.92)";
  ctx.lineWidth = Math.max(3, canvas.width / 220);
  ctx.beginPath();
  ctx.moveTo(outerQuad[0][0], outerQuad[0][1]);
  for (let i = 1; i < 4; i++) ctx.lineTo(outerQuad[i][0], outerQuad[i][1]);
  ctx.closePath();
  ctx.stroke();
  ctx.restore();
}

function stopAutoScanLoop() {
  if (state.autoScanTimer) {
    clearInterval(state.autoScanTimer);
    state.autoScanTimer = null;
  }
  state.autoScanBusy = false;
  state.lastDetectedNorm = null;
  state.stableHitCount = 0;
}

function startAutoScanLoop() {
  stopAutoScanLoop();
  state.autoScanTimer = setInterval(async () => {
    if (!state.stream || !state.scannerReady || state.decodingActive || state.isFrozenFrame || state.autoScanBusy) {
      return;
    }
    const video = $("cameraVideo");
    if (video.videoWidth === 0 || video.videoHeight === 0) return;

    state.autoScanBusy = true;
    try {
      // Downscale preview frame to max 560px for super-fast ~40ms background detection
      const maxDim = 560;
      const scale = Math.min(1, maxDim / Math.max(video.videoWidth, video.videoHeight));
      const dw = Math.max(64, Math.round(video.videoWidth * scale));
      const dh = Math.max(64, Math.round(video.videoHeight * scale));
      state.detectCanvas.width = dw;
      state.detectCanvas.height = dh;
      const dctx = state.detectCanvas.getContext("2d", { willReadFrequently: true });
      dctx.drawImage(video, 0, 0, dw, dh);
      const rgba = dctx.getImageData(0, 0, dw, dh).data;
      const buf = new Uint8ClampedArray(rgba).buffer;

      const det = await workerClient.call("detect_fast", { rgbaBuffer: buf, width: dw, height: dh }, { transfer: [buf] });
      // Guard in case state changed while awaiting worker
      if (!state.stream || state.decodingActive || state.isFrozenFrame) return;

      const overlay = $("arOverlayCanvas");
      if (overlay.width !== video.videoWidth || overlay.height !== video.videoHeight) {
        overlay.width = video.videoWidth;
        overlay.height = video.videoHeight;
      }

      if (det.found) {
        const cornersPx = det.cornersNorm.map(([u, v]) => [u * video.videoWidth, v * video.videoHeight]);
        overlay.classList.remove("hidden");
        overlay.style.opacity = "1";
        drawQuadOutline(overlay, cornersPx, { color: "#22e568", clearFirst: true });

        // Check stability against previous detection so we auto-capture once steady
        let stable = false;
        if (state.lastDetectedNorm) {
          let maxMove = 0;
          for (let i = 0; i < 4; i++) {
            const d = Math.hypot(
              det.cornersNorm[i][0] - state.lastDetectedNorm[i][0],
              det.cornersNorm[i][1] - state.lastDetectedNorm[i][1]
            );
            if (d > maxMove) maxMove = d;
          }
          stable = maxMove < 0.06;
        }
        state.lastDetectedNorm = det.cornersNorm;
        state.stableHitCount = stable ? state.stableHitCount + 1 : 1;

        if (state.stableHitCount >= 2) {
          $("arStatusPill").textContent = "自動認識ロック！復元を開始...";
          stopAutoScanLoop();
          captureAndDecodeFrame({ presetCorners: cornersPx });
        } else {
          $("arStatusPill").textContent = "コード検出中... そのまま固定してください";
        }
      } else {
        state.lastDetectedNorm = null;
        state.stableHitCount = 0;
        overlay.getContext("2d").clearRect(0, 0, overlay.width, overlay.height);
        overlay.classList.add("hidden");
        $("arStatusPill").textContent =
          state.fusedCount > 0
            ? `自動スキャン中 (${state.fusedCount}F統合済) — コードを写してください`
            : "自動スキャン中 — NeuroQR をカメラに写してください";
      }
    } catch {
      // Ignore transient frame detection errors
    } finally {
      state.autoScanBusy = false;
    }
  }, 340);
}

function resumeLiveAutoScan() {
  if (!state.stream) return;
  state.isFrozenFrame = false;
  setCodeSpinner(false);
  $("cameraVideo").classList.remove("hidden");
  $("scanCanvas").classList.add("hidden");
  const overlay = $("arOverlayCanvas");
  overlay.getContext("2d").clearRect(0, 0, overlay.width, overlay.height);
  overlay.classList.add("hidden");
  $("arStatusPill").textContent =
    state.fusedCount > 0
      ? `自動スキャン中 (${state.fusedCount}F統合済) — コードを写してください`
      : "自動スキャン中 — NeuroQR をカメラに写してください";
  updateArButtons();
  startAutoScanLoop();
}

async function decodeCanvasInWorker(capCanvas, { accumulate = true, presetCorners = null } = {}) {
  const w = capCanvas.width;
  const h = capCanvas.height;
  const overlayCanvas = $("arOverlayCanvas");
  overlayCanvas.width = w;
  overlayCanvas.height = h;

  state.decodingActive = true;
  updateArButtons();

  // Immediately show 60fps spinner + progress bar right on top of the detected 2D code!
  setCodeSpinner(true, {
    label: "49点アライメント補正中...",
    detail: "5% • コード検出中",
    progress: 0.05,
    cornersPx: presetCorners,
    frameW: w,
    frameH: h,
  });

  const ctx = capCanvas.getContext("2d", { willReadFrequently: true });
  const rgba = ctx.getImageData(0, 0, w, h).data;
  const buf = new Uint8ClampedArray(rgba).buffer;

  try {
    const res = await workerClient.call(
      "decode_frame",
      { rgbaBuffer: buf, width: w, height: h, accumulate, presetCorners },
      {
        transfer: [buf],
        onProgress: modelProgressCb("VQ-f8 Decoder", { showInCameraHud: true }),
        onStage: (st) => {
          const activeCorners = st.cornersPx || presetCorners;
          if (st.stage === "aligning") {
            setCodeSpinner(true, {
              label: "歪み補正中...",
              detail: "6% • 座標変換",
              progress: 0.06,
              cornersPx: activeCorners,
              frameW: w,
              frameH: h,
            });
          } else if (st.stage === "corners_locked") {
            drawQuadOutline(capCanvas, st.cornersPx);
            setCodeSpinner(true, {
              label: "49点メッシュ補正中 (1/2)...",
              detail: "10% • 4隅ロック完了",
              progress: 0.1,
              cornersPx: activeCorners,
              frameW: w,
              frameH: h,
            });
          } else if (st.stage === "mesh_pass1") {
            setCodeSpinner(true, {
              label: "49点メッシュ補正中 (2/2)...",
              detail: "18% • サブピクセル補正",
              progress: 0.18,
              cornersPx: activeCorners,
              frameW: w,
              frameH: h,
            });
          } else if (st.stage === "sampling_bits") {
            setCodeSpinner(true, {
              label: "ビット抽出中...",
              detail: "24% • ソフトビット算出",
              progress: 0.24,
              cornersPx: activeCorners,
              frameW: w,
              frameH: h,
            });
          } else if (st.stage === "init_decoder") {
            setCameraHud(false);
            setCodeSpinner(true, {
              label: "AIモデルを初期化中...",
              detail: "26% • セッション準備中",
              progress: 0.26,
              cornersPx: activeCorners,
              frameW: w,
              frameH: h,
            });
          } else if (st.stage === "decoding") {
            drawQuadOutline(capCanvas, st.cornersPx);
            setCameraHud(false);
            startVqEstimatedProgress({
              label: `AI復元中... (${st.anchorsFound}/49点 • ${st.fusedCount}F)`,
              cornersPx: st.cornersPx,
              frameW: w,
              frameH: h,
            });
            $("arStatusPill").textContent = `復元中 (${st.anchorsFound}/49点 • ${st.fusedCount}フレーム)`;
            setStatus(`Anchors ${st.anchorsFound}/49 locked. Decoding in Web Worker...`);
          }
        },
      }
    );

    saveMeasuredVqMs(res.vqMs);
    stopVqProgressTimer();

    paintRgbaOnCanvas(res.reconBuffer, 512, 512, $("scanOutCanvas"));
    paintRgbaOnCanvas(res.overlayBuffer, res.width, res.height, overlayCanvas);
    drawOuterGlowBorder(overlayCanvas, res.outerQuad);

    state.fusedCount = res.fusedCount;
    state.hasArResult = true;
    state.overlayStepIdx = 0;
    overlayCanvas.classList.remove("hidden");
    setCameraHud(false);
    setCodeSpinner(false);

    $("arStatusPill").textContent =
      `復元完了 (${res.fusedCount}F • ${res.anchorsFound}/49点 • ${(res.vqMs / 1000).toFixed(1)}s)`;
    $("scanMeta").textContent =
      `Fused ${res.fusedCount} frame(s) • Anchors: ${res.anchorsFound}/49 (corr ${res.meanAnchorCorr.toFixed(2)}) • OpenCV: ${res.cvMs.toFixed(0)}ms • VQ-f8: ${(res.vqMs / 1000).toFixed(2)}s`;
    setStatus(`Decoded successfully (${res.anchorsFound}/49 anchors locked).`);
  } finally {
    state.decodingActive = false;
    setCameraHud(false);
    setCodeSpinner(false);
    updateArButtons();
  }
}

async function decodeUploadedImage(img) {
  stopAutoScanLoop();
  const srcCanvas = $("scanCanvas");
  const maxDim = 2000;
  const scale = Math.min(1, maxDim / Math.max(img.naturalWidth || img.width, img.naturalHeight || img.height));
  srcCanvas.width = Math.round((img.naturalWidth || img.width) * scale);
  srcCanvas.height = Math.round((img.naturalHeight || img.height) * scale);
  srcCanvas.getContext("2d").drawImage(img, 0, 0, srcCanvas.width, srcCanvas.height);

  srcCanvas.classList.remove("hidden");
  $("arOverlayCanvas").classList.add("hidden");
  await workerClient.call("reset_fusion");
  state.fusedCount = 0;
  await decodeCanvasInWorker(srcCanvas, { accumulate: false });
}

async function startCamera({ forceFullscreen = false } = {}) {
  try {
    setStatus("Starting rear camera & preloading offline AI decoder in Web Worker...");
    state.stream = await navigator.mediaDevices.getUserMedia({
      video: {
        facingMode: { ideal: "environment" },
        width: { ideal: 1920 },
        height: { ideal: 1080 },
      },
      audio: false,
    });
    const video = $("cameraVideo");
    video.srcObject = state.stream;
    await video.play();

    video.classList.remove("hidden");
    $("scanCanvas").classList.add("hidden");
    $("arOverlayCanvas").classList.add("hidden");
    state.isFrozenFrame = false;
    state.hasArResult = false;
    state.fusedCount = 0;
    await workerClient.call("reset_fusion");

    $("btnStartCam").disabled = true;
    $("btnStopCam").disabled = false;
    $("btnToggleFullscreen").disabled = false;
    $("btnResetFusion").disabled = false;
    $("btnCaptureFrame").disabled = true;

    setFullscreenAr(forceFullscreen || isMobileViewport());
    $("arTopBar").classList.remove("hidden");
    $("arBottomBar").classList.remove("hidden");
    $("arStatusPill").textContent = "準備中...";
    updateArButtons();

    if (!state.scannerReady) {
      setCameraHud(true, {
        title: "OpenCV.js を準備中...",
        detail: "バックグラウンド読み取りエンジンを初期化しています",
        spinner: true,
      });
      await workerClient.call(
        "prepare_scanner",
        {},
        {
          onProgress: modelProgressCb("VQ-f8 Decoder", { showInCameraHud: true }),
          onStage: (st) => {
            if (st.stage === "init_decoder") {
              setCameraHud(true, {
                title: "オフラインAIモデルを初期化中...",
                detail: "まもなく自動スキャンを開始します",
                progress: 1,
                spinner: true,
              });
            }
          },
        }
      );
      state.scannerReady = true;
    }

    setCameraHud(false);
    $("btnCaptureFrame").disabled = false;
    updateArButtons();
    resumeLiveAutoScan();
    setStatus("Auto-scan camera ready. Point at a NeuroQR code — no button tap needed!");
  } catch (err) {
    console.error(err);
    setCameraHud(false);
    stopCamera();
    setStatus(`Camera error: ${err.message}`);
  }
}

function stopCamera() {
  stopAutoScanLoop();
  if (state.stream) {
    for (const track of state.stream.getTracks()) track.stop();
    state.stream = null;
  }
  state.isFrozenFrame = false;
  state.decodingActive = false;
  setFullscreenAr(false);
  setCameraHud(false);
  setCodeSpinner(false);
  $("arTopBar").classList.add("hidden");
  $("arBottomBar").classList.add("hidden");
  $("cameraVideo").classList.add("hidden");
  $("scanCanvas").classList.remove("hidden");
  $("btnStartCam").disabled = false;
  $("btnStopCam").disabled = true;
  $("btnToggleFullscreen").disabled = true;
  $("btnCaptureFrame").disabled = true;
}

async function captureAndDecodeFrame({ presetCorners = null } = {}) {
  const video = $("cameraVideo");
  if (!state.stream || video.videoWidth === 0 || state.decodingActive) return;
  stopAutoScanLoop();

  const capCanvas = $("scanCanvas");
  capCanvas.width = video.videoWidth;
  capCanvas.height = video.videoHeight;
  capCanvas.getContext("2d").drawImage(video, 0, 0);

  if (presetCorners) {
    drawQuadOutline(capCanvas, presetCorners);
  }

  state.isFrozenFrame = true;
  $("cameraVideo").classList.add("hidden");
  capCanvas.classList.remove("hidden");
  $("arOverlayCanvas").classList.add("hidden");

  try {
    await decodeCanvasInWorker(capCanvas, { accumulate: true, presetCorners });
  } catch (err) {
    console.error(err);
    $("arStatusPill").textContent = "検出失敗 — 自動スキャンを再開します";
    setStatus(`Scan failed (retrying auto-scan): ${err.message}`);
    setTimeout(() => {
      if (state.stream && !state.decodingActive) resumeLiveAutoScan();
    }, 900);
  }
}

function saveReconstructedPhoto() {
  const a = document.createElement("a");
  a.download = "neuroqr_reconstructed.png";
  a.href = $("scanOutCanvas").toDataURL("image/png");
  a.click();
}

// ============================================================
// Initialization
// ============================================================
async function init() {
  initTabs();

  if ("serviceWorker" in navigator) {
    navigator.serviceWorker.register("./sw.js").catch(() => {});
  }

  const updateNetBadge = () => {
    const el = $("netBadge");
    if (navigator.onLine) {
      el.textContent = "Online (Models cached after 1st run)";
      el.classList.remove("offline");
    } else {
      el.textContent = "OFFLINE MODE (100% Local)";
      el.classList.add("offline");
    }
  };
  window.addEventListener("online", updateNetBadge);
  window.addEventListener("offline", updateNetBadge);
  updateNetBadge();

  setStatus("Loading NeuroQR v1 spec tables & Mochi sample...");
  state.tables = await loadSpecTables("./assets/spec_v1_231.bin");

  const [mochiImg, tokResp] = await Promise.all([
    loadImageElement("./assets/mochi_sample.jpg"),
    fetch("./assets/mochi_tokens.bin"),
  ]);
  const tokBuf = await tokResp.arrayBuffer();
  const sampleTokens = new Int32Array(tokBuf);
  drawCenterCrop512(mochiImg, state.refCanvas);
  drawCenterCrop512(mochiImg, $("encodeInputCanvas"));
  syncReferenceAndLab(sampleTokens);
  $("btnDownloadQr").disabled = false;

  // Mobile quick-launch CTA
  $("btnMobileArLaunch").addEventListener("click", () => {
    switchTab("decode");
    startCamera({ forceFullscreen: true });
  });

  // Tab 1: Encode
  $("encodeFileInput").addEventListener("change", (e) => {
    const file = e.target.files?.[0];
    e.target.value = "";
    if (file) handleEncodeFile(file);
  });
  $("btnLoadSample").addEventListener("click", () => {
    state.encodeRunId++;
    state.encodingActive = false;
    setEncodeHud(false);
    $("btnEncode").disabled = false;
    drawCenterCrop512(mochiImg, state.refCanvas);
    drawCenterCrop512(mochiImg, $("encodeInputCanvas"));
    syncReferenceAndLab(sampleTokens);
    $("btnDownloadQr").disabled = false;
    $("encodeMeta").textContent = "Loaded pre-encoded sample photo (Mochi • 6.00 KB).";
    setStatus("Loaded sample photo (Mochi).");
  });
  $("btnEncode").addEventListener("click", runEncode);
  $("btnDownloadQr").addEventListener("click", downloadNeuroQrPng);

  // Tab 2: Noise Lab
  $("labBerSlider").addEventListener("input", (e) => {
    state.labBer = Number(e.target.value) / 100;
    $("labBerVal").textContent = `${Number(e.target.value).toFixed(1)}%`;
    applyBerToLabGrid();
  });
  $("labInterleave").addEventListener("change", rebuildLabGrid);
  $("btnBrushGlare").addEventListener("click", () => {
    state.labBrushMode = "glare";
    $("btnBrushGlare").classList.add("active");
    $("btnBrushInk").classList.remove("active");
  });
  $("btnBrushInk").addEventListener("click", () => {
    state.labBrushMode = "ink";
    $("btnBrushInk").classList.add("active");
    $("btnBrushGlare").classList.remove("active");
  });
  $("btnLabReset").addEventListener("click", () => {
    $("labBerSlider").value = "0";
    $("labBerVal").textContent = "0.0%";
    state.labBer = 0;
    rebuildLabGrid();
  });
  $("btnLabDecode").addEventListener("click", runLabDecode);

  const labCanvas = $("labQrCanvas");
  labCanvas.addEventListener("pointerdown", (e) => {
    state.labDrawing = true;
    labCanvas.setPointerCapture(e.pointerId);
    paintSmudgeOnLab(e);
  });
  labCanvas.addEventListener("pointermove", (e) => {
    if (state.labDrawing) paintSmudgeOnLab(e);
  });
  labCanvas.addEventListener("pointerup", () => {
    state.labDrawing = false;
  });

  // Tab 3: Decode / Auto-Scan AR Camera
  $("scanFileInput").addEventListener("change", async (e) => {
    const file = e.target.files?.[0];
    if (!file) return;
    stopCamera();
    const url = URL.createObjectURL(file);
    try {
      const img = await loadImageElement(url);
      await decodeUploadedImage(img);
    } catch (err) {
      console.error(err);
      setStatus(`Scan error: ${err.message}`);
    } finally {
      URL.revokeObjectURL(url);
    }
  });
  $("btnLoadSampleQr").addEventListener("click", async () => {
    stopCamera();
    try {
      const img = await loadImageElement("./assets/mochi_neuroqr_v1.png");
      await decodeUploadedImage(img);
    } catch (err) {
      console.error(err);
      setStatus(`Sample scan error: ${err.message}`);
    }
  });
  $("btnStartCam").addEventListener("click", () => startCamera());
  $("btnStopCam").addEventListener("click", stopCamera);
  $("btnToggleFullscreen").addEventListener("click", () => setFullscreenAr(!state.isFullscreenAr));
  $("btnCaptureFrame").addEventListener("click", () => captureAndDecodeFrame());

  const resetAndRescan = async () => {
    await workerClient.call("reset_fusion");
    state.fusedCount = 0;
    state.hasArResult = false;
    $("arOverlayCanvas").classList.add("hidden");
    $("scanMeta").textContent = "Accumulated frames cleared. Ready for fresh scan.";
    if (state.stream) resumeLiveAutoScan();
    else updateArButtons();
  };
  $("btnResetFusion").addEventListener("click", resetAndRescan);

  // Fullscreen AR HUD controls
  $("btnArClose").addEventListener("click", stopCamera);
  $("btnArShutter").addEventListener("click", () => captureAndDecodeFrame());
  $("btnArRefine").addEventListener("click", () => resumeLiveAutoScan());
  $("btnArReset").addEventListener("click", resetAndRescan);
  $("btnArSave").addEventListener("click", saveReconstructedPhoto);
  $("btnArToggleOverlay").addEventListener("click", () => {
    state.overlayStepIdx = (state.overlayStepIdx + 1) % OVERLAY_OPACITY_STEPS.length;
    updateArButtons();
  });

  setStatus("Ready! Try Encode, Noise Lab, or Auto-Scan AR Camera.");
}

init().catch((err) => {
  console.error(err);
  setStatus(`Init error: ${err.message}`);
});
