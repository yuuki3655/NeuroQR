/**
 * NeuroQR Static Web Demo UI Controller
 *  Tab 1: Encode (Photo -> VQ-f8 -> NeuroQR v1 PNG)
 *  Tab 2: Noise Lab (Interactive BER slider + Smudge/Glare brush + Live VQ-f8 Decode)
 *  Tab 3: Decode & Scan (Upload NeuroQR photo OR Live Camera Multi-Frame Soft-Bit Fusion)
 */

import { decodeTokensToCanvas, encodeImageCanvas } from "./ort_engine.js";
import { decodeCanvasToBits, fuseSoftBits, loadOpenCV } from "./reader_opencv.js";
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

const state = {
  tables: null,
  // Shared current encoded image (defaults to pre-encoded Mochi sample)
  refCanvas: document.createElement("canvas"),
  cleanTokens: null,
  cleanBits: null,
  // Noise Lab state
  labCleanGrid: null,
  labNoisyGrid: null,
  labBrushMode: "glare", // "glare" (0=white) | "ink" (1=black)
  labDrawing: false,
  labBer: 0.03,
  // Camera / multi-frame scan state
  stream: null,
  autoScanning: false,
  softFrames: [],
};

state.refCanvas.width = 512;
state.refCanvas.height = 512;

const $ = (id) => document.getElementById(id);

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

function modelProgressCb(label) {
  return (loaded, total) => {
    const mb = (loaded / (1024 * 1024)).toFixed(1);
    const tot = (total / (1024 * 1024)).toFixed(1);
    setStatus(`Downloading ${label} (${mb} / ${tot} MB)...`, total > 0 ? loaded / total : 0);
  };
}

/** Center-crop any HTMLImageElement onto a 512x512 canvas. */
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

// ============================================================
// Tab Navigation
// ============================================================
function initTabs() {
  document.querySelectorAll(".tab-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      const target = btn.dataset.tab;
      document.querySelectorAll(".tab-btn").forEach((b) => b.classList.toggle("active", b === btn));
      document
        .querySelectorAll(".tab-panel")
        .forEach((p) => p.classList.toggle("active", p.id === `tab-${target}`));
      if (target !== "decode") stopCamera();
    });
  });
}

// ============================================================
// Tab 1: Encode (Photo -> NeuroQR v1 PNG)
// ============================================================
function syncReferenceAndLab(tokens) {
  state.cleanTokens = new Int32Array(tokens);
  state.cleanBits = tokensToBits(state.cleanTokens);

  // Render full-resolution downloadable NeuroQR in Encode tab
  const grid = encodeBitsToGrid(state.cleanBits, state.tables, {
    useInterleave: true,
    useWhitening: true,
  });
  renderGridToCanvas(grid, $("encodeQrCanvas"), 4);

  // Sync Noise Lab reference & grids
  const labRef = $("labRefCanvas");
  labRef.width = 512;
  labRef.height = 512;
  labRef.getContext("2d").drawImage(state.refCanvas, 0, 0);
  rebuildLabGrid();
}

async function handleEncodeFile(file) {
  const url = URL.createObjectURL(file);
  try {
    const img = await loadImageElement(url);
    drawCenterCrop512(img, state.refCanvas);
    drawCenterCrop512(img, $("encodeInputCanvas"));
    $("encodeMeta").textContent = `Loaded ${file.name} -> center-cropped 512×512. Click "Encode to NeuroQR".`;
  } finally {
    URL.revokeObjectURL(url);
  }
}

async function runEncode() {
  const btn = $("btnEncode");
  btn.disabled = true;
  try {
    setStatus("Loading VQ-f8 INT8 Encoder (25.4 MB, cached offline after 1st load)...", 0);
    const { tokens, elapsedMs } = await encodeImageCanvas(
      state.refCanvas,
      modelProgressCb("VQ-f8 Encoder")
    );
    setStatus("Generating NeuroQR v1 2D code...", 1);
    syncReferenceAndLab(tokens);
    $("encodeMeta").textContent =
      `Encoded in ${(elapsedMs / 1000).toFixed(2)}s • 64×64×12 = 49,152 bits (6.00 KB) • 231×231 grid (7×7 anchors)`;
    $("btnDownloadQr").disabled = false;
    setStatus(`Encode complete (${(elapsedMs / 1000).toFixed(2)}s, 100% in-browser).`);
  } catch (err) {
    console.error(err);
    setStatus(`Error: ${err.message}`);
  } finally {
    btn.disabled = false;
  }
}

function downloadNeuroQrPng() {
  // Render crisp 6px/cell (1482x1482) PNG for printing / high-res display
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
// Tab 2: Interactive Noise Lab (BER slider + Smudge/Glare Brush)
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
    // Flip data cells independently with probability `ber` (keep finder/alignment intact)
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
      if (x >= 0 && x < s && y >= 0 && y < s) {
        state.labNoisyGrid[y * s + x] = val;
      }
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
    setStatus("Loading VQ-f8 INT8 Decoder (36.9 MB, cached offline after 1st load)...", 0);
    const useInterleave = $("labInterleave").checked;
    const rxBits = extractBitsFromGrid(state.labNoisyGrid, state.tables, {
      useInterleave,
      useWhitening: true,
    });
    const ber = computeBer(state.cleanBits, rxBits);
    const rxTokens = bitsToTokens(rxBits);

    const { elapsedMs, imageData } = await decodeTokensToCanvas(
      rxTokens,
      $("labOutCanvas"),
      modelProgressCb("VQ-f8 Decoder")
    );
    const refData = state.refCanvas.getContext("2d").getImageData(0, 0, 512, 512).data;
    const psnr = computePsnrRgba(refData, imageData.data);
    $("labStats").textContent =
      `BER: ${(ber * 100).toFixed(2)}% • PSNR: ${psnr.toFixed(2)} dB • Decoded in ${(elapsedMs / 1000).toFixed(2)}s (0% ECC)`;
    setStatus(`Noise Lab decoded in ${(elapsedMs / 1000).toFixed(2)}s (BER ${(ber * 100).toFixed(2)}%).`);
  } catch (err) {
    console.error(err);
    setStatus(`Decode error: ${err.message}`);
  } finally {
    btn.disabled = false;
  }
}

// ============================================================
// Tab 3: Decode / Camera Scan (OpenCV.js + Multi-Frame Soft-Bit Fusion)
// ============================================================
function drawQuadOverlay(canvas, cornersPx) {
  const ctx = canvas.getContext("2d");
  ctx.strokeStyle = "#22e568";
  ctx.lineWidth = Math.max(3, canvas.width / 220);
  ctx.beginPath();
  ctx.moveTo(cornersPx[0][0], cornersPx[0][1]);
  for (let i = 1; i < 4; i++) ctx.lineTo(cornersPx[i][0], cornersPx[i][1]);
  ctx.closePath();
  ctx.stroke();

  // Top-left indicator
  ctx.strokeStyle = "#38bdf8";
  ctx.beginPath();
  ctx.arc(cornersPx[0][0], cornersPx[0][1], Math.max(10, canvas.width / 55), 0, Math.PI * 2);
  ctx.stroke();
}

async function decodeUploadedImage(img) {
  const srcCanvas = $("scanCanvas");
  // Cap working resolution to max 2200px to keep WASM memory low on mobile browsers
  const maxDim = 2200;
  const scale = Math.min(1, maxDim / Math.max(img.naturalWidth || img.width, img.naturalHeight || img.height));
  srcCanvas.width = Math.round((img.naturalWidth || img.width) * scale);
  srcCanvas.height = Math.round((img.naturalHeight || img.height) * scale);
  srcCanvas.getContext("2d").drawImage(img, 0, 0, srcCanvas.width, srcCanvas.height);

  setStatus("Loading OpenCV.js & detecting 49 alignment anchors...", 0.3);
  const res = await decodeCanvasToBits(srcCanvas, state.tables, { cellPx: 8 });
  drawQuadOverlay(srcCanvas, res.cornersPx);

  setStatus(
    `Found ${res.anchorsFound}/49 anchors (${res.elapsedMs.toFixed(0)}ms). Running VQ-f8 Decoder...`,
    0.7
  );
  const tokens = bitsToTokens(res.bits);
  const { elapsedMs } = await decodeTokensToCanvas(
    tokens,
    $("scanOutCanvas"),
    modelProgressCb("VQ-f8 Decoder")
  );
  $("scanMeta").textContent =
    `Anchors: ${res.anchorsFound}/49 (corr ${res.meanAnchorCorr.toFixed(2)}) • OpenCV: ${res.elapsedMs.toFixed(0)}ms • VQ-f8 Decode: ${(elapsedMs / 1000).toFixed(2)}s`;
  setStatus(`Decoded successfully (${res.anchorsFound}/49 anchors locked).`);
}

async function startCamera() {
  try {
    setStatus("Requesting rear camera & loading OpenCV.js...");
    await loadOpenCV();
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
    $("btnStartCam").disabled = true;
    $("btnStopCam").disabled = false;
    $("btnCaptureFrame").disabled = false;
    $("btnResetFusion").disabled = false;
    state.softFrames = [];
    $("scanMeta").textContent =
      "Camera active. Frame the NeuroQR code clearly and tap 'Capture & Fuse Frame' (repeat to progressively sharpen!).";
    setStatus("Camera ready. Tap 'Capture & Fuse Frame' to scan.");
  } catch (err) {
    console.error(err);
    setStatus(`Camera error: ${err.message}`);
  }
}

function stopCamera() {
  if (state.stream) {
    for (const track of state.stream.getTracks()) track.stop();
    state.stream = null;
  }
  $("cameraVideo").classList.add("hidden");
  $("scanCanvas").classList.remove("hidden");
  $("btnStartCam").disabled = false;
  $("btnStopCam").disabled = true;
  $("btnCaptureFrame").disabled = true;
}

async function captureAndFuseFrame() {
  const video = $("cameraVideo");
  if (!state.stream || video.videoWidth === 0) return;

  $("btnCaptureFrame").disabled = true;
  try {
    const capCanvas = $("scanCanvas");
    capCanvas.width = video.videoWidth;
    capCanvas.height = video.videoHeight;
    capCanvas.getContext("2d").drawImage(video, 0, 0);

    setStatus("Detecting NeuroQR & extracting soft bits...");
    const res = await decodeCanvasToBits(capCanvas, state.tables, { cellPx: 8 });
    state.softFrames.push(res.softBits);
    const { bits } = fuseSoftBits(state.softFrames);
    const tokens = bitsToTokens(bits);

    setStatus(`Fused ${state.softFrames.length} frame(s). Decoding with VQ-f8...`);
    const { elapsedMs } = await decodeTokensToCanvas(
      tokens,
      $("scanOutCanvas"),
      modelProgressCb("VQ-f8 Decoder")
    );
    $("scanMeta").textContent =
      `Fused ${state.softFrames.length} frame(s) • Last frame: ${res.anchorsFound}/49 anchors (${res.elapsedMs.toFixed(0)}ms) • VQ-f8: ${(elapsedMs / 1000).toFixed(2)}s`;
    setStatus(`Progressive fusion updated (${state.softFrames.length} frame(s)).`);
  } catch (err) {
    console.error(err);
    setStatus(`Frame scan failed (hold steady & fill frame): ${err.message}`);
  } finally {
    if (state.stream) $("btnCaptureFrame").disabled = false;
  }
}

// ============================================================
// Initialization
// ============================================================
async function init() {
  initTabs();

  // Register offline Service Worker
  if ("serviceWorker" in navigator) {
    navigator.serviceWorker.register("./sw.js").catch(() => {});
  }

  // Show online/offline badge live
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

  // Pre-load clean Mochi sample + pre-encoded tokens so every tab is instantly usable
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

  // Wire Encode tab
  $("encodeFileInput").addEventListener("change", (e) => {
    if (e.target.files?.[0]) handleEncodeFile(e.target.files[0]);
  });
  $("btnLoadSample").addEventListener("click", async () => {
    drawCenterCrop512(mochiImg, state.refCanvas);
    drawCenterCrop512(mochiImg, $("encodeInputCanvas"));
    syncReferenceAndLab(sampleTokens);
    setStatus("Loaded sample photo (Mochi).");
  });
  $("btnEncode").addEventListener("click", runEncode);
  $("btnDownloadQr").addEventListener("click", downloadNeuroQrPng);

  // Wire Noise Lab tab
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

  // Wire Decode / Scan tab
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
  $("btnStartCam").addEventListener("click", startCamera);
  $("btnStopCam").addEventListener("click", stopCamera);
  $("btnCaptureFrame").addEventListener("click", captureAndFuseFrame);
  $("btnResetFusion").addEventListener("click", () => {
    state.softFrames = [];
    $("scanMeta").textContent = "Accumulated frames cleared. Ready for fresh scan.";
  });

  setStatus("Ready! Try Encode, Noise Lab (drag BER slider or paint smudges), or Decode/Scan.");
}

init().catch((err) => {
  console.error(err);
  setStatus(`Init error: ${err.message}`);
});
