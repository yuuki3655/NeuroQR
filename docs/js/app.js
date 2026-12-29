/**
 * NeuroQR Static Web Demo UI Controller
 *  Tab 1: Encode (Photo -> VQ-f8 -> NeuroQR v1 PNG)
 *  Tab 2: Noise Lab (Interactive BER slider + Smudge/Glare brush + Live VQ-f8 Decode)
 *  Tab 3: Decode & Fullscreen AR Camera Scan (Perspective AR Overlay + Multi-Frame Soft-Bit Fusion)
 */

import { decodeTokensToCanvas, encodeImageCanvas, getDecoderSession } from "./ort_engine.js";
import {
  decodeCanvasToBits,
  fuseSoftBits,
  loadOpenCV,
  warpImageOntoCodeOverlay,
} from "./reader_opencv.js";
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
  // Camera & AR overlay state
  stream: null,
  isFullscreenAr: false,
  isFrozenFrame: false,
  decoderReady: false,
  softFrames: [],
  overlayStepIdx: 0,
  hasArResult: false,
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

/** Show or hide the centered frosted-glass HUD right over the camera view. */
function setCameraHud(visible, { title = "", detail = "", progress = null, spinner = true } = {}) {
  const hud = $("cameraHud");
  if (!visible) {
    hud.classList.add("hidden");
    return;
  }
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
// Tab 1: Encode (Photo -> NeuroQR v1 PNG)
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
    state.decoderReady = true;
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
// Tab 3: Decode & Fullscreen AR Camera Scan
// ============================================================
function setFullscreenAr(enabled) {
  state.isFullscreenAr = enabled;
  $("cameraStage").classList.toggle("fullscreen", enabled);
  document.body.classList.toggle("ar-fullscreen-active", enabled);
  $("arTopBar").classList.toggle("hidden", !enabled && !state.stream);
  $("arBottomBar").classList.toggle("hidden", !enabled && !state.stream);
  $("btnToggleFullscreen").textContent = enabled ? "Exit Fullscreen" : "Fullscreen";
}

function updateArOverlayButtons() {
  const op = OVERLAY_OPACITY_STEPS[state.overlayStepIdx];
  const overlay = $("arOverlayCanvas");
  overlay.style.opacity = String(op);
  $("btnArToggleOverlay").textContent = op === 0 ? "Overlay: Off" : `Overlay: ${Math.round(op * 100)}%`;
  $("btnArToggleOverlay").classList.toggle("hidden", !state.hasArResult);
  $("btnArSave").classList.toggle("hidden", !state.hasArResult);
  $("btnArResumeLive").classList.toggle("hidden", !state.isFrozenFrame || !state.stream);
}

function resumeLiveCameraView() {
  if (!state.stream) return;
  state.isFrozenFrame = false;
  $("cameraVideo").classList.remove("hidden");
  $("scanCanvas").classList.add("hidden");
  $("arOverlayCanvas").classList.add("hidden");
  $("arStatusPill").textContent =
    state.softFrames.length > 0
      ? `Live • ${state.softFrames.length} frame(s) fused — aim & tap Scan`
      : "Live Camera — frame the NeuroQR code";
  updateArOverlayButtons();
}

function drawQuadOverlay(canvas, cornersPx) {
  const ctx = canvas.getContext("2d");
  ctx.strokeStyle = "#22e568";
  ctx.lineWidth = Math.max(3, canvas.width / 220);
  ctx.beginPath();
  ctx.moveTo(cornersPx[0][0], cornersPx[0][1]);
  for (let i = 1; i < 4; i++) ctx.lineTo(cornersPx[i][0], cornersPx[i][1]);
  ctx.closePath();
  ctx.stroke();

  ctx.strokeStyle = "#38bdf8";
  ctx.beginPath();
  ctx.arc(cornersPx[0][0], cornersPx[0][1], Math.max(10, canvas.width / 55), 0, Math.PI * 2);
  ctx.stroke();
}

async function decodeUploadedImage(img) {
  const srcCanvas = $("scanCanvas");
  const overlayCanvas = $("arOverlayCanvas");
  const maxDim = 2200;
  const scale = Math.min(1, maxDim / Math.max(img.naturalWidth || img.width, img.naturalHeight || img.height));
  srcCanvas.width = Math.round((img.naturalWidth || img.width) * scale);
  srcCanvas.height = Math.round((img.naturalHeight || img.height) * scale);
  srcCanvas.getContext("2d").drawImage(img, 0, 0, srcCanvas.width, srcCanvas.height);

  overlayCanvas.width = srcCanvas.width;
  overlayCanvas.height = srcCanvas.height;
  overlayCanvas.classList.add("hidden");
  srcCanvas.classList.remove("hidden");

  setCameraHud(true, {
    title: "2次元コードを解析中...",
    detail: "OpenCV.js で49点のアライメントを検出しています",
  });
  setStatus("Loading OpenCV.js & detecting 49 alignment anchors...", 0.3);

  try {
    const res = await decodeCanvasToBits(srcCanvas, state.tables, { cellPx: 8 });
    drawQuadOverlay(srcCanvas, res.cornersPx);

    setStatus(
      `Found ${res.anchorsFound}/49 anchors (${res.elapsedMs.toFixed(0)}ms). Running VQ-f8 Decoder...`,
      0.6
    );
    setCameraHud(true, {
      title: state.decoderReady ? "画像を復元中..." : "オフラインAIモデルをダウンロード中...",
      detail: state.decoderReady
        ? `${res.anchorsFound}/49 アンカー検出済 • VQ-f8 デコード中`
        : "初回のみ約 36.9 MB を取得します",
    });

    const tokens = bitsToTokens(res.bits);
    const { elapsedMs } = await decodeTokensToCanvas(
      tokens,
      $("scanOutCanvas"),
      modelProgressCb("VQ-f8 Decoder", { showInCameraHud: true })
    );
    state.decoderReady = true;

    // Also warp reconstructed photo directly over the detected 2D code!
    await warpImageOntoCodeOverlay($("scanOutCanvas"), overlayCanvas, res.cornersPx);
    state.hasArResult = true;
    state.overlayStepIdx = 0;
    overlayCanvas.classList.remove("hidden");
    updateArOverlayButtons();

    $("scanMeta").textContent =
      `Anchors: ${res.anchorsFound}/49 (corr ${res.meanAnchorCorr.toFixed(2)}) • OpenCV: ${res.elapsedMs.toFixed(0)}ms • VQ-f8 Decode: ${(elapsedMs / 1000).toFixed(2)}s`;
    setStatus(`Decoded successfully (${res.anchorsFound}/49 anchors locked).`);
  } finally {
    setCameraHud(false);
  }
}

async function startCamera({ forceFullscreen = false } = {}) {
  try {
    setStatus("Starting rear camera & preloading offline AI decoder...");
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
    state.softFrames = [];

    $("btnStartCam").disabled = true;
    $("btnStopCam").disabled = false;
    $("btnToggleFullscreen").disabled = false;
    $("btnResetFusion").disabled = false;
    $("btnCaptureFrame").disabled = true;
    $("btnArShutter").disabled = true;

    // Automatically enter fullscreen AR mode on smartphones (or when launched from mobile CTA)
    setFullscreenAr(forceFullscreen || isMobileViewport());
    $("arTopBar").classList.remove("hidden");
    $("arBottomBar").classList.remove("hidden");
    $("arStatusPill").textContent = "準備中...";
    updateArOverlayButtons();

    // Preload OpenCV.js + VQ-f8 INT8 Decoder right away with clear centered camera progress HUD
    setCameraHud(true, {
      title: "OpenCV.js を準備中...",
      detail: "カメラ映像の読み取りエンジンを初期化しています",
      spinner: true,
    });
    await loadOpenCV();

    if (!state.decoderReady) {
      setCameraHud(true, {
        title: "オフラインAIモデルをダウンロード中...",
        detail: "0.0 / 36.9 MB (0%)",
        progress: 0,
        spinner: true,
      });
      await getDecoderSession(modelProgressCb("VQ-f8 Decoder", { showInCameraHud: true }));
      state.decoderReady = true;
    }

    setCameraHud(false);
    $("btnCaptureFrame").disabled = false;
    $("btnArShutter").disabled = false;
    $("arStatusPill").textContent = "準備完了 • コードを写して Scan";
    $("scanMeta").textContent =
      "Camera & offline AI model ready. Frame the NeuroQR code and tap 'Scan & Fuse' — the reconstructed photo will overlay directly on the 2D code.";
    setStatus("Camera & offline AI model ready.");
  } catch (err) {
    console.error(err);
    setCameraHud(false);
    stopCamera();
    setStatus(`Camera error: ${err.message}`);
  }
}

function stopCamera() {
  if (state.stream) {
    for (const track of state.stream.getTracks()) track.stop();
    state.stream = null;
  }
  state.isFrozenFrame = false;
  setFullscreenAr(false);
  setCameraHud(false);
  $("arTopBar").classList.add("hidden");
  $("arBottomBar").classList.add("hidden");
  $("cameraVideo").classList.add("hidden");
  $("scanCanvas").classList.remove("hidden");
  $("btnStartCam").disabled = false;
  $("btnStopCam").disabled = true;
  $("btnToggleFullscreen").disabled = true;
  $("btnCaptureFrame").disabled = true;
}

async function captureAndFuseFrame() {
  const video = $("cameraVideo");
  if (!state.stream || video.videoWidth === 0) return;

  // If currently viewing a frozen AR result, briefly unfreeze to grab a fresh live frame
  $("btnCaptureFrame").disabled = true;
  $("btnArShutter").disabled = true;

  try {
    const capCanvas = $("scanCanvas");
    const overlayCanvas = $("arOverlayCanvas");
    capCanvas.width = video.videoWidth;
    capCanvas.height = video.videoHeight;
    capCanvas.getContext("2d").drawImage(video, 0, 0);

    // Freeze the captured frame on screen so the AR overlay aligns pixel-perfectly on the 2D code
    state.isFrozenFrame = true;
    $("cameraVideo").classList.add("hidden");
    capCanvas.classList.remove("hidden");
    overlayCanvas.width = capCanvas.width;
    overlayCanvas.height = capCanvas.height;
    overlayCanvas.classList.add("hidden");

    setCameraHud(true, {
      title: "2次元コードを検出中...",
      detail: "49点アライメント & 歪み補正を実行中",
      spinner: true,
    });
    setStatus("Detecting NeuroQR & extracting soft bits...");

    const res = await decodeCanvasToBits(capCanvas, state.tables, { cellPx: 8 });
    drawQuadOverlay(capCanvas, res.cornersPx);
    state.softFrames.push(res.softBits);
    const { bits } = fuseSoftBits(state.softFrames);
    const tokens = bitsToTokens(bits);

    setCameraHud(true, {
      title: `画像をオフライン復元中... (${state.softFrames.length}フレーム統合)`,
      detail: `${res.anchorsFound}/49 アンカー検出済 • VQ-f8 デコード中`,
      spinner: true,
    });
    setStatus(`Fused ${state.softFrames.length} frame(s). Decoding with VQ-f8...`);

    const { elapsedMs } = await decodeTokensToCanvas(
      tokens,
      $("scanOutCanvas"),
      modelProgressCb("VQ-f8 Decoder", { showInCameraHud: true })
    );
    state.decoderReady = true;

    // Warp the reconstructed 512x512 photo right onto the detected 2D code quad!
    await warpImageOntoCodeOverlay($("scanOutCanvas"), overlayCanvas, res.cornersPx);
    state.hasArResult = true;
    state.overlayStepIdx = 0;
    overlayCanvas.classList.remove("hidden");
    setCameraHud(false);
    updateArOverlayButtons();

    $("arStatusPill").textContent =
      `復元完了 (${state.softFrames.length}F • ${res.anchorsFound}/49点 • ${(elapsedMs / 1000).toFixed(1)}s)`;
    $("scanMeta").textContent =
      `Fused ${state.softFrames.length} frame(s) • Last frame: ${res.anchorsFound}/49 anchors (${res.elapsedMs.toFixed(0)}ms) • VQ-f8: ${(elapsedMs / 1000).toFixed(2)}s`;
    setStatus(`Progressive AR fusion updated (${state.softFrames.length} frame(s)).`);
  } catch (err) {
    console.error(err);
    setCameraHud(false);
    resumeLiveCameraView();
    $("arStatusPill").textContent = "検出失敗 — 近づけてもう一度 Scan";
    setStatus(`Frame scan failed (hold steady & fill frame): ${err.message}`);
  } finally {
    if (state.stream) {
      $("btnCaptureFrame").disabled = false;
      $("btnArShutter").disabled = false;
    }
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

  // Mobile quick-launch CTA opens Decode tab & starts fullscreen AR camera directly
  $("btnMobileArLaunch").addEventListener("click", () => {
    switchTab("decode");
    startCamera({ forceFullscreen: true });
  });

  // Tab 1: Encode
  $("encodeFileInput").addEventListener("change", (e) => {
    if (e.target.files?.[0]) handleEncodeFile(e.target.files[0]);
  });
  $("btnLoadSample").addEventListener("click", () => {
    drawCenterCrop512(mochiImg, state.refCanvas);
    drawCenterCrop512(mochiImg, $("encodeInputCanvas"));
    syncReferenceAndLab(sampleTokens);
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

  // Tab 3: Decode / Fullscreen AR Camera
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
  $("btnCaptureFrame").addEventListener("click", captureAndFuseFrame);

  const resetFusion = () => {
    state.softFrames = [];
    state.hasArResult = false;
    $("arOverlayCanvas").classList.add("hidden");
    $("scanMeta").textContent = "Accumulated frames cleared. Ready for fresh scan.";
    if (state.stream) resumeLiveCameraView();
    else updateArOverlayButtons();
  };
  $("btnResetFusion").addEventListener("click", resetFusion);

  // Fullscreen AR HUD buttons
  $("btnArClose").addEventListener("click", stopCamera);
  $("btnArShutter").addEventListener("click", captureAndFuseFrame);
  $("btnArReset").addEventListener("click", resetFusion);
  $("btnArResumeLive").addEventListener("click", resumeLiveCameraView);
  $("btnArSave").addEventListener("click", saveReconstructedPhoto);
  $("btnArToggleOverlay").addEventListener("click", () => {
    state.overlayStepIdx = (state.overlayStepIdx + 1) % OVERLAY_OPACITY_STEPS.length;
    updateArOverlayButtons();
  });

  setStatus("Ready! Try Encode, Noise Lab, or AR Camera Scan.");
}

init().catch((err) => {
  console.error(err);
  setStatus(`Init error: ${err.message}`);
});
