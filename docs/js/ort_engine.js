/**
 * ONNX Runtime Web wrapper for NeuroQR VQ-f8 (BinTree-PCA baked in, INT8 quantized).
 * Runs 100% client-side in WebAssembly (zero backend, offline cache friendly).
 */

const ORT_VERSION = "1.20.1";
const ORT_BASE = `https://cdn.jsdelivr.net/npm/onnxruntime-web@${ORT_VERSION}/dist/`;

export const MODEL_URLS = Object.freeze({
  encoder: "./models/neuroqr_vq_encoder_int8.onnx",
  decoder: "./models/neuroqr_vq_decoder_int8.onnx",
});

let _ortReady = null;
let _encoderSession = null;
let _decoderSession = null;

function ensureOrtLoaded() {
  if (window.ort) return Promise.resolve(window.ort);
  if (_ortReady) return _ortReady;

  _ortReady = new Promise((resolve, reject) => {
    const script = document.createElement("script");
    script.src = `${ORT_BASE}ort.min.js`;
    script.async = true;
    script.onload = () => {
      if (!window.ort) {
        reject(new Error("onnxruntime-web script loaded but window.ort is missing"));
        return;
      }
      window.ort.env.wasm.wasmPaths = ORT_BASE;
      // Single-threaded SIMD works on GitHub Pages without COOP/COEP headers
      window.ort.env.wasm.numThreads = 1;
      window.ort.env.wasm.simd = true;
      resolve(window.ort);
    };
    script.onerror = () => reject(new Error("Failed to load onnxruntime-web"));
    document.head.appendChild(script);
  });
  return _ortReady;
}

async function fetchWithProgress(url, onProgress) {
  const resp = await fetch(url);
  if (!resp.ok) throw new Error(`Failed to fetch model (${resp.status}): ${url}`);

  const total = Number(resp.headers.get("content-length") || 0);
  if (!resp.body || !total) {
    const buf = new Uint8Array(await resp.arrayBuffer());
    if (onProgress) onProgress(buf.byteLength, buf.byteLength);
    return buf;
  }

  const reader = resp.body.getReader();
  const chunks = [];
  let loaded = 0;
  while (true) {
    const { done, value } = await reader.read();
    if (done) break;
    chunks.push(value);
    loaded += value.byteLength;
    if (onProgress) onProgress(loaded, total);
  }
  const merged = new Uint8Array(loaded);
  let offset = 0;
  for (const chunk of chunks) {
    merged.set(chunk, offset);
    offset += chunk.byteLength;
  }
  return merged;
}

export async function getEncoderSession(onProgress) {
  if (_encoderSession) return _encoderSession;
  const ort = await ensureOrtLoaded();
  const bytes = await fetchWithProgress(MODEL_URLS.encoder, onProgress);
  _encoderSession = await ort.InferenceSession.create(bytes, {
    executionProviders: ["wasm"],
    graphOptimizationLevel: "all",
  });
  return _encoderSession;
}

export async function getDecoderSession(onProgress) {
  if (_decoderSession) return _decoderSession;
  const ort = await ensureOrtLoaded();
  const bytes = await fetchWithProgress(MODEL_URLS.decoder, onProgress);
  _decoderSession = await ort.InferenceSession.create(bytes, {
    executionProviders: ["wasm"],
    graphOptimizationLevel: "all",
  });
  return _decoderSession;
}

/**
 * Encode a 512x512 HTMLCanvasElement into BinTree-PCA sorted Int32Array tokens `[4096]`.
 */
export async function encodeImageCanvas(canvas512, onProgress) {
  const ort = await ensureOrtLoaded();
  const sess = await getEncoderSession(onProgress);

  const ctx = canvas512.getContext("2d");
  const { data } = ctx.getImageData(0, 0, 512, 512);
  const hw = 512 * 512;
  const chw = new Float32Array(3 * hw);

  for (let i = 0; i < hw; i++) {
    const p = i * 4;
    chw[i] = data[p] / 255.0;
    chw[hw + i] = data[p + 1] / 255.0;
    chw[2 * hw + i] = data[p + 2] / 255.0;
  }

  const inputTensor = new ort.Tensor("float32", chw, [1, 3, 512, 512]);
  const t0 = performance.now();
  const outputs = await sess.run({ image: inputTensor });
  const elapsedMs = performance.now() - t0;
  const tokens = new Int32Array(outputs.tokens.data);
  return { tokens, elapsedMs };
}

/**
 * Decode BinTree-PCA sorted Int32Array tokens `[4096]` directly onto a 512x512 canvas.
 */
export async function decodeTokensToCanvas(tokensInt32, outCanvas, onProgress) {
  const ort = await ensureOrtLoaded();
  const sess = await getDecoderSession(onProgress);

  const clamped = new Int32Array(4096);
  for (let i = 0; i < 4096; i++) {
    clamped[i] = Math.max(0, Math.min(4095, tokensInt32[i]));
  }

  const inputTensor = new ort.Tensor("int32", clamped, [1, 64, 64]);
  const t0 = performance.now();
  const outputs = await sess.run({ tokens: inputTensor });
  const elapsedMs = performance.now() - t0;

  const chw = outputs.image.data;
  const hw = 512 * 512;
  outCanvas.width = 512;
  outCanvas.height = 512;
  const ctx = outCanvas.getContext("2d");
  const imgData = ctx.createImageData(512, 512);
  const rgba = imgData.data;

  for (let i = 0; i < hw; i++) {
    const p = i * 4;
    rgba[p] = Math.max(0, Math.min(255, Math.round(chw[i] * 255)));
    rgba[p + 1] = Math.max(0, Math.min(255, Math.round(chw[hw + i] * 255)));
    rgba[p + 2] = Math.max(0, Math.min(255, Math.round(chw[2 * hw + i] * 255)));
    rgba[p + 3] = 255;
  }
  ctx.putImageData(imgData, 0, 0);
  return { elapsedMs, imageData: imgData };
}
