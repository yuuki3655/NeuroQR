/**
 * Service Worker for offline NeuroQR Web Demo.
 * - Cache-first for immutable large assets (ONNX models, binary spec tables, CDN runtimes)
 * - Network-first (bypassing stale HTTP cache) with offline fallback for HTML/CSS/JS
 */

const CACHE_NAME = "neuroqr-demo-v12";
const PRECACHE = [
  "./",
  "./index.html",
  "./css/style.css?v=12",
  "./js/app.js?v=12",
  "./js/decode_worker.js?v=12",
  "./js/spec_v1.js?v=12",
  "./assets/spec_v1_231.bin",
  "./assets/mochi_sample.jpg",
  "./assets/mochi_tokens.bin",
  "./assets/mochi_neuroqr_v1.png",
];

function isCacheFirst(url) {
  return (
    url.pathname.includes("/models/") ||
    url.pathname.includes("/assets/") ||
    url.hostname.includes("cdn.jsdelivr.net")
  );
}

self.addEventListener("install", (event) => {
  event.waitUntil(
    caches.open(CACHE_NAME).then((cache) => cache.addAll(PRECACHE)).then(() => self.skipWaiting())
  );
});

self.addEventListener("activate", (event) => {
  event.waitUntil(
    caches
      .keys()
      .then((keys) => Promise.all(keys.filter((k) => k !== CACHE_NAME).map((k) => caches.delete(k))))
      .then(() => self.clients.claim())
  );
});

self.addEventListener("fetch", (event) => {
  if (event.request.method !== "GET") return;
  const url = new URL(event.request.url);

  if (isCacheFirst(url)) {
    event.respondWith(
      caches.match(event.request).then((cached) => {
        if (cached) return cached;
        return fetch(event.request).then((resp) => {
          if (resp && (resp.ok || resp.type === "opaque")) {
            const clone = resp.clone();
            caches.open(CACHE_NAME).then((cache) => cache.put(event.request, clone));
          }
          return resp;
        });
      })
    );
    return;
  }

  // Network-first (revalidating HTTP cache) for app shell, falling back to SW cache offline
  event.respondWith(
    fetch(event.request, { cache: "no-cache" })
      .then((resp) => {
        if (resp && resp.ok) {
          const clone = resp.clone();
          caches.open(CACHE_NAME).then((cache) => cache.put(event.request, clone));
        }
        return resp;
      })
      .catch(() => caches.match(event.request))
  );
});
