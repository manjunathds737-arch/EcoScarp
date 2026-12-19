/* EcoScrap Service Worker v2 — Instant App Shell, Icon Fonts & Offline Support */
const CACHE_NAME = 'ecoscrap-shell-v2';

const CORE_ASSETS = [
  '/static/css/style.css',
  '/static/css/dashboard.css',
  '/static/icons/icon-192.png',
  '/static/icons/icon-512.png',
  '/static/icons/icon-maskable-192.png',
  '/static/icons/icon-maskable-512.png',
  '/static/icons/apple-touch-icon.png',
  '/static/manifest.json',
  '/i18n/en.js',
  '/i18n/kn.js'
];

const CDN_ASSETS = [
  'https://cdn.jsdelivr.net/npm/bootstrap@5.3.3/dist/css/bootstrap.min.css',
  'https://cdn.jsdelivr.net/npm/bootstrap-icons@1.11.3/font/bootstrap-icons.min.css',
  'https://cdn.jsdelivr.net/npm/bootstrap@5.3.3/dist/js/bootstrap.bundle.min.js'
];

const CACHEABLE_CDN_ORIGINS = new Set([
  'https://cdn.jsdelivr.net',
  'https://fonts.googleapis.com',
  'https://fonts.gstatic.com'
]);

self.addEventListener('install', (event) => {
  event.waitUntil(
    caches.open(CACHE_NAME).then((cache) => {
      const localPromises = CORE_ASSETS.map((url) => cache.add(url).catch(() => {}));
      const cdnPromises = CDN_ASSETS.map((url) => cache.add(new Request(url, { mode: 'cors' })).catch(() => {}));
      return Promise.all([...localPromises, ...cdnPromises]);
    }).then(() => self.skipWaiting())
  );
});

self.addEventListener('activate', (event) => {
  event.waitUntil(
    caches.keys().then((keys) =>
      Promise.all(
        keys.filter((k) => k !== CACHE_NAME).map((k) => caches.delete(k))
      )
    ).then(() => self.clients.claim())
  );
});

function isStaticSameOrigin(pathname) {
  return (
    pathname.startsWith('/static/css/') ||
    pathname.startsWith('/static/icons/') ||
    pathname === '/static/manifest.json' ||
    pathname.startsWith('/i18n/')
  );
}

self.addEventListener('fetch', (event) => {
  const req = event.request;
  if (req.method !== 'GET') return;

  const url = new URL(req.url);

  // 1. Cache-first for external CDN stylesheets, JS, and icon/text fonts (0ms icons!)
  if (CACHEABLE_CDN_ORIGINS.has(url.origin)) {
    event.respondWith(
      caches.match(req).then((cached) => {
        if (cached) return cached;
        return fetch(req).then((res) => {
          if (res && (res.ok || res.type === 'opaque')) {
            const copy = res.clone();
            caches.open(CACHE_NAME).then((cache) => cache.put(req, copy));
          }
          return res;
        });
      })
    );
    return;
  }

  if (url.origin !== self.location.origin) return;

  // 2. Cache-first + silent background refresh for static CSS, icons, manifest, and i18n bundles
  if (isStaticSameOrigin(url.pathname)) {
    event.respondWith(
      caches.match(req).then((cached) => {
        const networkFetch = fetch(req).then((res) => {
          if (res && res.ok) {
            const copy = res.clone();
            caches.open(CACHE_NAME).then((cache) => cache.put(req, copy));
          }
          return res;
        }).catch(() => cached);
        return cached || networkFetch;
      })
    );
    return;
  }

  // 3. Network-first for live HTML navigation & APIs (keeps CSRF/session fresh) with clean offline card
  if (req.mode === 'navigate') {
    event.respondWith(
      fetch(req).catch(() =>
        new Response(
          '<!doctype html><html><head><meta name="viewport" content="width=device-width,initial-scale=1">' +
          '<title>EcoScrap - Offline</title>' +
          '<style>body{font-family:system-ui,-apple-system,sans-serif;background:#f8fafc;color:#1e293b;display:flex;align-items:center;justify-content:center;min-height:100vh;margin:0;padding:24px;text-align:center}.card{background:#fff;border-radius:18px;padding:28px;max-width:360px;box-shadow:0 10px 30px rgba(0,0,0,.08)}button{background:#0d9668;color:#fff;border:0;border-radius:10px;padding:12px 22px;font-weight:600;font-size:15px;margin-top:12px}</style>' +
          '</head><body><div class="card"><h2>You are offline</h2><p>Check your internet connection and tap Retry to continue using EcoScrap.</p><button onclick="location.reload()">Retry</button></div></body></html>',
          { status: 503, headers: { 'Content-Type': 'text/html; charset=utf-8' } }
        )
      )
    );
  }
});
