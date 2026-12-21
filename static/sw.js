/* EcoScrap Service Worker v11 — EcoScrap v2 50-class AI, bounding boxes & seller verification UI */
const CACHE_NAME = 'ecoscrap-shell-v11';

const CORE_ASSETS = [
  '/static/vendor/bootstrap.min.css',
  '/static/vendor/bootstrap-icons.min.css',
  '/static/vendor/bootstrap.bundle.min.js',
  '/static/vendor/fonts/bootstrap-icons.woff2',
  '/static/css/style.css',
  '/static/css/dashboard.css',
  '/static/icons/icon-192.png',
  '/static/icons/icon-512.png',
  '/static/icons/icon-maskable-192.png',
  '/static/icons/icon-maskable-512.png',
  '/static/icons/apple-touch-icon.png',
  '/static/icons/icon.svg',
  '/static/manifest.json',
  '/i18n/en.js',
  '/i18n/kn.js'
];

const CACHEABLE_FONT_ORIGINS = new Set([
  'https://fonts.googleapis.com',
  'https://fonts.gstatic.com'
]);

self.addEventListener('install', (event) => {
  event.waitUntil(
    caches.open(CACHE_NAME).then((cache) =>
      Promise.all(CORE_ASSETS.map((url) => cache.add(url).catch(() => {})))
    ).then(() => self.skipWaiting())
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

function isImmutableVendor(pathname) {
  return pathname.startsWith('/static/vendor/');
}

function isSwrAsset(pathname) {
  return (
    pathname.startsWith('/static/css/') ||
    pathname.startsWith('/static/icons/') ||
    pathname === '/static/manifest.json' ||
    pathname === '/manifest.json' ||
    pathname.startsWith('/i18n/')
  );
}

function fetchWithRetry(req) {
  return fetch(req).catch(() =>
    new Promise((resolve) => setTimeout(resolve, 1200)).then(() => fetch(req))
  );
}

self.addEventListener('fetch', (event) => {
  const req = event.request;
  if (req.method !== 'GET') return;

  const url = new URL(req.url);

  // 1. Cache-first for optional Google Fonts
  if (CACHEABLE_FONT_ORIGINS.has(url.origin)) {
    event.respondWith(
      caches.match(req).then((cached) => {
        if (cached) return cached;
        return fetch(req).then((res) => {
          if (res && (res.ok || res.type === 'opaque')) {
            const copy = res.clone();
            caches.open(CACHE_NAME).then((cache) => cache.put(req, copy));
          }
          return res;
        }).catch(() => cached);
      })
    );
    return;
  }

  if (url.origin !== self.location.origin) return;

  // 2. Cache-first for immutable local vendor assets (0ms instant load)
  if (isImmutableVendor(url.pathname)) {
    event.respondWith(
      caches.match(req, { ignoreSearch: url.pathname.startsWith('/static/vendor/fonts/') }).then((cached) => {
        if (cached) return cached;
        return fetch(req).then((res) => {
          if (res && res.ok) {
            const copy = res.clone();
            caches.open(CACHE_NAME).then((cache) => cache.put(req, copy));
          }
          return res;
        });
      })
    );
    return;
  }

  // 3. Stale-while-revalidate for app CSS, icons, manifest & i18n bundles
  if (isSwrAsset(url.pathname)) {
    event.respondWith(
      caches.open(CACHE_NAME).then((cache) =>
        cache.match(req).then((cached) => {
          const networkPromise = fetch(req).then((res) => {
            if (res && res.ok) {
              cache.put(req, res.clone());
            }
            return res;
          }).catch(() => cached);
          return cached || networkPromise;
        })
      )
    );
    return;
  }

  // 4. Network-first with automatic retry + auto-reconnecting screen for live HTML navigation
  if (req.mode === 'navigate') {
    event.respondWith(
      fetchWithRetry(req).catch(() =>
        new Response(
          '<!doctype html><html><head><meta name="viewport" content="width=device-width,initial-scale=1">' +
          '<title>EcoScrap - Connecting</title>' +
          '<style>body{font-family:system-ui,-apple-system,sans-serif;background:#f8fafc;color:#1e293b;display:flex;align-items:center;justify-content:center;min-height:100vh;margin:0;padding:24px;text-align:center}.card{background:#fff;border-radius:18px;padding:28px;max-width:360px;box-shadow:0 10px 30px rgba(0,0,0,.08)}.spin{width:34px;height:34px;border:4px solid #d1fae5;border-top-color:#0d9668;border-radius:50%;animation:s .8s linear infinite;margin:0 auto 14px}@keyframes s{to{transform:rotate(360deg)}}button{background:#0d9668;color:#fff;border:0;border-radius:10px;padding:12px 22px;font-weight:600;font-size:15px;margin-top:12px;cursor:pointer}</style>' +
          '</head><body><div class="card"><div class="spin"></div><h2>Connecting to EcoScrap...</h2><p>The server is waking up or your network dropped briefly. Retrying automatically.</p><button onclick="location.reload()">Retry Now</button></div>' +
          '<script>setInterval(function(){fetch("/health",{cache:"no-store"}).then(function(r){if(r.ok)location.reload();}).catch(function(){});},3000);</script>' +
          '</body></html>',
          { status: 503, headers: { 'Content-Type': 'text/html; charset=utf-8' } }
        )
      )
    );
  }
});
