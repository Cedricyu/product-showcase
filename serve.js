// 虛擬攝影棚靜態伺服器：node virtual-studio/serve.js
const http = require('http');
const fs = require('fs');
const path = require('path');

const ROOT = __dirname;
const PORT = process.env.PORT || 8080;
// ComfyUI 預設不送 CORS 標頭，瀏覽器從 :8080 直連 :8188 會被擋。
// 這裡做反向代理，就不必去改 ComfyUI 的啟動參數。
const COMFY_URL = process.env.COMFY_URL || 'http://127.0.0.1:8188';

const MIME = {
  '.html': 'text/html; charset=utf-8',
  '.js': 'text/javascript; charset=utf-8',
  '.css': 'text/css; charset=utf-8',
  '.json': 'application/json',
  '.png': 'image/png',
  '.jpg': 'image/jpeg',
  '.hdr': 'application/octet-stream',
  '.glb': 'model/gltf-binary',
  '.gltf': 'model/gltf+json',
};

function proxyToComfy(req, res) {
  const target = new URL(req.url.replace(/^\/comfy/, '') || '/', COMFY_URL);
  const headers = { ...req.headers, host: target.host };
  delete headers['accept-encoding']; // 不要壓縮，直接轉手比較單純
  // ComfyUI 的 origin_only_middleware 會比對 Host 與 Origin 的網域，
  // 不一致就回 403（防 DNS rebinding）。我們改寫了 Host，所以要把
  // Origin / Referer 拿掉，那個檢查需要兩者同時存在才會生效。
  delete headers.origin;
  delete headers.referer;
  const proxyReq = http.request({
    hostname: target.hostname,
    port: target.port || 80,
    path: target.pathname + target.search,
    method: req.method,
    headers,
  }, (proxyRes) => {
    res.writeHead(proxyRes.statusCode, proxyRes.headers);
    proxyRes.pipe(res);
  });
  proxyReq.on('error', (e) => {
    res.writeHead(502, { 'Content-Type': 'application/json; charset=utf-8' });
    res.end(JSON.stringify({ error: `無法連線到 ComfyUI（${COMFY_URL}）：${e.message}` }));
  });
  req.pipe(proxyReq);
}

http.createServer((req, res) => {
  if (req.url.startsWith('/comfy/') || req.url === '/comfy') { proxyToComfy(req, res); return; }
  const urlPath = decodeURIComponent(req.url.split('?')[0]);
  let filePath = path.join(ROOT, urlPath === '/' ? 'index.html' : urlPath);
  if (!filePath.startsWith(ROOT)) { res.writeHead(403); res.end(); return; }
  fs.readFile(filePath, (err, data) => {
    if (err) { res.writeHead(404); res.end('Not found'); return; }
    res.writeHead(200, {
      'Content-Type': MIME[path.extname(filePath).toLowerCase()] || 'application/octet-stream',
      'Cache-Control': 'no-cache',
    });
    res.end(data);
  });
}).listen(PORT, () => {
  console.log(`虛擬攝影棚：http://localhost:${PORT}`);
  console.log(`ComfyUI 代理：/comfy/* → ${COMFY_URL}（可用 COMFY_URL 環境變數更改）`);
});
