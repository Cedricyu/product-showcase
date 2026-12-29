// 影片 3D 掃描：影片 → 抽幀 → 去背 → 求相機位置 → 輪廓重建（visual hull）→ splat 深度修形 → 烘焙貼圖。
// 全部在瀏覽器裡算，影片不會上傳；只有去背模型與求解器的程式碼是從 CDN 抓下來的。
//
// 求相機位置有兩條路：
//   特徵點（SfM）：Splat.js 的求解器，不要求等速，但商品或背景要有紋理
//   輪廓：由輪廓一致性反推，素面商品也能用；轉速不平均時先用光流挑出轉角等距的影格
// 輪廓看不出凹進去的地方（碗內、把手內側），那些由 splat 的深度補上；沒有 WebGPU 就只能填平。
//
// 座標：轉軸 = 世界 Y 軸，相機到轉軸的距離定為 1（真實尺寸無法從影片得知）。
import * as THREE from 'three';

const ORT_BASE = 'https://cdn.jsdelivr.net/npm/onnxruntime-web@1.31.1/dist/';
// 去背模型：通用的主體分割，不限人像。版本釘在 commit 上
const MODELS = {
  // BEN2（MIT）：輪廓準、海報與牆面不會混進來，但需要 WebGPU 與半精度運算
  fine: { url: 'https://huggingface.co/onnx-community/BEN2-ONNX/resolve/c552aa82688edce09f0ac9d2e31ad53d9d629010/onnx/model_fp16.onnx', size: 1024, mb: 219 },
  // U²-Netp（Apache-2.0）：很小，沒有 WebGPU 也跑得動
  fast: { url: 'https://huggingface.co/BritishWerewolf/U-2-Netp/resolve/7112208dbac3a3642496c8d54e2f0f9bb3dc1dc8/onnx/model.onnx', size: 320, mb: 5 },
};
// Splat.js（MIT，https://github.com/arrival-space/splat.js）的 SfM 求解器，釘在 commit 上
const SFM_URL = 'https://cdn.jsdelivr.net/gh/arrival-space/splat.js@03d9ea56e93b85f31d3196ce98188b4273c90b18/src/sfm/sfm.js';
const FRAME_MAX = 640; // 工作解析度（長邊）

const breathe = () => new Promise((r) => setTimeout(r, 0)); // 讓出主執行緒，進度才畫得出來
const clamp = (v, a, b) => (v < a ? a : v > b ? b : v);
const mean = (a) => a.reduce((s, v) => s + v, 0) / (a.length || 1);
const median = (a) => { const b = [...a].sort((x, y) => x - y); return b[b.length >> 1]; };

function makeCanvas(w, h) {
  const c = document.createElement('canvas');
  c.width = w; c.height = h;
  return c;
}

// 重複使用的暫存畫布：瀏覽器很慢才會釋放畫布，每格新開一張會吃掉大量記憶體
const scratch = {};
function scratchCtx(name, w, h) {
  const c = scratch[name] || (scratch[name] = makeCanvas(w, h));
  if (c.width !== w || c.height !== h) { c.width = w; c.height = h; }
  const ctx = c.getContext('2d', { willReadFrequently: true });
  ctx.imageSmoothingQuality = 'high';
  return ctx;
}
function dropScratch() { for (const k in scratch) { scratch[k].width = scratch[k].height = 0; delete scratch[k]; } }

// ---------- 抽幀 ----------
// 等事件。只計算頁面看得到的時間：切到別的分頁時瀏覽器可能停止解碼。逾時回傳 false
function once(target, ok, ms) {
  return new Promise((resolve, reject) => {
    let left = ms;
    const done = (fn, v) => { clearInterval(t); target.removeEventListener(ok, good); target.removeEventListener('error', bad); fn(v); };
    const good = () => done(resolve, true);
    const bad = () => done(reject, new Error('This browser cannot decode the video. Try an H.264 MP4 or WebM'));
    const t = setInterval(() => { if (!document.hidden && (left -= 250) <= 0) done(resolve, false); }, 250);
    target.addEventListener(ok, good);
    target.addEventListener('error', bad);
  });
}

// 播一下就停：有的瀏覽器（Safari）播過才開始解碼。拒絕播放時照樣往下試
async function nudge(video) {
  await Promise.race([video.play().catch(() => {}), new Promise((r) => setTimeout(r, 3000))]);
  video.pause();
}

async function seek(video, t) {
  for (let i = 0; i < 3; i++) {
    const seeked = once(video, 'seeked', 15000);
    video.currentTime = Math.max(0.001, t + i * 0.01);
    if (await seeked) return;
    await nudge(video); // 解碼卡住，推一下再試
  }
  throw new Error(`Reading the video timed out at ${t.toFixed(1)} s. Try a shorter or 1080p video`);
}

// 開影片，把 use(取格函式, 長度) 跑完後釋放。取格函式：grab(時間, 長邊上限) → { w, h, rgba }
async function withVideo(file, use) {
  const url = URL.createObjectURL(file);
  const video = document.createElement('video');
  video.muted = true; video.playsInline = true; video.preload = 'auto';
  video.style.cssText = 'position:fixed;left:0;top:0;width:2px;height:2px;opacity:0.01;pointer-events:none'; // 不在頁面上的影片，有的瀏覽器不解碼
  document.body.append(video);
  try {
    const ready = once(video, 'loadedmetadata', 60000);
    video.src = url;
    video.load();
    if (!(await ready)) throw new Error('The video did not open within 60 s. If it is in cloud storage, download it to this computer first');
    await nudge(video);
    if (!isFinite(video.duration)) await seek(video, 1e7); // MediaRecorder 錄的 WebM 沒寫長度，跳到最後面才會算出來
    const dur = isFinite(video.duration) ? video.duration : video.currentTime;
    if (!(dur > 0.5)) throw new Error('The video is too short');
    // rect = { x, y, sw, sh, w, h }：從原始解析度裁 sw×sh，縮放成 w×h
    const grab = async (t, max, rect) => {
      if (rect) {
        const ctx = scratchCtx('crop', rect.w, rect.h);
        await seek(video, t);
        ctx.drawImage(video, rect.x, rect.y, rect.sw, rect.sh, 0, 0, rect.w, rect.h);
        return { w: rect.w, h: rect.h, rgba: ctx.getImageData(0, 0, rect.w, rect.h).data };
      }
      const s = Math.min(1, max / Math.max(video.videoWidth, video.videoHeight));
      const w = Math.round(video.videoWidth * s), h = Math.round(video.videoHeight * s);
      const ctx = scratchCtx('grab' + max, w, h);
      await seek(video, t);
      ctx.drawImage(video, 0, 0, w, h);
      return { w, h, rgba: ctx.getImageData(0, 0, w, h).data };
    };
    return await use(grab, dur, video.videoWidth, video.videoHeight);
  } finally {
    video.removeAttribute('src');
    video.load();
    video.remove();
    URL.revokeObjectURL(url);
  }
}

async function extractFrames(file, opt, step) {
  return withVideo(file, async (grab, dur) => {
    let { count } = opt;
    let times = Array.from({ length: count }, (_, i) => (i / count) * dur), pace = null;
    if (opt.motion !== 'handheld') {
      const n = Math.round(clamp(Math.max(count * 3, dur * 6), 90, Math.max(90, dur * 24)));
      const small = [];
      for (let i = 0; i < n; i++) {
        await step((i / n) * 0.6, `Measuring motion ${i + 1}/${n}`);
        small.push(toGray(await grab((i / n) * dur, 320)));
      }
      pace = await measurePace(small);
      if (pace.uneven) times = pace.pick(count).map((x) => (x / n) * dur);
      else if (pace.handheld) {
        if (!opt.fixedCount) count = opt.count = Math.round(clamp(dur * 3.2, 64, 160)); // 長影片多取，相鄰影格才有足夠重疊
        times = Array.from({ length: count }, (_, i) => (i / count) * dur);
        // 手持容易晃糊：每一段挑最銳利的那格
        const sharp = small.map(sharpness);
        times = times.map((_, i) => {
          const a = Math.round((i / count) * n), b = Math.max(a + 1, Math.round(((i + 1) / count) * n));
          let best = a;
          for (let k = a; k < b && k < n; k++) if (sharp[k] > sharp[best]) best = k;
          return (best / n) * dur;
        });
      }
    }
    const frames = [];
    for (let i = 0; i < count; i++) {
      await step((pace ? 0.6 : 0) + (i / count) * (pace ? 0.4 : 1), `Extracting frames ${i + 1}/${count}`);
      frames.push({ t: i, time: times[i], ...(await grab(times[i], FRAME_MAX)) });
    }
    return Object.assign(frames, { pace });
  });
}

// ---------- 光流測速 ----------
// 轉速不平均（手轉、走走停停）時，先量相鄰影格轉了多少，再挑「轉角等距」的影格，
// 後面的求解就能照等速處理。
//
// 相機俯視仰角 e、物體繞垂直軸轉 δ 時，點 (X, Y, Z) 的畫面垂直位移 = δ·X·sin(e)：
// 只跟「離轉軸的水平距離」有關，跟深度無關，所以不受商品厚薄影響。
// 對每對影格擬合 dy = a·x + b·x·y + c·y + d（後三項吸收透視），a 就正比於轉角。
function toGray({ w, h, rgba }) {
  const g = new Float32Array(w * h);
  for (let i = 0; i < g.length; i++) g[i] = 0.299 * rgba[i * 4] + 0.587 * rgba[i * 4 + 1] + 0.114 * rgba[i * 4 + 2];
  return { w, h, g };
}

function sharpness({ w, h, g }) { // 拉普拉斯的平均強度
  let s = 0;
  for (let y = 1; y < h - 1; y++) for (let x = 1; x < w - 1; x++) { const i = y * w + x; s += (4 * g[i] - g[i - 1] - g[i + 1] - g[i - w] - g[i + w]) ** 2; }
  return s;
}

function pyramid(im) {
  const out = [im];
  for (let l = 1; l < 4; l++) {
    const p = out[l - 1], w = p.w >> 1, h = p.h >> 1, g = new Float32Array(w * h);
    for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) {
      const i = 2 * y * p.w + 2 * x;
      g[y * w + x] = (p.g[i] + p.g[i + 1] + p.g[i + p.w] + p.g[i + p.w + 1]) / 4;
    }
    out.push({ w, h, g });
  }
  return out;
}

// 金字塔 Lucas–Kanade：把 (x, y) 從 A 追到 B，追丟回傳 null
function track(A, B, x, y) {
  const R = 5, N = (2 * R + 1) ** 2, I = new Float32Array(N), gx = new Float32Array(N), gy = new Float32Array(N);
  let dx = 0, dy = 0;
  for (let l = A.length - 1; l >= 0; l--) {
    const a = A[l], b = B[l], px = (x + 0.5) / 2 ** l - 0.5, py = (y + 0.5) / 2 ** l - 0.5;
    dx *= 2; dy *= 2;
    let xx = 0, xy = 0, yy = 0;
    for (let j = -R, k = 0; j <= R; j++) for (let i = -R; i <= R; i++, k++) {
      const u = px + i, v = py + j;
      I[k] = bilinear(a.g, a.w, a.h, u, v);
      gx[k] = (bilinear(a.g, a.w, a.h, u + 1, v) - bilinear(a.g, a.w, a.h, u - 1, v)) / 2;
      gy[k] = (bilinear(a.g, a.w, a.h, u, v + 1) - bilinear(a.g, a.w, a.h, u, v - 1)) / 2;
      xx += gx[k] * gx[k]; xy += gx[k] * gy[k]; yy += gy[k] * gy[k];
    }
    const det = xx * yy - xy * xy;
    if (det < 1e-3 * (xx + yy) ** 2 + 1) { if (l) continue; return null; }
    let err = 0;
    for (let it = 0; it < 8; it++) {
      let bx = 0, by = 0; err = 0;
      for (let j = -R, k = 0; j <= R; j++) for (let i = -R; i <= R; i++, k++) {
        const d = I[k] - bilinear(b.g, b.w, b.h, px + i + dx, py + j + dy);
        bx += d * gx[k]; by += d * gy[k]; err += Math.abs(d);
      }
      const sx = (yy * bx - xy * by) / det, sy = (xx * by - xy * bx) / det;
      dx += sx; dy += sy;
      if (sx * sx + sy * sy < 1e-4) break;
    }
    if (!l && (err / N > 12 || Math.hypot(dx, dy) > 40)) return null;
  }
  return [dx, dy];
}

function solveLinear(M, b) { // 高斯消去，小矩陣用
  const n = b.length, a = M.map((r, i) => [...r, b[i]]);
  for (let c = 0; c < n; c++) {
    let p = c;
    for (let r = c + 1; r < n; r++) if (Math.abs(a[r][c]) > Math.abs(a[p][c])) p = r;
    if (Math.abs(a[p][c]) < 1e-9) return null;
    [a[c], a[p]] = [a[p], a[c]];
    for (let r = 0; r < n; r++) if (r !== c) { const k = a[r][c] / a[c][c]; for (let q = c; q <= n; q++) a[r][q] -= k * a[c][q]; }
  }
  return a.map((r, i) => r[n] / r[i]);
}

// ims = 等時間間隔的灰階小圖
export async function measurePace(ims) {
  const { w, h } = ims[0], n = ims.length;
  // 整段影片裡亮度有變化的像素 = 轉動的主體；大半個畫面都在變就是手持
  const lo = new Float32Array(w * h).fill(255), hi = new Float32Array(w * h);
  for (let i = 0; i < n; i += 3) for (let k = 0; k < lo.length; k++) { const v = ims[i].g[k]; if (v < lo[k]) lo[k] = v; if (v > hi[k]) hi[k] = v; }
  const active = new Uint8Array(w * h);
  let cnt = 0;
  for (let k = 0; k < active.length; k++) if (hi[k] - lo[k] > 24) { active[k] = 1; cnt++; }
  const none = { uneven: false, handheld: cnt > active.length * 0.7 };
  if (none.handheld) return none;
  if (cnt < active.length * 0.005) return none;

  const slope = new Float32Array(n - 1), speed = new Float32Array(n - 1);
  let A = pyramid(ims[0]);
  for (let i = 0; i < n - 1; i++) {
    if (i % 4 === 0) await breathe();
    const B = pyramid(ims[i + 1]), g = ims[i].g, pts = [];
    for (let y = 10; y < h - 10; y += 6) for (let x = 10; x < w - 10; x += 6) { // 每格挑梯度最強的點
      let best = 60, at = -1;
      for (let j = 0; j < 6; j += 2) for (let k = 0; k < 6; k += 2) {
        const q = (y + j) * w + x + k;
        if (!active[q]) continue;
        const e = Math.min(Math.abs(g[q + 1] - g[q - 1]) + Math.abs(g[q + 2] - g[q - 2]), Math.abs(g[q + w] - g[q - w]) + Math.abs(g[q + 2 * w] - g[q - 2 * w])) * 4;
        if (e > best) { best = e; at = q; }
      }
      if (at >= 0) pts.push([at % w, (at / w) | 0]);
    }
    const tr = [];
    for (const [x, y] of pick(pts, 260)) {
      const f = track(A, B, x, y);
      if (!f) continue;
      const r = track(B, A, x + f[0], y + f[1]); // 追過去再追回來，對不上的不要
      if (r && Math.hypot(f[0] + r[0], f[1] + r[1]) < 0.4) tr.push([(x - w / 2) / w, (y - h / 2) / w, f[0], f[1]]);
    }
    A = B;
    if (tr.length < 12) { slope[i] = NaN; speed[i] = NaN; continue; }
    speed[i] = median(tr.map((t) => Math.hypot(t[2], t[3])));
    let wt = tr.map(() => 1), sol = null;
    for (let it = 0; it < 10; it++) {
      const M = [0, 1, 2, 3].map(() => [0, 0, 0, 0]), b = [0, 0, 0, 0];
      tr.forEach(([x, y, , dy], k) => {
        const row = [x, x * y, y, 1];
        for (let p = 0; p < 4; p++) { b[p] += wt[k] * row[p] * dy; for (let q = 0; q < 4; q++) M[p][q] += wt[k] * row[p] * row[q]; }
      });
      for (let p = 0; p < 3; p++) M[p][p] += 1e-3;
      sol = solveLinear(M, b);
      if (!sol) break;
      const res = tr.map(([x, y, , dy]) => Math.abs(sol[0] * x + sol[1] * x * y + sol[2] * y + sol[3] - dy));
      const s = Math.max(0.03, 1.48 * median(res)) * 3;
      wt = res.map((r) => (r < s ? (1 - (r / s) ** 2) ** 2 : 0));
    }
    slope[i] = sol ? sol[0] : NaN;
  }
  // 垂直光流的正負號前後一致才可信；仰角太低時訊號太弱，退而用光流大小
  const ok = [...slope].filter((v) => !Number.isNaN(v));
  if (ok.length < n * 0.5) return none;
  const total = ok.reduce((s, v) => s + v, 0), sure = Math.abs(total) / ok.reduce((s, v) => s + Math.abs(v), 1e-9);
  const vertical = sure > 0.9;
  let rate = Array.from(vertical ? slope.map((v) => v * Math.sign(total)) : speed);
  rate = rate.map((v, i) => { let k = 1; while (Number.isNaN(v) && k < n) { v = !Number.isNaN(rate[i - k] ?? NaN) ? rate[i - k] : (rate[i + k] ?? NaN); k++; } return v; });
  rate = rate.map((_, i) => median(rate.slice(Math.max(0, i - 1), i + 2)));
  rate = rate.map((_, i) => Math.max(0, mean(rate.slice(Math.max(0, i - 1), i + 2))));
  const m = mean(rate), wide = rate.map((_, i) => mean(rate.slice(Math.max(0, i - 4), i + 5))); // 看趨勢，不看單格雜訊
  const cv = Math.sqrt(mean(wide.map((v) => (v - m) ** 2))) / m;
  const cum = [0];
  for (const v of rate) cum.push(cum[cum.length - 1] + v);
  cum.push(cum[n - 1] + m);
  const pickAt = (count) => Array.from({ length: count }, (_, i) => {
    const q = (i / count) * cum[n];
    let k = 0;
    while (k < n - 1 && cum[k + 1] <= q) k++;
    return Math.min(n - 1, k + (q - cum[k]) / (cum[k + 1] - cum[k] || 1));
  });
  // 只靠光流大小時會混進商品厚薄的影響，門檻放寬
  return { uneven: cv > (vertical ? 0.12 : 0.3), handheld: false, cv, vertical, sure, sign: Math.sign(total), rate, cum, pick: pickAt };
}

// ---------- 去背 ----------
let segmenter = null; // 用完就釋放，顯示卡記憶體留給 splat 訓練
// 模型存進瀏覽器的快取，下次不用再下載（file:// 開啟時沒有快取可用，就每次下載）
async function fetchModel({ url, mb }, progress) {
  // 快取沿用專案舊名，改了會讓使用者重新下載模型
  const cache = await globalThis.caches?.open('virtual-studio-models').catch(() => null);
  const hit = await cache?.match(url);
  if (hit) return new Uint8Array(await hit.arrayBuffer());
  const res = await fetch(url);
  if (!res.ok) throw new Error(`Model download failed (${res.status})`);
  const parts = [], reader = res.body.getReader();
  for (let got = 0; ;) {
    const { done, value } = await reader.read();
    if (done) break;
    parts.push(value); got += value.length;
    await progress(got / (mb * 1e6), `Downloading cutout model ${Math.round(got / 1e6)}/${mb} MB (first time only)`);
  }
  const blob = new Blob(parts);
  await cache?.put(url, new Response(blob)).catch(() => {}); // 空間不足就算了
  return new Uint8Array(await blob.arrayBuffer());
}

async function loadSegmenter(kind, progress) {
  const ort = await import(/* @vite-ignore */ ORT_BASE + 'ort.webgpu.min.mjs');
  ort.env.wasm.wasmPaths = ORT_BASE;
  ort.env.wasm.numThreads = 1; // 多執行緒要 COOP/COEP 標頭，靜態伺服器與單檔版都沒有
  const model = MODELS[kind], adapter = await navigator.gpu?.requestAdapter();
  if (kind === 'fine' && !adapter?.features.has('shader-f16')) throw new Error('This device does not support WebGPU half precision');
  const data = await fetchModel(model, progress);
  const make = (ep) => ort.InferenceSession.create(data, { executionProviders: [ep] });
  // 預設會留住每一層的暫存，5 MB 的模型佔到 440 MB 顯示記憶體。這樣設平時 5 MB、最高 194 MB，結果相同
  const gpu = kind === 'fast' ? { name: 'webgpu', preferredLayout: 'NCHW', storageBufferCacheMode: 'lazyRelease' } : 'webgpu';
  let session = null;
  if (adapter) session = await make(gpu).catch((err) => { if (kind === 'fine') throw err; console.warn('WebGPU cutout unavailable, using WASM', err); return null; });
  return (segmenter = { ort, kind, S: model.size, session: session || await make('wasm') });
}

async function releaseSegmenter() {
  const s = segmenter;
  segmenter = null;
  await s?.session.release();
}

// 主體機率圖，S×S
async function segment({ ort, session, kind, S }, src, box) {
  const ctx = scratchCtx('input', S, S);
  ctx.drawImage(src, box.x, box.y, box.w, box.h, 0, 0, S, S);
  const d = ctx.getImageData(0, 0, S, S).data, fast = kind === 'fast';
  let mx = fast ? 1 : 255;
  if (fast) for (let i = 0; i < d.length; i++) if (i % 4 !== 3 && d[i] > mx) mx = d[i];
  const input = new Float32Array(3 * S * S);
  const M = [0.485, 0.456, 0.406], D = [0.229, 0.224, 0.225];
  for (let i = 0; i < S * S; i++) {
    for (let c = 0; c < 3; c++) input[c * S * S + i] = (d[i * 4 + c] / mx - M[c]) / D[c];
  }
  const feed = new ort.Tensor('float32', input, [1, 3, S, S]), res = await session.run({ [session.inputNames[0]]: feed });
  const out = Float32Array.from(res[session.outputNames[0]].data);
  feed.dispose(); for (const k in res) res[k].dispose();
  if (!fast) return out; // 已經是 0–1
  let lo = Infinity, hi = -Infinity;
  for (const v of out) { if (v < lo) lo = v; if (v > hi) hi = v; }
  return Float32Array.from(out, (v) => (v - lo) / (hi - lo || 1));
}

// 機率圖貼回影格的 b 範圍
function paintMask(a, S, b, w, h) {
  const m = new Uint8Array(w * h);
  for (let y = Math.max(0, b.y | 0); y < Math.min(h, b.y + b.h); y++) {
    for (let x = Math.max(0, b.x | 0); x < Math.min(w, b.x + b.w); x++) {
      if (bilinear(a, S, S, ((x + 0.5 - b.x) / b.w) * S - 0.5, ((y + 0.5 - b.y) / b.h) * S - 0.5) > 0.5) m[y * w + x] = 1;
    }
  }
  return m;
}

function bilinear(a, w, h, x, y) {
  x = clamp(x, 0, w - 1.001); y = clamp(y, 0, h - 1.001);
  const x0 = x | 0, y0 = y | 0, fx = x - x0, fy = y - y0, i = y0 * w + x0;
  return (a[i] * (1 - fx) + a[i + 1] * fx) * (1 - fy) + (a[i + w] * (1 - fx) + a[i + w + 1] * fx) * fy;
}

function maskBox(mask, w, h) {
  let x0 = w, y0 = h, x1 = -1, y1 = -1, area = 0;
  for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) {
    if (!mask[y * w + x]) continue;
    area++;
    if (x < x0) x0 = x; if (x > x1) x1 = x; if (y < y0) y0 = y; if (y > y1) y1 = y;
  }
  return { x0, y0, x1, y1, area };
}

async function maskByAI(seg, frame) {
  const { w, h } = frame;
  const ctx = scratchCtx('frame', w, h), src = ctx.canvas;
  ctx.putImageData(new ImageData(frame.rgba, w, h), 0, 0);
  const paint = async (b) => cleanMask(paintMask(await segment(seg, src, b), seg.S, b, w, h), w, h);
  const first = await paint({ x: 0, y: 0, w, h });
  if (seg.kind === 'fine') return first;
  const b = maskBox(first, w, h);
  if (b.area < w * h * 0.003) return first;
  // 第二趟只看主體周圍，320×320 的輸入解析度集中在輪廓上
  const pad = 0.15 * Math.max(b.x1 - b.x0, b.y1 - b.y0) + 4;
  const x = Math.max(0, Math.floor(b.x0 - pad)), y = Math.max(0, Math.floor(b.y0 - pad));
  const box = { x, y, w: Math.min(w, Math.ceil(b.x1 + pad)) - x, h: Math.min(h, Math.ceil(b.y1 + pad)) - y };
  if (box.w * box.h > w * h * 0.8) return first;
  const second = await paint(box);
  const ratio = maskBox(second, w, h).area / b.area;
  return ratio > 0.6 && ratio < 1.6 ? second : first; // 裁切後認錯主體就退回第一趟
}

// 純色背景：與畫面邊緣取樣的背景色比色差，Otsu 自動找門檻。不需要模型，離線可用
function maskByColor(frame) {
  const { w, h, rgba } = frame;
  const refs = [];
  const B = Math.max(4, Math.round(Math.min(w, h) * 0.04)), K = 6;
  const patch = (x0, y0, x1, y1) => {
    const c = [0, 0, 0]; let n = 0;
    for (let y = y0 | 0; y < y1; y++) for (let x = x0 | 0; x < x1; x++, n++) {
      for (let k = 0; k < 3; k++) c[k] += rgba[(y * w + x) * 4 + k];
    }
    refs.push(c.map((v) => v / n));
  };
  for (let i = 0; i < K; i++) {
    patch((i * w) / K, 0, ((i + 1) * w) / K, B); patch((i * w) / K, h - B, ((i + 1) * w) / K, h);
    patch(0, (i * h) / K, B, ((i + 1) * h) / K); patch(w - B, (i * h) / K, w, ((i + 1) * h) / K);
  }
  const dist = new Uint8Array(w * h), hist = new Float64Array(256);
  for (let i = 0; i < w * h; i++) {
    let best = 1e9;
    for (const c of refs) {
      const r = rgba[i * 4] - c[0], g = rgba[i * 4 + 1] - c[1], b = rgba[i * 4 + 2] - c[2];
      const l = (r + g + b) / 3; // 亮度差打折：陰影只變暗不變色
      best = Math.min(best, Math.hypot(r - l, g - l, b - l) * 1.6 + Math.abs(l) * 0.8);
    }
    dist[i] = Math.min(255, best);
    hist[dist[i]]++;
  }
  let sum = 0; for (let i = 0; i < 256; i++) sum += i * hist[i];
  let wb = 0, sb = 0, bestV = -1, thr = 20;
  for (let i = 0; i < 256; i++) {
    wb += hist[i]; sb += i * hist[i];
    const wf = w * h - wb;
    if (!wb || !wf) continue;
    const v = wb * wf * (sb / wb - (sum - sb) / wf) ** 2;
    if (v > bestV) { bestV = v; thr = i; }
  }
  const m = new Uint8Array(w * h);
  for (let i = 0; i < m.length; i++) m[i] = dist[i] > thr ? 1 : 0;
  return cleanMask(m, w, h);
}

// 連通塊：對每一塊呼叫 fn(像素索引陣列, 是否碰到畫面邊緣)
function eachBlob(m, w, h, value, fn) {
  const seen = new Uint8Array(w * h), stack = [];
  for (let s = 0; s < m.length; s++) {
    if (seen[s] || m[s] !== value) continue;
    const px = []; let edge = false;
    seen[s] = 1; stack.push(s);
    while (stack.length) {
      const i = stack.pop(), x = i % w, y = (i / w) | 0;
      px.push(i);
      if (x === 0 || y === 0 || x === w - 1 || y === h - 1) edge = true;
      if (x > 0 && !seen[i - 1] && m[i - 1] === value) { seen[i - 1] = 1; stack.push(i - 1); }
      if (x < w - 1 && !seen[i + 1] && m[i + 1] === value) { seen[i + 1] = 1; stack.push(i + 1); }
      if (y > 0 && !seen[i - w] && m[i - w] === value) { seen[i - w] = 1; stack.push(i - w); }
      if (y < h - 1 && !seen[i + w] && m[i + w] === value) { seen[i + w] = 1; stack.push(i + w); }
    }
    fn(px, edge);
  }
}

// 只留最大的一塊；補掉小破洞（一個假破洞會在模型上鑿穿一條隧道），大洞保留（提把）
function cleanMask(m, w, h) {
  let best = [];
  eachBlob(m, w, h, 1, (px) => { if (px.length > best.length) best = px; });
  const out = new Uint8Array(w * h);
  for (const i of best) out[i] = 1;
  const holes = [];
  eachBlob(out, w, h, 0, (px, edge) => { if (!edge && px.length < best.length * 0.004) holes.push(px); });
  for (const px of holes) for (const i of px) out[i] = 1;
  return out;
}

// ---------- 距離場（Felzenszwalb 精確 EDT） ----------
function edt1d(f, n, d, v, z) {
  let k = 0; v[0] = 0; z[0] = -Infinity; z[1] = Infinity;
  for (let q = 1; q < n; q++) {
    let s;
    do {
      const p = v[k];
      s = (f[q] + q * q - f[p] - p * p) / (2 * q - 2 * p);
    } while (s <= z[k] && --k >= 0);
    k++; v[k] = q; z[k] = s; z[k + 1] = Infinity;
  }
  k = 0;
  for (let q = 0; q < n; q++) {
    while (z[k + 1] < q) k++;
    d[q] = (q - v[k]) ** 2 + f[v[k]];
  }
}

// 到最近一個 mask === value 像素的距離
function distanceTo(mask, w, h, value) {
  const n = Math.max(w, h), g = new Float32Array(w * h);
  const f = new Float64Array(n), d = new Float64Array(n), v = new Int32Array(n), z = new Float64Array(n + 1);
  for (let i = 0; i < g.length; i++) g[i] = mask[i] === value ? 0 : 1e9;
  for (let x = 0; x < w; x++) {
    for (let y = 0; y < h; y++) f[y] = g[y * w + x];
    edt1d(f, h, d, v, z);
    for (let y = 0; y < h; y++) g[y * w + x] = d[y];
  }
  for (let y = 0; y < h; y++) {
    for (let x = 0; x < w; x++) f[x] = g[y * w + x];
    edt1d(f, w, d, v, z);
    for (let x = 0; x < w; x++) g[y * w + x] = Math.sqrt(d[x]);
  }
  return g;
}

function signedDistance(mask, w, h) { // 內部為正
  const a = distanceTo(mask, w, h, 0), b = distanceTo(mask, w, h, 1);
  for (let i = 0; i < a.length; i++) a[i] = a[i] > 0 ? a[i] - 0.5 : 0.5 - b[i];
  return a;
}

function contourPoints(mask, w, h, n) {
  const pts = [];
  for (let y = 1; y < h - 1; y++) for (let x = 1; x < w - 1; x++) {
    const i = y * w + x;
    if (mask[i] && !(mask[i - 1] && mask[i + 1] && mask[i - w] && mask[i + w])) pts.push([x, y]);
  }
  const out = [];
  for (let k = 0; k < n && pts.length; k++) out.push(pts[Math.floor(((k + 0.5) / n) * pts.length)]);
  return out;
}

// ---------- 相機 ----------
// g = { e 仰角, fov 長邊視角（度）, ox 轉軸水平偏移 px, k 轉速修正 }；f.adj = 每幀微調
function makeView(f, g, period, dir) {
  const a = f.adj, th = dir * (((2 * Math.PI * f.t) / period) * g.k + a.th);
  const e = THREE.MathUtils.degToRad(g.e), st = Math.sin(th), ct = Math.cos(th), se = Math.sin(e), ce = Math.cos(e);
  const focal = (Math.max(f.w, f.h) / 2 / Math.tan(THREE.MathUtils.degToRad(g.fov) / 2)) * a.s;
  return camera(f, focal, f.w / 2 + g.ox + a.ox, f.h / 2 + a.oy,
    [ct, 0, -st], [-se * st, ce, -se * ct], [-ce * st, -se, -ce * ct], [ce * st, se, ce * ct]);
}

const dot = (a, b) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
// r 右、u 上、n 前（視線）、p 相機位置；r0/u0/d0 是預先算好的平移項
function camera(f, focal, cx, cy, r, u, n, p) {
  return { f, w: f.w, h: f.h, sdf: f.sdf, focal, cx, cy, r, u, n, p, r0: -dot(p, r), u0: -dot(p, u), d0: -dot(p, n) };
}

function sampleSdf(v, x, y, z) {
  const n = v.n, r = v.r, u = v.u;
  const d = v.d0 + x * n[0] + y * n[1] + z * n[2];
  if (d < 0.05) return -1e3;
  const k = v.focal / d;
  return bilinear(v.sdf, v.w, v.h, v.cx + k * (v.r0 + x * r[0] + y * r[1] + z * r[2]), v.cy - k * (v.u0 + x * u[0] + y * u[1] + z * u[2]));
}

// 主體中心（各視角穿過輪廓中央的視線的最近交點）與外接半徑
function bounds(views) {
  const m = new THREE.Matrix3().set(0, 0, 0, 0, 0, 0, 0, 0, 0), e = m.elements, b = new THREE.Vector3();
  for (const v of views) {
    const x = ((v.f.box.x0 + v.f.box.x1) / 2 - v.cx) / v.focal, y = -((v.f.box.y0 + v.f.box.y1) / 2 - v.cy) / v.focal;
    const q = [0, 1, 2].map((i) => v.r[i] * x + v.u[i] * y + v.n[i]), l = Math.hypot(...q);
    for (let i = 0; i < 3; i++) for (let j = 0; j < 3; j++) {
      const a = (i === j ? 1 : 0) - (q[i] * q[j]) / (l * l);
      e[j * 3 + i] += a;
      b.setComponent(i, b.getComponent(i) + a * v.p[j]);
    }
  }
  const c = b.applyMatrix3(m.invert()).toArray();
  let R = 0;
  for (const v of views) {
    const d = Math.max(0.1, v.d0 + dot(c, v.n)), k = v.focal / d, o = v.f.box;
    const cx = v.cx + k * (v.r0 + dot(c, v.r)), cy = v.cy - k * (v.u0 + dot(c, v.u));
    R = Math.max(R, Math.hypot(Math.max(cx - o.x0, o.x1 - cx), Math.max(cy - o.y0, o.y1 - cy)) / k);
  }
  return { c, R: Math.min(R * 1.05, 0.85) };
}

// 輪廓一致性：輪廓上每條視線都應該擦過真實物體，所以一定存在某個深度落在「所有其他視角」的輪廓內。
// 找不到就代表相機參數錯了，差多少像素就是誤差。
const DEPTHS = 56;
function rayBest(v, px, others, bd) {
  const a = (px[0] - v.cx) / v.focal, b = -(px[1] - v.cy) / v.focal;
  const dx = v.r[0] * a + v.u[0] * b + v.n[0], dy = v.r[1] * a + v.u[1] * b + v.n[1], dz = v.r[2] * a + v.u[2] * b + v.n[2];
  const mid = v.d0 + dot(bd.c, v.n);
  let best = -1e3, at = mid;
  const probe = (t) => {
    const x = v.p[0] + dx * t, y = v.p[1] + dy * t, z = v.p[2] + dz * t;
    let m = 1e3;
    for (const o of others) {
      if (o === v) continue;
      const s = sampleSdf(o, x, y, z);
      if (s < m) { m = s; if (m <= best) return; }
    }
    best = m; at = t;
  };
  const step = (2 * bd.R) / DEPTHS;
  for (let i = 0; i <= DEPTHS; i++) probe(Math.max(0.05, mid - bd.R + i * step));
  const c = at;
  for (let i = -5; i <= 5; i++) if (i) probe(c + (i / 6) * step);
  return best;
}

function coherence(views, rayViews, cap) {
  const bd = bounds(views);
  let sum = 0, n = 0;
  for (const v of rayViews) for (const px of v.f.contour) { sum += Math.min(cap, Math.max(0, -rayBest(v, px, views, bd))); n++; }
  return sum / n;
}

function nelderMead(fn, x0, scale, iters) {
  const n = x0.length;
  let s = [x0, ...x0.map((_, i) => x0.map((v, j) => (i === j ? v + scale[j] : v)))].map((x) => ({ x, f: fn(x) }));
  for (let it = 0; it < iters; it++) {
    s.sort((a, b) => a.f - b.f);
    const worst = s[n], c = x0.map((_, j) => mean(s.slice(0, n).map((p) => p.x[j])));
    const at = (k) => { const x = c.map((v, j) => v + k * (worst.x[j] - v)); return { x, f: fn(x) }; };
    const r = at(-1);
    if (r.f < s[0].f) { const e = at(-2); s[n] = e.f < r.f ? e : r; }
    else if (r.f < s[n - 1].f) s[n] = r;
    else {
      const k = at(r.f < worst.f ? -0.5 : 0.5);
      if (k.f < Math.min(r.f, worst.f)) s[n] = k;
      else s = s.map((p, i) => { if (!i) return p; const x = p.x.map((v, j) => (v + s[0].x[j]) / 2); return { x, f: fn(x) }; });
    }
  }
  return s.sort((a, b) => a.f - b.f)[0];
}

const pick = (a, n) => (a.length <= n ? a : Array.from({ length: n }, (_, i) => a[Math.floor((i * a.length) / n)]));

function solveGlobal(frames, period, dir, init, iters, cap) {
  const sub = pick(frames, 24), rays = pick(sub, 14);
  const W = Math.max(frames[0].w, frames[0].h);
  const toG = (x) => ({ e: x[0], fov: x[1], ox: x[2], k: x[3] });
  const fn = (x) => {
    const g = toG(x);
    // 超出合理範圍的懲罰；焦距與轉速用很弱的先驗，資料分不出來時不亂飄
    const out = Math.max(0, -5 - g.e, g.e - 75) + Math.max(0, 12 - g.fov, g.fov - 100) + Math.max(0, Math.abs(g.ox) / W - 0.35) * 100;
    if (out > 0) return cap + out;
    const views = sub.map((f) => makeView(f, g, period, dir));
    return coherence(views, views.filter((v) => rays.includes(v.f)), cap) + 1e-4 * (g.fov - 55) ** 2 * 0.2 + 40 * (g.k - 1) ** 2;
  };
  const r = nelderMead(fn, [init.e, init.fov, init.ox, init.k], [6, 8, W * 0.015, 0.015], iters);
  return { g: toG(r.x), loss: r.f };
}

// 手持繞拍：每幀各自微調平移、縮放、角度，讓輪廓貼合其他視角重建出的物體
function refineFrames(frames, g, period, dir, cap) {
  const views = frames.map((f) => makeView(f, g, period, dir));
  const bd = bounds(views);
  const step = (2 * Math.PI) / period;
  const next = frames.map((f, i) => {
    const others = pick(views.filter((_, j) => j !== i), 26), a = f.adj;
    const fn = (x) => {
      const v = makeView({ ...f, adj: { ox: x[0], oy: x[1], s: x[2], th: x[3] } }, g, period, dir);
      let s = 0;
      for (const px of f.contour) s += Math.min(cap, Math.abs(rayBest(v, px, others, bd)));
      return s / f.contour.length + 0.4 * (x[3] / step) ** 2 * 0.2;
    };
    const x = nelderMead(fn, [a.ox, a.oy, a.s, a.th], [4, 4, 0.02, step * 0.3], 36).x;
    return { ox: x[0], oy: x[1], s: x[2], th: x[3] };
  });
  // 整體的縮放與旋轉是多餘的自由度，扣掉平均避免漂移；阻尼 0.7 避免來回震盪
  const ms = mean(next.map((a) => a.s)), mt = mean(next.map((a) => a.th));
  frames.forEach((f, i) => {
    const n = { ox: next[i].ox, oy: next[i].oy, s: next[i].s / ms, th: next[i].th - mt };
    for (const k of Object.keys(n)) f.adj[k] += 0.7 * (n[k] - f.adj[k]);
  });
}

// 找出繞完一圈要幾格：把主體裁成小圖，比較相隔 j 格的畫面像不像
function detectPeriod(frames) {
  const T = 20, n = frames.length;
  const th = frames.map(({ box: b, w, rgba, mask }) => {
    const o = new Float32Array(T * T * 3);
    for (let y = 0; y < T; y++) for (let x = 0; x < T; x++) {
      const i = Math.round(b.y0 + ((y + 0.5) / T) * (b.y1 - b.y0)) * w + Math.round(b.x0 + ((x + 0.5) / T) * (b.x1 - b.x0));
      for (let c = 0; c < 3; c++) o[(y * T + x) * 3 + c] = mask[i] ? rgba[i * 4 + c] : 128;
    }
    return o;
  });
  const dist = (j) => mean(th.slice(0, n - j).map((a, i) => { let s = 0; const b = th[i + j]; for (let k = 0; k < a.length; k++) s += Math.abs(a[k] - b[k]); return s / a.length; }));
  const near = dist(1);
  let best = null;
  for (let j = Math.ceil(n * 0.55); j <= n - 4; j++) {
    const d = dist(j);
    if (d < near * 1.4 && d < dist(j - 1) && d <= dist(j + 1) && (!best || d < best.d)) best = { j, d };
  }
  if (!best) return n; // 沒有重複的畫面 → 整支影片當作一圈
  const a = dist(best.j - 1), c = dist(best.j + 1);
  return best.j + clamp((0.5 * (a - c)) / (a - 2 * best.d + c || 1), -0.5, 0.5);
}

// 背景有沒有在動：沒動 = 相機固定（轉盤）
// 光流量出來的間距仍有小誤差：逐格只微調轉角，讓輪廓貼合其他視角
function refineAngles(frames, g, period, dir, cap) {
  const views = frames.map((f) => makeView(f, g, period, dir)), bd = bounds(views), step = (2 * Math.PI) / period;
  const next = frames.map((f, i) => {
    const others = pick(views.filter((_, j) => Math.abs(j - i) > 1), 26), pts = pick(f.contour, 16);
    const at = (th) => {
      const v = makeView({ ...f, adj: { ...f.adj, th } }, g, period, dir);
      let s = 0;
      for (const px of pts) s += Math.min(cap, Math.max(0, -rayBest(v, px, others, bd)));
      return s / pts.length + 0.05 * ((th - f.adj.th) / step) ** 2;
    };
    return nelderMead((x) => at(x[0]), [f.adj.th], [step * 0.5], 12).x[0];
  });
  const m = mean(next.map((v, i) => v - frames[i].adj.th));
  frames.forEach((f, i) => { f.adj.th += 0.7 * (next[i] - m - f.adj.th); });
}

function backgroundMotion(frames) {
  const diffs = [];
  for (let i = 1; i < frames.length; i++) {
    const a = frames[i - 1], b = frames[i];
    let s = 0, n = 0;
    for (let k = 0; k < a.sdf.length; k += 7) {
      if (a.sdf[k] > -12 || b.sdf[k] > -12) continue;
      s += Math.abs(a.rgba[k * 4] - b.rgba[k * 4]) + Math.abs(a.rgba[k * 4 + 1] - b.rgba[k * 4 + 1]) + Math.abs(a.rgba[k * 4 + 2] - b.rgba[k * 4 + 2]);
      n += 3;
    }
    if (n) diffs.push(s / n);
  }
  return diffs.length ? median(diffs) : 0;
}

// ---------- 特徵點求解（SfM） ----------
// 整個求解器放在一個 blob Worker 裡，主執行緒不會卡。它自己還會開子 Worker，
// 而瀏覽器不准直接開跨網域的 Worker，所以把建構子換成「用 blob 包一層 import」。
const SFM_WORKER = `
const Native = self.Worker;
if (Native) self.Worker = class extends Native {
  constructor(url, o) { super(URL.createObjectURL(new Blob(['import ' + JSON.stringify(String(url))], { type: 'text/javascript' })), o); }
};
self.onmessage = async ({ data: { images, extra } }) => {
  try {
    const { runSfM } = await import(${JSON.stringify(SFM_URL)});
    let pairs = 1;
    const log = (m) => { const q = /usable pairs: (\\d+)/.exec(m); if (q) pairs = +q[1]; self.postMessage({ log: String(m) }); };
    const r = await runSfM(images, log, () => [0, 0, 0], {
      siftFeats: 8000, siftFirstOctave: -1, refineAspect: false, ...extra,
      onEvent: (e) => self.postMessage({ stage: e.stage, done: e.done, total: e.total }),
    });
    self.postMessage({ result: { cams: r.cams, points: r.points.map((p) => p.X), rms: r.rmsBA, bent: r.against / pairs } });
  } catch (err) { self.postMessage({ error: String((err && err.message) || err) }); }
};`;
const SFM_STAGE = { features: 'Finding features', matching: 'Matching features', focal: 'Estimating focal length', register: 'Solving camera positions', ba: 'Refining cameras' };

async function runSfm(images, step, extra = {}) {
  const url = URL.createObjectURL(new Blob([SFM_WORKER], { type: 'text/javascript' }));
  const worker = new Worker(url, { type: 'module' });
  let msg = 'Loading solver', p = 0, out = null;
  worker.onmessage = ({ data }) => {
    if (data.log) { console.debug('[sfm]', data.log); return; }
    if (data.result || data.error) { out = data; return; }
    msg = SFM_STAGE[data.stage] || msg;
    if (data.total) p = Math.max(p, { features: 0, matching: 0.3 }[data.stage] ?? 0.5) + 0.002;
  };
  worker.onerror = (e) => { out = { error: e.message || 'worker could not start' }; };
  worker.postMessage({ images, extra });
  const t0 = performance.now();
  try {
    while (!out) { // 輪詢而不是 await：按取消時 step 會丟例外，finally 就能終止 worker
      await step(Math.min(p, 0.98), `${msg} (${Math.round((performance.now() - t0) / 1000)} s)`);
      await new Promise((r) => setTimeout(r, 150));
      if (performance.now() - t0 > 6e5) out = { error: 'timed out' };
    }
  } finally { worker.terminate(); URL.revokeObjectURL(url); }
  if (out.error) throw new Error(out.error);
  return out.result;
}

// masked：只留主體（轉盤的背景不動，會跟主體的運動互相矛盾）。
// 邊緣用漸層淡出到主體平均灰，否則輪廓線會被當成特徵點，而輪廓是會隨視角滑動的
function sfmImage(f, masked) {
  const { w, h, rgba, sdf } = f, gray = new Uint8Array(w * h);
  let sum = 0, n = 0;
  for (let i = 0; i < gray.length; i++) {
    gray[i] = 0.299 * rgba[i * 4] + 0.587 * rgba[i * 4 + 1] + 0.114 * rgba[i * 4 + 2] + 0.5;
    if (masked && sdf[i] > 0) { sum += gray[i]; n++; }
  }
  if (masked) for (let i = 0; i < gray.length; i++) { const a = clamp(sdf[i] / 6, 0, 1); gray[i] = gray[i] * a + (sum / n) * (1 - a); }
  return { name: String(f.t), fw: w, fh: h, gray };
}

// 少數幾格可能被解到錯的位置，而一格錯就會把外形切掉一塊。
// 影片的軌跡是連續的：用前後各三格依時間內插出預期位置，每次只刪偏最遠的一格再重算，
// 才不會讓壞的影格連累鄰居
function dropJumps(cams, when) {
  cams = cams.map((c) => ({ c, i: when(c), p: [0, 1, 2].map((k) => -(c.R[k] * c.t[0] + c.R[3 + k] * c.t[1] + c.R[6 + k] * c.t[2])) }));
  const dist = (a, b) => Math.hypot(a[0] - b[0], a[1] - b[1], a[2] - b[2]);
  const hops = (a) => a.slice(1).map((q, k) => dist(q.p, a[k].p));
  for (let k = cams.length >> 2; k > 0; k--) {
    const off = cams.map((q, n) => {
      const a = cams.slice(Math.max(0, n - 3), n), b = cams.slice(n + 1, n + 4);
      // 走動有快有慢，所以跟附近的步距比，不跟整段的平均比
      const step = Math.max(median(hops(cams)), median(hops([...cams.slice(Math.max(0, n - 5), n), ...cams.slice(n + 1, n + 6)])));
      if (!a.length || !b.length) { const r = a.length ? a[a.length - 1] : b[0]; return dist(q.p, r.p) / step / 2; }
      const guess = a.flatMap((x) => b.map((y) => x.p.map((v, d) => v + ((y.p[d] - v) * (q.i - x.i)) / (y.i - x.i))));
      return dist(q.p, [0, 1, 2].map((d) => median(guess.map((g) => g[d])))) / step;
    });
    const worst = off.indexOf(Math.max(...off));
    if (off[worst] < 2) break;
    cams.splice(worst, 1);
  }
  return cams.map((q) => q.c);
}

// 剩下的再用輪廓檢查：拿掉哪一格能讓整體誤差明顯下降，那一格就是錯的
function dropMisfits(views, cap) {
  const score = (vs) => coherence(pick(vs, 40), pick(vs, 10), cap), most = views.length * 0.15;
  let cur = views, loss = score(cur);
  for (let k = 0; k < most && loss > 1; k++) {
    let best = null;
    for (const v of cur) { const rest = cur.filter((o) => o !== v), l = score(rest); if (!best || l < best.l) best = { rest, l }; }
    if (best.l > loss * 0.85) break;
    cur = best.rest; loss = best.l;
  }
  return cur;
}

// 繞不滿一圈時軌跡平面不可靠。人拿相機很少歪頭，所以各格的「右」方向大致都是水平的：
// 與它們最垂直的方向就是上方。主體附近若有一片接近水平的平面（底座、桌面）再對齊它
function levelUp(raw, points, avg, c0) {
  const M = [0, 1, 2].map((i) => [0, 1, 2].map((j) => raw.reduce((s, c) => s + c.r[i] * c.r[j], 0) / raw.length));
  let up = avg.clone();
  for (let k = 0; k < 200; k++) up.set(...[0, 1, 2].map((i) => up.getComponent(i) * 1.001 - (M[i][0] * up.x + M[i][1] * up.y + M[i][2] * up.z))).normalize();
  if (up.dot(avg) < 0) up.negate();
  if (up.dot(avg) < 0.8) up = avg.clone();
  const c = new THREE.Vector3(...c0), dist = median(raw.map((v) => Math.hypot(...v.p.map((x, i) => x - c0[i]))));
  const near = points.map((p) => new THREE.Vector3(...p)).filter((p) => p.distanceTo(c) < dist * 0.45);
  if (near.length < 60) return up;
  let seed = 1, best = { n: 0 };
  const rnd = () => (seed = (seed * 16807) % 2147483647) / 2147483647, at = () => near[Math.floor(rnd() * near.length)];
  for (let k = 0; k < 4000; k++) {
    const a = at(), nrm = at().clone().sub(a).cross(at().clone().sub(a));
    if (nrm.lengthSq() < 1e-14) continue;
    nrm.normalize(); if (nrm.dot(up) < 0) nrm.negate();
    if (nrm.dot(up) < 0.94) continue; // 20° 以內才算水平面
    let n = 0;
    for (const p of near) if (Math.abs(p.x * nrm.x + p.y * nrm.y + p.z * nrm.z - a.dot(nrm)) < dist * 0.004) n++;
    if (n > best.n) best = { n, nrm };
  }
  return best.n > near.length * 0.12 ? best.nrm : up;
}

// 手持影片：只比對時間相近的影格。全部互相比對的話，重複的圖案（同款海報、整排一樣的商品）
// 會讓求解器把不同地方當成同一處，軌跡因此折斷。bent = 與結果矛盾的影格對比例，用它判斷好壞
async function solveVideo(frames, step) {
  const images = frames.map((f) => sfmImage(f, false)), n = images.length, near = [];
  for (let i = 0; i < n; i++) for (let j = i + 1; j < Math.min(n, i + 15); j++) near.push([i, j]);
  const base = { secondLook: false, searchSubsetAbove: 999, _matched: { pairs: near, raw: null } };
  const tries = [
    { ...base, focalPrior: Math.max(images[0].fw, images[0].fh) * 0.94 }, // 手機主鏡頭錄影的常見焦距，省下搜尋
    base, // 不是手機主鏡頭：搜尋焦距
    {}, // 剪接過或晃得太厲害，前後接不起來：全部互相比對
  ];
  let best = null, error = null;
  for (const extra of tries) {
    try {
      const r = await runSfm(images, step, extra), score = r.cams.length / n - 2 * r.bent;
      if (!best || score > best.score) best = Object.assign(r, { score });
      if (r.cams.length > n * 0.9 && r.bent < 0.02 && r.rms < 1) break;
    } catch (err) {
      await step(0.5, 'Trying another solver'); // 使用者按了取消的話會在這裡丟出去
      error = err;
    }
  }
  if (!best) throw error;
  return best;
}

// 把求解結果轉正：繞行平面的法線當作上方，主體中心當原點，平均拍攝距離當單位長
async function solveBySfm(frames, scene, step) {
  const r = scene ? await solveVideo(frames, step) : await runSfm(frames.map((f) => sfmImage(f, true)), step);
  let { cams, points, rms } = r;
  const need = Math.max(12, frames.length * 0.6), short = () => new Error(`Camera positions were found for only ${cams.length}/${frames.length} frames`);
  if (cams.length < need) throw short();
  cams.sort((a, b) => a.imgIdx - b.imgIdx);
  if (!scene || r.bent > 0.02) cams = dropJumps(cams, (c) => frames[c.imgIdx].time ?? c.imgIdx);
  if (cams.length < need) throw short();
  let used = cams.map((c) => frames[c.imgIdx]);
  const raw = cams.map(({ R, t, f, cx, cy }) => ({
    f, cx, cy, r: [R[0], R[1], R[2]], u: [-R[3], -R[4], -R[5]], n: [R[6], R[7], R[8]],
    p: [0, 1, 2].map((i) => -(R[i] * t[0] + R[3 + i] * t[1] + R[6 + i] * t[2])),
  }));
  const v3 = (a) => new THREE.Vector3(...a);
  const c0 = bounds(raw.map((c, i) => camera(used[i], c.f, c.cx, c.cy, c.r, c.u, c.n, c.p)).filter((v) => v.f.mask)).c;
  const pos = raw.map((c) => v3(c.p)), mid = pos.reduce((a, q) => a.add(q), v3([0, 0, 0])).divideScalar(pos.length);
  const up = v3([0, 0, 0]), avg = v3([0, 0, 0]);
  pos.forEach((q, i) => up.add(q.clone().sub(mid).cross(pos[(i + 1) % pos.length].clone().sub(mid))));
  raw.forEach((c) => avg.add(v3(c.u)));
  up.normalize(); avg.normalize();
  if (up.dot(avg) < 0) up.negate();
  if (up.dot(avg) < 0.8) up.copy(avg); // 沒繞成圈，平面不可信，改用相機的平均上方
  if (scene) up.copy(levelUp(raw, points, avg, c0));
  const rot = new THREE.Quaternion().setFromUnitVectors(up, v3([0, 1, 0]));
  // 正面（+Z）：繞滿一圈時取第一格的方向，否則取拍攝範圍的中央，免得一載入就看到沒拍到的那側
  const rel = raw.map((c) => v3(c.p).sub(v3(c0)).applyQuaternion(rot).setY(0).normalize()), sum = rel.reduce((a, q) => a.add(q), v3([0, 0, 0]));
  const first = sum.length() > raw.length * 0.3 ? sum : rel[0];
  rot.premultiply(new THREE.Quaternion().setFromAxisAngle(v3([0, 1, 0]), -Math.atan2(first.x, first.z)));
  const scale = 1 / mean(raw.map((c) => v3(c.p).distanceTo(v3(c0))));
  const dir = (a) => v3(a).applyQuaternion(rot).toArray();
  let out = raw.map((c) => [c.f, c.cx, c.cy, dir(c.r), dir(c.u), dir(c.n), v3(c.p).sub(v3(c0)).multiplyScalar(scale).applyQuaternion(rot).toArray()]);
  const all = out.map((c, i) => camera(used[i], ...c)), views = scene ? all : dropMisfits(all, Math.max(used[0].w, used[0].h) * 0.03);
  out = out.filter((_, i) => views.includes(all[i])); used = views.map((v) => v.f);
  const az = views.map((v) => Math.atan2(v.p[0], v.p[2])).sort((a, b) => a - b);
  const gap = Math.max(...az.map((a, i) => (i ? a - az[i - 1] : a + 2 * Math.PI - az[az.length - 1])));
  const W = Math.max(used[0].w, used[0].h), seen = views.filter((v) => v.f.mask);
  return {
    kind: 'sfm', frames: used, cams: out, rms, trusted: scene && rms < 1.5 && r.bent < 0.05 && r.cams.length > frames.length * 0.8 && points.length > 400, shaky: scene && (r.bent > 0.02 || r.cams.length < frames.length * 0.9),
    points: points.map((X) => v3(X).sub(v3(c0)).multiplyScalar(scale).applyQuaternion(rot).toArray()), gap: THREE.MathUtils.radToDeg(gap),
    g: { e: median(views.map((v) => THREE.MathUtils.radToDeg(Math.asin(clamp(v.p[1] / Math.hypot(...v.p), -1, 1))))),
      fov: THREE.MathUtils.radToDeg(2 * Math.atan(W / 2 / median(raw.map((c) => c.f)))) },
    loss: coherence(pick(seen, 30), pick(seen, 14), W * 0.03),
  };
}

async function calibrate(frames, opt, step) {
  const { handheld } = opt;
  let sfm = null;
  if (opt.solver !== 'silhouette') {
    try {
      sfm = await solveBySfm(frames, handheld, (p, m) => step(p * 0.6, m));
      sfm.handheld = handheld;
    } catch (err) {
      await step(0.6, 'Not enough features, using silhouettes'); // 使用者按了取消的話會在這裡丟出去
      console.warn('SfM:', err);
      if (opt.solver === 'sfm') throw new Error(`Feature solver failed: ${err.message}`);
    }
    // 手持用整個畫面求解，重投影誤差小就可信；輪廓誤差此時反映的是去背不一致，不是相機錯
    if (sfm && (sfm.trusted || sfm.loss < 2.5 || opt.solver === 'sfm')) return sfm;
  }
  frames = frames.filter((f) => f.mask);
  const sil = await solveBySilhouette(frames, opt, (p, m) => step(sfm === null && opt.solver === 'silhouette' ? p : 0.6 + 0.4 * p, m));
  return sfm && sfm.loss < sil.loss ? sfm : { ...sil, kind: 'silhouette', frames, gap: 0 };
}

// ---------- 輪廓求解 ----------
async function solveBySilhouette(frames, opt, step) {
  const { w, h } = frames[0];
  const cap = Math.max(w, h) * 0.03;
  // 正反面很像的商品會讓週期判錯，所以「整支影片剛好一圈」也列入候選，用輪廓誤差決定
  const seen = (detectPeriod(frames) * opt.count) / frames.length;
  const periods = opt.laps !== 'auto' ? [opt.count / +opt.laps] : seen > opt.count - 0.5 ? [opt.count] : [seen, opt.count];
  const dirs = opt.direction === 'auto' ? [1, -1] : [+opt.direction];
  const cxs = frames.map((f) => (f.box.x0 + f.box.x1) / 2), cys = frames.map((f) => (f.box.y0 + f.box.y1) / 2);
  const medH = median(frames.map((f) => f.box.y1 - f.box.y0));

  const solve = async (handheld, p0, p1) => {
    const out = [];
    for (const dir of dirs) {
      const at = (x) => p0 + (p1 - p0) * ((dirs.indexOf(dir) + x) / dirs.length);
      const mode = handheld ? 'handheld' : 'turntable';
      const oy = mean(cys) - h / 2;
      frames.forEach((f, i) => {
        // 手持時相機會跟著主體，先以主體在畫面中的位置與高度估計晃動
        f.adj = handheld
          ? { ox: cxs[i] - w / 2, oy: cys[i] - h / 2 - oy, s: (f.box.y1 - f.box.y0) / medH, th: 0 }
          : { ox: 0, oy: 0, s: 1, th: 0 };
      });
      const ox = handheld ? 0 : mean(cxs) - w / 2;
      let best = null;
      const starts = [5, 18, 32, 50];
      for (const e of starts) {
        await step(at((starts.indexOf(e) / starts.length) * 0.4), `Calibrating camera (${mode})`);
        for (const T of periods) {
          const r = solveGlobal(frames, T, dir, { e, fov: 50, ox, k: 1 }, 26, cap);
          if (!best || r.loss < best.loss) best = { ...r, period: T };
        }
      }
      const period = best.period;
      best = solveGlobal(frames, period, dir, best.g, 70, cap);
      if (handheld) {
        for (let i = 0; i < 4; i++) {
          await step(at(0.5 + i * 0.12), `Calibrating camera (${mode}, pass ${i + 1})`);
          refineFrames(frames, best.g, period, dir, cap);
          await breathe();
          best = solveGlobal(frames, period, dir, best.g, 30, cap);
        }
      }
      if (!handheld && opt.uneven) {
        for (let i = 0; i < 3; i++) {
          await step(at(0.6 + i * 0.12), `Refining angles (pass ${i + 1})`);
          refineAngles(frames, best.g, period, dir, cap);
          best = solveGlobal(frames, period, dir, best.g, 30, cap);
        }
      }
      out.push({ ...best, dir, period, handheld, adj: frames.map((f) => ({ ...f.adj })) });
    }
    if (out.length === 1) return out[0];
    // 仰角低時正轉反轉的輪廓幾乎一樣，要靠顏色分辨：方向對了，同一點在各視角的顏色才會一致
    const [a, b] = out.sort((x, y) => x.loss - y.loss);
    if (b.loss > a.loss * 1.8 && b.loss - a.loss > 0.6) return a;
    for (const c of out) c.photo = photoError(frames, c);
    return a.photo <= b.photo ? a : b;
  };

  const motion = backgroundMotion(frames);
  const mode = opt.motion === 'auto' ? (motion > 5 ? 'handheld' : 'turntable') : opt.motion;
  let cal = await solve(mode === 'handheld', 0, 0.6);
  // 純白背景的手持影片看起來也像「背景沒動」，誤差太大就改用手持再試一次
  if (opt.motion === 'auto' && mode === 'turntable' && cal.loss > 2) {
    const alt = await solve(true, 0.6, 1);
    if (alt.loss < cal.loss * 0.7) cal = alt;
  }
  frames.forEach((f, i) => { f.adj = cal.adj[i]; });
  return cal;
}

export const viewsOf = (frames, cal) => (cal.cams ? cal.cams.map((c, i) => camera(frames[i], ...c)) : frames.map((f, i) => makeView({ ...f, adj: cal.adj[i] }, cal.g, cal.period, cal.dir)));

// ---------- 體積與網格 ----------
// 每個格點取「第 k+1 小」的輪廓距離（換算成世界單位）；k 讓少數去背失敗的影格不會把模型挖壞
// partial：影格只拍到局部，落在畫面外的視角不表示意見（而不是當成在輪廓外）
async function carve(views, box, n, k, step, partial) {
  const size = box.max.map((v, i) => v - box.min[i]);
  const cell = Math.max(...size) / n;
  const dim = size.map((s) => Math.ceil(s / cell) + 5);
  const org = box.min.map((v) => v - 2 * cell);
  const F = new Float32Array(dim[0] * dim[1] * dim[2]);
  const low = new Float64Array(k + 1), P = [0, 0, 0];
  for (let y = 0, i = 0; y < dim[1]; y++) {
    if (step && y % 6 === 0) await step(y / dim[1], 'Reconstructing shape');
    const Y = org[1] + y * cell;
    for (let z = 0; z < dim[2]; z++) for (let x = 0; x < dim[0]; x++, i++) {
      const X = org[0] + x * cell, Z = org[2] + z * cell;
      low.fill(1e3);
      let seen = 0;
      for (const v of views) {
        if (partial) { P[0] = X; P[1] = Y; P[2] = Z; if (!project(v, P)) continue; }
        seen++;
        const d = v.d0 + X * v.n[0] + Y * v.n[1] + Z * v.n[2];
        let s = (sampleSdf(v, X, Y, Z) * d) / v.focal;
        if (s >= low[k]) continue;
        let j = k;
        while (j > 0 && low[j - 1] > s) { low[j] = low[j - 1]; j--; }
        low[j] = s;
        if (low[k] < -3 * cell) break;
      }
      F[i] = seen < views.length * 0.15 && low[k] > 0 ? -cell : low[k];
      if (!x || !y || !z || x === dim[0] - 1 || y === dim[1] - 1 || z === dim[2] - 1) F[i] = Math.min(F[i], -0.1 * cell);
    }
  }
  return { F, dim, org, cell };
}

// 從仰角 e 拍不到平坦的底面與頂面，輪廓法會在那裡多長出一個斜率剛好是 tan(e) 的錐體。
// 斜率吻合的那一段就是假的，切平。
function trimCaps(vol, e, cutBottom, base = -Infinity) {
  const { F, dim, org, cell } = vol, [nx, ny, nz] = dim;
  const r = new Float64Array(ny);
  for (let y = 0; y < ny; y++) {
    const m = new Uint8Array(nx * nz);
    let any = 0;
    for (let i = 0; i < m.length; i++) if (F[y * nx * nz + i] > 0) { m[i] = 1; any = 1; }
    if (any) { const d = distanceTo(m, nx, nz, 0); let q = 0; for (const v of d) if (v > q) q = v; r[y] = q; }
  }
  let y0 = 0, y1 = ny - 1;
  while (y0 < ny && !r[y0]) y0++;
  while (y1 > y0 && !r[y1]) y1--;
  const H = y1 - y0, tan = Math.tan(THREE.MathUtils.degToRad(e));
  const cone = (at) => {
    let end = 0;
    for (let i = 3; i < H * 0.3; i++) {
      const q = (at(i) * tan) / (i + 0.5);
      if (q < 0.8) break;
      if (q < 1.5) end = i;
    }
    return end;
  };
  const lo = Math.max((base - org[1]) / cell, y0) + Math.max(e > 4 ? cone((i) => r[y0 + i]) : 0, H * cutBottom);
  const hi = y1 - (e > 4 ? cone((i) => r[y1 - i]) : 0);
  for (let y = 0, i = 0; y < ny; y++) {
    const c = Math.min(y - lo, hi - y) * cell;
    for (let k = 0; k < nx * nz; k++, i++) if (c < F[i]) F[i] = c;
  }
  return { floor: org[1] + lo * cell };
}

// Naive surface nets：每個跨越表面的格子放一個頂點，比 marching cubes 平滑、三角形也更均勻
function surfaceNets({ F, dim, org, cell }) {
  const [nx, ny, nz] = dim, sx = 1, sz = nx, sy = nx * nz;
  const id = new Int32Array(F.length).fill(-1), pos = [], idx = [];
  const corner = [0, sx, sz, sx + sz, sy, sy + sx, sy + sz, sy + sx + sz];
  const edges = [[0, 1], [0, 2], [0, 4], [1, 3], [1, 5], [2, 3], [2, 6], [3, 7], [4, 5], [4, 6], [5, 7], [6, 7]];
  for (let y = 0; y < ny - 1; y++) for (let z = 0; z < nz - 1; z++) for (let x = 0; x < nx - 1; x++) {
    const i = y * sy + z * sz + x;
    let c = 0;
    for (let k = 0; k < 8; k++) if (F[i + corner[k]] > 0) c |= 1 << k;
    if (c === 0 || c === 255) continue;
    let px = 0, py = 0, pz = 0, n = 0;
    for (const [a, b] of edges) {
      if (((c >> a) & 1) === ((c >> b) & 1)) continue;
      const fa = F[i + corner[a]], t = fa / (fa - F[i + corner[b]]);
      const at = (bit) => ((a >> bit) & 1) + t * (((b >> bit) & 1) - ((a >> bit) & 1));
      px += at(0); pz += at(1); py += at(2); n++;
    }
    id[i] = pos.length / 3;
    pos.push(org[0] + (x + px / n) * cell, org[1] + (y + py / n) * cell, org[2] + (z + pz / n) * cell);
  }
  const quad = (a, b, c, d, flip) => { if (flip) idx.push(a, c, b, a, d, c); else idx.push(a, b, c, a, c, d); };
  for (let y = 1; y < ny - 1; y++) for (let z = 1; z < nz - 1; z++) for (let x = 1; x < nx - 1; x++) {
    const i = y * sy + z * sz + x, s = F[i] > 0;
    if (s !== F[i + sx] > 0) quad(id[i], id[i - sy], id[i - sy - sz], id[i - sz], !s);
    if (s !== F[i + sy] > 0) quad(id[i], id[i - sz], id[i - sz - sx], id[i - sx], !s);
    if (s !== F[i + sz] > 0) quad(id[i], id[i - sx], id[i - sx - sy], id[i - sy], !s);
  }
  return { pos: new Float32Array(pos), idx: new Uint32Array(idx) };
}

// 只留最大的一塊；share > 0 時，達到最大塊這個比例的也留（細的部位可能斷開）
function keepLargest({ pos, idx }, share = 1) {
  const n = pos.length / 3, p = Int32Array.from({ length: n }, (_, i) => i);
  const find = (i) => { while (p[i] !== i) { p[i] = p[p[i]]; i = p[i]; } return i; };
  for (let i = 0; i < idx.length; i += 3) { p[find(idx[i])] = find(idx[i + 1]); p[find(idx[i + 1])] = find(idx[i + 2]); }
  const count = new Int32Array(n);
  let best = 0;
  for (let i = 0; i < n; i++) if (++count[find(i)] > count[best]) best = find(i);
  const map = new Int32Array(n).fill(-1), P = [], I = [];
  for (let i = 0; i < n; i++) if (count[find(i)] >= count[best] * share) { map[i] = P.length / 3; P.push(pos[i * 3], pos[i * 3 + 1], pos[i * 3 + 2]); }
  for (const i of idx) if (map[i] >= 0) I.push(map[i]);
  return { pos: new Float32Array(P), idx: new Uint32Array(I) };
}

function toGeometry({ pos, idx }) {
  const g = new THREE.BufferGeometry();
  g.setAttribute('position', new THREE.BufferAttribute(pos, 3));
  g.setIndex(new THREE.BufferAttribute(idx, 1));
  g.computeVertexNormals();
  return g;
}

// ---------- 上色 ----------
// 每個頂點投影回看得到它的影格取色。回傳線性色，以及同一點在各視角的顏色變異（越小越一致）
// 逐一列出「哪個頂點在哪個視角看得到」：fn(頂點, 視角編號, 視線夾角 cos, 離輪廓邊緣的權重, u, v, 深度)
// depthOf 是 splat 的深度圖：比網格自己的深度準，能擋掉「前面其實有東西」的視角
function eachSeen(P, N, views, depthOf, fn) {
  const n = P.length / 3, Z = 6; // 深度圖一格 = 6 px
  const u = new Float32Array(n), v = new Float32Array(n), d = new Float32Array(n);
  views.forEach((c, ci) => {
    const zw = Math.ceil(c.w / Z), zh = Math.ceil(c.h / Z), zb = new Float32Array(zw * zh).fill(9);
    for (let i = 0; i < n; i++) {
      const x = P[i * 3], y = P[i * 3 + 1], z = P[i * 3 + 2];
      d[i] = c.d0 + x * c.n[0] + y * c.n[1] + z * c.n[2];
      const k = c.focal / d[i];
      u[i] = c.cx + k * (c.r0 + x * c.r[0] + y * c.r[1] + z * c.r[2]);
      v[i] = c.cy - k * (c.u0 + x * c.u[0] + y * c.u[1] + z * c.u[2]);
      if (d[i] < 0.05 || u[i] < 0 || v[i] < 0 || u[i] >= c.w || v[i] >= c.h) { d[i] = 99; continue; }
      const q = ((v[i] / Z) | 0) * zw + ((u[i] / Z) | 0);
      if (d[i] < zb[q]) zb[q] = d[i];
    }
    const px = 1 / c.focal, map = depthOf && depthOf(c);
    for (let i = 0; i < n; i++) {
      if (d[i] > 9) continue;
      const vx = c.p[0] - P[i * 3], vy = c.p[1] - P[i * 3 + 1], vz = c.p[2] - P[i * 3 + 2];
      const cos = (N[i * 3] * vx + N[i * 3 + 1] * vy + N[i * 3 + 2] * vz) / Math.hypot(vx, vy, vz);
      if (cos < 0.12) continue;
      // 被前面的部位擋住就不取；容許值隨斜度放寬，避免斜面自己擋自己
      if (d[i] > zb[((v[i] / Z) | 0) * zw + ((u[i] / Z) | 0)] + px * Z * (2 + 1.5 / cos)) continue;
      let edge = clamp((bilinear(c.sdf, c.w, c.h, u[i], v[i]) - 1) / 3, 0.001, 1); // 輪廓邊緣混到背景色，降權
      if (map) {
        const s = map.z[((v[i] * map.px) | 0) * map.w + ((u[i] * map.px) | 0)];
        if (s && d[i] - s > 0.035 * d[i]) continue;
        if (!s) edge = 0.001; // 前後兩層的交界，分不出是誰的顏色
      }
      fn(i, ci, cos, edge, u[i], v[i], d[i]);
    }
  });
}

// 線性色 → 0-255 的 sRGB
function toBytes(col) {
  const out = new Float32Array(col.length), c = new THREE.Color();
  for (let i = 0; i < col.length; i += 3) { c.setRGB(col[i], col[i + 1], col[i + 2]).convertLinearToSRGB(); out[i] = c.r * 255; out[i + 1] = c.g * 255; out[i + 2] = c.b * 255; }
  return out;
}
// 與參考色差越多權重越低：前面有東西擋住，或是反光
const agree = (rgba, q, ref, i) => Math.exp(-((rgba[q] - ref[i]) ** 2 + (rgba[q + 1] - ref[i + 1]) ** 2 + (rgba[q + 2] - ref[i + 2]) ** 2) / 3000);

function colorize(geo, views, power, depthOf, ref) {
  const P = geo.attributes.position.array, N = geo.attributes.normal.array, n = P.length / 3;
  const col = new Float32Array(n * 3), wsum = new Float32Array(n), sq = new Float32Array(n), cnt = new Uint8Array(n);
  const lin = Float32Array.from({ length: 256 }, (_, i) => new THREE.Color().setRGB(i / 255, 0, 0, THREE.SRGBColorSpace).r);
  eachSeen(P, N, views, depthOf, (i, ci, cos, edge, u, v) => {
    const c = views[ci], q = (Math.min(c.h - 1, Math.round(v)) * c.w + Math.min(c.w - 1, Math.round(u))) * 4;
    const w = cos ** power * edge * (ref ? agree(c.f.rgba, q, ref, i * 3) + 1e-6 : 1);
    let L = 0;
    for (let k = 0; k < 3; k++) { const s = lin[c.f.rgba[q + k]]; col[i * 3 + k] += w * s; L += s / 3; }
    wsum[i] += w; sq[i] += w * L * L; if (edge > 0.5) cnt[i]++;
  });
  let err = 0, m = 0;
  for (let i = 0; i < n; i++) {
    if (!wsum[i]) continue;
    for (let k = 0; k < 3; k++) col[i * 3 + k] /= wsum[i];
    if (cnt[i] < 3) continue;
    const L = (col[i * 3] + col[i * 3 + 1] + col[i * 3 + 2]) / 3;
    err += Math.max(0, sq[i] / wsum[i] - L * L); m++;
  }
  // 沒有任何視角看得到的頂點（底面）從鄰居擴散過來
  const I = geo.index.array;
  for (let it = 0; it < 400; it++) {
    const add = new Map();
    for (let t = 0; t < I.length; t += 3) for (let a = 0; a < 3; a++) {
      const from = I[t + a], to = I[t + ((a + 1) % 3)];
      if (wsum[to] || !wsum[from]) continue;
      const s = add.get(to) || [0, 0, 0, 0];
      for (let k = 0; k < 3; k++) s[k] += col[from * 3 + k];
      s[3]++; add.set(to, s);
    }
    if (!add.size) break;
    for (const [i, s] of add) { for (let k = 0; k < 3; k++) col[i * 3 + k] = s[k] / s[3]; wsum[i] = 1e-6; }
  }
  return { col, err: m ? err / m : 1 };
}

// 用 splat 的深度修形：體素到表面的距離取各視角平均，再與輪廓重建取交集。
// 只看得到表面前後一小段（trunc）；更後面的看不到，不表態，留給輪廓決定
async function fuseDepth({ F, dim, org, cell }, views, depthOf, step) {
  const trunc = 3 * cell, at = [];
  for (let i = 0; i < F.length; i++) if (F[i] > -1.5 * cell) at.push(i);
  const [nx, , nz] = dim, m = at.length, X = new Float32Array(m), Y = new Float32Array(m), Z = new Float32Array(m), sum = new Float32Array(m), cnt = new Uint16Array(m), hid = new Uint16Array(m);
  at.forEach((i, j) => { const y = Math.floor(i / (nx * nz)), r = i - y * nx * nz; X[j] = org[0] + (r % nx) * cell; Y[j] = org[1] + y * cell; Z[j] = org[2] + Math.floor(r / nx) * cell; });
  for (let c = 0; c < views.length; c++) {
    if (c % 4 === 0) await step(c / views.length, 'Refining shape');
    const v = views[c], { w, h, z, px } = depthOf(v);
    for (let j = 0; j < m; j++) {
      const x = X[j], y = Y[j], q = Z[j], d = v.d0 + x * v.n[0] + y * v.n[1] + q * v.n[2];
      if (d < 0.05) continue;
      const k = v.focal / d, a = ((v.cx + k * (v.r0 + x * v.r[0] + y * v.r[1] + q * v.r[2])) * px) | 0, b = ((v.cy - k * (v.u0 + x * v.u[0] + y * v.u[1] + q * v.u[2])) * px) | 0;
      if (a < 0 || b < 0 || a >= w || b >= h) continue;
      const s = z[b * w + a];
      if (!s) continue;
      if (d - s > trunc) { hid[j]++; continue; }
      sum[j] += Math.max(d - s, -trunc); cnt[j]++;
    }
  }
  // 要有夠多視角同意才挖：少數幾格被圍欄之類的東西擋到，不能推翻其他視角
  for (let j = 0; j < m; j++) if (cnt[j] > 2 && cnt[j] > 0.4 * hid[j]) F[at[j]] = Math.min(F[at[j]], sum[j] / cnt[j]);
}

// Taubin 平滑：一縮一放，去掉體素與輪廓交集留下的紋路，體積不縮水
function smooth({ pos, idx }, rounds) {
  const n = pos.length / 3, acc = new Float32Array(n * 3), deg = new Uint16Array(n);
  for (let it = 0; it < rounds * 2; it++) {
    acc.fill(0); deg.fill(0);
    for (let t = 0; t < idx.length; t += 3) for (let a = 0; a < 3; a++) {
      const p = idx[t + a], q = idx[t + ((a + 1) % 3)];
      for (let k = 0; k < 3; k++) { acc[p * 3 + k] += pos[q * 3 + k]; acc[q * 3 + k] += pos[p * 3 + k]; }
      deg[p]++; deg[q]++;
    }
    const f = it % 2 ? -0.53 : 0.5;
    for (let i = 0; i < n; i++) if (deg[i]) for (let k = 0; k < 3; k++) pos[i * 3 + k] += f * (acc[i * 3 + k] / deg[i] - pos[i * 3 + k]);
  }
}

// 烘焙貼圖。surfaceNets 的面都是四邊形，每個分到一小塊 T×T 的貼圖，不需要展 UV。
// 每個頂點挑最正對、最近的幾個視角，格內再把權重內插，所以相鄰的格子接得起來
async function bakeTexture(geo, views, col, depthOf, step) {
  const P = geo.attributes.position.array, N = geo.attributes.normal.array, I = geo.index.array, n = P.length / 3, quads = I.length / 6;
  const TOP = 4, ids = new Int16Array(n * (TOP + 1)).fill(-1), ws = new Float32Array(n * (TOP + 1));
  const ref = toBytes(col);
  await step(0, 'Baking texture');
  eachSeen(P, N, views, depthOf, (i, ci, cos, edge, u, v, d) => {
    const c = views[ci], q = (Math.min(c.h - 1, Math.round(v)) * c.w + Math.min(c.w - 1, Math.round(u))) * 4, { rgba } = c.f;
    const w = (cos * cos * (c.focal / d) / 1000) ** 2 * edge * agree(rgba, q, ref, i * 3), b = i * (TOP + 1);
    if (w <= ws[b + TOP]) return;
    let j = TOP;
    while (j > 0 && ws[b + j - 1] < w) { ws[b + j] = ws[b + j - 1]; ids[b + j] = ids[b + j - 1]; j--; }
    ws[b + j] = w; ids[b + j] = ci;
  });
  let T = 10; // 含四周各 1 px 的出血
  while (T > 5 && quads * T * T > 4096 * 4096 * 0.98) T--;
  const cols = Math.min(Math.floor(4096 / T), Math.ceil(Math.sqrt(quads))), W = cols * T, H = Math.ceil(quads / cols) * T;
  const canvas = makeCanvas(W, H), ctx = canvas.getContext('2d'), img = ctx.createImageData(W, H), out = img.data;
  const pos = new Float32Array(quads * 12), nor = new Float32Array(quads * 12), uv = new Float32Array(quads * 8), idx = new Uint32Array(quads * 6);
  const cu = [0, 1, 1, 0], cv = [0, 0, 1, 1], vw = new Float32Array(views.length * 4);
  for (let f = 0; f < quads; f++) {
    if (f % 4000 === 0) await step(f / quads, 'Baking texture');
    const t = f * 6, q = I[t + 2] === I[t + 4] ? [I[t], I[t + 1], I[t + 2], I[t + 5]] : [I[t], I[t + 4], I[t + 1], I[t + 2]]; // surfaceNets 的 quad() 有正反兩種寫法
    const x0 = (f % cols) * T, y0 = Math.floor(f / cols) * T, used = [];
    q.forEach((i, a) => {
      for (let k = 0; k < 3; k++) { pos[f * 12 + a * 3 + k] = P[i * 3 + k]; nor[f * 12 + a * 3 + k] = N[i * 3 + k]; }
      uv[f * 8 + a * 2] = (x0 + 1 + cu[a] * (T - 2)) / W; uv[f * 8 + a * 2 + 1] = 1 - (y0 + 1 + cv[a] * (T - 2)) / H;
      const b = i * (TOP + 1);
      for (let j = 0; j < TOP; j++) {
        const id = ids[b + j];
        if (id < 0) break;
        if (!used.includes(id)) used.push(id);
        vw[id * 4 + a] = ws[b + j] - ws[b + TOP]; // 扣掉第一個落選的，視角進出名單時權重才連續
      }
    });
    idx.set([0, 1, 2, 0, 2, 3].map((k) => f * 4 + k), t);
    for (let y = 0; y < T; y++) for (let x = 0; x < T; x++) {
      const s = (x - 0.5) / (T - 2), r = (y - 0.5) / (T - 2), g = [(1 - s) * (1 - r), s * (1 - r), s * r, (1 - s) * r];
      let X = 0, Y = 0, Z = 0, R = 0, G = 0, B = 0, S = 1e-5;
      for (let a = 0; a < 4; a++) {
        const i = q[a] * 3;
        X += g[a] * P[i]; Y += g[a] * P[i + 1]; Z += g[a] * P[i + 2];
        R += 1e-5 * g[a] * ref[i]; G += 1e-5 * g[a] * ref[i + 1]; B += 1e-5 * g[a] * ref[i + 2];
      }
      for (const id of used) {
        const w = g[0] * vw[id * 4] + g[1] * vw[id * 4 + 1] + g[2] * vw[id * 4 + 2] + g[3] * vw[id * 4 + 3];
        if (w <= 0) continue;
        const c = views[id], k = c.focal / (c.d0 + X * c.n[0] + Y * c.n[1] + Z * c.n[2]);
        const u = clamp(c.cx + k * (c.r0 + X * c.r[0] + Y * c.r[1] + Z * c.r[2]), 0, c.w - 1.01), v = clamp(c.cy - k * (c.u0 + X * c.u[0] + Y * c.u[1] + Z * c.u[2]), 0, c.h - 1.01);
        const iu = u | 0, iv = v | 0, fu = u - iu, fv = v - iv, p = (iv * c.w + iu) * 4, p2 = p + c.w * 4, d = c.f.rgba;
        const A = (1 - fu) * (1 - fv) * w, BB = fu * (1 - fv) * w, C = (1 - fu) * fv * w, D = fu * fv * w;
        R += A * d[p] + BB * d[p + 4] + C * d[p2] + D * d[p2 + 4];
        G += A * d[p + 1] + BB * d[p + 5] + C * d[p2 + 1] + D * d[p2 + 5];
        B += A * d[p + 2] + BB * d[p + 6] + C * d[p2 + 2] + D * d[p2 + 6];
        S += w;
      }
      const o = ((y0 + y) * W + x0 + x) * 4;
      out[o] = R / S; out[o + 1] = G / S; out[o + 2] = B / S; out[o + 3] = 255;
    }
    for (const id of used) vw.fill(0, id * 4, id * 4 + 4);
  }
  ctx.putImageData(img, 0, 0);
  const map = new THREE.CanvasTexture(canvas);
  map.colorSpace = THREE.SRGBColorSpace;
  map.generateMipmaps = false; map.minFilter = map.magFilter = THREE.LinearFilter; // 小塊之間只留 1 px，縮圖會互相滲色
  map.userData.mimeType = 'image/jpeg';
  const g = new THREE.BufferGeometry();
  g.setAttribute('position', new THREE.BufferAttribute(pos, 3));
  g.setAttribute('normal', new THREE.BufferAttribute(nor, 3));
  g.setAttribute('uv', new THREE.BufferAttribute(uv, 2));
  g.setIndex(new THREE.BufferAttribute(idx, 1));
  return { geo: g, map };
}

function hullBox(views) {
  const { c, R } = bounds(views);
  return { min: c.map((v) => v - R), max: c.map((v) => v + R) };
}

function photoError(frames, cal) {
  const views = pick(viewsOf(frames, cal), 24), box = hullBox(views);
  const vol = { ...box };
  const size = box.max[0] - box.min[0], n = 56, cell = size / n;
  // 同步的小型版 carve
  const dim = [n + 5, n + 5, n + 5], org = box.min.map((v) => v - 2 * cell), F = new Float32Array(dim[0] ** 3);
  for (let y = 0, i = 0; y < dim[1]; y++) for (let z = 0; z < dim[2]; z++) for (let x = 0; x < dim[0]; x++, i++) {
    let a = 1e3, b = 1e3;
    for (const v of views) {
      const s = sampleSdf(v, org[0] + x * cell, org[1] + y * cell, org[2] + z * cell);
      if (s < a) { b = a; a = s; } else if (s < b) b = s;
      if (b < -20) break;
    }
    F[i] = b;
    if (!x || !y || !z || x === n + 4 || y === n + 4 || z === n + 4) F[i] = Math.min(F[i], -0.1);
  }
  Object.assign(vol, { F, dim, org, cell });
  const mesh = surfaceNets(vol);
  if (!mesh.idx.length) return 1;
  return colorize(toGeometry(mesh), views, 1).err;
}

// ---------- 對外 ----------
export const SCAN_DEFAULTS = { count: 0, method: 'ai', motion: 'auto', laps: 'auto', direction: 'auto', solver: 'auto', grid: 192, cutBottom: 0 };

// 已抽好的影格 → 掃描資料（測試時可以跳過影片解碼直接餵影格）
export async function scanFrames(frames, options, step) {
  const pace = frames.pace;
  const opt = { ...SCAN_DEFAULTS, ...options, count: frames.length, uneven: !!(pace && pace.uneven) };
  const warnings = [];
  let method = opt.method, seg = null;
  const auto = opt.motion === 'auto';
  // 手持影片這一趟只用來找主體在哪，抽約 40 格就夠；之後會從原始解析度逐格重做
  const every = navigator.gpu && opt.solver !== 'silhouette' && (opt.motion === 'handheld' || (auto && pace?.handheld)) ? Math.max(1, Math.round(frames.length / 40)) : 1;
  for (const kind of { ai: ['fine', 'fast'], fast: ['fast'] }[method] || []) {
    await step(0.12, 'Loading cutout model');
    try { seg = await loadSegmenter(kind, (p, m) => step(0.12 + 0.03 * Math.min(1, p), m)); break; } catch (err) {
      console.warn(err); // 按了取消的話，下一個 step 會再丟出去
      if (kind === 'fine') warnings.push('The fine cutout model cannot run on this device, so the fast model was used and edges are rougher');
    }
  }
  if (method !== 'color' && !seg) {
    method = 'color';
    warnings.push('The cutout model could not be loaded (no connection?), so plain-background cutout was used');
  }
  const some = frames.filter((_, i) => i % every === 0);
  for (let i = 0; i < some.length; i++) {
    const f = some[i];
    await step(0.15 + 0.35 * (i / some.length), `Removing background ${i + 1}/${some.length}`);
    if (!f.mask) f.mask = seg ? await maskByAI(seg, f) : maskByColor(f);
    f.box = maskBox(f.mask, f.w, f.h);
  }
  if (seg) await releaseSegmenter(); // 求相機要好一陣子，先把模型的顯示記憶體還回去，裁切主體時再載入
  const med = median(some.map((f) => f.box.area));
  const { w, h } = frames[0];
  if (med < w * h * 0.004) throw new Error('No subject found. Film the subject larger in the frame, or try another cutout method');
  for (const f of some) f.sdf = signedDistance(f.mask, w, h);
  opt.handheld = opt.motion === 'handheld' || every > 1 || (auto && backgroundMotion(frames) > 5);
  // 手持時遠近差很多、又用整個畫面求相機，去背不準的影格也有用；之後會再依 3D 位置檢查
  const good = frames.filter((f) => !f.mask || (opt.handheld ? f.box.area > w * h * 0.004 : f.box.area > med * 0.4 && f.box.area < med * 2.5));
  if (good.length < 12) throw new Error(`Cutout worked on only ${good.length} frames; at least 12 are needed`);
  if (good.length < frames.length) warnings.push(`Skipped ${frames.length - good.length} frames with a bad cutout`);
  const masked = good.filter((f) => f.mask);
  const cut = masked.filter((f) => f.box.x0 < 2 || f.box.y0 < 2 || f.box.x1 > w - 3 || f.box.y1 > h - 3).length;
  for (const f of masked) f.contour = contourPoints(f.mask, w, h, 24);

  const cal = await calibrate(good, opt, (p, m) => step(0.5 + 0.28 * p, m));
  const scene = cal.trusted && !!navigator.gpu; // 走「先訓練場景、再切出主體」的路線
  const lost = good.length - cal.frames.length;
  if (!scene) maskedOnly(cal);
  if (cut > masked.length * 0.2 && !scene) warnings.push(CROPPED); // 場景路線等找到主體的 3D 位置再判斷
  if (cal.loss > 3 && !scene) warnings.push(`Silhouettes do not line up well (error ${cal.loss.toFixed(1)} px), so the shape may be off. Make sure the video covers a full turn, or set Capture and Turns manually`);
  if (cal.shaky || (opt.handheld && cal.kind !== 'sfm')) warnings.push(SHAKY);
  if (cal.gap > 50) warnings.push(`${Math.round(cal.gap)}° was not filmed; that side has no data and will look broken`);
  if (cal.kind === 'sfm' && lost > 0) warnings.push(`Skipped ${lost} frames whose camera position could not be found`);
  return { frames: cal.frames, all: masked, cal, pace, warnings, method, scene, seg: seg && seg.kind };
}

// 不走場景路線時，後面每一步都要用到去背，沒去背的影格就不用了
function maskedOnly(cal) {
  if (cal.cams) cal.cams = cal.cams.filter((_, i) => cal.frames[i].mask);
  cal.frames = cal.frames.filter((f) => f.mask);
}

// 載入的 splat 檔沒有影片可以參考：由 densityVolume 的體素取表面，顏色放在頂點上
export function surfaceOf(vol) {
  const mesh = keepLargest(surfaceNets(vol), 0.04);
  if (mesh.idx.length < 300) throw new Error('The splats are too scattered to form a surface');
  smooth(mesh, 5);
  const geo = toGeometry(mesh), { pos } = mesh, col = new Float32Array(pos.length), c = new THREE.Color(), { dim, org, cell, rgb } = vol;
  for (let i = 0; i < pos.length; i += 3) {
    const x0 = Math.floor((pos[i] - org[0]) / cell), y0 = Math.floor((pos[i + 1] - org[1]) / cell), z0 = Math.floor((pos[i + 2] - org[2]) / cell);
    let best = -Infinity, at = 0;
    for (let k = 0; k < 8; k++) { const o = (y0 + (k >> 2)) * dim[0] * dim[2] + (z0 + ((k >> 1) & 1)) * dim[0] + x0 + (k & 1); if (rgb[o * 3] + rgb[o * 3 + 1] + rgb[o * 3 + 2] > 0 && vol.F[o] > best) { best = vol.F[o]; at = o; } }
    c.setRGB(rgb[at * 3], rgb[at * 3 + 1], rgb[at * 3 + 2], THREE.SRGBColorSpace).toArray(col, i);
  }
  geo.setAttribute('color', new THREE.BufferAttribute(col, 3));
  const obj = new THREE.Mesh(geo, new THREE.MeshStandardMaterial({ name: 'Scanned surface', vertexColors: true, roughness: 0.65, metalness: 0 }));
  obj.name = '3D scan';
  const root = new THREE.Group();
  root.add(obj);
  return root;
}

// 掃描資料 → 網格。調解析度或底部裁切時只要重跑這一段
export async function buildMesh(scan, options, step) {
  const opt = { ...SCAN_DEFAULTS, ...options };
  const views = viewsOf(scan.frames, scan.cal);
  const k = Math.max(1, Math.floor(views.length * 0.04));
  // 先用粗格找出實際範圍，細格才不會浪費在空的地方
  const rough = await carve(views, scan.box || hullBox(views), 48, k, null, scan.scene);
  const box = { min: [9, 9, 9], max: [-9, -9, -9] };
  const [nx, ny, nz] = rough.dim;
  for (let y = 0, i = 0; y < ny; y++) for (let z = 0; z < nz; z++) for (let x = 0; x < nx; x++, i++) {
    if (rough.F[i] <= -rough.cell) continue;
    [x, y, z].forEach((q, a) => {
      const c = rough.org[a] + q * rough.cell;
      box.min[a] = Math.min(box.min[a], c - rough.cell); box.max[a] = Math.max(box.max[a], c + rough.cell);
    });
  }
  if (box.min[0] > box.max[0]) throw new Error('The silhouettes do not overlap, so nothing can be reconstructed. Make sure the video circles a single subject');
  const vol = await carve(views, box, opt.grid, k, (p, m) => step(0.8 + 0.12 * p, m), scan.scene);
  if (scan.depthOf) await fuseDepth(vol, views, scan.depthOf, (p, m) => step(0.9 + 0.03 * p, m));
  const { floor } = trimCaps(vol, scan.cal.g.e, opt.cutBottom, scan.base);
  const mesh = keepLargest(surfaceNets(vol), scan.scene ? 0.04 : 1);
  if (mesh.idx.length < 300) throw new Error('The reconstruction is empty. Check the cutout preview');
  await step(0.93, 'Coloring');
  smooth(mesh, 5);
  const geo = toGeometry(mesh);
  let { col } = colorize(geo, views, 1, scan.depthOf); // 先讓所有視角平均表決，再逐次收斂到多數的顏色
  for (const power of [1, 4]) ({ col } = colorize(geo, views, power, scan.depthOf, toBytes(col)));
  const skin = await bakeTexture(geo, views, col, scan.depthOf, (p, m) => step(0.94 + 0.06 * p, m));
  const obj = new THREE.Mesh(skin.geo, new THREE.MeshStandardMaterial({ name: 'Scanned surface', map: skin.map, roughness: 0.65, metalness: 0 }));
  obj.name = '3D scan';
  const root = new THREE.Group();
  root.add(obj);
  // 給 splat 訓練當起點的表面點（sRGB）
  const P = geo.attributes.position.array, C = col, seeds = [], c = new THREE.Color(), every = Math.max(1, Math.floor(P.length / 3 / 12000));
  for (let i = 0; i < P.length; i += 3 * every) {
    c.setRGB(C[i], C[i + 1], C[i + 2]).convertLinearToSRGB();
    seeds.push({ X: [P[i], P[i + 1], P[i + 2]], rgb: [c.r, c.g, c.b] });
  }
  return { root, triangles: mesh.idx.length / 3, seeds, floor: opt.cutBottom > 0 ? floor : -Infinity };
}

export async function scanVideo(file, options, step) {
  const opt = { ...SCAN_DEFAULTS, ...options };
  opt.fixedCount = opt.count > 0; // 0 = 自動
  if (!opt.fixedCount) opt.count = 48;
  try {
    const frames = await extractFrames(file, opt, (p, m) => step(0.12 * p, m));
    const scan = await scanFrames(frames, opt, step);
    if (scan.scene) await focusSubject(file, scan, step);
    return scan;
  } finally {
    await releaseSegmenter();
    dropScratch();
  }
}

// ---------- 場景路線：聚焦主體 ----------
// 3D 點在畫面上的位置；在鏡頭後面或畫面外則為 null
function project(v, X) {
  const d = v.d0 + dot(X, v.n);
  if (d < 0.05) return null;
  const x = v.cx + (v.focal / d) * (v.r0 + dot(X, v.r)), y = v.cy - (v.focal / d) * (v.u0 + dot(X, v.u));
  return x < 0 || y < 0 || x >= v.w || y >= v.h ? null : { x, y, d };
}

// 一點在幾成（拍得到它的）視角裡落在去背範圍內
function vote(X, views) {
  let n = 0, k = 0;
  for (const v of views) {
    if (!project(v, X)) continue;
    n++; if (sampleSdf(v, ...X) > -0.004 * v.w) k++;
  }
  return n > views.length * 0.15 ? k / n : 0;
}

const SHAKY = 'Camera positions may be inaccurate and the shape may be distorted. Move slower and keep more background in the frame';
const CROPPED = 'Parts of the subject are out of frame, so the result will be incomplete';

// 以特徵點投票找出主體在 3D 的位置，回到影片從原始解析度裁出它，重新去背。
// 每格都框同一塊 3D 區域，去背模型看到的構圖一致，結果也比較一致
async function focusSubject(file, scan, step) {
  const { cal } = scan, views = viewsOf(scan.frames, cal), seen = views.filter((v) => v.f.mask);
  const drop = () => { scan.scene = false; maskedOnly(cal); scan.frames = cal.frames; };
  const score = cal.points.map((X) => vote(X, seen));
  let core = cal.points.filter((_, i) => score[i] > 0.75);
  if (core.length < 30) core = cal.points.filter((_, i) => score[i] > 0.5);
  if (core.length < 30) return drop();
  const mid = (a) => [0, 1, 2].map((k) => median(a.map((p) => p[k])));
  const far = (p, c) => Math.hypot(p[0] - c[0], p[1] - c[1], p[2] - c[2]);
  let c = mid(core);
  const m = median(core.map((p) => far(p, c)));
  core = core.filter((p) => far(p, c) < 3.5 * m);
  const lo = [0, 1, 2].map((k) => Math.min(...core.map((p) => p[k]))), hi = [0, 1, 2].map((k) => Math.max(...core.map((p) => p[k])));
  c = lo.map((v, k) => (v + hi[k]) / 2);
  let R = Math.max(...core.map((p) => far(p, c)));
  // 光滑的部位（腿、把手）沒有特徵點，再用整個都在畫面內的去背範圍補足半徑
  const reach = seen.map((v) => {
    const o = v.f.box, s = project(v, c);
    if (!s || o.x0 < 3 || o.y0 < 3 || o.x1 > v.w - 4 || o.y1 > v.h - 4) return 0;
    return (Math.hypot(Math.max(s.x - o.x0, o.x1 - s.x), Math.max(s.y - o.y0, o.y1 - s.y)) * s.d) / v.focal;
  }).filter(Boolean).sort((a, b) => a - b);
  if (reach.length > 5) R = clamp(reach[Math.floor(reach.length * 0.75)], R, R * 1.8);
  Object.assign(scan, { center: c, radius: R });
  const seg = scan.seg && await loadSegmenter(scan.seg, () => step(0.8, 'Loading cutout model'));
  await withVideo(file, async (grab, dur, W, H) => {
    const q = W / scan.frames[0].w;
    const rects = views.map((v) => {
      const d = v.d0 + dot(c, v.n), k = v.focal / d, side = 2 * 1.7 * R * k * q, sw = Math.min(W, side), sh = Math.min(H, side);
      const x = (v.cx + k * (v.r0 + dot(c, v.r))) * q - sw / 2, y = (v.cy - k * (v.u0 + dot(c, v.u))) * q - sh / 2;
      return { x: clamp(x, 0, W - sw), y: clamp(y, 0, H - sh), sw, sh };
    });
    const outside = views.filter((v) => core.filter((X) => !project(v, X)).length > core.length * 0.05).length;
    if (outside > views.length * 0.2) scan.warnings.push(CROPPED);
    const out = Math.round(clamp(median(rects.map((r) => Math.max(r.sw, r.sh))), 256, 900));
    const frames = [], cams = [];
    for (let i = 0; i < views.length; i++) {
      await step(0.8 + 0.2 * (i / views.length), `Cropping subject ${i + 1}/${views.length}`);
      const r = rects[i], z = out / Math.max(r.sw, r.sh), w = Math.round(r.sw * z), h = Math.round(r.sh * z);
      const f = { t: scan.frames[i].t, ...(await grab(scan.frames[i].time, 0, { ...r, w, h })) };
      if (seg) {
        const ctx = scratchCtx('frame', w, h), src = ctx.canvas;
        ctx.putImageData(new ImageData(f.rgba, w, h), 0, 0);
        const all = { x: 0, y: 0, w, h };
        f.mask = paintMask(await segment(seg, src, all), seg.S, all, w, h);
      } else f.mask = maskByColor(f);
      setMask(f, f.mask);
      frames.push(f);
      const [fo, cx, cy, ...pose] = cal.cams[i];
      cams.push([fo * q * z, (cx * q - r.x) * z, (cy * q - r.y) * z, ...pose]);
    }
    // 去背認錯東西、或主體被柱子之類擋住：畫面內的主體特徵點多半不在去背範圍裡，整格不用
    const ok = viewsOf(frames, { ...cal, cams }).map((v) => {
      let n = 0, k = 0;
      for (const X of core) { const s = project(v, X); if (s) { n++; if (sampleSdf(v, ...X) > -0.01 * v.w) k++; } }
      return n > 8 && k > n * 0.6;
    });
    if (ok.filter(Boolean).length < ok.length * 0.7 && !cal.shaky) scan.warnings.push(SHAKY); // 主體位置在各格對不起來
    if (ok.filter(Boolean).length < 12) return drop();
    scan.frames = frames.filter((_, i) => ok[i]);
    scan.cal = { ...cal, frames: scan.frames, cams: cams.filter((_, i) => ok[i]) };
    scan.all = scan.frames;
  });
  if (!scan.scene) return;
  // 種子點的顏色取自離它最近的影格
  const vs = viewsOf(scan.frames, scan.cal);
  scan.seeds = cal.points.map((X) => {
    let rgb = null, near = Infinity;
    for (const v of vs) {
      const s = project(v, X);
      if (!s || s.d >= near) continue;
      const i = ((s.y | 0) * v.w + (s.x | 0)) * 4;
      near = s.d; rgb = [v.f.rgba[i] / 255, v.f.rgba[i + 1] / 255, v.f.rgba[i + 2] / 255];
    }
    return rgb && { X, rgb };
  }).filter(Boolean);
}

export function setMask(f, mask) {
  f.mask = mask;
  f.box = maskBox(f.mask, f.w, f.h);
  f.sdf = signedDistance(f.mask, f.w, f.h);
  f.contour = contourPoints(f.mask, f.w, f.h, 24);
}

export { vote };

// 去背預覽：把背景換成棋盤格，讓人一眼看出去背有沒有失敗
export function drawMaskSheet(canvas, frames) {
  const cols = 4, show = pick(frames, 8);
  const tw = 140, thh = Math.round(tw * Math.max(...show.map((f) => f.h / f.w)));
  canvas.width = cols * tw; canvas.height = Math.ceil(show.length / cols) * thh;
  const ctx = canvas.getContext('2d');
  show.forEach((f, n) => {
    const { w, h } = f, z = Math.min(tw / w, thh / h);
    const img = new ImageData(w, h);
    for (let i = 0; i < w * h; i++) {
      const c = (((i % w) >> 4) + (((i / w) | 0) >> 4)) & 1 ? 70 : 50;
      for (let k = 0; k < 3; k++) img.data[i * 4 + k] = f.mask[i] ? f.rgba[i * 4 + k] : c;
      img.data[i * 4 + 3] = 255;
    }
    const tmp = makeCanvas(w, h);
    tmp.getContext('2d').putImageData(img, 0, 0);
    ctx.drawImage(tmp, (n % cols) * tw + (tw - w * z) / 2, Math.floor(n / cols) * thh + (thh - h * z) / 2, w * z, h * z);
  });
}
