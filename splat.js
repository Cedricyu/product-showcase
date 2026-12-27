// Gaussian splat：用 Splat.js（MIT）在 WebGPU 上訓練，再用自己的 WebGL 光柵化器畫進攝影棚。
// 顏色帶著影片當時的光線；棚內的燈逐顆算出亮度再乘上去（lightBy／shade），影子也由 splat 自己投（caster）。
import * as THREE from 'three';

const LIB = 'https://cdn.jsdelivr.net/gh/arrival-space/splat.js@03d9ea56e93b85f31d3196ce98188b4273c90b18/src/index.js';
const STRIDE = 16; // Splat.js 的參數排列：0-2 位置、3-5 log 尺寸、6-9 四元數 wxyz、10-12 顏色 logit、13 不透明度 logit（已乘上拍攝距離的抗鋸齒補償，匯出用）、14 補償前的不透明度 logit（自己畫的時候用）
const sig = (v) => 1 / (1 + Math.exp(-v));
const wait = (ms) => new Promise((r) => setTimeout(r, ms));

export const canTrain = () => !!navigator.gpu;

// views = scan.js 的相機；seeds = [{ X, rgb }]（掃描網格的表面點）
// masked = false：連背景一起訓練，之後再用 cutSubject 切出主體
export async function trainSplat(views, seeds, iters, step, masked = true) {
  await step(0, '載入 splat 訓練器');
  const lib = await import(/* @vite-ignore */ LIB);
  const canvasOf = (w, h, fill) => {
    const c = document.createElement('canvas');
    c.width = w; c.height = h;
    const x = c.getContext('2d'), img = x.createImageData(w, h);
    fill(img.data); x.putImageData(img, 0, 0);
    return c;
  };
  const frames = views.map((v, i) => {
    const { w, h, rgba, sdf } = v.f;
    const photo = canvasOf(w, h, (d) => d.set(rgba));
    const mask = masked && canvasOf(w, h, (d) => { for (let k = 0; k < sdf.length; k++) { d[k * 4] = d[k * 4 + 1] = d[k * 4 + 2] = 255 * Math.min(1, Math.max(0, sdf[k] + 0.5)); d[k * 4 + 3] = 255; } });
    return lib.processSource(photo, w, h, `f${i}`, Math.max(w, h), { featMaxDim: Math.max(w, h), ...(mask ? { mask } : {}) });
  });
  // Splat.js 的相機：x_cam = R·X + t，y 向下、z 向前
  const cams = views.map((v, i) => {
    const R = [...v.r, ...v.u.map((a) => -a), ...v.n];
    return { imgIdx: i, R, t: [0, 3, 6].map((k) => -(R[k] * v.p[0] + R[k + 1] * v.p[1] + R[k + 2] * v.p[2])), f: v.focal, cx: v.cx, cy: v.cy };
  });
  const s = lib.createSession({ maxIters: iters, initTarget: 50000, holdout: null, excludeBlurry: false, trainer: { shDeg: 0 }, maxViewW: Math.max(...views.map((v) => v.w)), maxViewH: Math.max(...views.map((v) => v.h)) });
  let psnr = 0, lost = null;
  s.on('metrics', (e) => { if (e.psnrTrain) psnr = e.psnrTrain; });
  s.on('log', (m) => { if (/lost|frame loop:/i.test(m)) lost = m; console.debug('[splat]', m); });
  try {
    s.useFrames(frames);
    s.useReconstruction({ cams, points: seeds });
    await s.seed();
    s.start();
    const t0 = performance.now();
    while (s.training) {
      const it = s.trainer.iter, sec = (performance.now() - t0) / 1000;
      const eta = it > 200 ? `，約剩 ${Math.ceil((sec * (iters - it)) / it)} 秒` : '';
      await step(it / iters, `訓練 splat ${it}/${iters}${eta}`);
      await wait(150);
      if (lost) throw new Error(lost);
    }
    const { data, n } = await s._locked(() => s.trainer.readGaussians());
    const pos = Float32Array.from(cams.flatMap(lib.camPosition));
    const baked = lib.bakeOpacityCompensation(data, n, cams[0].f, pos, s.trainer.dilate);
    for (let i = 0; i < n; i++) baked[i * STRIDE + 14] = data[i * STRIDE + 13];
    let m = 0; // 幾乎看不見的不留
    for (let i = 0; i < n; i++) if (sig(baked[i * STRIDE + 13]) > 0.02) baked.copyWithin(m++ * STRIDE, i * STRIDE, (i + 1) * STRIDE);
    const out = baked.slice(0, m * STRIDE);
    return { data: out, n: m, psnr };
  } finally { s.dispose(); }
}

// ---------- 檔案 ----------
const SH0 = 0.28209479177387814, logit = (p) => { const q = Math.min(0.9999, Math.max(0.0001, p)); return Math.log(q / (1 - q)); };
const PLY_FIELDS = ['x', 'y', 'z', 'nx', 'ny', 'nz', 'f_dc_0', 'f_dc_1', 'f_dc_2', 'opacity', 'scale_0', 'scale_1', 'scale_2', 'rot_0', 'rot_1', 'rot_2', 'rot_3'];

// 標準 3DGS PLY。註明 Y 朝上，自己載回來時才知道不用翻
export function toPly({ data, n }) {
  const head = `ply\nformat binary_little_endian 1.0\ncomment up +y\nelement vertex ${n}\n${PLY_FIELDS.map((f) => `property float ${f}\n`).join('')}end_header\n`;
  const out = new Float32Array(n * PLY_FIELDS.length);
  for (let i = 0; i < n; i++) {
    const b = i * STRIDE, o = i * PLY_FIELDS.length;
    for (let k = 0; k < 3; k++) { out[o + k] = data[b + k]; out[o + 6 + k] = (sig(data[b + 10 + k]) - 0.5) / SH0; out[o + 10 + k] = data[b + 3 + k]; }
    out[o + 9] = data[b + 13];
    out.set(data.subarray(b + 6, b + 10), o + 13);
  }
  return new Blob([head, out], { type: 'application/octet-stream' });
}

// 讀 3DGS 的 .ply 或 .splat → { data, n, up }。up：檔案有註明時的朝上方向。視角相關的顏色（f_rest）不讀
export function readSplat(name, buf) {
  const rows = [], add = (x, y, z, sx, sy, sz, qw, qx, qy, qz, r, g, b, a) => {
    const row = [x, y, z, sx, sy, sz, qw, qx, qy, qz, r, g, b, a, a, 0];
    if (a > -4 && row.every(Number.isFinite)) rows.push(row); // 幾乎透明或壞掉的不要
  };
  let up = null;
  if (/\.splat$/i.test(name)) { // 每顆 32 bytes：位置、尺寸（float）、RGBA、四元數（byte）
    if (!buf.byteLength || buf.byteLength % 32) throw new Error('這個 .splat 檔的大小不對，可能沒有下載完整');
    const f = new Float32Array(buf), u = new Uint8Array(buf), q = (v) => (v - 128) / 128, ln = (v) => Math.log(Math.max(v, 1e-9));
    for (let i = 0; i < buf.byteLength / 32; i++) {
      const o = i * 8, b = i * 32;
      add(f[o], f[o + 1], f[o + 2], ln(f[o + 3]), ln(f[o + 4]), ln(f[o + 5]), q(u[b + 28]), q(u[b + 29]), q(u[b + 30]), q(u[b + 31]),
        logit(u[b + 24] / 255), logit(u[b + 25] / 255), logit(u[b + 26] / 255), logit(u[b + 27] / 255));
    }
  } else {
    const text = new TextDecoder('latin1').decode(new Uint8Array(buf, 0, Math.min(buf.byteLength, 65536))), m = /end_header\r?\n/.exec(text);
    if (!text.startsWith('ply') || !m) throw new Error('這不是有效的 PLY 檔');
    const head = text.slice(0, m.index);
    if (!/format binary_little_endian/.test(head)) throw new Error('只支援二進位（binary little endian）的 PLY');
    if (/element chunk/.test(head)) throw new Error('這是壓縮過的 PLY，請先匯出成標準 3DGS PLY');
    if (/comment up \+y/.test(head)) up = 'y';
    const SIZE = { char: 1, uchar: 1, int8: 1, uint8: 1, short: 2, ushort: 2, int16: 2, uint16: 2, int: 4, uint: 4, int32: 4, uint32: 4, float: 4, float32: 4, double: 8, float64: 8 };
    const el = /element vertex (\d+)([\s\S]*?)(?=\nelement |$)/.exec(head), at = {};
    if (!el || head.indexOf('element ') !== el.index) throw new Error('看不懂這個 PLY 的欄位');
    let size = 0;
    for (const [, type, key] of el[2].matchAll(/property (\w+) (\w+)/g)) { if (!SIZE[type]) throw new Error('看不懂這個 PLY 的欄位'); at[key] = [size, type]; size += SIZE[type]; }
    const need = PLY_FIELDS.filter((k) => !k.startsWith('n'));
    if (need.some((k) => !at[k] || !/^float(32)?$/.test(at[k][1]))) throw new Error('這個 PLY 不是 Gaussian splat（可能是點雲或一般網格）');
    const n = +el[1], start = m.index + m[0].length, dv = new DataView(buf);
    if (buf.byteLength < start + n * size) throw new Error('PLY 檔不完整，可能沒有下載完');
    for (let i = 0; i < n; i++) {
      const [x, y, z, r, g, b, a, s0, s1, s2, w, i1, j1, k1] = need.map((k) => dv.getFloat32(start + i * size + at[k][0], true));
      add(x, y, z, s0, s1, s2, w, i1, j1, k1, logit(0.5 + SH0 * r), logit(0.5 + SH0 * g), logit(0.5 + SH0 * b), a);
    }
  }
  if (rows.length < 50) throw new Error('檔案裡沒有看得見的 splat');
  const data = new Float32Array(rows.length * STRIDE);
  rows.forEach((r, i) => data.set(r, i * STRIDE));
  return { data, n: rows.length, up };
}

// 轉成 Y 朝上。up：'y' 不動、'-y' 上下顛倒（多數 3DGS 檔是這樣）、'z' Z 朝上
export function orient({ data, n }, up) {
  if (up === 'y') return { data, n };
  const out = data.slice(), turn = new THREE.Quaternion().setFromAxisAngle(new THREE.Vector3(1, 0, 0), up === 'z' ? -Math.PI / 2 : Math.PI), v = new THREE.Vector3();
  for (let i = 0; i < n; i++) {
    const b = i * STRIDE;
    v.fromArray(data, b).applyQuaternion(turn).toArray(out, b);
    _q.set(data[b + 7], data[b + 8], data[b + 9], data[b + 6]).premultiply(turn);
    out[b + 6] = _q.w; out[b + 7] = _q.x; out[b + 8] = _q.y; out[b + 9] = _q.z;
  }
  return { data: out, n };
}

// 沒有影片視角時，直接由 splat 的密度求表面：累加到格子裡，從外面灌水，灌不到的就是內部。
// 回傳 scan.js 的 surfaceOf 吃的體素，外加各格的平均顏色
export function densityVolume(model, N) {
  const { data, n } = model, box = modelBox(model), size = box.max.map((v, k) => v - box.min[k]), big = Math.max(...size), cell = big / N;
  const dim = size.map((s) => Math.ceil(s / cell) + 5), org = box.min.map((v) => v - 2 * cell), [nx, ny, nz] = dim, sy = nx * nz;
  const F = new Float32Array(nx * ny * nz), rgb = new Float32Array(F.length * 3), blur = (0.6 * cell) ** 2;
  for (let i = 0; i < n; i++) {
    const b = i * STRIDE, a = sig(data[b + 13]), C = covariance(data, b);
    if (Math.max(C[0], C[3], C[5]) > (big * 0.12) ** 2) continue; // 大片霧狀的不算表面
    const A = C[0] + blur, D = C[3] + blur, E = C[5] + blur, [, B, G, , H] = C;
    const i0 = D * E - H * H, i1 = G * H - B * E, i2 = B * H - G * D, det = A * i0 + B * i1 + G * i2, i3 = A * E - G * G, i4 = B * G - A * H, i5 = A * D - B * B;
    const p = [0, 1, 2].map((k) => (data[b + k] - org[k]) / cell), r = [A, D, E].map((q) => 2 * Math.sqrt(q) / cell), col = [0, 1, 2].map((k) => sig(data[b + 10 + k]));
    const lo = p.map((q, k) => Math.max(1, Math.ceil(q - r[k]))), hi = p.map((q, k) => Math.min(dim[k] - 2, Math.floor(q + r[k])));
    for (let y = lo[1]; y <= hi[1]; y++) for (let z = lo[2]; z <= hi[2]; z++) for (let x = lo[0]; x <= hi[0]; x++) {
      const u = (x - p[0]) * cell, v = (y - p[1]) * cell, w = (z - p[2]) * cell;
      const m = (i0 * u * u + i3 * v * v + i5 * w * w + 2 * (i1 * u * v + i2 * u * w + i4 * v * w)) / det;
      if (m > 4) continue;
      const g = a * Math.exp(-0.5 * m), o = y * sy + z * nx + x;
      F[o] += g; for (let k = 0; k < 3; k++) rgb[o * 3 + k] += g * col[k];
    }
  }
  for (let o = 0; o < F.length; o++) if (F[o]) for (let k = 0; k < 3; k++) rgb[o * 3 + k] /= F[o];
  const thr = 0.35, SEAL = 3;
  const spread = (from, ok, rounds) => { // 往六個方向擴散到 ok 的格子
    const mark = Uint8Array.from(from);
    let edge = []; for (let o = 0; o < mark.length; o++) if (mark[o]) edge.push(o);
    for (let t = 0; t < rounds && edge.length; t++) {
      const next = [];
      for (const o of edge) {
        const y = Math.floor(o / sy), z = Math.floor((o - y * sy) / nx), x = o - y * sy - z * nx;
        const go = (q) => { if (!mark[q] && ok(q)) { mark[q] = 1; next.push(q); } };
        if (x > 0) go(o - 1); if (x < nx - 1) go(o + 1); if (z > 0) go(o - nx); if (z < nz - 1) go(o + nx); if (y > 0) go(o - sy); if (y < ny - 1) go(o + sy);
      }
      edge = next;
    }
    return mark;
  };
  // splat 之間有縫，先把外殼加厚封住才灌水，灌完再讓水往回淹到真正的表面
  const wall = spread(Uint8Array.from(F, (v) => +(v >= thr)), () => true, SEAL), rim = new Uint8Array(F.length);
  for (let o = 0; o < F.length; o++) { const y = Math.floor(o / sy), z = Math.floor((o - y * sy) / nx), x = o - y * sy - z * nx; if (!x || !y || !z || x === nx - 1 || y === ny - 1 || z === nz - 1) rim[o] = 1; }
  const out = spread(spread(rim, (q) => !wall[q], Infinity), (q) => F[q] < thr, SEAL);
  for (let o = 0; o < F.length; o++) F[o] = Math.min(F[o] - thr, 1); // 封頂，內插出來的表面才平順
  for (let o = 0; o < F.length; o++) if (!out[o] && F[o] <= 0) F[o] = thr;
  return { F, dim, org, cell, rgb };
}

// 從整個場景切出主體：每顆 splat 由各視角的去背範圍投票，再只留相連的最大一團。
// 少數幾格去背出錯不影響結果
export function cutSubject({ data, n }, views, vote, center, radius) {
  const keep = [], X = [0, 0, 0];
  for (let i = 0; i < n; i++) {
    const b = i * STRIDE;
    for (let k = 0; k < 3; k++) X[k] = data[b + k];
    if (Math.hypot(X[0] - center[0], X[1] - center[1], X[2] - center[2]) > radius * 1.3) continue;
    if (Math.exp(Math.max(data[b + 3], data[b + 4], data[b + 5])) > radius * 0.25) continue; // 大片霧狀的背景
    if (vote(X, views) < 0.65) continue;
    // 長條的兩端也要在主體裡，否則邊緣會長出毛刺
    const a = [0, 1, 2].reduce((m, k) => (data[b + 3 + k] > data[b + 3 + m] ? k : m), 0), len = 1.5 * Math.exp(data[b + 3 + a]);
    if (len > radius * 0.02) {
      const e = _m.makeRotationFromQuaternion(_q.set(data[b + 7], data[b + 8], data[b + 9], data[b + 6]).normalize()).elements;
      if ([len, -len].some((t) => vote(X.map((v, k) => v + t * e[a * 4 + k]), views) < 0.5)) continue;
    }
    keep.push(i);
  }
  // 相連性：放進格子裡做 26 鄰域的連通塊，以不透明度加總比大小
  const cell = radius / 16, key = (x, y, z) => (x + 512) * 1048576 + (y + 512) * 1024 + z + 512, cells = new Map();
  for (const i of keep) {
    const q = [0, 1, 2].map((k) => Math.round((data[i * STRIDE + k] - center[k]) / cell)), id = key(...q);
    if (!cells.has(id)) cells.set(id, { q, w: 0, ids: [] });
    const c = cells.get(id); c.ids.push(i); c.w += sig(data[i * STRIDE + 13]);
  }
  for (const [id, c] of cells) if (c.w < 0.5) cells.delete(id); // 零星漂浮物
  let best = { w: 0, ids: [] };
  for (const c0 of cells.values()) {
    if (c0.seen) continue;
    const g = { w: 0, ids: [] }, stack = [c0];
    c0.seen = true;
    while (stack.length) {
      const c = stack.pop();
      g.w += c.w; for (const i of c.ids) g.ids.push(i);
      for (let a = -1; a <= 1; a++) for (let b = -1; b <= 1; b++) for (let d = -1; d <= 1; d++) {
        const o = cells.get(key(c.q[0] + a, c.q[1] + b, c.q[2] + d));
        if (o && !o.seen) { o.seen = true; stack.push(o); }
      }
    }
    if (g.w > best.w) best = g;
  }
  return pickRows(data, best.ids);
}

export function pickRows(data, ids) {
  const out = new Float32Array(ids.length * STRIDE);
  ids.forEach((i, k) => out.set(data.subarray(i * STRIDE, (i + 1) * STRIDE), k * STRIDE));
  return { data: out, n: ids.length };
}

// 主體站在底座上時，底座以下的都是背景碎片（各視角的遮罩都蓋住它，投票分不出來）。
// 底座 = 最底下三成裡，鋪滿過半占地面積的那一層；回傳它的下緣高度。
// 雙腳站立之類沒有底座的，每層都只占一小塊，不裁
export function baseHeight({ data, n }) {
  const N = 40, G = 24, at = (k, q) => Float32Array.from({ length: n }, (_, i) => data[i * STRIDE + k]).sort()[Math.floor((n - 1) * q)];
  const lo = [0, 1, 2].map((k) => at(k, 0.005)), hi = [0, 1, 2].map((k) => at(k, 0.995));
  const area = Array.from({ length: N }, () => new Set()), all = new Set(), w = new Float64Array(N);
  let total = 0;
  for (let i = 0; i < n; i++) {
    const b = i * STRIDE, a = sig(data[b + 13]), [x, y, z] = [0, 1, 2].map((k) => (data[b + k] - lo[k]) / (hi[k] - lo[k]));
    total += a;
    const k = Math.floor(y * N);
    if (k >= 0 && k < N) w[k] += a;
    if (a < 0.2 || x < 0 || x >= 1 || z < 0 || z >= 1 || k < 0 || k >= N) continue;
    const id = Math.floor(x * G) * G + Math.floor(z * G);
    all.add(id); area[k].add(id); if (k) area[k - 1].add(id); // 相鄰兩層合看，底座才不會剛好被切成兩半
  }
  let top = 0;
  for (let k = 1; k < N * 0.3; k++) if (area[k].size > area[top].size) top = k;
  if (area[top].size < all.size * 0.5) return -Infinity;
  let k = top;
  while (k > 0 && area[k - 1].size > area[top].size * 0.7) k--;
  let below = 0;
  for (let i = 0; i < k; i++) below += w[i];
  return below < total * 0.15 ? lo[1] + (k * (hi[1] - lo[1])) / N : -Infinity;
}

// 去掉頭尾 0.2% 的範圍，零星飛點不會把它撐大
export function modelBox({ data, n }) {
  const min = [], max = [];
  for (let k = 0; k < 3; k++) {
    const a = Float32Array.from({ length: n }, (_, i) => data[i * STRIDE + k]).sort();
    min.push(a[Math.floor(n * 0.002)]); max.push(a[Math.floor(n * 0.998)]);
  }
  const pad = Math.max(...max.map((v, k) => v - min[k])) * 0.03;
  return { min: min.map((v) => v - pad), max: max.map((v) => v + pad) };
}

export function cutBelow({ data, n }, y) {
  const ids = [];
  for (let i = 0; i < n; i++) { // 中心在上面、但長條往下拖過界的也去掉
    const b = i * STRIDE, above = data[b + 1] - y;
    if (above >= 0 && Math.sqrt(covariance(data, b)[3]) < above + 0.015) ids.push(i);
  }
  return pickRows(data, ids);
}

// 3D 共變異數的上三角 [xx, xy, xz, yy, yz, zz]
const _q = new THREE.Quaternion(), _m = new THREE.Matrix4();
function covariance(data, b) {
  const e = _m.makeRotationFromQuaternion(_q.set(data[b + 7], data[b + 8], data[b + 9], data[b + 6]).normalize()).elements;
  const s = [0, 1, 2].map((k) => Math.exp(2 * data[b + 3 + k]));
  const c = (r, k) => s[0] * e[r] * e[k] + s[1] * e[4 + r] * e[4 + k] + s[2] * e[8 + r] * e[8 + k];
  return [c(0, 0), c(0, 1), c(0, 2), c(1, 1), c(1, 2), c(2, 2)];
}

// 切好的主體在某個視角的輪廓（累積不透明度 > 0.35）。各視角必然互相一致，適合拿來重建網格
export function silhouette({ data, n }, v) {
  const T = new Float32Array(v.w * v.h).fill(1);
  for (let i = 0; i < n; i++) {
    const b = i * STRIDE, x = data[b], y = data[b + 1], z = data[b + 2];
    const d = v.d0 + x * v.n[0] + y * v.n[1] + z * v.n[2];
    if (d < 0.05) continue;
    const k = v.focal / d, X = v.r0 + x * v.r[0] + y * v.r[1] + z * v.r[2], Y = v.u0 + x * v.u[0] + y * v.u[1] + z * v.u[2];
    const cx = v.cx + k * X, cy = v.cy - k * Y, C = covariance(data, b), a = sig(data[b + 13]);
    const jx = [0, 1, 2].map((q) => k * (v.r[q] - (X / d) * v.n[q])), jy = [0, 1, 2].map((q) => -k * (v.u[q] - (Y / d) * v.n[q]));
    const quad = (p, q) => p[0] * (C[0] * q[0] + C[1] * q[1] + C[2] * q[2]) + p[1] * (C[1] * q[0] + C[3] * q[1] + C[4] * q[2]) + p[2] * (C[2] * q[0] + C[4] * q[1] + C[5] * q[2]);
    const A = quad(jx, jx) + 0.1, B = quad(jx, jy), D = quad(jy, jy) + 0.1, det = A * D - B * B;
    const rx = Math.min(80, 2.5 * Math.sqrt(A)), ry = Math.min(80, 2.5 * Math.sqrt(D));
    for (let py = Math.max(0, Math.ceil(cy - ry)); py <= Math.min(v.h - 1, cy + ry); py++) for (let px = Math.max(0, Math.ceil(cx - rx)); px <= Math.min(v.w - 1, cx + rx); px++) {
      const u = px - cx, w = py - cy, r = (D * u * u - 2 * B * u * w + A * w * w) / det;
      if (r < 6.25) T[py * v.w + px] *= 1 - a * Math.exp(-0.5 * r);
    }
  }
  return Uint8Array.from(T, (t) => (t < 0.65 ? 1 : 0));
}

const LIGHT_LAYER = 5;
const VS = /* glsl */`
  uniform highp sampler2D tex; uniform vec2 size;
  #ifdef SHADOW // 從燈的位置看：相機矩陣由 three 提供
    #define mv modelViewMatrix
    #define proj projectionMatrix
    #define focal (vec2(projectionMatrix[0][0], projectionMatrix[1][1]) * size * 0.5)
    uniform float seed; varying float vCut; varying float vDist;
  #else
    uniform vec2 focal; uniform mat4 mv; uniform mat4 proj;
    uniform highp sampler2D light; uniform float relight;
    const bool isOrtho = false;
  #endif
  #ifdef DEPTH
    varying float vDist;
  #endif
  attribute float id; varying vec2 vP; varying vec4 vC;
  vec4 at(int k) { int i = int(id) * 3 + k, w = 3072; return texelFetch(tex, ivec2(i % w, i / w), 0); }
  void main() {
    gl_Position = vec4(0.0, 0.0, 2.0, 1.0);
    vec4 a = at(0), b = at(1), c = at(2);
    vec4 cam = mv * vec4(a.xyz, 1.0);
    if (cam.z > -0.02) return;
    mat3 V = mat3(b.x, b.y, b.z, b.y, b.w, c.x, b.z, c.x, c.y);
    mat3 M = mat3(mv);
    float z = -cam.z;
    #ifdef SHADOW
      bool isOrtho = projectionMatrix[3][3] == 1.0;
    #endif
    // 投影的雅可比矩陣：把 3D 共變異數壓成螢幕上的橢圓（像素單位）
    vec3 jx = vec3(focal.x / z, 0.0, focal.x * cam.x / (z * z)), jy = vec3(0.0, focal.y / z, focal.y * cam.y / (z * z));
    if (isOrtho) { jx = vec3(focal.x, 0.0, 0.0); jy = vec3(0.0, focal.y, 0.0); }
    vec3 px = jx * M, py = jy * M;
    float A = dot(px, V * px), B = dot(px, V * py), C = dot(py, V * py), det = max(A * C - B * B, 0.0);
    // 抗鋸齒：橢圓至少撐開到約一個像素，不透明度等比例降低，遠近看起來才一致
    A += 0.1; C += 0.1;
    float fade = sqrt(det / (A * C - B * B));
    float mid = 0.5 * (A + C), d = length(vec2(0.5 * (A - C), B));
    float l1 = mid + d, l2 = max(mid - d, 0.05);
    // 長軸方向：兩個等價的算式取不會大數相減的那個，否則長條的 splat 會隨誤差亂轉、畫面閃爍
    vec2 e = A >= C ? vec2(l1 - C, B) : vec2(B, l1 - A);
    e = d < 1e-6 * mid ? vec2(1.0, 0.0) : normalize(e);
    vP = position.xy * 3.0;
    vec2 off = e * vP.x * min(sqrt(l1), 1024.0) + vec2(-e.y, e.x) * vP.y * min(sqrt(l2), 1024.0);
    int q = int(a.w);
    vC = vec4(vec3(q & 255, (q >> 8) & 255, (q >> 16) & 255) / 255.0, c.z * fade);
    #ifndef SHADOW
      if (relight > 0.0) { // 棚內的燈照在這顆上的亮度，乘到線性顏色上（1.25：預設燈光下和影片差不多亮）；太亮時整體壓縮，不讓顏色偏白
        int w = textureSize(light, 0).x, i = int(id);
        vec3 lin = pow(vC.rgb, vec3(2.2)) * mix(vec3(1.0), texelFetch(light, ivec2(i % w, i / w), 0).rgb * 1.25, relight);
        float top = max(lin.r, max(lin.g, lin.b));
        if (top > 0.7) lin *= (0.7 + 0.3 * (1.0 - exp((0.7 - top) / 0.3))) / top;
        vC.rgb = pow(lin, vec3(1.0 / 2.2));
      }
    #endif
    vec4 clip = proj * cam;
    gl_Position = vec4(clip.xy / clip.w + off * 2.0 / size, 0.0, 1.0);
    #ifdef DEPTH
      vDist = z;
    #endif
    #ifdef SHADOW
      gl_Position.z = clip.z / clip.w;
      vCut = fract(sin(id * 12.9898) * 43758.5453 + seed); // 每顆每格的門檻不同，平均起來就是半透明的影子
      float p = projectionMatrix[2][2], q2 = projectionMatrix[3][2], near = q2 / (p - 1.0), far = q2 / (p + 1.0);
      vDist = (length(cam.xyz) - near) / (far - near); // 點光源存的是距離
    #endif
  }`;
const SHADOW_FS = /* glsl */`
  #include <packing>
  varying vec2 vP; varying vec4 vC; varying float vCut; varying float vDist;
  void main() {
    if (vC.a * exp(-0.5 * dot(vP, vP)) <= max(vCut, 0.02)) discard;
    #ifdef POINT
      gl_FragColor = packDepthToRGBA(clamp(vDist, 0.0, 1.0));
    #else
      gl_FragColor = packDepthToRGBA(gl_FragCoord.z);
    #endif
  }`;
const FS = /* glsl */`
  uniform float exposure; varying vec2 vP; varying vec4 vC;
  #ifdef DEPTH
    varying float vDist;
  #endif
  void main() {
    float r = dot(vP, vP); if (r > 9.0) discard;
    float a = vC.a * exp(-0.5 * r);
    #ifdef DEPTH
      gl_FragColor = vec4(vDist * a, vDist * vDist * a, 0.0, a); return;
    #endif
    vec3 c = vC.rgb;
    if (exposure != 1.0) c = pow(min(pow(c, vec3(2.2)) * exposure, 1.0), vec3(1.0 / 2.2));
    gl_FragColor = vec4(c * a, a);
  }`;

// 畫在顯影後的畫面上（splat 的顏色與混色都是在 sRGB 空間訓練的），不經過色調映射
export class SplatView {
  constructor({ data, n }) {
    this.n = n;
    this.anchor = new THREE.Object3D(); // 掛在掃描網格旁邊，跟著縮放旋轉
    const W = 3072, H = Math.ceil((n * 3) / W), t = new Float32Array(W * H * 4);
    this.pos = new Float32Array(n * 3);
    for (let i = 0; i < n; i++) {
      const b = i * STRIDE, o = i * 12;
      for (let k = 0; k < 3; k++) t[o + k] = this.pos[i * 3 + k] = data[b + k];
      const byte = (k) => Math.round(255 * sig(data[b + 10 + k]));
      t[o + 3] = byte(0) | (byte(1) << 8) | (byte(2) << 16); // 2^24 以內的整數，浮點存得下
      t.set([...covariance(data, b), sig(data[b + 14]), 0], o + 4);
    }
    this.tex = new THREE.DataTexture(t, W, H, THREE.RGBAFormat, THREE.FloatType);
    this.tex.needsUpdate = true;
    const g = new THREE.InstancedBufferGeometry();
    g.setAttribute('position', new THREE.Float32BufferAttribute([-1, -1, 0, 1, -1, 0, 1, 1, 0, -1, 1, 0], 3));
    g.setIndex([0, 1, 2, 0, 2, 3]);
    this.order = new THREE.InstancedBufferAttribute(new Float32Array(n), 1);
    this.order.setUsage(THREE.DynamicDrawUsage);
    g.setAttribute('id', this.order);
    g.instanceCount = n;
    this.mat = new THREE.ShaderMaterial({
      uniforms: { tex: { value: this.tex }, size: { value: new THREE.Vector2() }, focal: { value: new THREE.Vector2() }, mv: { value: new THREE.Matrix4() },
        proj: { value: null }, exposure: { value: 1 }, light: { value: null }, relight: { value: 0 } },
      vertexShader: VS, fragmentShader: FS, transparent: true, depthTest: false, depthWrite: false, toneMapped: false, side: THREE.DoubleSide,
      blending: THREE.CustomBlending, blendSrc: THREE.OneFactor, blendDst: THREE.OneMinusSrcAlphaFactor,
    });
    const mesh = new THREE.Mesh(g, this.mat);
    mesh.frustumCulled = false;
    this.scene = new THREE.Scene();
    this.scene.add(mesh);
    // 投影用的分身：主畫面不畫（頂點全在畫面外），只在陰影貼圖裡出現
    const dg = g.clone();
    dg.setAttribute('id', new THREE.InstancedBufferAttribute(Float32Array.from({ length: n }, (_, i) => i), 1));
    dg.instanceCount = n;
    this.seed = { value: 0 };
    this.heavy = n > 200000; // 太多顆時改由替身網格投影，否則每盞燈每格都要重畫一次全部
    const depth = (defines) => new THREE.ShaderMaterial({ defines: { SHADOW: 1, ...defines }, uniforms: { tex: { value: this.tex }, size: { value: new THREE.Vector2(1024, 1024) }, seed: this.seed }, vertexShader: VS, fragmentShader: SHADOW_FS });
    this.caster = new THREE.Mesh(dg, new THREE.ShaderMaterial({ vertexShader: 'void main() { gl_Position = vec4(0.0, 0.0, 2.0, 1.0); }', fragmentShader: 'void main() { discard; }', shadowSide: THREE.DoubleSide }));
    Object.assign(this.caster, { castShadow: true, frustumCulled: false, matrixAutoUpdate: false, customDepthMaterial: depth({}), customDistanceMaterial: depth({ POINT: 1 }) });
    // 底部高度：不透明度加權的最低 0.5%，不受零星的碎片影響
    const low = Array.from({ length: n }, (_, i) => { const b = i * STRIDE; return [data[b + 1] - Math.sqrt(t[i * 12 + 7]), sig(data[b + 14])]; }).sort((p, q) => p[0] - q[0]);
    let left = 0.005 * low.reduce((m, p) => m + p[1], 0);
    this.bottom = low.find((p) => (left -= p[1]) <= 0)[0];
    this.last = new THREE.Matrix4().set(...new Array(16).fill(0));
  }

  // 準備打光：每顆 splat 借用最近的網格表面的法線，當成一個點交給 three 的標準材質算亮度（含面光源、陰影、環境遮蔽），
  // 一顆寫進亮度貼圖的一格，多格平均由透明度混色完成
  lightBy(geo, floatBlend) {
    const { n, pos } = this, P = geo.attributes.position.array, N = geo.attributes.normal.array, nor = new Float32Array(n * 3), lift = new Float32Array(n * 3), cell = new Float32Array(n * 2);
    geo.computeBoundingBox();
    const box = geo.boundingBox, size = Math.max(...box.getSize(new THREE.Vector3()).toArray()), h = size / 48, grid = new Map();
    const key = (x, y, z) => (x + 512) * 1048576 + (y + 512) * 1024 + z + 512, at = (v) => Math.max(-500, Math.min(500, Math.floor(v / h)));
    for (let i = 0; i < P.length; i += 3) { const k = key(at(P[i]), at(P[i + 1]), at(P[i + 2])); if (!grid.has(k)) grid.set(k, []); grid.get(k).push(i); }
    const W = 1024, H = Math.ceil(n / W), c = box.getCenter(new THREE.Vector3()).toArray(), v = new THREE.Vector3();
    for (let i = 0; i < n; i++) {
      const o = i * 3, a = at(pos[o]), b = at(pos[o + 1]), d = at(pos[o + 2]);
      let best = (3 * h) ** 2, j = -1;
      for (let r = 0; r < 3 && j < 0; r++) for (let x = -r; x <= r; x++) for (let y = -r; y <= r; y++) for (let z = -r; z <= r; z++) {
        if (Math.max(Math.abs(x), Math.abs(y), Math.abs(z)) < r) continue;
        for (const q of grid.get(key(a + x, b + y, d + z)) || []) { const e = (P[q] - pos[o]) ** 2 + (P[q + 1] - pos[o + 1]) ** 2 + (P[q + 2] - pos[o + 2]) ** 2; if (e < best) { best = e; j = q; } }
      }
      if (j >= 0) v.set(N[j], N[j + 1], N[j + 2]); else v.set(pos[o] - c[0], pos[o + 1] - c[1], pos[o + 2] - c[2]); // 遠離表面的碎片：朝外
      v.normalize().toArray(nor, o);
      for (let k = 0; k < 3; k++) lift[o + k] = pos[o + k] + nor[o + k] * size * 0.015; // splat 有厚度，稍微抬高才不會被自己擋住
      cell[i * 2] = ((i % W) + 0.5) / W * 2 - 1; cell[i * 2 + 1] = (Math.floor(i / W) + 0.5) / H * 2 - 1;
    }
    const g = new THREE.BufferGeometry();
    g.setAttribute('position', new THREE.BufferAttribute(lift, 3));
    g.setAttribute('normal', new THREE.BufferAttribute(nor, 3));
    g.setAttribute('cell', new THREE.BufferAttribute(cell, 2));
    const m = new THREE.MeshStandardMaterial({ color: 0xffffff, roughness: 1, metalness: 0, transparent: true, depthTest: false, depthWrite: false });
    m.onBeforeCompile = (s) => { s.vertexShader = 'attribute vec2 cell;\n' + s.vertexShader.replace('#include <fog_vertex>', 'gl_Position = vec4( cell, 0.0, 1.0 ); gl_PointSize = 1.0;'); };
    this.lit = new THREE.Points(g, m);
    Object.assign(this.lit, { receiveShadow: true, frustumCulled: false, matrixAutoUpdate: false });
    this.lit.layers.set(LIGHT_LAYER);
    this.light = new THREE.WebGLRenderTarget(W, H, { type: floatBlend ? THREE.FloatType : THREE.HalfFloatType, minFilter: THREE.NearestFilter, magFilter: THREE.NearestFilter, depthBuffer: false });
    this.mat.uniforms.light.value = this.light.texture;
  }

  // 第 n 格的亮度併入平均。陰影貼圖沿用剛畫完的那一格
  shade(r, scene, camera, n) {
    const { lit, light } = this, { background } = scene, mask = camera.layers.mask, auto = r.shadowMap.autoUpdate, ac = r.autoClear;
    scene.traverse((o) => { if (o.isLight) o.layers.enable(LIGHT_LAYER); }); // three 只算與相機同層的燈
    lit.matrix.copy(this.anchor.matrixWorld);
    lit.material.opacity = 1 / (n + 1);
    scene.background = null; camera.layers.set(LIGHT_LAYER); r.shadowMap.autoUpdate = false; r.autoClear = n === 0;
    scene.add(lit);
    r.setRenderTarget(light);
    r.render(scene, camera);
    scene.remove(lit);
    scene.background = background; camera.layers.mask = mask; r.shadowMap.autoUpdate = auto; r.autoClear = ac;
  }

  // 由遠到近排序（計數排序，數萬顆只要幾毫秒）
  sort(mv) {
    if (mv.equals(this.last)) return;
    this.last.copy(mv);
    const e = mv.elements, { n, pos } = this, z = new Float32Array(n), B = 65536;
    let lo = Infinity, hi = -Infinity;
    for (let i = 0; i < n; i++) { const d = z[i] = e[2] * pos[i * 3] + e[6] * pos[i * 3 + 1] + e[10] * pos[i * 3 + 2]; if (d < lo) lo = d; if (d > hi) hi = d; }
    const k = (B - 1) / (hi - lo || 1), count = new Uint32Array(B + 1);
    for (let i = 0; i < n; i++) count[((z[i] - lo) * k | 0) + 1]++;
    for (let i = 0; i < B; i++) count[i + 1] += count[i];
    for (let i = 0; i < n; i++) this.order.array[count[(z[i] - lo) * k | 0]++] = i;
    this.order.needsUpdate = true;
  }

  render(r, camera, w, h) {
    const u = this.mat.uniforms, size = w ? u.size.value.set(w, h) : r.getDrawingBufferSize(u.size.value);
    this.anchor.updateWorldMatrix(true, false);
    u.mv.value.multiplyMatrices(camera.matrixWorldInverse, this.anchor.matrixWorld);
    u.proj.value = camera.projectionMatrix;
    u.focal.value.set(camera.projectionMatrix.elements[0] * size.x / 2, camera.projectionMatrix.elements[5] * size.y / 2);
    u.exposure.value = r.toneMappingExposure;
    this.sort(u.mv.value);
    const ac = r.autoClear;
    r.autoClear = false;
    r.render(this.scene, camera);
    r.autoClear = ac;
  }

  // 疊到線性浮點影像上（DNG 用）
  overLinear(r, camera, dst, w, h) {
    const rt = new THREE.WebGLRenderTarget(w, h), px = new Uint8Array(w * h * 4), old = r.getClearColor(new THREE.Color()), oa = r.getClearAlpha(), ex = r.toneMappingExposure;
    r.setRenderTarget(rt); r.setClearColor(0, 0); r.clear();
    r.toneMappingExposure = 1; // 曝光由 DNG 編碼時再乘
    this.render(r, camera, w, h);
    r.toneMappingExposure = ex;
    r.readRenderTargetPixels(rt, 0, 0, w, h, px);
    r.setRenderTarget(null); r.setClearColor(old, oa); rt.dispose();
    const c = new THREE.Color();
    for (let i = 0; i < px.length; i += 4) {
      const a = px[i + 3] / 255;
      if (!a) continue;
      c.setRGB(Math.min(1, px[i] / 255 / a), Math.min(1, px[i + 1] / 255 / a), Math.min(1, px[i + 2] / 255 / a), THREE.SRGBColorSpace);
      dst[i] = dst[i] * (1 - a) + c.r * a; dst[i + 1] = dst[i + 1] * (1 - a) + c.g * a; dst[i + 2] = dst[i + 2] * (1 - a) + c.b * a;
    }
  }

  dispose() {
    const c = this.caster;
    if (this.lit) for (const o of [this.lit.geometry, this.lit.material, this.light]) o.dispose();
    for (const o of [this.tex, this.mat, this.scene.children[0].geometry, c.geometry, c.material, c.customDepthMaterial, c.customDistanceMaterial]) o.dispose();
  }
}

// 從拍攝當時的相機看 splat 有多遠，用來重建網格。需要浮點混色，不支援時 make 傳回 null
export class SplatDepth {
  static make(renderer, model) { return renderer.extensions.has('EXT_float_blend') ? new SplatDepth(renderer, model) : null; }
  constructor(renderer, model) {
    this.r = renderer; this.view = new SplatView(model);
    this.view.mat.defines.DEPTH = 1;
    this.rt = new THREE.WebGLRenderTarget(1, 1, { type: THREE.FloatType, minFilter: THREE.NearestFilter, magFilter: THREE.NearestFilter });
    this.cam = new THREE.PerspectiveCamera();
  }

  // { w, h, z, px }：z 是各像素的深度（由上到下），看不到主體或前後混在一起的邊緣為 0；px 是縮小倍率
  of(v) {
    const { r, rt, cam, view } = this, px = 0.5, w = Math.ceil(v.w * px), h = Math.ceil(v.h * px), n = 0.01, f = 100;
    rt.setSize(w, h);
    cam.matrixAutoUpdate = cam.matrixWorldAutoUpdate = false;
    cam.matrixWorldInverse.set(...v.r, v.r0, ...v.u, v.u0, ...v.n.map((a) => -a), -v.d0, 0, 0, 0, 1);
    cam.projectionMatrix.set((2 * v.focal) / v.w, 0, 1 - (2 * v.cx) / v.w, 0, 0, (2 * v.focal) / v.h, (2 * v.cy) / v.h - 1, 0, 0, 0, -(f + n) / (f - n), (-2 * f * n) / (f - n), 0, 0, -1, 0);
    const old = r.getClearColor(new THREE.Color()), oa = r.getClearAlpha(), buf = new Float32Array(w * h * 4), z = new Float32Array(w * h);
    r.setRenderTarget(rt); r.setClearColor(0, 0); r.clear();
    view.render(r, cam, w, h);
    r.readRenderTargetPixels(rt, 0, 0, w, h, buf);
    r.setRenderTarget(null); r.setClearColor(old, oa);
    for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) {
      const i = ((h - 1 - y) * w + x) * 4, a = buf[i + 3];
      if (a < 0.6) continue;
      const d = buf[i] / a, s2 = buf[i + 1] / a - d * d;
      if (s2 < (0.03 * d) ** 2) z[y * w + x] = d - Math.sqrt(Math.max(s2, 0)); // 半透明疊起來的平均落在表面後方，補回來
    }
    return { w, h, z, px };
  }

  dispose() { this.view.dispose(); this.rt.dispose(); }
}
