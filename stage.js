// 展示台造型與佈景環境。實景佈景用 assets.js 載入的掃描素材擺出來；幾何佈景由程式產生。
// 同一個種子永遠擺得一樣。
import * as THREE from 'three';
import { mergeGeometries } from 'three/addons/utils/BufferGeometryUtils.js';
import { loadSurface, loadPanorama, loadModel, meanColor } from './assets.js';

const TAU = Math.PI * 2;
const BACK = 3.65; // 佈景的正後方（從 +z 往 +x 量），與預設鏡頭相對
const V3 = (...p) => new THREE.Vector3(...p);

function random(seed) { // mulberry32
  let a = seed >>> 0;
  const f = () => { a = (a + 0x6d2b79f5) | 0; let t = Math.imul(a ^ (a >>> 15), 1 | a); t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t; return ((t ^ (t >>> 14)) >>> 0) / 4294967296; };
  f.range = (lo, hi) => lo + (hi - lo) * f();
  f.pick = (list) => list[Math.floor(f() * list.length)];
  return f;
}
const hash = (x, y, z) => { let h = Math.imul(x, 374761393) ^ Math.imul(y, 668265263) ^ Math.imul(z, 1274126177); h = Math.imul(h ^ (h >>> 13), 1274126177); return ((h ^ (h >>> 16)) >>> 0) / 4294967296; };
function noise(x, y, z) { // 平滑的雜訊，-1 到 1
  const X = Math.floor(x), Y = Math.floor(y), Z = Math.floor(z), s = (t) => t * t * (3 - 2 * t), u = s(x - X), v = s(y - Y), w = s(z - Z), L = (a, b, t) => a + (b - a) * t;
  const row = (j, k) => L(hash(X, Y + j, Z + k), hash(X + 1, Y + j, Z + k), u);
  return 2 * L(L(row(0, 0), row(1, 0), v), L(row(0, 1), row(1, 1), v), w) - 1;
}

// 貼圖座標以實際尺寸計（tile：一張貼圖鋪幾公尺）：朝上的面由上往下貼，側面繞著中軸貼。g 要是不共用頂點的
function surfaceUV(g, tile, around = 0) {
  const p = g.attributes.position, uv = new Float32Array(p.count * 2), a = V3(), b = V3(), c = V3(), n = V3();
  for (let i = 0; i < p.count; i += 3) {
    a.fromBufferAttribute(p, i); b.fromBufferAttribute(p, i + 1); c.fromBufferAttribute(p, i + 2);
    n.crossVectors(b.clone().sub(a), c.clone().sub(a)).normalize();
    const flat = Math.abs(n.y) > 0.7, first = Math.atan2(a.x + b.x + c.x, a.z + b.z + c.z);
    [a, b, c].forEach((v, k) => {
      let u = v.x, w = v.z;
      if (!flat) { w = v.y; if (around) { let t = Math.atan2(v.x, v.z); if (t - first > Math.PI) t -= TAU; if (first - t > Math.PI) t += TAU; u = t * around; } else if (Math.abs(n.x) > Math.abs(n.z)) u = v.z; }
      uv[(i + k) * 2] = u / tile; uv[(i + k) * 2 + 1] = w / tile;
    });
  }
  g.setAttribute('uv', new THREE.BufferAttribute(uv, 2));
  return g;
}

// ---------- 展示台 ----------
function lathe(r, height, bevel) {
  const pts = [[0, -height], [r, -height], [r, -height], [r, -bevel]];
  for (let i = 0; i <= 6; i++) { const a = (i / 6) * Math.PI / 2; pts.push([r - bevel + bevel * Math.cos(a), -bevel + bevel * Math.sin(a)]); }
  pts.push([r - bevel, 0], [0, 0]);
  return new THREE.LatheGeometry(pts.map((p) => new THREE.Vector2(...p)), 96);
}
// 圓角多邊形柱
function prism(corners, height, b, c) {
  const s = new THREE.Shape(), n = corners.length, to = (p, q) => { const d = Math.hypot(q[0] - p[0], q[1] - p[1]), t = Math.min(0.45, c / d); return [p[0] + (q[0] - p[0]) * t, p[1] + (q[1] - p[1]) * t]; };
  corners.forEach((p, i) => {
    const a = to(p, corners[(i + n - 1) % n]), z = to(p, corners[(i + 1) % n]);
    if (i) s.lineTo(...a); else s.moveTo(...a);
    s.quadraticCurveTo(...p, ...z);
  });
  s.closePath();
  return new THREE.ExtrudeGeometry(s, { depth: height - 2 * b, bevelSize: b, bevelThickness: b, bevelSegments: 5, curveSegments: 8 }).rotateX(-Math.PI / 2).translate(0, b - height, 0);
}
const polygon = (n, r, turn = 0) => Array.from({ length: n }, (_, i) => [r * Math.cos((i / n) * TAU + turn), r * Math.sin((i / n) * TAU + turn)]);
// 由中心往外、再往下繞的一圈圈頂點：頂面平、側面照 side(角度, 0 上緣→1 底部) 給的半徑。頂面與側面各一組材質
function slab(height, side, tops, downs, tile, topTile = tile) {
  const N = 192, rings = [], pos = [], uv = [], idx = [], W = N + 1;
  for (let i = 0; i <= tops; i++) rings.push([i / tops, 0]);
  for (let i = 0; i <= downs; i++) rings.push([1, (i / downs) ** 1.3, true]); // 上緣重複一圈，頂面與側面的貼圖才分得開
  const girth = side(0, 0);
  for (const [k, d, wall] of rings) for (let j = 0; j <= N; j++) {
    const a = (j % N) / N * TAU, r = side(a, d) * k, x = r * Math.sin(a), z = r * Math.cos(a);
    pos.push(x, -d * height, z);
    if (wall) uv.push((j / N) * Math.round((TAU * girth) / tile), (-d * height) / tile); else uv.push(x / topTile + 0.5, z / topTile + 0.5);
  }
  for (let i = 0; i < rings.length - 1; i++) if (i !== tops) for (let j = 0; j < N; j++) { const a = i * W + j, b = a + W; idx.push(a, b, a + 1, b, b + 1, a + 1); }
  const g = new THREE.BufferGeometry();
  g.setAttribute('position', new THREE.Float32BufferAttribute(pos, 3));
  g.setAttribute('uv', new THREE.Float32BufferAttribute(uv, 2));
  g.setIndex(idx);
  g.computeVertexNormals();
  const n = g.attributes.normal, v = V3(), q = V3(); // 接縫兩側的法線要一致
  for (let i = tops + 1; i < rings.length; i++) { v.fromBufferAttribute(n, i * W).add(q.fromBufferAttribute(n, i * W + N)).normalize(); n.setXYZ(i * W, v.x, v.y, v.z); n.setXYZ(i * W + N, v.x, v.y, v.z); }
  for (let i = 0; i < (tops + 1) * W; i++) n.setXYZ(i, 0, 1, 0);
  g.addGroup(0, tops * N * 6, 0); g.addGroup(tops * N * 6, Infinity, 1);
  return g;
}

// 頂面固定在 y = 0，往下長
export function standGeometry({ shape, size, height }) {
  const r = size / 2, b = Math.min(0.025, height / 3), tile = 1.1; // b：邊緣倒角，才會有一圈高光
  const finish = (g, around) => surfaceUV(g.index ? g.toNonIndexed() : g, tile, around);
  if (shape === 'square') return finish(prism(polygon(4, (r - b) * Math.SQRT2, Math.PI / 4), height, b, 0.06));
  if (shape === 'hex') return finish(prism(polygon(6, r - b), height, b, 0.04));
  if (shape === 'tier') { // 兩層：上層放商品
    const h = height / 2, e = Math.min(0.025, h / 3);
    return finish(mergeGeometries([lathe(r * 0.72, h, e), lathe(r, h, e).translate(0, -h, 0)]), r);
  }
  if (shape === 'rock') {
    // 16 個角、角與角之間接近直線，像敲下來的石塊；上緣磨圓，往下漸寬
    const K = 16, A = TAU / K, at = (i, d) => { const a = (i % K) * A, x = Math.cos(a), z = Math.sin(a); return r * (0.9 + 0.12 * noise(x * 1.6 + 9, z * 1.6, 3) + 0.05 * noise(x * 7, 5, z * 7)) * (1 + 0.08 * Math.sqrt(d) + 0.05 * (1 + noise(x * 4, d * 3, z * 4)) * d); };
    return slab(height, (a, d) => {
      const i = Math.floor(a / A + 1e-6), t = a - i * A, p = at(i, d), q = at(i + 1, d), x = Math.cos(a), z = Math.sin(a), y = d * height;
      const chord = (p * q * Math.sin(A)) / (p * Math.sin(t) + q * Math.sin(A - t)), edge = Math.max(0, 1 - y / 0.035);
      return chord * (1 + 0.012 * noise(x * 14, y * 14, z * 14) + 0.006 * noise(x * 40, y * 30, z * 40)) - 0.02 * edge * edge;
    }, 12, 36, 0.9);
  }
  if (shape === 'wood') { // 原木切片
    const wob = (a) => 1 + 0.03 * noise(Math.cos(a) * 1.4, Math.sin(a) * 1.4, 7) + 0.008 * noise(Math.cos(a) * 9, Math.sin(a) * 9, 2);
    return slab(height, (a, d) => r * wob(a) * (1 + 0.008 * noise(Math.cos(a) * 30, d * height * 6, Math.sin(a) * 30)) - 0.012 * Math.max(0, 1 - (d * height) / 0.02) ** 2, 12, 24, 0.7, size * 1.04);
  }
  return finish(lathe(r, height, b), r);
}

// 原木切面：年輪、放射狀裂紋、鋸痕，全部算出來的
let rings = null;
export function woodRings() {
  if (rings) return rings;
  const S = 1024, cv = document.createElement('canvas'), ctx = cv.getContext('2d'), img = (cv.width = cv.height = S, ctx.createImageData(S, S));
  const cracks = Array.from({ length: 9 }, (_, i) => [hash(i, 1, 2) * TAU - Math.PI, 0.15 + 0.5 * hash(i, 5, 2), 0.004 + 0.006 * hash(i, 9, 1)]);
  for (let y = 0; y < S; y++) for (let x = 0; x < S; x++) {
    const u = (x / S - 0.5) * 2, v = (y / S - 0.5) * 2, a = Math.atan2(v, u), k = Math.hypot(u, v) * (1 + 0.06 * noise(u * 1.3, v * 1.3, 4)) + 0.008 * noise(u * 9, v * 9, 1);
    const t = k * 34 + 2.2 * noise(k * 7, 3, 8), f = t - Math.floor(t), late = f ** 4 * (0.45 + 0.4 * hash(Math.floor(t), 3, 1)); // 每一圈由淺到深再突然變淺
    const heart = 1 - smooth(0.25, 0.75, k + 0.08 * noise(u * 3, v * 3, 2)), grain = noise(a * 60, k * 12, 1) * 0.05 + noise(u * 150, v * 6, 2) * 0.05 + noise(u * 3, v * 3, 9) * 0.07;
    let l = 1 + grain - late * 0.42 - heart * 0.2 - 0.25 * smooth(0.9, 1, k);
    for (const [ang, from, wide] of cracks) { let d = Math.abs(a - ang + 0.05 * noise(k * 6, ang, 1)); if (d > Math.PI) d = TAU - d; if (k > from && d * k < wide * (k - from) * 3) l *= 0.35; }
    const o = (y * S + x) * 4;
    img.data[o] = 203 * l; img.data[o + 1] = (160 - heart * 14) * l; img.data[o + 2] = (112 - heart * 18) * l; img.data[o + 3] = 255;
  }
  ctx.putImageData(img, 0, 0);
  rings = new THREE.CanvasTexture(cv); rings.colorSpace = THREE.SRGBColorSpace; rings.anisotropy = 8;
  return rings;
}
export const SURFACES = { concrete_floor_worn_001: 'Concrete', white_plaster_02: 'Plaster', rock_boulder_dry: 'Rock', sandstone_cracks: 'Sandstone', oak_veneer_01: 'Oak', wood_table_001: 'Dark wood' };

// ---------- 佈景 ----------
// 實景：天空（全景）、地面、展示台 [造型, 材質]、物件。
// 物件：[檔名, 數量, 最長邊下限, 上限, 離展示台最近, 最遠, 往兩側的角度, 選項]
const FERN = { alpha: 'fern_02_alpha' }, POT = { whole: true, alpha: 'potted_plant_02_leaves_alpha' };
const SCENES = {
  forest: { name: 'Forest', skies: ['mossy_forest', 'misty_pines'], grounds: ['forrest_ground_01', 'brown_mud_leaves_01'], relief: 0.12, stands: [['wood'], ['rock', 'rock_boulder_dry']],
    props: [['rock_moss_set_01', 6, 0.5, 1.3, 0.25, 2.2, 1.45], ['fern_02', 14, 0.5, 0.95, 0.1, 2.2, 1.6, FERN], ['shrub_sorrel_01', 40, 0.12, 0.24, 0.04, 1.4, 2.6, { alpha: 'shrub_sorrel_01_alpha' }], ['rock_moss_set_01', 9, 0.08, 0.22, 0.05, 1.6, 2.4]] },
  meadow: { name: 'Meadow', skies: ['meadow_2', 'lilienstein', 'autumn_park'], grounds: ['leafy_grass'], relief: 0.1, stands: [['wood'], ['rock', 'rock_boulder_dry'], ['round', 'white_plaster_02']],
    props: [['rock_moss_set_02', 4, 0.4, 0.9, 0.35, 2.2, 1.45], ['flower_gazania', 34, 0.16, 0.34, 0.05, 1.9, 2.4, { alpha: 'flower_gazania_alpha' }], ['shrub_03', 16, 0.35, 0.7, 0.3, 2.3, 1.5, { alpha: 'shrub_03_alpha' }], ['shrub_sorrel_01', 40, 0.1, 0.22, 0.04, 1.6, 2.6, { alpha: 'shrub_sorrel_01_alpha' }]] },
  desert: { name: 'Desert', skies: ['goegap', 'klippad_dawn_2', 'rogland_overcast'], grounds: ['sandy_gravel_02', 'gravelly_sand'], relief: 0.16, stands: [['rock', 'sandstone_cracks'], ['round', 'sandstone_cracks']],
    props: [['namaqualand_boulder_03', 3, 0.7, 1.4, 0.35, 2.2, 1.35], ['namaqualand_boulder_05', 5, 0.35, 0.9, 0.2, 2, 1.5], ['namaqualand_boulder_05', 16, 0.05, 0.16, 0.05, 2, 2.5], ['shrub_03', 8, 0.3, 0.55, 0.2, 2.2, 1.5, { alpha: 'shrub_03_alpha' }]] },
  coast: { name: 'Coast', skies: ['spiaggia_di_mondello', 'fish_hoek_beach', 'umhlanga_sunrise'], grounds: ['coast_sand_01', 'aerial_beach_01'], relief: 0.07, stands: [['rock', 'rock_boulder_dry'], ['round', 'white_plaster_02'], ['square', 'oak_veneer_01']],
    props: [['boulder_01', 4, 0.5, 1.2, 0.35, 2.2, 1.35], ['boulder_01', 9, 0.06, 0.2, 0.05, 1.8, 2.4], ['dry_branches_medium_01', 4, 0.5, 0.9, 0.15, 1.6, 1.8], ['lambis_shell', 6, 0.1, 0.17, 0.05, 0.9, 2.2]] },
  snow: { name: 'Snow', skies: ['snowy_forest_path_01', 'snowy_park_01', 'snowy_hillside'], grounds: ['snow_02'], relief: 0.16, stands: [['rock', 'rock_boulder_dry'], ['wood'], ['round', 'concrete_floor_worn_001']],
    props: [['boulder_01', 5, 0.4, 1.1, 0.3, 2.2, 1.4], ['dry_branches_medium_01', 6, 0.5, 1, 0.15, 1.8, 1.7], ['boulder_01', 8, 0.06, 0.18, 0.05, 1.8, 2.4]] },
  room: { name: 'Interior', skies: ['wooden_lounge', 'large_corridor', 'cayley_interior'], grounds: ['wood_floor', 'laminate_floor_02'], relief: 0, smooth: true, stands: [['round', 'concrete_floor_worn_001'], ['tier', 'white_plaster_02'], ['square', 'oak_veneer_01'], ['hex', 'wood_table_001']],
    props: [['potted_plant_02', 3, 0.8, 1.15, 0.3, 1.2, 1.5, POT]] },
};
const PALETTES = [
    ['#f0d9d0', '#fbf3ee', '#efd3c8', ['#e8a598', '#f5e3d8', '#c97b6b', '#f3c9b5']],
    ['#cfdcea', '#f4f7fa', '#c5d5e6', ['#7fa3c7', '#e9eff5', '#f2c57c', '#a9c3dc']],
    ['#d8e0cf', '#f6f5ec', '#ccd8c0', ['#8fa87a', '#f1ead6', '#d9a066', '#b7c8a4']],
    ['#ddd3ea', '#f7f3fb', '#d3c6e4', ['#a48cc9', '#f2e6f3', '#f0b6b0', '#c5b3de']],
    ['#2f3440', '#4a5162', '#2b303b', ['#5f6a82', '#c9a26a', '#3d4454', '#8892a8']]];
export const themeNames = [...Object.entries(SCENES).map(([id, t]) => [id, t.name]), ['shapes', 'Geometric shapes']];

// 種子決定的內容。sky 沒有 = 純色背景
export function designOf(theme, seed) {
  const rnd = random(seed), height = rnd.pick([0.15, 0.2, 0.3]);
  if (theme === 'shapes') {
    const [bg, color, tint, colors] = rnd.pick(PALETTES);
    return { bg, color, tint, colors, shape: rnd.pick(['round', 'tier', 'hex', 'square']), surface: '', height, ground: 'beige_wall_001' };
  }
  const t = SCENES[theme], [shape, surface = ''] = rnd.pick(t.stands);
  return { sky: rnd.pick(t.skies), ground: rnd.pick(t.grounds), shape, surface, color: '#ffffff', height, turn: rnd.range(-0.4, 0.4) };
}

// 載入一組佈景要用的素材。res：全景解析度。progress(完成數, 總數)
export async function loadScenery(theme, design, res, progress) {
  const stand = design.shape === 'wood' ? 'bark_brown_02' : design.surface;
  const jobs = [loadSurface(design.ground), design.sky && loadPanorama(design.sky, res), ...(SCENES[theme]?.props || []).map(([name, , , , , , , opt]) => loadModel(name, opt)), stand && loadSurface(stand)];
  let done = 0;
  const [ground, sky, ...models] = await Promise.all(jobs.map(async (j) => { const r = await j; progress(++done, jobs.length); return r; }));
  return { ground, sky, models };
}

// 收集零件，最後併成一個網格，一次就畫完
class Parts {
  constructor() { this.list = []; }
  add(geo, color, { at = [0, 0, 0], turn = [0, 0, 0], scale = 1, vary } = {}) {
    const g = geo.index ? geo.toNonIndexed() : geo;
    g.applyMatrix4(new THREE.Matrix4().compose(V3(...at), new THREE.Quaternion().setFromEuler(new THREE.Euler(...turn, 'YXZ')), Array.isArray(scale) ? V3(...scale) : V3(scale, scale, scale)));
    const p = g.attributes.position, c = new THREE.Color(color), col = new Float32Array(p.count * 3);
    for (let i = 0; i < p.count; i++) { const k = vary ? vary(p.getX(i), p.getY(i), p.getZ(i)) : 1; col[i * 3] = c.r * k; col[i * 3 + 1] = c.g * k; col[i * 3 + 2] = c.b * k; }
    g.setAttribute('color', new THREE.BufferAttribute(col, 3));
    for (const k of Object.keys(g.attributes)) if (!['position', 'normal', 'color'].includes(k)) g.deleteAttribute(k);
    surfaceUV(g, 0.8);
    this.list.push(g);
  }
  merge() { const g = this.list.length ? mergeGeometries(this.list) : new THREE.BufferGeometry(); for (const p of this.list) p.dispose(); return g; }
}

function arch(w, h, thick, depth) {
  const s = new THREE.Shape(), r = w / 2, q = r - thick, up = h - r;
  s.moveTo(-r, 0); s.lineTo(-r, up); s.absarc(0, up, r, Math.PI, 0, true); s.lineTo(r, 0);
  if (thick < r) { s.lineTo(q, 0); s.lineTo(q, up); s.absarc(0, up, q, 0, Math.PI, false); s.lineTo(-q, 0); }
  s.closePath();
  return new THREE.ExtrudeGeometry(s, { depth, bevelSize: 0.012, bevelThickness: 0.012, bevelSegments: 3, curveSegments: 32 }).translate(0, 0.012, -depth / 2);
}

function shapes({ put, parts, rnd, colors, n, R }) {
  const c = () => rnd.pick(colors), face = (a) => a + Math.PI; // 正面朝中央
  const big = R + 0.75, w = rnd.range(1.3, 1.8), a0 = BACK + rnd.range(-0.15, 0.15);
  put.fixed(a0, big, w * 0.5, (at) => parts.add(arch(w, rnd.range(1.7, 2.3), rnd.pick([0.16, 0.24, 2]), 0.16), c(), { at, turn: [0, face(a0), 0] }));
  const kinds = [
    (at, a, s) => parts.add(lathe(s * 0.5, s * rnd.range(0.8, 2.6), 0.015).translate(0, 0, 0), c(), { at: [at[0], at[1] + s, at[2]], scale: [1, 1, 1] }),
    (at, a, s) => parts.add(new THREE.SphereGeometry(s * 0.5, 40, 28), c(), { at: [at[0], at[1] + s * 0.5, at[2]] }),
    (at, a, s) => parts.add(prism(polygon(4, s * 0.6, Math.PI / 4), s, 0.015, 0.03), c(), { at: [at[0], at[1] + s, at[2]], turn: [0, a + rnd.range(-0.5, 0.5), 0] }),
    (at, a, s) => parts.add(new THREE.ConeGeometry(s * 0.45, s * 1.3, 48), c(), { at: [at[0], at[1] + s * 0.65, at[2]] }),
    (at, a, s) => parts.add(new THREE.TorusGeometry(s * 0.5, s * 0.14, 20, 56), c(), { at: [at[0], at[1] + s * 0.64, at[2]], turn: [0, a + rnd.range(-0.5, 0.5), 0] }),
    (at, a, s) => { for (let i = 0; i < 3; i++) parts.add(prism([[-s * 0.6, -s * (0.45 - i * 0.3)], [s * 0.6, -s * (0.45 - i * 0.3)], [s * 0.6, s * 0.45], [-s * 0.6, s * 0.45]], s * 0.28, 0.01, 0.01), colors[i % 2], { at: [at[0], at[1] + s * 0.28 * (i + 1), at[2]], turn: [0, a + Math.PI, 0] }); },
    (at, a, s) => parts.add(arch(s * 1.3, s * 1.5, s * 0.22, s * 0.3), c(), { at, turn: [0, face(a), 0] }),
  ];
  for (let i = 0; i < 9 * n; i++) { const s = rnd.range(0.25, 0.6), k = rnd.pick(kinds); put(s * 0.75, 0.25, 1.7, 1.45, (at, a) => k(at, a, s)); }
  for (let i = 0; i < 6 * n; i++) { const s = rnd.range(0.06, 0.13); put(s, 0.12, 0.9, 2.2, (at) => parts.add(new THREE.SphereGeometry(s, 28, 20), c(), { at: [at[0], at[1] + s, at[2]] })); }
}

const smooth = (a, b, x) => { const t = Math.min(1, Math.max(0, (x - a) / (b - a))); return t * t * (3 - 2 * t); };

// 傳回 { land, things, dispose }。地面中心在原點、y = 0；半徑 R 以內留給展示台。amount：物件多寡（1 = 標準）
export function buildScenery({ theme, seed, amount, R, design, assets }) {
  const rnd = random(seed ^ 0x5bd1e995), scene = SCENES[theme], used = [], things = new THREE.Group(), o = seed % 97, relief = scene?.relief || 0;
  const height = (x, z) => relief * smooth(R + 0.05, R + 1.3, Math.hypot(x, z)) * (noise(x * 0.8 + o, 0, z * 0.8) + 0.25 * noise(x * 2.6, o, z * 2.6)); // 展示台周圍是平的
  // 在展示台外圍找一個不重疊的位置：half 是正後方往兩側的角度，大的東西只放後面才不會擋鏡頭
  const put = (size, near, far, half, make) => {
    for (let t = 0; t < 14; t++) {
      const a = BACK + rnd.range(-half, half), d = R + near + size + (far - near) * rnd(), x = Math.sin(a) * d, z = Math.cos(a) * d;
      if (used.some((u) => Math.hypot(u[0] - x, u[1] - z) < (u[2] + size) * 0.85)) continue;
      used.push([x, z, size]); make([x, height(x, z), z], a);
      return;
    }
  };
  put.fixed = (a, d, size, make) => { const x = Math.sin(a) * d, z = Math.cos(a) * d; used.push([x, z, size * 0.5]); make([x, height(x, z), z]); };

  const own = []; // 這次才產生、換掉時要釋放的；掃描素材留在快取裡
  if (scene) {
    const spots = new Map(), e = new THREE.Euler(), q = new THREE.Quaternion();
    scene.props.forEach(([, count, lo, hi, near, far, half], i) => {
      for (let j = 0; j < Math.round(count * amount); j++) {
        const v = rnd.pick(assets.models[i]), size = rnd.range(lo, hi), s = size / Math.max(v.size.x, v.size.y, v.size.z), foot = (Math.max(v.size.x, v.size.z) * s) / 2, leaf = v.parts.some((p) => p.material.userData.leaf);
        put(leaf ? foot * 0.6 : foot, near, far, half, ([x, y, z]) => {
          const tilt = leaf || !relief ? 0 : 0.12;
          q.setFromEuler(e.set(rnd.range(-tilt, tilt), rnd() * TAU, rnd.range(-tilt, tilt)));
          if (!spots.has(v)) spots.set(v, []);
          spots.get(v).push(new THREE.Matrix4().compose(V3(x, y - (leaf || !relief ? 0 : v.size.y * s * 0.14), z), q, V3(s, s, s))); // 石頭埋一點進地裡
        });
      }
    });
    for (const [v, list] of spots) for (const { geometry, material } of v.parts) {
      const m = new THREE.InstancedMesh(geometry, material, list.length);
      list.forEach((x, i) => m.setMatrixAt(i, x));
      m.frustumCulled = false;
      things.add(m); own.push(m);
    }
  } else {
    const parts = new Parts();
    shapes({ put, parts, rnd, colors: design.colors, n: amount, R });
    const m = new THREE.Mesh(parts.merge(), new THREE.MeshStandardMaterial({ vertexColors: true, roughness: 0.85, normalMap: assets.ground.normalMap, side: THREE.DoubleSide }));
    things.add(m); own.push(m.geometry, m.material);
  }

  // 地面往外漸漸透明，融進背景
  const A = 160, N = 120, far = R + (scene ? 9 : 6), tile = scene ? 1.9 : 0.8, pos = [], col = [], uv = [], idx = [], c = new THREE.Color(design.tint || '#ffffff');
  // 全景裡的地面有多亮、什麼顏色，前景的地面就往那邊靠：近處只靠一點，遠處完全一致（0.5 是背景亮度，0.3 約是地面受到的光）
  const albedo = scene && meanColor(assets.ground.map), aim = scene ? assets.sky.ground.map((v, k) => Math.min(3, Math.max(0.3, (v * 0.5) / 0.3 / Math.max(0.02, albedo[k])))) : [1, 1, 1];
  for (let i = 0; i <= N; i++) for (let j = 0; j <= A; j++) {
    const d = far * (i / N) ** 1.5, a = (j / A) * TAU, x = Math.sin(a) * d, z = Math.cos(a) * d, mix = 0.25 + 0.75 * smooth(R + 0.4, R + 4, d), k = (scene && relief ? 1 + 0.16 * noise(x * 0.9, o, z * 0.9) + 0.08 * noise(x * 3, o, z * 3) : 1); // 深淺不一，看不出貼圖重複
    pos.push(x, height(x, z), z); uv.push(x / tile, z / tile); col.push(c.r * k * (1 + (aim[0] - 1) * mix), c.g * k * (1 + (aim[1] - 1) * mix), c.b * k * (1 + (aim[2] - 1) * mix), 1 - smooth(R + (scene ? 2.6 : 2.2), far, d));
    if (i < N && j < A) { const p = i * (A + 1) + j, b = p + A + 1; idx.push(p, b, p + 1, b, b + 1, p + 1); }
  }
  const g = new THREE.BufferGeometry();
  g.setAttribute('position', new THREE.Float32BufferAttribute(pos, 3));
  g.setAttribute('uv', new THREE.Float32BufferAttribute(uv, 2));
  g.setAttribute('color', new THREE.Float32BufferAttribute(col, 4));
  g.setIndex(idx); g.computeVertexNormals();
  const maps = scene ? assets.ground : { normalMap: assets.ground.normalMap };
  const land = new THREE.Mesh(g, new THREE.MeshStandardMaterial({ ...maps, vertexColors: true, transparent: true, roughness: scene ? 1 : 0.85 }));
  land.material.defines.STAGE = ''; // 吃「影子濃度」，見 studio.js
  land.userData.noShadow = true; land.receiveShadow = true;
  own.push(g, land.material);
  // 只寫深度的材質：splat 疊上來時要被佈景擋住，葉片要照遮罩鏤空
  for (const m of things.children) { m.userData.depth = new THREE.MeshBasicMaterial({ colorWrite: false, side: m.material.side, alphaMap: m.material.alphaMap, alphaTest: m.material.alphaTest }); own.push(m.userData.depth); }
  return { land, things, dispose: () => own.forEach((x) => x.dispose()) };
}
