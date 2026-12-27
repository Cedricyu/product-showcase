// 實景素材：從 Poly Haven（CC0）載入 360° 環境光、掃描材質與掃描物件，用到才下載，載過的留在記憶體。
import * as THREE from 'three';
import { RGBELoader } from 'three/addons/loaders/RGBELoader.js';
import { GLTFLoader } from 'three/addons/loaders/GLTFLoader.js';
import { MeshoptSimplifier } from 'meshoptimizer/simplifier';

const HOST = 'https://dl.polyhaven.org/file/ph-assets/';
const MAX_TRIS = 14000; // 掃描件動輒十萬面，每盞燈的影子都要重畫很多次；細節留給法線貼圖
const cache = new Map();
const once = (key, make) => {
  if (!cache.has(key)) cache.set(key, make().catch((err) => { cache.delete(key); throw err; })); // 失敗的不留，下次可以重試
  return cache.get(key);
};
// 模型檔寫的貼圖路徑在伺服器上不存在，實際放在 jpg 資料夾
const manager = new THREE.LoadingManager().setURLModifier((u) => u.replace(/\/gltf\/(\w+\/\w+)\/textures\//, '/jpg/$1/'));
const image = (url, srgb, wrap = true) => once(url, async () => {
  const t = await new THREE.TextureLoader().loadAsync(url);
  if (srgb) t.colorSpace = THREE.SRGBColorSpace;
  if (wrap) t.wrapS = t.wrapT = THREE.RepeatWrapping;
  t.anisotropy = 8;
  return t;
});

// 掃描材質：顏色、法線、arm（R 遮蔽、G 粗糙、B 金屬）
export const loadSurface = async (name) => {
  const [map, normalMap, arm] = await Promise.all([['diff', true], ['nor_gl'], ['arm']].map(([k, srgb]) => image(`${HOST}Textures/jpg/1k/${name}/${name}_${k}_1k.jpg`, srgb)));
  return { map, normalMap, aoMap: arm, roughnessMap: arm };
};

// 貼圖的平均顏色（線性）
export function meanColor({ image: img, userData }) {
  if (!userData.mean) {
    const cv = document.createElement('canvas'), ctx = cv.getContext('2d', { willReadFrequently: true });
    cv.width = cv.height = 16; ctx.imageSmoothingQuality = 'high'; ctx.drawImage(img, 0, 0, 16, 16);
    const d = ctx.getImageData(0, 0, 16, 16).data, c = new THREE.Color(), s = [0, 0, 0];
    for (let i = 0; i < d.length; i += 4) { c.setRGB(d[i] / 255, d[i + 1] / 255, d[i + 2] / 255, THREE.SRGBColorSpace).toArray().forEach((v, k) => { s[k] += v / 256; }); }
    userData.mean = s;
  }
  return userData.mean;
}

// 360° 全景。太陽比天空亮上萬倍，而且它的影子畫不出來，所以把亮度壓在平均的 6 倍以內，主光交給棚燈。
// gain：乘上去之後平均亮度為 1；sun：最亮處的方位（從 +z 往 +x 量），用來轉到跟主燈同一側。
// ground：畫面裡地面（俯角 8–35 度）的平均顏色，用來讓前景的地面接得上
const recent = []; // 一張全景解開後數十 MB，只留最近 3 張
export const loadPanorama = (name, res) => once(`${name}@${res}`, async () => {
  const tex = await new RGBELoader().loadAsync(`${HOST}HDRIs/hdr/${res}/${name}_${res}.hdr`);
  const { data, width: w, height: h } = tex.image, half = THREE.DataUtils.fromHalfFloat, lum = (i) => 0.21 * half(data[i]) + 0.72 * half(data[i + 1]) + 0.07 * half(data[i + 2]);
  let sum = 0, area = 0, top = 0, sun = 0;
  for (let y = 2; y < h; y += 5) { const k = Math.sin(((y + 0.5) / h) * Math.PI); for (let x = 0; x < w; x += 5) {
    const l = lum((y * w + x) * 4);
    sum += Math.min(l, 8) * k; area += k;
    if (l > top) { top = l; sun = Math.PI / 2 - ((x / w - 0.5) * Math.PI * 2); }
  } }
  const ground = [0, 0, 0]; let n = 0; // 第 0 列是最下面
  for (let y = Math.round(h * 0.306); y < h * 0.456; y += 4) for (let x = 0; x < w; x += 7) { for (let k = 0; k < 3; k++) ground[k] += Math.min(8, half(data[(y * w + x) * 4 + k])); n++; }
  const mean = sum / area, cap = THREE.DataUtils.toHalfFloat(mean * 6);
  for (let i = 0; i < data.length; i++) if (i % 4 !== 3 && data[i] > cap) data[i] = cap; // 正的半精度浮點可以直接比大小
  tex.mapping = THREE.EquirectangularReflectionMapping;
  tex.needsUpdate = true;
  recent.push([`${name}@${res}`, tex]);
  if (recent.length > 3) { const [key, old] = recent.shift(); cache.delete(key); old.dispose(); }
  return { tex, gain: 1 / mean, sun, ground: ground.map((v) => v / n / mean) };
});

// 掃描物件。檔案裡常有好幾株／好幾顆排在一起：拆成各自的款式，底部置中在原點。
// whole：整個檔案是一件（盆栽）。alpha：葉片的透明遮罩另外存一張圖
export const loadModel = (name, { whole = false, alpha } = {}) => once(`model:${name}`, async () => {
  const [gltf, mask] = await Promise.all([
    new GLTFLoader(manager).loadAsync(`${HOST}Models/gltf/1k/${name}/${name}_1k.gltf`),
    alpha && image(`${HOST}Models/jpg/1k/${name}/${alpha}_1k.jpg`, false, false), MeshoptSimplifier.ready]);
  if (mask && mask.flipY) { mask.flipY = false; mask.needsUpdate = true; }
  const pieces = [];
  gltf.scene.updateMatrixWorld(true);
  gltf.scene.traverse((o) => {
    if (!o.isMesh) return;
    const m = o.material, leaf = m.alphaTest > 0 || (alpha && !whole);
    if (leaf && mask) { m.alphaMap = mask; m.alphaTest = 0.45; }
    m.transparent = false;
    m.side = leaf ? THREE.DoubleSide : THREE.FrontSide;
    m.userData.leaf = leaf;
    pieces.push({ geometry: simplify(o.geometry.applyMatrix4(o.matrixWorld), leaf), material: m });
  });
  const variants = (whole ? [pieces] : pieces.map((p) => [p])).map((parts) => {
    const box = new THREE.Box3();
    for (const { geometry: g } of parts) { g.computeBoundingBox(); box.union(g.boundingBox); }
    const c = box.getCenter(new THREE.Vector3()), size = box.getSize(new THREE.Vector3());
    for (const { geometry: g } of parts) g.translate(-c.x, -box.min.y, -c.z);
    return { parts, size };
  });
  const big = Math.max(...variants.map((v) => v.size.length()));
  return variants.filter((v) => v.size.length() > big * 0.3); // 零碎的小片不要
});

function simplify(g, leaf) {
  const count = g.index.count;
  if (leaf || count <= MAX_TRIS * 3) return g; // 葉片各自不相連，減面會破掉
  const pos = new Float32Array(g.attributes.position.count * 3), v = new THREE.Vector3();
  for (let i = 0; i < pos.length / 3; i++) v.fromBufferAttribute(g.attributes.position, i).toArray(pos, i * 3);
  const src = new Uint32Array(g.index.array), target = MAX_TRIS * 3;
  const [idx] = MeshoptSimplifier.simplify(src, pos, 3, target, 0.05);
  if (!idx.length) return g;
  g.setIndex(new THREE.BufferAttribute(idx, 1));
  return g;
}
