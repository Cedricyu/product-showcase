import * as THREE from 'three';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';
import { TransformControls } from 'three/addons/controls/TransformControls.js';
import { RectAreaLightUniformsLib } from 'three/addons/lights/RectAreaLightUniformsLib.js';
import { scanVideo, buildMesh, drawMaskSheet, viewsOf, setMask, vote, surfaceOf } from './scan.js';
import { StudioRenderer, gradientEnvironment, SAMPLES } from './studio.js';
import { trainSplat, SplatView, canTrain, cutSubject, cutBelow, baseHeight, modelBox, silhouette, SplatDepth, readSplat, orient, densityVolume, toPly } from './splat.js';

RectAreaLightUniformsLib.init();

// ---------- 基本場景 ----------
const viewport = document.getElementById('viewport');
const statusEl = document.getElementById('status');

const renderer = new THREE.WebGLRenderer({ antialias: true, preserveDrawingBuffer: true });
renderer.toneMapping = THREE.ACESFilmicToneMapping;
renderer.toneMappingExposure = 1;
viewport.appendChild(renderer.domElement);

const scene = new THREE.Scene();

// 柔和的漸層環境（攝影棚天光）
const envTex = gradientEnvironment(0xbfc8d6, 0x30343c);
scene.environment = envTex;
scene.environmentIntensity = 0.7;

// 固定的針孔相機：35mm 焦距（約 40° 視角）、無景深。
const FOCAL_LENGTH = 35;
const camera = new THREE.PerspectiveCamera(40, 1, 0.05, 100);
camera.position.set(1.8, 1.25, 3.2);

const controls = new OrbitControls(camera, renderer.domElement);
controls.target.set(0, 0.45, 0);
controls.maxPolarAngle = Math.PI * 0.5;
controls.minDistance = 0.6;
controls.maxDistance = 12;
controls.update();

// ---------- 展示台 ----------
// 台座頂面固定在 y = 0（商品落地的高度），往下長。地面是只接影子的透明圓盤，
// 其餘直接透出背景色，所以沒有地平線，背景顏色也不受打光影響。
const stage = new THREE.Group();
scene.add(stage);
const stand = { shape: 'round', size: 1.7, height: 0.3, bg: '#d9dade' };
const standMat = new THREE.MeshStandardMaterial({ color: 0xf1f1f3, roughness: 0.55, metalness: 0 });
standMat.defines.STAGE = ''; // 吃「影子濃度」，見 studio.js
const standMesh = new THREE.Mesh(new THREE.BufferGeometry(), standMat);
const floor = new THREE.Mesh(new THREE.CircleGeometry(8, 64).rotateX(-Math.PI / 2), new THREE.ShadowMaterial({ opacity: 0.3 }));
floor.userData.noShadow = true; // 自己不投影，只接影子
floor.receiveShadow = true;
stage.add(standMesh, floor);

function standGeometry({ shape, size, height }) {
  const r = size / 2, b = Math.min(0.025, height / 3); // b：邊緣倒角，才會有一圈高光
  if (shape === 'square') {
    const s = new THREE.Shape(), q = r - b, c = 0.06; // 圓角方形
    s.moveTo(-q + c, -q);
    s.lineTo(q - c, -q); s.absarc(q - c, -q + c, c, -Math.PI / 2, 0);
    s.lineTo(q, q - c); s.absarc(q - c, q - c, c, 0, Math.PI / 2);
    s.lineTo(-q + c, q); s.absarc(-q + c, q - c, c, Math.PI / 2, Math.PI);
    s.lineTo(-q, -q + c); s.absarc(-q + c, -q + c, c, Math.PI, Math.PI * 1.5);
    return new THREE.ExtrudeGeometry(s, { depth: height - 2 * b, bevelSize: b, bevelThickness: b, bevelSegments: 5, curveSegments: 10 })
      .rotateX(-Math.PI / 2).translate(0, b - height, 0);
  }
  const pts = [[0, -height], [r, -height], [r, -height], [r, -b]];
  for (let i = 0; i <= 6; i++) { const a = (i / 6) * Math.PI / 2; pts.push([r - b + b * Math.cos(a), -b + b * Math.sin(a)]); }
  pts.push([r - b, 0], [0, 0]);
  return new THREE.LatheGeometry(pts.map((p) => new THREE.Vector2(...p)), 96);
}

function buildStand() {
  standMesh.geometry.dispose();
  standMesh.visible = stand.shape !== 'none';
  if (standMesh.visible) standMesh.geometry = standGeometry(stand);
  floor.position.y = standMesh.visible ? -stand.height : 0;
}

function applyBackdrop() { // 上方略暗的同色漸層，比單一平色有空間感
  if (scene.background) scene.background.dispose();
  const c = new THREE.Color(stand.bg);
  scene.background = gradientEnvironment(c.clone().multiplyScalar(0.72), c, 1);
}
buildStand();
applyBackdrop();

// ---------- 商品 ----------
const productGroup = new THREE.Group();
scene.add(productGroup);

function disposeObject(root) {
  root.traverse((o) => {
    if (o.geometry) o.geometry.dispose();
    const mats = Array.isArray(o.material) ? o.material : o.material ? [o.material] : [];
    for (const m of mats) {
      for (const v of Object.values(m)) {
        if (v && v.isTexture) v.dispose();
      }
      m.dispose();
    }
  });
}

function setProduct(object3d) {
  for (const child of [...productGroup.children]) disposeObject(child);
  productGroup.clear();
  productGroup.add(object3d);
  productGroup.scale.setScalar(1);
  productGroup.rotation.set(0, 0, 0);
  document.getElementById('prodScale').value = 1;
  document.getElementById('prodRot').value = 0;
  document.getElementById('prodScaleV').textContent = '1.00';
  document.getElementById('prodRotV').textContent = '0°';
  studio.splat = null;
  upgradeMaterials(object3d);
  invalidate();
  showLoading(false);
  refreshMaterialUI();
}

// 載入的模型：自動置中、落地、縮放到 ~1.1 單位
function normalizeModel(root) {
  const box = new THREE.Box3().setFromObject(root);
  const size = box.getSize(new THREE.Vector3());
  const maxDim = Math.max(size.x, size.y, size.z) || 1;
  const s = 1.1 / maxDim;
  root.scale.setScalar(s);
  const box2 = new THREE.Box3().setFromObject(root);
  const center = box2.getCenter(new THREE.Vector3());
  root.position.x -= center.x;
  root.position.z -= center.z;
  root.position.y -= box2.min.y;
  return root;
}

// ---------- 渲染器（studio.js） ----------
const studio = new StudioRenderer(renderer, scene, camera);
const invalidate = () => studio.invalidate(); // 場景、燈光、材質、視角有變就呼叫

let scanBusy = false; // 3D 掃描計算中：讓出 GPU 與主執行緒

// 渲染模式狀態。必須宣告在這裡——UI 區塊在檔案中段就會呼叫
// syncRenderModeRows()，若宣告留在後面的渲染區塊會落入 TDZ 而拋錯。
const render2D = { mode: 'studio', bands: 4, outline: 0.012, outlineColor: '#141414' };

function showLoading(v) {
  document.getElementById('loading').style.display = v ? 'flex' : 'none';
}

controls.addEventListener('change', invalidate);


// ---------- 燈光系統 ----------
const AIM = new THREE.Vector3(0, 0.45, 0); // 打光目標點（商品中心附近）
const lights = [];
let lightSeq = 0;
let selected = null;

const TYPE_NAME = { softbox: '柔光箱', spot: '聚光燈', point: '點光源' };

// ---------- 燈光位置圖示與拖曳（獨立覆蓋層，不會出現在輸出照片） ----------
const overlayScene = new THREE.Scene();
const helpersGroup = new THREE.Group();
overlayScene.add(helpersGroup);
let showHelpers = true;

const aimLine = new THREE.Line(
  new THREE.BufferGeometry().setFromPoints([new THREE.Vector3(), new THREE.Vector3()]),
  new THREE.LineBasicMaterial({ color: 0x4f8cff, transparent: true, opacity: 0.4 })
);
aimLine.visible = false;
overlayScene.add(aimLine);

const tc = new TransformControls(camera, renderer.domElement);
tc.setMode('translate');
tc.setSize(0.7);
overlayScene.add(tc.isObject3D ? tc : tc.getHelper());
tc.addEventListener('dragging-changed', (e) => { controls.enabled = !e.value; });
tc.addEventListener('objectChange', () => {
  if (!selected) return;
  const h = helperMap.get(selected.id);
  if (!h) return;
  const rel = h.position.clone().sub(AIM);
  const len = Math.max(rel.length(), 1e-4);
  selected.distance = THREE.MathUtils.clamp(Math.round(len * 100) / 100, 0.3, 8);
  selected.elevation = THREE.MathUtils.clamp(
    Math.round(THREE.MathUtils.radToDeg(Math.asin(THREE.MathUtils.clamp(rel.y / len, -1, 1))) * 10) / 10, -5, 89);
  selected.azimuth = Math.round(THREE.MathUtils.radToDeg(Math.atan2(rel.x, rel.z)) * 10) / 10;
  applyLight(selected);
  studio.syncLights(lights);
  renderParams();
});

const helperMap = new Map(); // light id -> helper group

function makeHelper(def) {
  const g = new THREE.Group();
  g.userData.lightId = def.id;
  const core = new THREE.Group();
  if (def.type === 'softbox') {
    core.add(
      new THREE.Mesh(new THREE.PlaneGeometry(1, 1),
        new THREE.MeshBasicMaterial({ color: 0xffffff, transparent: true, opacity: 0.12, side: THREE.DoubleSide, depthWrite: false })),
      new THREE.LineSegments(new THREE.EdgesGeometry(new THREE.PlaneGeometry(1, 1)),
        new THREE.LineBasicMaterial({ color: 0xffcc66 }))
    );
  } else if (def.type === 'spot') {
    const cone = new THREE.Mesh(new THREE.ConeGeometry(0.09, 0.2, 16, 1, true),
      new THREE.MeshBasicMaterial({ color: 0xffcc66, wireframe: true }));
    cone.rotation.x = Math.PI / 2; // 錐尖朝向照射方向
    core.add(cone);
  } else {
    core.add(new THREE.Mesh(new THREE.SphereGeometry(0.07, 12, 8),
      new THREE.MeshBasicMaterial({ color: 0xffcc66, wireframe: true })));
  }
  g.add(core);
  g.userData.core = core;
  return g;
}

function recolorHelper(h, isSelected) {
  h.traverse((o) => {
    if (o.material && !o.material.transparent) o.material.color.set(isSelected ? 0x4f8cff : 0xffcc66);
  });
}

function syncHelpers() {
  for (const def of lights) {
    let h = helperMap.get(def.id);
    if (!h) {
      h = makeHelper(def);
      helperMap.set(def.id, h);
      helpersGroup.add(h);
    }
    h.position.copy(def.obj.position);
    h.lookAt(AIM);
    if (def.type === 'softbox') h.userData.core.scale.set(def.width, def.height, 1);
    recolorHelper(h, def === selected);
  }
  for (const [id, h] of helperMap) {
    if (!lights.some((l) => l.id === id)) {
      helpersGroup.remove(h);
      helperMap.delete(id);
    }
  }
  helpersGroup.visible = showHelpers;
  tc.enabled = showHelpers;
  const sel = selected && showHelpers ? helperMap.get(selected.id) : null;
  if (sel) {
    if (tc.object !== sel) tc.attach(sel);
    aimLine.geometry.setFromPoints([sel.position, AIM]);
    aimLine.visible = true;
  } else {
    tc.detach();
    aimLine.visible = false;
  }
}

// 點畫面上的燈光圖示可選取該燈
const raycaster = new THREE.Raycaster();
const pointerNdc = new THREE.Vector2();
let downAt = null;
renderer.domElement.addEventListener('pointerdown', (e) => { downAt = [e.clientX, e.clientY]; });
renderer.domElement.addEventListener('pointerup', (e) => {
  if (!downAt) return;
  const moved = (e.clientX - downAt[0]) ** 2 + (e.clientY - downAt[1]) ** 2 > 25;
  downAt = null;
  if (moved || tc.dragging) return;
  const rect = renderer.domElement.getBoundingClientRect();
  pointerNdc.set(((e.clientX - rect.left) / rect.width) * 2 - 1, -((e.clientY - rect.top) / rect.height) * 2 + 1);
  raycaster.setFromCamera(pointerNdc, camera);
  const hits = showHelpers ? raycaster.intersectObjects(helpersGroup.children, true) : [];
  if (!hits.length) {
    // 沒點到燈 → 點到商品就選它的材質
    const ph = raycaster.intersectObject(productGroup, true).find((h) => h.object.isMesh);
    if (ph) {
      const m = ph.object.material;
      const mat = Array.isArray(m) ? m[ph.face ? ph.face.materialIndex : 0] : m;
      if (mat) selectMaterial(mat, true);
    }
    return;
  }
  let o = hits[0].object;
  while (o && !o.userData.lightId) o = o.parent;
  const def = o && lights.find((l) => l.id === o.userData.lightId);
  if (def) selectLight(def);
});

function kelvinToColor(kelvin) {
  const t = kelvin / 100;
  let r, g, b;
  if (t <= 66) { r = 255; g = 99.47 * Math.log(t) - 161.12; }
  else { r = 329.7 * Math.pow(t - 60, -0.1332); g = 288.12 * Math.pow(t - 60, -0.0755); }
  if (t >= 66) b = 255;
  else if (t <= 19) b = 0;
  else b = 138.52 * Math.log(t - 10) - 305.04;
  const c = (v) => Math.min(255, Math.max(0, v)) / 255;
  return new THREE.Color(c(r), c(g), c(b));
}

function createLight(type, preset = {}) {
  const def = Object.assign({
    id: ++lightSeq,
    type,
    azimuth: 35, elevation: 40, distance: 2.4,
    intensity: type === 'softbox' ? 7 : type === 'spot' ? 60 : 20,
    kelvin: 5500,
    width: 1, height: 1,       // 柔光箱尺寸
    angle: 28, penumbra: 0.6,  // 聚光燈
    enabled: true,
    obj: null,
  }, preset);

  if (type === 'softbox') {
    def.obj = new THREE.RectAreaLight(0xffffff, def.intensity, def.width, def.height);
  } else if (type === 'spot') {
    const s = new THREE.SpotLight(0xffffff);
    s.intensity = def.intensity;
    s.angle = THREE.MathUtils.degToRad(def.angle);
    s.penumbra = def.penumbra;
    s.decay = 2;
    s.distance = 0;
    scene.add(s.target);
    def.obj = s;
  } else {
    def.obj = new THREE.PointLight(0xffffff, def.intensity, 0, 2);
  }

  scene.add(def.obj);
  applyLight(def);
  lights.push(def);
  selectLight(def);
  studio.syncLights(lights);
  return def;
}

function applyLight(def) {
  const az = THREE.MathUtils.degToRad(def.azimuth);
  const el = THREE.MathUtils.degToRad(def.elevation);
  const d = def.distance;
  const pos = new THREE.Vector3(
    d * Math.cos(el) * Math.sin(az),
    d * Math.sin(el),
    d * Math.cos(el) * Math.cos(az)
  ).add(AIM);

  const L = def.obj;
  L.position.copy(pos);
  L.color.copy(kelvinToColor(def.kelvin));
  L.intensity = def.enabled ? def.intensity : 0;
  L.visible = def.enabled;

  if (def.type === 'softbox') {
    L.width = def.width;
    L.height = def.height;
    L.lookAt(AIM);
  } else if (def.type === 'spot') {
    L.angle = THREE.MathUtils.degToRad(def.angle);
    L.penumbra = def.penumbra;
    L.target.position.copy(AIM);
    L.target.updateMatrixWorld();
  }
  L.updateMatrixWorld();
  syncHelpers();
}

function removeLight(def) {
  scene.remove(def.obj);
  if (def.obj.target) scene.remove(def.obj.target);
  lights.splice(lights.indexOf(def), 1);
  if (selected === def) selected = lights[lights.length - 1] || null;
  refreshLightUI();
  studio.syncLights(lights);
}

function selectLight(def) {
  selected = def;
  refreshLightUI();
}

// ---------- 燈光 UI ----------
const listEl = document.getElementById('lightList');
const paramsEl = document.getElementById('lightParams');

function refreshLightUI() {
  listEl.innerHTML = '';
  for (const def of lights) {
    const item = document.createElement('div');
    item.className = 'light-item' + (def === selected ? ' selected' : '');
    const chk = document.createElement('input');
    chk.type = 'checkbox';
    chk.checked = def.enabled;
    chk.addEventListener('click', (e) => e.stopPropagation());
    chk.addEventListener('change', () => {
      def.enabled = chk.checked;
      applyLight(def);
      studio.syncLights(lights);
    });
    const name = document.createElement('span');
    name.className = 'name';
    name.textContent = `${TYPE_NAME[def.type]} ${def.id}`;
    const del = document.createElement('button');
    del.className = 'danger';
    del.textContent = '刪除';
    del.addEventListener('click', (e) => { e.stopPropagation(); removeLight(def); });
    item.append(chk, name, del);
    item.addEventListener('click', () => selectLight(def));
    listEl.appendChild(item);
  }
  renderParams();
  syncHelpers();
}

function sliderRow(label, min, max, step, value, fmt, onChange) {
  const row = document.createElement('div');
  row.className = 'row';
  const lab = document.createElement('label');
  lab.textContent = label;
  const input = document.createElement('input');
  input.type = 'range';
  input.min = min; input.max = max; input.step = step; input.value = value;
  const val = document.createElement('span');
  val.className = 'val';
  val.textContent = fmt(value);
  input.addEventListener('input', () => {
    const v = parseFloat(input.value);
    val.textContent = fmt(v);
    onChange(v);
  });
  row.append(lab, input, val);
  return row;
}

const deg = (v) => `${Math.round(v)}°`;
const num2 = (v) => (+v).toFixed(2);
const num1 = (v) => (+v).toFixed(1);
const num3 = (v) => (+v).toFixed(3);
const kfmt = (v) => `${Math.round(v)}K`;

function renderParams() {
  paramsEl.innerHTML = '';
  const def = selected;
  if (!def) {
    paramsEl.innerHTML = '<div class="hint">還沒有燈——按上面的按鈕新增一盞。</div>';
    return;
  }
  const upd = (fn) => (v) => { fn(v); applyLight(def); studio.syncLights(lights); };

  paramsEl.appendChild(sliderRow('水平角度', -180, 180, 1, def.azimuth, deg, upd(v => def.azimuth = v)));
  paramsEl.appendChild(sliderRow('仰角', -5, 89, 1, def.elevation, deg, upd(v => def.elevation = v)));
  paramsEl.appendChild(sliderRow('距離', 0.3, 8, 0.05, def.distance, num2, upd(v => def.distance = v)));

  const maxI = def.type === 'softbox' ? 30 : def.type === 'spot' ? 300 : 100;
  paramsEl.appendChild(sliderRow('強度', 0, maxI, maxI / 200, def.intensity, num1, upd(v => def.intensity = v)));
  paramsEl.appendChild(sliderRow('色溫', 2000, 10000, 50, def.kelvin, kfmt, upd(v => def.kelvin = v)));

  if (def.type === 'softbox') {
    paramsEl.appendChild(sliderRow('寬度', 0.1, 3, 0.05, def.width, num2, upd(v => def.width = v)));
    paramsEl.appendChild(sliderRow('高度', 0.1, 3, 0.05, def.height, num2, upd(v => def.height = v)));
  } else if (def.type === 'spot') {
    paramsEl.appendChild(sliderRow('光束角度', 5, 60, 1, def.angle, deg, upd(v => def.angle = v)));
    paramsEl.appendChild(sliderRow('柔邊', 0, 1, 0.05, def.penumbra, num2, upd(v => def.penumbra = v)));
  }
}

document.getElementById('showHelpersChk').addEventListener('change', (e) => {
  showHelpers = e.target.checked;
  syncHelpers();
});
document.getElementById('addSoftbox').addEventListener('click', () => createLight('softbox'));
document.getElementById('addSpot').addEventListener('click', () => createLight('spot'));
document.getElementById('addPoint').addEventListener('click', () => createLight('point'));

// ---------- 商品 UI：載入 splat 檔 ----------
const loadMsgEl = document.getElementById('loadMsg');
function setLoadMsg(text, isWarn) {
  loadMsgEl.textContent = text;
  loadMsgEl.style.display = text ? 'block' : 'none';
  loadMsgEl.style.color = isWarn ? '#e8a13c' : 'var(--dim)';
}

let loadedSplat = null; // 檔案裡的原始資料，改朝上方向時重用

function loadFiles(fileList) {
  const files = [...fileList], video = files.find(isVideoFile), file = files.find((f) => /\.(ply|splat)$/i.test(f.name));
  if (scanBusy) { setLoadMsg('⚠ 掃描進行中，請等它完成或先取消。', true); return; }
  if (video && globalThis.STUDIO_HOSTED) { setLoadMsg('⚠ 網頁版不能掃描影片，請載入 .ply 或 .splat。', true); return; }
  if (video) { runScan(video); return; }
  if (!file) { setLoadMsg('⚠ 只支援 .ply／.splat（Gaussian splat）與影片檔。', true); return; }
  showLoading(true);
  return file.arrayBuffer().then((buf) => {
    const model = readSplat(file.name, buf);
    return placeSplat(model, model.up || '-y');
  }).catch((err) => {
    console.error(err);
    setLoadMsg('⚠ 載入失敗：' + (err.message || err), true);
  }).finally(() => showLoading(false));
}

// 建好替身表面後才換掉畫面上的東西，失敗時原本的還在
async function placeSplat(raw, up, cut = 0) {
  await new Promise((r) => setTimeout(r, 30)); // 先讓「載入中」顯示出來
  let model = orient(raw, up);
  if (cut > 0) { const { min, max } = modelBox(model); model = cutBelow(model, min[1] + cut * (max[1] - min[1])); }
  const root = normalizeModel(surfaceOf(densityVolume(model, 128)));
  loadedSplat = raw;
  document.getElementById('splatUp').value = up;
  document.getElementById('splatUp').disabled = false;
  scanEl('scanCut').value = cut;
  scanEl('scanCutV').textContent = `${Math.round(cut * 100)}%`;
  dropSplat();
  scanData = null; // 影片掃描的裁切、重新訓練不適用
  setScanMsg('');
  scanEl('scanSheet').style.display = 'none';
  scanSplat = { model, cut: model, n: model.n, view: new SplatView(model) };
  scanRoot = root;
  setProduct(scanRoot);
  showSplat();
  scanEl('btnSplat').disabled = true;
  setLoadMsg(`已載入：${model.n.toLocaleString()} 顆 splat`, false);
}
function replaceSplat() {
  if (!loadedSplat || scanBusy) return;
  showLoading(true);
  placeSplat(loadedSplat, document.getElementById('splatUp').value, +scanEl('scanCut').value).catch((err) => setLoadMsg('⚠ ' + err.message, true)).finally(() => showLoading(false));
}
document.getElementById('splatUp').addEventListener('change', replaceSplat);

document.getElementById('btnLoad').addEventListener('click', () => document.getElementById('fileInput').click());
document.getElementById('fileInput').addEventListener('change', (e) => {
  if (e.target.files.length) loadFiles(e.target.files);
  e.target.value = '';
});
const dropzone = document.getElementById('dropzone');
window.addEventListener('dragover', (e) => { e.preventDefault(); dropzone.style.display = 'flex'; });
window.addEventListener('dragleave', (e) => { if (!e.relatedTarget) dropzone.style.display = 'none'; });
window.addEventListener('drop', (e) => {
  e.preventDefault();
  dropzone.style.display = 'none';
  if (e.dataTransfer.files.length) loadFiles(e.dataTransfer.files);
});

const prodScale = document.getElementById('prodScale');
const prodRot = document.getElementById('prodRot');
prodScale.addEventListener('input', () => {
  document.getElementById('prodScaleV').textContent = num2(prodScale.value);
  productGroup.scale.setScalar(parseFloat(prodScale.value));
  invalidate();
});
prodRot.addEventListener('input', () => {
  document.getElementById('prodRotV').textContent = deg(prodRot.value);
  productGroup.rotation.y = THREE.MathUtils.degToRad(parseFloat(prodRot.value));
  invalidate();
});

// ---------- 影片 3D 掃描 UI（演算法在 scan.js） ----------
const isVideoFile = (f) => /^video\//.test(f.type) || /\.(mp4|mov|webm|m4v|mkv)$/i.test(f.name);
const scanEl = (id) => document.getElementById(id);
let scanData = null;      // 去背與校正的結果，調裁切時重用
let scanRoot = null;      // 目前的掃描結果：替身網格，splat 掛在它底下
let scanInfo = null;      // buildMesh 的結果（三角形數、splat 起始點）
let scanSplat = null;     // { view: SplatView, model: 未裁底的資料, cut: 裁過的, n, psnr }
let scanCancelled = false;

async function scanStep(p, text) {
  if (scanCancelled) throw new Error('已取消');
  scanEl('scanBar').value = p;
  setScanMsg(`${Math.round(p * 100)}%　${text}`);
  await new Promise((r) => setTimeout(r, 0)); // 讓畫面更新、按得到取消
}
function setScanMsg(text, warn) {
  scanEl('scanMsg').textContent = text;
  scanEl('scanMsg').style.color = warn ? '#e8a13c' : 'var(--dim)';
}
const scanOptions = () => ({
  method: scanEl('scanMethod').value, solver: scanEl('scanSolver').value, motion: scanEl('scanMotion').value,
  laps: scanEl('scanLaps').value, direction: scanEl('scanDir').value,
  count: +scanEl('scanCount').value, cutBottom: +scanEl('scanCut').value,
});

async function withScanBusy(fn) {
  if (scanBusy) return;
  scanBusy = true; scanCancelled = false;
  scanEl('btnScan').disabled = true;
  scanEl('btnScanCancel').style.display = '';
  scanEl('scanBar').style.display = 'block';
  try { await fn(); } catch (err) {
    if (!scanCancelled) console.error(err);
    setScanMsg(scanCancelled ? '已取消掃描' : '⚠ ' + (err.message || err), !scanCancelled);
  } finally {
    scanBusy = false;
    scanEl('btnScan').disabled = false;
    scanEl('btnScanCancel').style.display = 'none';
    scanEl('scanBar').style.display = 'none';
  }
}

async function meshFromScan() {
  const depth = scanSplat && SplatDepth.make(renderer, scanSplat.model);
  scanData.depthOf = depth && ((v) => depth.of(v));
  try { scanInfo = await buildMesh(scanData, scanOptions(), scanStep); } finally { if (depth) depth.dispose(); }
  scanRoot = normalizeModel(scanInfo.root);
  setProduct(scanRoot);
  setLoadMsg('');
  if (scanSplat) viewSplat();
  showScan();
}

// 有 splat 時網格仍在場景裡，只是不畫出來：splat 打光用的法線、卡通模式和 AI 條件圖都靠它。沒有 WebGPU 時才直接顯示網格
function showSplat() {
  const mesh = scanRoot && scanRoot.getObjectByName('3D 掃描');
  if (!mesh || scanRoot.parent !== productGroup) return;
  const on = !!scanSplat;
  if (scanSplat) {
    const { view } = scanSplat;
    view.standIn = mesh;
    if (!view.lit) view.lightBy(mesh.geometry, renderer.extensions.has('EXT_float_blend'));
    view.mat.uniforms.relight.value = +scanEl('scanRelight').value;
    scanRoot.add(view.anchor);
    // 以 splat 的底部落地：網格底下常有重建的碎塊，照它落地 splat 會浮起來。兩者一起移，條件圖才對得上
    scanRoot.position.y = -view.bottom * scanRoot.scale.y;
  }
  mesh.material.colorWrite = mesh.material.depthWrite = !on;
  studio.splat = on ? scanSplat.view : null;
  scanEl('btnSplatSave').disabled = !scanSplat;
  document.getElementById('matSection').style.display = on ? 'none' : ''; // 材質只對網格有用
  invalidate();
}

function showScan() {
  showSplat();
  scanEl('btnSplat').disabled = !canTrain();
  const { cal, frames, pace, warnings } = scanData;
  setScanMsg([`完成：${frames.length} 個視角`,
    `${cal.handheld ? '手持繞拍' : '轉盤'}　${cal.kind === 'sfm' ? '特徵點求解' : '輪廓求解'}　仰角 ${cal.g.e.toFixed(0)}°　${cal.trusted ? `重投影誤差 ${cal.rms.toFixed(2)}` : `輪廓誤差 ${cal.loss.toFixed(1)}`} px`,
    ...(pace && pace.uneven && cal.kind !== 'sfm' ? ['轉速不平均，已用光流改取轉角等距的影格'] : []),
    ...(scanSplat ? [`Splat ${scanSplat.n.toLocaleString()} 顆　PSNR ${scanSplat.psnr.toFixed(1)} dB`] : []),
    ...warnings.map((w) => '⚠ ' + w)].join('\n'), warnings.length > 0);
}

// 底部裁切對 splat 與網格用同一個高度
function viewSplat() {
  const s = scanSplat, cut = scanInfo.floor > -Infinity ? cutBelow(s.model, scanInfo.floor) : s.model;
  if (s.view) { s.view.anchor.removeFromParent(); s.view.dispose(); }
  Object.assign(s, { view: new SplatView(cut), n: cut.n, cut });
}

function dropSplat() {
  if (!scanSplat) return;
  studio.splat = null;
  if (scanSplat.view) { scanSplat.view.anchor.removeFromParent(); scanSplat.view.dispose(); }
  scanSplat = null;
}

async function splatFromScan() {
  const views = viewsOf(scanData.frames, scanData.cal), { scene } = scanData;
  const res = await trainSplat(views, scene ? scanData.seeds : scanInfo.seeds, +scanEl('scanIters').value, scanStep, !scene);
  let model = res;
  if (scene) {
    await scanStep(0.99, '切出主體');
    model = cutSubject(res, scanData.votes || (scanData.votes = views.map((v) => ({ ...v }))), vote, scanData.center, scanData.radius);
    if (model.n < 200) throw new Error('切不出主體，請檢查去背預覽');
    scanData.base = baseHeight(model);
    model = cutBelow(model, scanData.base);
    scanData.box = modelBox(model);
    for (const v of views) { setMask(v.f, silhouette(model, v)); await new Promise((r) => setTimeout(r, 0)); }
  }
  dropSplat();
  scanSplat = { model, psnr: res.psnr };
  return meshFromScan(); // 有了 splat 的深度，網格重建一次會準很多
}

function runScan(file) {
  scanEl('scanSection').open = true;
  return withScanBusy(async () => {
    scanEl('scanSheet').style.display = 'none';
    const data = await scanVideo(file, scanOptions(), scanStep);
    loadedSplat = null; document.getElementById('splatUp').disabled = true;
    scanData = data; // 成功才換掉，取消或失敗時仍可調整上一次的結果
    dropSplat();
    drawMaskSheet(scanEl('scanSheet'), data.all);
    scanEl('scanSheet').style.display = 'block';
    // 手持影片先訓練再切主體，網格由結果推得；其他情況先有網格，splat 是加值
    if (data.scene) return splatFromScan();
    await meshFromScan();
    if (canTrain()) await splatFromScan();
  });
}

scanEl('btnScan').addEventListener('click', () => scanEl('scanInput').click());
scanEl('scanInput').addEventListener('change', (e) => {
  const f = e.target.files[0];
  e.target.value = '';
  if (f) runScan(f);
});
scanEl('btnScanCancel').addEventListener('click', () => { scanCancelled = true; });
for (const [id, fmt] of [['scanCount', (v) => (+v ? v : '自動')], ['scanCut', (v) => `${Math.round(v * 100)}%`]]) {
  scanEl(id).addEventListener('input', (e) => { scanEl(id + 'V').textContent = fmt(e.target.value); });
}
scanEl('scanCut').addEventListener('change', () => { if (scanData) withScanBusy(meshFromScan); else replaceSplat(); });
scanEl('btnSplat').addEventListener('click', () => { if (scanData) withScanBusy(splatFromScan); });
scanEl('scanRelight').addEventListener('input', (e) => {
  scanEl('scanRelightV').textContent = (+e.target.value).toFixed(2);
  if (scanSplat && scanSplat.view) scanSplat.view.mat.uniforms.relight.value = +e.target.value;
  invalidate();
});
scanEl('btnSplatSave').addEventListener('click', () => downloadBlob(toPly(scanSplat.cut), `scan-${stamp()}.ply`));
if (!canTrain()) scanEl('splatNote').textContent = '⚠ 這個瀏覽器沒有 WebGPU，無法訓練 splat，掃描結果會比較粗糙。';

// ---------- 材質編輯 ----------
// 只在直接顯示網格時有用（沒有 WebGPU、無法訓練 splat）。掃描表面是 MeshStandardMaterial，
// transmission / clearcoat / sheen 要 Physical 才畫得出來，所以放進場景時統一升級。
const MAT_NUM_KEYS = ['metalness', 'roughness', 'transmission', 'ior', 'thickness', 'attenuationDistance',
  'clearcoat', 'clearcoatRoughness', 'sheen', 'sheenRoughness', 'iridescence', 'specularIntensity',
  'emissiveIntensity', 'opacity'];
const MAT_COLOR_KEYS = ['color', 'emissive', 'sheenColor', 'attenuationColor', 'specularColor'];
const MAT_MAP_KEYS = { map: '顏色貼圖', normalMap: '法線貼圖', roughnessMap: '粗糙度貼圖',
  metalnessMap: '金屬度貼圖', emissiveMap: '自發光貼圖', aoMap: 'AO 貼圖' };

function toPhysical(src) {
  if (!src || src.isMeshPhysicalMaterial || !src.isMeshStandardMaterial) return src;
  const p = new THREE.MeshPhysicalMaterial();
  THREE.MeshStandardMaterial.prototype.copy.call(p, src); // 只複製 Standard 的欄位，Physical 的維持預設
  p.defines = { STANDARD: '', PHYSICAL: '' };
  src.dispose(); // 貼圖還在用，只釋放材質本身
  return p;
}

function snapshotMaterial(m) {
  const s = { num: {}, color: {}, maps: {}, transparent: m.transparent };
  for (const k of MAT_NUM_KEYS) if (k in m) s.num[k] = m[k];
  for (const k of MAT_COLOR_KEYS) if (m[k] && m[k].isColor) s.color[k] = m[k].clone();
  for (const k of Object.keys(MAT_MAP_KEYS)) if (m[k]) s.maps[k] = m[k];
  return s;
}

function upgradeMaterials(root) {
  const cache = new Map(); // 共用的材質升級後仍然共用
  const up = (m) => {
    if (!cache.has(m)) {
      const p = toPhysical(m);
      if (p && !p.userData.__orig) p.userData.__orig = snapshotMaterial(p);
      cache.set(m, p);
    }
    return cache.get(m);
  };
  root.traverse((o) => {
    if (!o.isMesh || !o.material) return;
    o.material = Array.isArray(o.material) ? o.material.map(up) : up(o.material);
  });
}

const markMaterialsDirty = invalidate;

const MAT_PRESETS = {
  '拋光金屬': { metalness: 1, roughness: 0.06, transmission: 0, clearcoat: 0, sheen: 0 },
  '霧面金屬': { metalness: 1, roughness: 0.4, transmission: 0, clearcoat: 0, sheen: 0 },
  '亮面塑膠': { metalness: 0, roughness: 0.15, transmission: 0, clearcoat: 0.3, clearcoatRoughness: 0.05, sheen: 0 },
  '霧面塑膠': { metalness: 0, roughness: 0.6, transmission: 0, clearcoat: 0, sheen: 0 },
  '陶瓷': { metalness: 0, roughness: 0.25, transmission: 0, clearcoat: 1, clearcoatRoughness: 0.03, sheen: 0 },
  '橡膠': { metalness: 0, roughness: 0.92, transmission: 0, clearcoat: 0, sheen: 0 },
  '透明玻璃': { metalness: 0, roughness: 0, transmission: 1, ior: 1.5, thickness: 0.05, clearcoat: 0, sheen: 0, opacity: 1 },
  '霧面玻璃': { metalness: 0, roughness: 0.35, transmission: 1, ior: 1.5, thickness: 0.05, clearcoat: 0, sheen: 0, opacity: 1 },
  '絨布': { metalness: 0, roughness: 0.85, transmission: 0, clearcoat: 0, sheen: 1, sheenRoughness: 0.5 },
};

const matSelect = document.getElementById('matSelect');
const matParamsEl = document.getElementById('matParams');
let matList = [];
let selectedMat = null;

function refreshMaterialUI() {
  const counts = new Map();
  productGroup.traverse((o) => {
    if (!o.isMesh || !o.material) return;
    for (const m of Array.isArray(o.material) ? o.material : [o.material]) {
      counts.set(m, (counts.get(m) || 0) + 1);
    }
  });
  matList = [...counts.keys()].filter((m) => m.isMeshStandardMaterial);
  matSelect.innerHTML = '';
  matList.forEach((m, i) => {
    const opt = document.createElement('option');
    opt.value = i;
    opt.textContent = `${m.name || `材質 ${i + 1}`}（${counts.get(m)} 個網格）`;
    matSelect.appendChild(opt);
  });
  if (!matList.includes(selectedMat)) selectedMat = matList[0] || null;
  selectMaterial(selectedMat);
}

function selectMaterial(mat, fromClick) {
  if (mat && !matList.includes(mat)) return;
  selectedMat = mat;
  if (mat) matSelect.value = matList.indexOf(mat);
  renderMaterialParams();
  if (fromClick) {
    const sec = document.getElementById('matSection');
    sec.open = true;
    sec.scrollIntoView({ behavior: 'smooth', block: 'start' });
  }
}
matSelect.addEventListener('change', () => selectMaterial(matList[+matSelect.value]));

function colorRow(label, color, onChange) {
  const row = document.createElement('div');
  row.className = 'row';
  const lab = document.createElement('label');
  lab.textContent = label;
  const input = document.createElement('input');
  input.type = 'color';
  input.value = '#' + color.getHexString();
  input.addEventListener('input', () => onChange(input.value));
  row.append(lab, input);
  return row;
}

function checkRow(label, text, checked, onChange) {
  const row = document.createElement('div');
  row.className = 'row';
  const lab = document.createElement('label');
  lab.textContent = label;
  const wrap = document.createElement('label');
  wrap.style.cssText = 'width:auto;color:var(--text);display:flex;align-items:center;gap:6px;cursor:pointer;';
  const chk = document.createElement('input');
  chk.type = 'checkbox';
  chk.checked = checked;
  chk.addEventListener('change', () => onChange(chk.checked));
  wrap.append(chk, text);
  row.append(lab, wrap);
  return row;
}

function subhead(text) {
  const d = document.createElement('div');
  d.className = 'subhead';
  d.textContent = text;
  return d;
}

function renderMaterialParams() {
  matParamsEl.innerHTML = '';
  const m = selectedMat;
  if (!m) {
    matParamsEl.innerHTML = '<div class="hint">目前的商品沒有可編輯的材質。</div>';
    return;
  }
  const el = (node) => matParamsEl.appendChild(node);
  const num = (key, fn) => (v) => { m[key] = v; if (fn) fn(v); markMaterialsDirty(); };
  const col = (key) => (hex) => { m[key].set(hex); markMaterialsDirty(); };

  // 預設材質：只改質感參數、保留顏色與貼圖
  const presets = document.createElement('div');
  presets.className = 'presets';
  for (const [name, vals] of Object.entries(MAT_PRESETS)) {
    const b = document.createElement('button');
    b.textContent = name;
    b.addEventListener('click', () => {
      Object.assign(m, vals);
      m.transparent = m.opacity < 1;
      m.needsUpdate = true;
      markMaterialsDirty();
      renderMaterialParams();
    });
    presets.appendChild(b);
  }
  el(presets);

  el(subhead('基本'));
  el(colorRow('基底顏色', m.color, col('color')));
  el(sliderRow('金屬度', 0, 1, 0.01, m.metalness, num2, num('metalness')));
  el(sliderRow('粗糙度', 0, 1, 0.01, m.roughness, num2, num('roughness')));
  el(sliderRow('高光強度', 0, 1, 0.01, m.specularIntensity, num2, num('specularIntensity')));
  el(sliderRow('不透明度', 0, 1, 0.01, m.opacity, num2, num('opacity', (v) => {
    const t = v < 1;
    if (m.transparent !== t) { m.transparent = t; m.needsUpdate = true; }
  })));

  el(subhead('透明與折射'));
  el(sliderRow('穿透', 0, 1, 0.01, m.transmission, num2, num('transmission')));
  el(sliderRow('折射率 IOR', 1, 2.5, 0.01, m.ior, num2, num('ior')));
  el(sliderRow('厚度', 0, 1, 0.005, m.thickness, num3, num('thickness')));
  el(colorRow('吸收顏色', m.attenuationColor, col('attenuationColor')));
  // 吸收距離：滑到最右 = 不吸收（Infinity）
  const ADMAX = 5;
  const adVal = isFinite(m.attenuationDistance) ? m.attenuationDistance : ADMAX;
  el(sliderRow('吸收距離', 0.01, ADMAX, 0.01, adVal, (v) => (v >= ADMAX ? '∞' : num2(v)),
    num('attenuationDistance', (v) => { if (v >= ADMAX) m.attenuationDistance = Infinity; })));

  el(subhead('塗層與絨面'));
  el(sliderRow('清漆層', 0, 1, 0.01, m.clearcoat, num2, num('clearcoat')));
  el(sliderRow('清漆粗糙度', 0, 1, 0.01, m.clearcoatRoughness, num2, num('clearcoatRoughness')));
  el(sliderRow('絨面', 0, 1, 0.01, m.sheen, num2, num('sheen')));
  el(sliderRow('絨面粗糙度', 0, 1, 0.01, m.sheenRoughness, num2, num('sheenRoughness')));
  el(colorRow('絨面顏色', m.sheenColor, col('sheenColor')));
  el(sliderRow('薄膜虹彩', 0, 1, 0.01, m.iridescence, num2, num('iridescence')));

  el(subhead('自發光'));
  el(colorRow('發光顏色', m.emissive, col('emissive')));
  el(sliderRow('發光強度', 0, 20, 0.1, m.emissiveIntensity, num1, num('emissiveIntensity')));

  const orig = m.userData.__orig;
  const mapKeys = orig ? Object.keys(orig.maps) : [];
  if (mapKeys.length) {
    el(subhead('貼圖'));
    for (const k of mapKeys) {
      el(checkRow(MAT_MAP_KEYS[k], '使用', !!m[k], (on) => {
        m[k] = on ? orig.maps[k] : null;
        m.needsUpdate = true; // 光柵化要重編 shader（USE_MAP 等 define）
        markMaterialsDirty();
      }));
    }
  }

  const btns = document.createElement('div');
  btns.className = 'btnrow';
  const reset = document.createElement('button');
  reset.textContent = '還原此材質';
  reset.disabled = !orig;
  reset.addEventListener('click', () => {
    for (const [k, v] of Object.entries(orig.num)) m[k] = v;
    for (const [k, c] of Object.entries(orig.color)) m[k].copy(c);
    for (const [k, t] of Object.entries(orig.maps)) m[k] = t;
    m.transparent = orig.transparent;
    m.needsUpdate = true;
    markMaterialsDirty();
    renderMaterialParams();
  });
  btns.appendChild(reset);
  el(btns);
}

// ---------- 環境 / 渲染 UI ----------
function bindSlider(id, fmt, fn) {
  const input = document.getElementById(id);
  const val = document.getElementById(id + 'V');
  input.addEventListener('input', () => {
    const v = parseFloat(input.value);
    if (val) val.textContent = fmt(v);
    fn(v);
  });
}

bindSlider('envInt', num2, (v) => {
  scene.environmentIntensity = v;
  invalidate();
});
for (const [id, key] of [['shDense', 'density'], ['shSoft', 'softness']]) bindSlider(id, num2, (v) => { studio[key] = v; invalidate(); });
for (const [id, fn] of Object.entries({
  bgColor: (v) => { stand.bg = v; applyBackdrop(); },
  standColor: (v) => standMat.color.set(v),
  standShape: (v) => { stand.shape = v; buildStand(); },
})) document.getElementById(id).addEventListener('input', (e) => { fn(e.target.value); invalidate(); });
bindSlider('standSize', num2, (v) => { stand.size = v; buildStand(); invalidate(); });
bindSlider('standHeight', num2, (v) => { stand.height = v; buildStand(); invalidate(); });
bindSlider('standRough', num2, (v) => { standMat.roughness = v; invalidate(); });
bindSlider('exposure', num2, (v) => {
  renderer.toneMappingExposure = v;
});

// ---------- 濾鏡（後製調色） ----------
// 疊在成品上的後製，不用重新計算，兩種渲染模式都適用。
// 預覽用 CSS filter（畫布）＋兩個疊層（soft-light 色溫、暗角）；
// 存 PNG 時用 2D canvas 的 ctx.filter 與同樣的混色公式重畫一次，兩邊在 Chromium 走同一套濾鏡實作。
const FX_DEFAULT = { brightness: 1, contrast: 1, saturate: 1, hue: 0, warmth: 0, grayscale: 0, sepia: 0, vignette: 0 };
const fx = { on: true, ...FX_DEFAULT };

const FX_PRESETS = {
  '原圖': {},
  '黑白': { grayscale: 1, contrast: 1.12 },
  '懷舊': { sepia: 0.6, contrast: 0.95, saturate: 0.85, vignette: 0.35 },
  '暖調': { warmth: 0.4, saturate: 1.05 },
  '冷調': { warmth: -0.4, brightness: 1.02 },
  '高對比': { contrast: 1.35, saturate: 1.15 },
  '柔和': { contrast: 0.85, brightness: 1.05, saturate: 0.9 },
  '褪色': { contrast: 0.8, saturate: 0.6, brightness: 1.08, sepia: 0.15 },
  '鮮豔': { saturate: 1.5, contrast: 1.1, vignette: 0.15 },
};

// 滑桿 id → 狀態欄位、顯示格式
const FX_SLIDERS = {
  fxBrightness: ['brightness', num2], fxContrast: ['contrast', num2], fxSaturate: ['saturate', num2],
  fxHue: ['hue', deg], fxWarmth: ['warmth', num2], fxGrayscale: ['grayscale', num2],
  fxSepia: ['sepia', num2], fxVignetteAmt: ['vignette', num2],
};

const fxCss = () => `brightness(${fx.brightness}) contrast(${fx.contrast}) saturate(${fx.saturate}) ` +
  `hue-rotate(${fx.hue}deg) grayscale(${fx.grayscale}) sepia(${fx.sepia})`;
const fxIsIdentity = () => Object.keys(FX_DEFAULT).every((k) => fx[k] === FX_DEFAULT[k]);
const fxActive = () => fx.on && !fxIsIdentity();
// 冷暖：正 = 橘、負 = 藍，以 soft-light 疊上去（保留明暗、只偏色）
const fxTintColor = () => (fx.warmth >= 0 ? '255,150,60' : '60,140,255');
// 暗角：依畫面比例的橢圓（CSS 的 farthest-corner），中心 45% 以內不受影響
const FX_VIG_INNER = 0.45;

const fxTintEl = document.getElementById('fxTint');
const fxVigEl = document.getElementById('fxVignette');

function applyFx() {
  const on = fxActive();
  renderer.domElement.style.filter = on ? fxCss() : '';
  const tint = on && fx.warmth !== 0;
  fxTintEl.style.display = tint ? 'block' : 'none';
  if (tint) fxTintEl.style.background = `rgba(${fxTintColor()},${Math.abs(fx.warmth)})`;
  const vig = on && fx.vignette > 0;
  fxVigEl.style.display = vig ? 'block' : 'none';
  if (vig) {
    fxVigEl.style.background = `radial-gradient(ellipse farthest-corner at center, ` +
      `rgba(0,0,0,0) ${FX_VIG_INNER * 100}%, rgba(0,0,0,${fx.vignette * 0.85}) 100%)`;
  }
}

// 把目前畫面套上濾鏡畫到新畫布（存 PNG 用）；沒有濾鏡就直接回傳原畫布
function canvasWithFx(src) {
  if (!fxActive()) return src;
  const w = src.width, h = src.height;
  const cv = document.createElement('canvas');
  cv.width = w; cv.height = h;
  const ctx = cv.getContext('2d');
  ctx.filter = fxCss();
  ctx.drawImage(src, 0, 0);
  ctx.filter = 'none';
  if (fx.warmth !== 0) {
    ctx.globalCompositeOperation = 'soft-light';
    ctx.fillStyle = `rgba(${fxTintColor()},${Math.abs(fx.warmth)})`;
    ctx.fillRect(0, 0, w, h);
    ctx.globalCompositeOperation = 'source-over';
  }
  if (fx.vignette > 0) {
    // 單位圓縮放成畫面比例的橢圓；farthest-corner 的半徑在單位座標下是 √2
    ctx.save();
    ctx.translate(w / 2, h / 2);
    ctx.scale(w / 2, h / 2);
    const R = Math.SQRT2;
    const g = ctx.createRadialGradient(0, 0, 0, 0, 0, R);
    g.addColorStop(FX_VIG_INNER, 'rgba(0,0,0,0)');
    g.addColorStop(1, `rgba(0,0,0,${fx.vignette * 0.85})`);
    ctx.fillStyle = g;
    ctx.fillRect(-1, -1, 2, 2);
    ctx.restore();
  }
  return cv;
}

function syncFxUI() {
  for (const [id, [key, fmt]] of Object.entries(FX_SLIDERS)) {
    document.getElementById(id).value = fx[key];
    document.getElementById(id + 'V').textContent = fmt(fx[key]);
  }
  document.getElementById('fxOn').checked = fx.on;
}

for (const [id, [key]] of Object.entries(FX_SLIDERS)) {
  bindSlider(id, FX_SLIDERS[id][1], (v) => { fx[key] = v; applyFx(); });
}
document.getElementById('fxOn').addEventListener('change', (e) => { fx.on = e.target.checked; applyFx(); });
{
  const box = document.getElementById('fxPresets');
  for (const [name, vals] of Object.entries(FX_PRESETS)) {
    const b = document.createElement('button');
    b.textContent = name;
    b.addEventListener('click', () => {
      Object.assign(fx, FX_DEFAULT, vals, { on: true });
      syncFxUI();
      applyFx();
    });
    box.appendChild(b);
  }
}

// ---------- 渲染模式 UI ----------
function syncRenderModeRows() {
  const toon = render2D.mode === 'toon';
  for (const id of ['rowToonBands', 'rowToonOutline', 'rowToonColor']) {
    document.getElementById(id).style.display = toon ? '' : 'none';
  }
}
document.getElementById('renderMode').addEventListener('change', (e) => {
  render2D.mode = e.target.value;
  invalidate();
  syncRenderModeRows();
});
bindSlider('toonBands', (v) => `${Math.round(v)}`, (v) => {
  render2D.bands = v;
  buildGradientMap(v);
});
bindSlider('toonOutline', num3, (v) => { render2D.outline = v; });
document.getElementById('toonColor').addEventListener('input', (e) => {
  render2D.outlineColor = e.target.value;
});
syncRenderModeRows();

document.getElementById('btnView').addEventListener('click', () => {
  camera.position.set(1.8, 1.25, 3.2);
  controls.target.set(0, 0.45, 0);
  controls.update();
});
// ---------- 輸出：PNG（螢幕所見）與 DNG（線性 RAW） ----------
// PNG 存的是畫面：已色調映射、8-bit、亮部已壓縮。
// DNG 存的是多格平均緩衝裡「色調映射之前」的 32-bit 浮點輻射值，
// 亮部保留額外寬容度，可以在 Lightroom / Camera Raw 用曝光與高光還原救回來。
// （NEF 是 Nikon 專有的感光元件馬賽克格式，渲染輸出寫不出合法的 NEF；
//   DNG 的 LinearRaw 才是規格允許、給已去馬賽克 RGB 用的 RAW 容器。）

// 只含一個檔案、不壓縮的 zip
async function zipOf(blob, name) {
  const data = new Uint8Array(await blob.arrayBuffer()), file = new TextEncoder().encode(name);
  let crc = -1;
  for (const b of data) { crc ^= b; for (let k = 0; k < 8; k++) crc = (crc >>> 1) ^ (0xedb88320 & -(crc & 1)); }
  const head = (central) => {
    const v = new DataView(new ArrayBuffer(central ? 46 : 30)), o = central ? 2 : 0;
    v.setUint32(0, central ? 0x02014b50 : 0x04034b50, true);
    if (central) v.setUint16(4, 20, true);
    v.setUint16(4 + o, 20, true); v.setUint16(12 + o, 0x21, true); // 日期欄不能是 0
    v.setUint32(14 + o, ~crc >>> 0, true); v.setUint32(18 + o, data.length, true); v.setUint32(22 + o, data.length, true);
    v.setUint16(26 + o, file.length, true);
    return v;
  };
  const end = new DataView(new ArrayBuffer(22));
  end.setUint32(0, 0x06054b50, true); end.setUint16(8, 1, true); end.setUint16(10, 1, true);
  end.setUint32(12, 46 + file.length, true); end.setUint32(16, 30 + file.length + data.length, true);
  return new Blob([head(false), file, data, head(true), file, end]);
}

// 在 Claude artifact 裡不能直接下載，要透過它的存檔功能，而且不收 .ply／.dng
const hostSave = globalThis.STUDIO_HOSTED && window.claude?.use('downloads');
async function saveInHost(blob, name) {
  const host = await Promise.race([hostSave, new Promise((r) => setTimeout(r, 4000, null))]);
  if (!host) { setLoadMsg('⚠ 從公開連結開啟時不能存檔。', true); return; }
  try { await host.save({ filename: `${name}.zip`, data: await zipOf(blob, name) }); } catch (err) {
    if (err.code !== 'declined') setLoadMsg(`⚠ 存檔失敗：${err.message || err.code}`, true);
  }
}

function downloadBlob(blob, name) {
  if (globalThis.STUDIO_HOSTED) { saveInHost(blob, name); return; }
  const url = URL.createObjectURL(blob);
  const a = document.createElement('a');
  a.href = url;
  a.download = name;
  a.click();
  setTimeout(() => URL.revokeObjectURL(url), 10000);
}

const stamp = () => {
  const d = new Date(), p = (n) => String(n).padStart(2, '0');
  return `${d.getFullYear()}${p(d.getMonth() + 1)}${p(d.getDate())}-${p(d.getHours())}${p(d.getMinutes())}${p(d.getSeconds())}`;
};

document.getElementById('btnSave').addEventListener('click', () => {
  drawClean(); // 重繪一次乾淨畫面，照片裡不含燈光圖示
  // 濾鏡在預覽時是 CSS，不在畫布像素裡，所以輸出時要再套一次
  canvasWithFx(renderer.domElement).toBlob((b) => downloadBlob(b, `studio-${stamp()}.png`), 'image/png');
});

// 白點之上保留 3 級亮部空間：線性 1.0 → 8192，到 65535 前還有 3 EV 沒被裁掉
const DNG_HEADROOM_STOPS = 3;

function linearToU16(w, h, src, exposure) {
  const scale = 65535 / Math.pow(2, DNG_HEADROOM_STOPS);
  const out = new Uint16Array(w * h * 3);
  for (let y = 0; y < h; y++) {
    const s0 = (h - 1 - y) * w * 4; // WebGL 由下往上、TIFF 由上往下，這裡翻轉
    const d0 = y * w * 3;
    for (let x = 0; x < w; x++) {
      const s = s0 + x * 4, d = d0 + x * 3;
      for (let c = 0; c < 3; c++) {
        const v = Math.round(Math.max(0, src[s + c]) * exposure * scale);
        out[d + c] = v > 65535 ? 65535 : v;
      }
    }
  }
  return out;
}

const TT = { BYTE: 1, ASCII: 2, SHORT: 3, LONG: 4, RATIONAL: 5, SRATIONAL: 10 };
const TT_SIZE = { 1: 1, 2: 1, 3: 2, 4: 4, 5: 8, 10: 8 };

function encodeLinearDNG(w, h, u16) {
  const ascii = (s) => {
    const b = [];
    for (let i = 0; i < s.length; i++) b.push(s.charCodeAt(i) & 0x7f);
    b.push(0);
    return b;
  };
  const now = new Date(), p = (n) => String(n).padStart(2, '0');
  const dateStr = `${now.getFullYear()}:${p(now.getMonth() + 1)}:${p(now.getDate())} ` +
    `${p(now.getHours())}:${p(now.getMinutes())}:${p(now.getSeconds())}`;

  // ColorMatrix1：XYZ(D65) → 線性 sRGB。我們的資料就是 sRGB 原色的線性值。
  const CM = [32406, 10000, -15372, 10000, -4986, 10000,
    -9689, 10000, 18758, 10000, 415, 10000,
    557, 10000, -2040, 10000, 10570, 10000];

  const imageBytes = w * h * 3 * 2;
  const e = (tag, type, values) => ({ tag, type, values });
  const entries = [
    e(254, TT.LONG, [0]),                 // NewSubfileType：主影像
    e(256, TT.LONG, [w]),
    e(257, TT.LONG, [h]),
    e(258, TT.SHORT, [16, 16, 16]),       // BitsPerSample
    e(259, TT.SHORT, [1]),                // Compression：無壓縮
    e(262, TT.SHORT, [34892]),            // PhotometricInterpretation：LinearRaw
    e(271, TT.ASCII, ascii('Virtual Studio')),
    e(272, TT.ASCII, ascii('Studio Renderer')),
    e(273, TT.LONG, [0]),                 // StripOffsets：排版後填入
    e(274, TT.SHORT, [1]),                // Orientation
    e(277, TT.SHORT, [3]),                // SamplesPerPixel
    e(278, TT.LONG, [h]),                 // RowsPerStrip
    e(279, TT.LONG, [imageBytes]),        // StripByteCounts
    e(284, TT.SHORT, [1]),                // PlanarConfiguration：交錯
    e(305, TT.ASCII, ascii('Virtual Studio')),
    e(306, TT.ASCII, ascii(dateStr)),
    e(50706, TT.BYTE, [1, 4, 0, 0]),      // DNGVersion
    e(50707, TT.BYTE, [1, 1, 0, 0]),      // DNGBackwardVersion
    e(50708, TT.ASCII, ascii('Virtual Studio Linear')),
    e(50717, TT.LONG, [65535, 65535, 65535]), // WhiteLevel
    e(50721, TT.SRATIONAL, CM),           // ColorMatrix1
    e(50728, TT.RATIONAL, [1, 1, 1, 1, 1, 1]), // AsShotNeutral：資料已白平衡
    e(50730, TT.SRATIONAL, [DNG_HEADROOM_STOPS, 1]), // BaselineExposure：補回亮部空間
    e(50778, TT.SHORT, [21]),             // CalibrationIlluminant1：D65
  ].sort((a, b) => a.tag - b.tag);        // TIFF 要求 tag 遞增

  const countOf = (x) => (x.type === TT.RATIONAL || x.type === TT.SRATIONAL)
    ? x.values.length / 2 : x.values.length;
  const bytesOf = (x) => countOf(x) * TT_SIZE[x.type];

  // 排版：檔頭 → IFD → 放不進 4 bytes 的值 → 影像資料
  let off = 8 + 2 + entries.length * 12 + 4;
  for (const x of entries) {
    const b = bytesOf(x);
    if (b > 4) { x.offset = off; off += b + (b % 2); }
  }
  const imageStart = off + (off % 2);
  entries.find((x) => x.tag === 273).values = [imageStart];

  const buf = new ArrayBuffer(imageStart + imageBytes);
  const dv = new DataView(buf);
  dv.setUint16(0, 0x4949, true);  // 'II' 小端序
  dv.setUint16(2, 42, true);
  dv.setUint32(4, 8, true);
  dv.setUint16(8, entries.length, true);

  const writeVals = (pos, x) => {
    const v = x.values;
    if (x.type === TT.BYTE || x.type === TT.ASCII) {
      for (let i = 0; i < v.length; i++) dv.setUint8(pos + i, v[i]);
    } else if (x.type === TT.SHORT) {
      for (let i = 0; i < v.length; i++) dv.setUint16(pos + i * 2, v[i], true);
    } else if (x.type === TT.LONG) {
      for (let i = 0; i < v.length; i++) dv.setUint32(pos + i * 4, v[i], true);
    } else { // RATIONAL / SRATIONAL：分子、分母各一個 LONG
      const set = x.type === TT.RATIONAL
        ? (o, n) => dv.setUint32(o, n, true)
        : (o, n) => dv.setInt32(o, n, true);
      for (let i = 0; i < v.length; i += 2) {
        set(pos + i * 4, v[i]);
        set(pos + i * 4 + 4, v[i + 1]);
      }
    }
  };

  entries.forEach((x, i) => {
    const p0 = 10 + i * 12;
    dv.setUint16(p0, x.tag, true);
    dv.setUint16(p0 + 2, x.type, true);
    dv.setUint32(p0 + 4, countOf(x), true);
    if (bytesOf(x) > 4) {
      dv.setUint32(p0 + 8, x.offset, true);
      writeVals(x.offset, x);
    } else {
      writeVals(p0 + 8, x); // 塞得下就直接內嵌，靠左對齊
    }
  });

  new Uint16Array(buf, imageStart, w * h * 3).set(u16);
  return new Blob([buf], { type: 'image/x-adobe-dng' });
}

document.getElementById('btnSaveRaw').addEventListener('click', (ev) => {
  const btn = ev.target;
  const label = btn.textContent;
  btn.disabled = true;
  btn.textContent = '產生中…';
  // 讓瀏覽器先畫出按鈕狀態；編碼幾百萬像素會卡住主執行緒
  setTimeout(() => {
    try {
      const { w, h, src } = studio.readLinear();
      const u16 = linearToU16(w, h, src, renderer.toneMappingExposure);
      downloadBlob(encodeLinearDNG(w, h, u16), `studio-${stamp()}.dng`);
    } catch (err) {
      console.error(err);
      alert('DNG 輸出失敗：' + (err.message || err));
    } finally {
      btn.disabled = false;
      btn.textContent = label;
    }
  }, 30);
});

// ---------- AI 生成用條件圖 ----------
// image gen model 沒辦法從單張圖可靠地換角度，但也不需要——角度由攝影棚決定。
// 這三張圖是把「這個角度」精確交給 AI 的橋樑：depth 與 normal 是 ControlNet 的
// 標準條件輸入，遮罩用來去背或局部重繪。全部用目前鏡頭與畫布尺寸算，與 PNG 成品像素對齊。
const AOV_VS = /* glsl */`
  varying vec3 vN;
  varying float vZ;
  void main() {
    vN = normalize(normalMatrix * normal);
    vec4 mv = modelViewMatrix * vec4(position, 1.0);
    vZ = -mv.z;
    gl_Position = projectionMatrix * mv;
  }`;

const aovDepthMat = new THREE.ShaderMaterial({
  vertexShader: AOV_VS,
  fragmentShader: `varying vec3 vN; varying float vZ;
    void main() { gl_FragColor = vec4(vZ, 0.0, 0.0, 1.0); }`,
});
const aovNormalMat = new THREE.ShaderMaterial({
  vertexShader: AOV_VS,
  fragmentShader: `varying vec3 vN; varying float vZ;
    void main() { gl_FragColor = vec4(normalize(vN) * 0.5 + 0.5, 1.0); }`,
});
const aovMaskMat = new THREE.MeshBasicMaterial({ color: 0xffffff });

function renderAOV(kind) {
  const w = renderer.domElement.width, h = renderer.domElement.height;
  if (!w || !h) throw new Error('畫布尺寸為 0，視窗可能被最小化或摺疊');
  const isDepth = kind === 'depth';
  const rt = new THREE.WebGLRenderTarget(w, h, {
    type: isDepth ? THREE.FloatType : THREE.UnsignedByteType,
    format: THREE.RGBAFormat,
    minFilter: THREE.NearestFilter, magFilter: THREE.NearestFilter,
    depthBuffer: true,
  });
  const prevTarget = renderer.getRenderTarget();
  const prevBg = scene.background;
  const prevClear = new THREE.Color();
  renderer.getClearColor(prevClear);
  const prevAlpha = renderer.getClearAlpha();
  const prevStage = stage.visible;

  scene.background = null; // 背景清成 0，這樣「沒有幾何」可以被明確辨認
  if (kind === 'mask') stage.visible = false;
  scene.overrideMaterial = isDepth ? aovDepthMat : (kind === 'normal' ? aovNormalMat : aovMaskMat);

  renderer.setRenderTarget(rt);
  renderer.setClearColor(0x000000, 1);
  renderer.clear();
  renderer.render(scene, camera);

  const buf = isDepth ? new Float32Array(w * h * 4) : new Uint8Array(w * h * 4);
  renderer.readRenderTargetPixels(rt, 0, 0, w, h, buf);

  scene.overrideMaterial = null;
  scene.background = prevBg;
  stage.visible = prevStage;
  renderer.setRenderTarget(prevTarget);
  renderer.setClearColor(prevClear, prevAlpha);
  rt.dispose();
  return { w, h, buf };
}

function aovToCanvas(kind) {
  const { w, h, buf } = renderAOV(kind);
  const cv = document.createElement('canvas');
  cv.width = w; cv.height = h;
  const ctx = cv.getContext('2d');
  const img = ctx.createImageData(w, h);
  let range = null;

  if (kind === 'depth') {
    let mn = Infinity, mx = -Infinity;
    for (let i = 0; i < buf.length; i += 4) {
      const d = buf[i];
      if (d > 0) { if (d < mn) mn = d; if (d > mx) mx = d; }
    }
    if (!isFinite(mn)) { mn = 0; mx = 1; }
    range = [mn, mx];
    const span = Math.max(mx - mn, 1e-6);
    for (let y = 0; y < h; y++) {
      const s0 = (h - 1 - y) * w * 4, d0 = y * w * 4; // WebGL 由下往上，影像由上往下
      for (let x = 0; x < w; x++) {
        const d = buf[s0 + x * 4];
        const v = d > 0 ? Math.round(255 * (1 - (d - mn) / span)) : 0; // 近 = 白，背景 = 黑
        const t = d0 + x * 4;
        img.data[t] = img.data[t + 1] = img.data[t + 2] = v;
        img.data[t + 3] = 255;
      }
    }
  } else {
    for (let y = 0; y < h; y++) {
      const s0 = (h - 1 - y) * w * 4, d0 = y * w * 4;
      for (let x = 0; x < w; x++) {
        const s = s0 + x * 4, t = d0 + x * 4;
        if (kind === 'mask') {
          const v = buf[s] > 127 ? 255 : 0;
          img.data[t] = img.data[t + 1] = img.data[t + 2] = v;
        } else {
          img.data[t] = buf[s]; img.data[t + 1] = buf[s + 1]; img.data[t + 2] = buf[s + 2];
        }
        img.data[t + 3] = 255;
      }
    }
  }
  ctx.putImageData(img, 0, 0);
  return { canvas: cv, range, w, h };
}

const AOV_LABEL = { depth: '深度圖', normal: '法線圖', mask: '遮罩' };
function exportAOV(kind) {
  const msg = document.getElementById('aovMsg');
  try {
    const { canvas, range, w, h } = aovToCanvas(kind);
    canvas.toBlob((b) => downloadBlob(b, `studio-${stamp()}-${kind}.png`), 'image/png');
    let text = `已匯出${AOV_LABEL[kind]}（${w}×${h}）`;
    if (range) text += `　深度範圍 ${range[0].toFixed(2)}–${range[1].toFixed(2)}（近=白）`;
    msg.textContent = text;
    msg.style.color = 'var(--dim)';
  } catch (err) {
    console.error(err);
    msg.textContent = '⚠ 匯出失敗：' + (err.message || err);
    msg.style.color = '#e8a13c';
  }
}
document.getElementById('btnDepth').addEventListener('click', () => exportAOV('depth'));
document.getElementById('btnNormal').addEventListener('click', () => exportAOV('normal'));
document.getElementById('btnMask').addEventListener('click', () => exportAOV('mask'));

// ---------- 尺寸 / 迴圈 ----------
function resize() {
  const w = viewport.clientWidth, h = viewport.clientHeight;
  renderer.setSize(w, h, false);
  renderer.setPixelRatio(Math.min(window.devicePixelRatio, 1.5));
  camera.aspect = w / h;
  // three 的焦距是由片幅高度推算的，而片幅高度隨長寬比變動，
  // 所以改變視窗大小後要用 mm 重設一次，焦距數值才會是權威的那個
  camera.setFocalLength(FOCAL_LENGTH);
  camera.updateProjectionMatrix();
  invalidate();
}
// 防抖動：拖曳視窗大小時不要每一格都重置取樣累積
let resizeTimer = 0;
window.addEventListener('resize', () => {
  clearTimeout(resizeTimer);
  resizeTimer = setTimeout(resize, 150);
});

// ---------- 卡通著色 ----------
// Toon 本質上是光柵化的技法：把連續的光照量化成幾個色階，再加描邊。
// 所以這裡是另一條渲染路徑，而不是疊在成品上的濾鏡。
// （狀態物件 render2D 宣告在檔案前段，因為 UI 區塊會先用到它）

// 階調貼圖：決定光照被切成幾段。NearestFilter 才會是硬邊的色階。
let gradientMap = null;
function buildGradientMap(bands) {
  if (gradientMap) gradientMap.dispose();
  const n = Math.max(2, bands | 0);
  const data = new Uint8Array(n);
  for (let i = 0; i < n; i++) data[i] = Math.round((i / (n - 1)) * 255);
  gradientMap = new THREE.DataTexture(data, n, 1, THREE.RedFormat);
  gradientMap.minFilter = gradientMap.magFilter = THREE.NearestFilter;
  gradientMap.needsUpdate = true;
  toonMats.clear(); // 階調換了，快取的材質要重建
  return gradientMap;
}

const toonMats = new Map();   // 原材質 → MeshToonMaterial
function toonMaterial(src) {
  let m = toonMats.get(src);
  if (!m) {
    m = new THREE.MeshToonMaterial({
      color: src.color ? src.color.clone() : new THREE.Color(0xffffff),
      map: src.map || null,
      vertexColors: src.vertexColors,
      gradientMap: gradientMap || buildGradientMap(render2D.bands),
      side: src.side !== undefined ? src.side : THREE.FrontSide,
      shadowSide: THREE.DoubleSide,
    });
    toonMats.set(src, m);
  } else if (src.color) {
    m.color.copy(src.color);
  }
  return m;
}

// 描邊用反向外殼：把背面沿法線往外推一圈，先畫在物體後面
const outlineMat = new THREE.ShaderMaterial({
  uniforms: { uThickness: { value: 0.012 }, uColor: { value: new THREE.Color(0x141414) } },
  vertexShader: /* glsl */`
    uniform float uThickness;
    void main() {
      vec3 p = position + normalize(normal) * uThickness / length(modelMatrix[0].xyz); // 粗細以場景單位計
      gl_Position = projectionMatrix * modelViewMatrix * vec4(p, 1.0);
    }`,
  fragmentShader: /* glsl */`
    uniform vec3 uColor;
    void main() { gl_FragColor = vec4(uColor, 1.0); }`,
  side: THREE.BackSide,
});

function eachSceneMesh(fn) {
  scene.traverse((o) => { if (o.isMesh && o.material && o !== floor) fn(o); });
}

function renderToon() {
  studio.jitter(0, true);
  invalidate(); // 探針的狀態被卡通模式改過，切回來要重算
  renderer.setRenderTarget(null);
  // 第一趟：卡通著色的正面（連同背景）
  const swapped = [];
  eachSceneMesh((o) => { swapped.push([o, o.material]); o.material = toonMaterial(o.material); });
  renderer.render(scene, camera);
  for (const [o, mat] of swapped) o.material = mat;

  // 第二趟：外推的背面，被正面擋住的部分靠深度剔除，露出來的就是輪廓。
  // 背景要先拿掉，否則會被覆寫材質重畫一次
  outlineMat.uniforms.uThickness.value = render2D.outline;
  outlineMat.uniforms.uColor.value.set(render2D.outlineColor);
  const bg = scene.background;
  scene.background = null;
  scene.overrideMaterial = outlineMat;
  renderer.autoClear = false;
  renderer.render(scene, camera);
  renderer.autoClear = true;
  scene.overrideMaterial = null;
  scene.background = bg;
}

// 不含燈光圖示的成品畫面，累積到最乾淨為止
function drawClean() {
  if (render2D.mode === 'toon') return renderToon();
  studio.settle();
  studio.present();
}

// 燈光圖示、拖曳箭頭都畫在成品上層；各自的 visible 決定要不要出現
function renderOverlay() {
  renderer.autoClear = false;
  renderer.clearDepth();
  renderer.render(overlayScene, camera);
  renderer.autoClear = true;
}

function animate() {
  requestAnimationFrame(animate);
  controls.update();

  if (scanBusy) return; // 掃描計算中：把 GPU 讓出來，畫面停在最後一格

  const on = `燈：${lights.filter((l) => l.enabled).length} 盞`;
  if (render2D.mode === 'toon') {
    renderToon();
    statusEl.textContent = `卡通著色　|　${render2D.bands} 階　|　${on}`;
  } else {
    studio.render();
    statusEl.textContent = `${studio.splat ? 'Splat　|　' : ''}柔化陰影 ${Math.round((studio.samples / SAMPLES) * 100)}%　|　${on}`;
  }
  renderOverlay();
}

// ---------- 啟動 ----------
resize();

// 預設雙燈：主燈（左前上方偏暖）＋補光（右側較弱偏冷）
createLight('softbox', { azimuth: -38, elevation: 45, distance: 2.2, intensity: 14, kelvin: 5300, width: 1.2, height: 1.2 });
createLight('softbox', { azimuth: 55, elevation: 18, distance: 2.6, intensity: 5, kelvin: 7000, width: 1.4, height: 1.0 });
selectLight(lights[0]);


invalidate();
animate();

// 除錯用
window.__studio = {
  THREE, studio, scene, camera, renderer, lights, helperMap, tc, overlayScene,
  renderAOV, fx, applyFx, canvasWithFx, aovToCanvas, drawClean,
  render2D, renderToon, buildGradientMap,
  loadFiles, productGroup,
  runScan, getScan: () => ({ data: scanData, root: scanRoot, splat: scanSplat }), getMatList: () => matList, selectMaterial, getSelectedMat: () => selectedMat,
  linearToU16, encodeLinearDNG,
  getSelected: () => selected,
};
