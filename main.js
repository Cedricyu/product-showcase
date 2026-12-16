import * as THREE from 'three';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';
import { TransformControls } from 'three/addons/controls/TransformControls.js';
import { GLTFLoader } from 'three/addons/loaders/GLTFLoader.js';
import { DRACOLoader } from 'three/addons/loaders/DRACOLoader.js';
import { KTX2Loader } from 'three/addons/loaders/KTX2Loader.js';
import { MeshoptDecoder } from 'three/addons/libs/meshopt_decoder.module.js';
import { RectAreaLightUniformsLib } from 'three/addons/lights/RectAreaLightUniformsLib.js';
import {
  WebGLPathTracer,
  ShapedAreaLight,
  PhysicalSpotLight,
  GradientEquirectTexture,
  PhysicalCamera,
} from 'three-gpu-pathtracer';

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
const envTex = new GradientEquirectTexture();
envTex.topColor.set(0xbfc8d6);
envTex.bottomColor.set(0x30343c);
envTex.update();
scene.environment = envTex;
scene.background = envTex;
scene.environmentIntensity = 0.35;
scene.backgroundIntensity = 0.35;

// PhysicalCamera 繼承 PerspectiveCamera，多了真實鏡頭的光圈與對焦。
// fStop = Infinity 時 bokehSize 為 0，函式庫會關掉 FEATURE_DOF，等同針孔相機。
const camera = new PhysicalCamera(40, 1, 0.05, 100);
camera.position.set(1.8, 1.25, 3.2);
camera.fStop = Infinity;
camera.apertureBlades = 0;
camera.apertureRotation = 0;
camera.anamorphicRatio = 1;
camera.focusDistance = 3.5;

const controls = new OrbitControls(camera, renderer.domElement);
controls.target.set(0, 0.45, 0);
controls.maxPolarAngle = Math.PI * 0.55;
controls.minDistance = 0.6;
controls.maxDistance = 12;
controls.update();

// ---------- 鏡頭 ----------
// 場景以「公尺」為單位：函式庫把 bokehSize（公釐）乘上 1e-3 換算成場景單位，
// 所以焦距與光圈用的就是現實中的數字。
const lens = {
  dof: false,        // 關 = 針孔（無景深，也不會編譯景深程式碼）
  focalLength: 35,   // mm（約等於原本的 40° 視角，換這個數字不會改變既有構圖）
  fStop: 2.8,
  focusDistance: 3.5,
  autoFocus: true,   // 對焦距離跟著 OrbitControls 的目標點走
  blades: 0,         // 0 = 圓形光圈；5~9 = 多邊形散景
  bladeRotation: 0,  // 度
  anamorphic: 1,
  // 徑向畸變：正 = 桶狀（廣角鏡典型）、負 = 枕狀（望遠鏡典型）
  // 範圍受限於 ±1/6：k1 更負時 r(1+k1r²) 會在 r > 1/√(3|k1|) 之後開始遞減，
  // 角落的光線會往回摺，畫面出現鏡像。NDC 角落半徑是 √2，所以安全上限是 1/6。
  k1: 0,
  k2: 0,
};

// 鏡頭畸變：在光線產生階段扭曲 NDC，而不是事後扭曲畫面。
// 這樣不會重新取樣、不會吃掉邊緣像素，景深散景也會跟著一起正確變形。
// 用 Brown-Conrady 徑向模型：scale = 1 + k1·r² + k2·r⁴
const LENS_NDC_MARKER = 'vec2 ndc = 2.0 * jitteredUv - vec2( 1.0 );';
const LENS_PATCH = `
			{
				float r2 = dot( ndc, ndc );
				// 下限保險：即使參數被設到範圍外，也不會讓縮放翻負而把畫面翻面
				float scale = 1.0 + lensDistortion.x * r2 + lensDistortion.y * r2 * r2;
				ndc *= max( scale, 0.05 );
			}
`;

function patchLensDistortion(mat) {
  if (!mat || mat.userData.__lensPatched) return mat && mat.userData.__lensPatched;
  if (!mat.fragmentShader.includes(LENS_NDC_MARKER)) {
    console.warn('鏡頭畸變：找不到著色器注入點，可能是函式庫版本改了');
    mat.userData.__lensPatched = 'failed';
    return false;
  }
  mat.fragmentShader = 'uniform vec2 lensDistortion;\n' +
    mat.fragmentShader.replace(LENS_NDC_MARKER, LENS_NDC_MARKER + LENS_PATCH);
  mat.uniforms.lensDistortion = { value: new THREE.Vector2(0, 0) };
  mat.needsUpdate = true;
  mat.userData.__lensPatched = true;
  return true;
}

// 全解析度與低解析度預覽兩個材質都要補
function ensureLensPatch() {
  const mats = [pathTracer._pathTracer, pathTracer._lowResPathTracer]
    .map((t) => t && t.material).filter(Boolean);
  for (const m of mats) {
    patchLensDistortion(m);
    if (m.uniforms.lensDistortion) m.uniforms.lensDistortion.value.set(lens.k1, lens.k2);
  }
}

function applyLens() {
  // 用 mm 反推 fov：三個參數（焦距、片幅、長寬比）決定視角
  camera.setFocalLength(lens.focalLength);
  camera.fStop = lens.dof ? lens.fStop : Infinity;
  camera.apertureBlades = lens.blades;
  camera.apertureRotation = THREE.MathUtils.degToRad(lens.bladeRotation);
  camera.anamorphicRatio = lens.anamorphic;
  camera.focusDistance = lens.focusDistance;
  camera.updateProjectionMatrix();
  ensureLensPatch();
  pathTracer.updateCamera();
}

function syncAutoFocus() {
  if (!lens.autoFocus) return false;
  const d = camera.position.distanceTo(controls.target);
  if (Math.abs(d - lens.focusDistance) < 1e-4) return false;
  lens.focusDistance = d;
  camera.focusDistance = d;
  const el = document.getElementById('focusDist');
  if (el) { el.value = d; document.getElementById('focusDistV').textContent = d.toFixed(2); }
  return true;
}

// ---------- 攝影棚背景（無縫弧形背板 cyclorama） ----------
function makeCycloramaGeometry(width, front, back, radius, height, seg) {
  const pts = [];
  pts.push([0, front]);
  pts.push([0, -back + radius]);
  for (let i = 1; i <= seg; i++) {
    const a = (i / seg) * Math.PI / 2;
    pts.push([radius - radius * Math.cos(a), (-back + radius) - radius * Math.sin(a)]);
  }
  pts.push([height, -back]);

  const pos = [], uv = [], idx = [];
  for (let p = 0; p < pts.length; p++) {
    for (let c = 0; c < 2; c++) {
      pos.push(c === 0 ? -width / 2 : width / 2, pts[p][0], pts[p][1]);
      uv.push(c, p / (pts.length - 1));
    }
  }
  for (let p = 0; p < pts.length - 1; p++) {
    const a = p * 2, b = (p + 1) * 2;
    idx.push(a, a + 1, b, a + 1, b + 1, b);
  }
  const g = new THREE.BufferGeometry();
  g.setAttribute('position', new THREE.Float32BufferAttribute(pos, 3));
  g.setAttribute('uv', new THREE.Float32BufferAttribute(uv, 2));
  g.setIndex(idx);
  g.computeVertexNormals();
  return g;
}

const cycMat = new THREE.MeshStandardMaterial({ color: 0xe3e3e6, roughness: 0.9, metalness: 0 });
const cyclorama = new THREE.Mesh(makeCycloramaGeometry(12, 5, 2.6, 1.4, 4.5, 24), cycMat);
scene.add(cyclorama);

// ---------- 示範商品 ----------
const productGroup = new THREE.Group();
scene.add(productGroup);

// file: 內建 GLB 模型（非同步載入）。要新增內建商品：把 .glb 放進 models/、
// 這裡加一行，再到 index.html 的下拉選單補一個 <option>；build 時會自動內嵌。
const DEMO_PRODUCTS = {
  perfumeGlb: { name: '香水瓶（模型）', file: 'models/perfume-bottle.glb' },
  bagGlb: { name: '手提包（模型）', file: 'models/handbag.glb' },
};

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
  upgradeMaterials(object3d); // 必須在 rebuildScene 之前：換掉材質物件要重新收集
  rebuildScene();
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

// ---------- Path Tracer ----------
const pathTracer = new WebGLPathTracer(renderer);
pathTracer.bounces = 5;
pathTracer.renderScale = 1;
pathTracer.filterGlossyFactor = 0.5;
if (pathTracer.tiles) pathTracer.tiles.set(2, 2);

// ---------- 互動預覽：與光柵化混用 ----------
// 取樣數還沒到 minSamples 之前，畫面需要先顯示「過渡畫面」。
// 函式庫提供兩條互斥的路：光柵化，或低解析度 path tracing。
//   raster  光柵化：即時、無雜訊，但沒有全域光照與折射，玻璃金屬會長得不一樣
//   lowres  低解析度追蹤：有雜訊但物理正確，所見即縮水版的成品
//   none    不要過渡畫面，直接等 path tracing
// 收斂後兩者都不再參與，成品完全是 path tracing 的結果。
const preview = { mode: 'raster', lowResScale: 0.3, fade: 500 };

function applyPreviewMode() {
  const m = preview.mode;
  // 函式庫的判斷式是 (!dynamicLowRes && rasterizeScene)，兩者必須互斥設定
  pathTracer.dynamicLowRes = m === 'lowres';
  pathTracer.rasterizeScene = m === 'raster';
  pathTracer.lowResScale = preview.lowResScale;
  pathTracer.fadeDuration = preview.fade;
}
applyPreviewMode();

let paused = false;

// 渲染模式狀態。必須宣告在這裡——UI 區塊在檔案中段就會呼叫
// syncRenderModeRows()，若宣告留在後面的渲染區塊會落入 TDZ 而拋錯。
const render2D = { mode: 'pt', bands: 4, outline: 0.012, outlineColor: '#141414' };

function rebuildScene() {
  showLoading(true);
  // 讓瀏覽器先畫出 loading 再做（setScene 會阻塞主執行緒一小段時間）
  requestAnimationFrame(() => {
    pathTracer.setScene(scene, camera);
    ensureLensPatch(); // setScene 之後材質可能被重建，畸變的修補要補回去
    showLoading(false);
  });
}

function showLoading(v) {
  document.getElementById('loading').style.display = v ? 'flex' : 'none';
}

controls.addEventListener('change', () => {
  syncAutoFocus(); // 轉動視角時對焦點跟著商品走，不然一轉就失焦
  pathTracer.updateCamera();
 
});


// ---------- 燈光系統 ----------
const AIM = new THREE.Vector3(0, 0.45, 0); // 打光目標點（商品中心附近）
const lights = [];
let lightSeq = 0;
let selected = null;

const TYPE_NAME = { softbox: '柔光箱', spot: '聚光燈', point: '點光源' };

// ---------- 燈光位置圖示與拖曳（獨立覆蓋層，不參與 ray tracing、不會出現在輸出照片） ----------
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
  pathTracer.updateLights();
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
    def.obj = new ShapedAreaLight(0xffffff, def.intensity, def.width, def.height);
  } else if (type === 'spot') {
    const s = new PhysicalSpotLight(0xffffff);
    s.intensity = def.intensity;
    s.angle = THREE.MathUtils.degToRad(def.angle);
    s.penumbra = def.penumbra;
    s.decay = 2;
    s.distance = 0;
    s.radius = 0.06;
    scene.add(s.target);
    def.obj = s;
  } else {
    def.obj = new THREE.PointLight(0xffffff, def.intensity, 0, 2);
  }

  scene.add(def.obj);
  applyLight(def);
  lights.push(def);
  selectLight(def);
  pathTracer.updateLights();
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
  pathTracer.updateLights();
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
      pathTracer.updateLights();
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
  const upd = (fn) => (v) => { fn(v); applyLight(def); pathTracer.updateLights(); };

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
  pathTracer.reset(); // 讓畫面立即重繪、移除殘留的圖示
});
document.getElementById('addSoftbox').addEventListener('click', () => createLight('softbox'));
document.getElementById('addSpot').addEventListener('click', () => createLight('spot'));
document.getElementById('addPoint').addEventListener('click', () => createLight('point'));

// ---------- 商品 UI：模型載入 ----------
// fileMap：跟模型一起拖進來的側檔（貼圖、.bin）→ blob URL
// __EMBED_DECODERS：發佈版內嵌的 Draco / Basis 解碼器（由打包腳本注入）
const fileMap = new Map();
const baseName = (url) => decodeURIComponent(url).split(/[\\/]/).pop().toLowerCase();

const manager = new THREE.LoadingManager();
manager.setURLModifier((url) => {
  const name = baseName(url);
  if (fileMap.has(name)) return fileMap.get(name);
  const embed = window.__EMBED_DECODERS;
  if (embed && embed[name]) return embed[name];
  return url;
});

const EMBEDDED = !!window.__EMBED_DECODERS;
const loader = new GLTFLoader(manager);
const draco = new DRACOLoader(manager);
draco.setDecoderPath(EMBEDDED ? '' : 'https://www.gstatic.com/draco/versioned/decoders/1.5.6/');
loader.setDRACOLoader(draco);
const ktx2 = new KTX2Loader(manager);
ktx2.setTranscoderPath(EMBEDDED ? '' : 'https://cdn.jsdelivr.net/npm/three@0.168.0/examples/jsm/libs/basis/');
ktx2.detectSupport(renderer);
loader.setKTX2Loader(ktx2);
loader.setMeshoptDecoder(MeshoptDecoder);

const loadMsgEl = document.getElementById('loadMsg');
function setLoadMsg(text, isWarn) {
  loadMsgEl.textContent = text;
  loadMsgEl.style.display = text ? 'block' : 'none';
  loadMsgEl.style.color = isWarn ? '#e8a13c' : 'var(--dim)';
}

// 從 glTF JSON 取出宣告，先檢查缺哪些外部檔、有沒有不支援的材質格式
function extractGltfJson(data, isGlb) {
  try {
    if (!isGlb) return JSON.parse(data);
    const dv = new DataView(data);
    if (dv.getUint32(0, true) !== 0x46546c67) return null; // 'glTF'
    const len = dv.getUint32(12, true);
    return JSON.parse(new TextDecoder().decode(new Uint8Array(data, 20, len)));
  } catch { return null; }
}

function preflight(json) {
  if (!json) return null;
  const ext = json.extensionsUsed || [];
  if (ext.includes('KHR_materials_pbrSpecularGlossiness')) {
    return '此模型使用舊版 SpecGloss 材質（three.js 已不支援），顏色貼圖不會顯示。請在建模軟體改用 PBR Metallic-Roughness 重新匯出。';
  }
  const missing = [];
  for (const item of [...(json.buffers || []), ...(json.images || [])]) {
    if (item.uri && !item.uri.startsWith('data:') && !fileMap.has(baseName(item.uri))) {
      missing.push(baseName(item.uri));
    }
  }
  if (missing.length) {
    return `模型引用外部檔案，貼圖才會跟著進來——請把這些檔案跟模型「一起」選取或拖入：${missing.join('、')}`;
  }
  return null;
}

function reportDiagnostics(gltf) {
  let meshes = 0;
  const mats = new Set(), texs = new Set();
  gltf.scene.traverse((o) => {
    if (!o.isMesh) return;
    meshes++;
    for (const m of Array.isArray(o.material) ? o.material : [o.material]) {
      mats.add(m);
      for (const v of Object.values(m)) if (v && v.isTexture) texs.add(v);
    }
  });
  setLoadMsg(`已載入：${meshes} 個網格、${mats.size} 個材質、${texs.size} 張貼圖`, false);
}

function loadModelFiles(fileList) {
  const files = [...fileList];
  const main = files.find((f) => /\.glb$/i.test(f.name)) || files.find((f) => /\.gltf$/i.test(f.name));
  if (!main) { setLoadMsg('沒有找到 .glb / .gltf 檔。', true); return; }

  for (const url of fileMap.values()) URL.revokeObjectURL(url);
  fileMap.clear();
  for (const f of files) {
    if (f !== main) fileMap.set(f.name.toLowerCase(), URL.createObjectURL(f));
  }

  const isGlb = /\.glb$/i.test(main.name);
  setLoadMsg('');
  showLoading(true);
  const reader = new FileReader();
  reader.onload = () => {
    const warn = preflight(extractGltfJson(reader.result, isGlb));
    if (warn) { showLoading(false); setLoadMsg('⚠ ' + warn, true); return; }
    loader.parse(reader.result, '', (gltf) => {
      setProduct(normalizeModel(gltf.scene));
      reportDiagnostics(gltf);
      markCustomProduct(main.name);
    }, (err) => {
      showLoading(false);
      setLoadMsg('⚠ 模型載入失敗：' + ((err && err.message) || err), true);
      console.error(err);
    });
  };
  if (isGlb) reader.readAsArrayBuffer(main); else reader.readAsText(main);
}

document.getElementById('btnLoad').addEventListener('click', () => document.getElementById('fileInput').click());
document.getElementById('fileInput').addEventListener('change', (e) => {
  if (e.target.files.length) loadModelFiles(e.target.files);
  e.target.value = '';
});
// 拖入自己的模型時，在選單頂端插一個暫時項目標示目前顯示的是它。
// 沒有這個的話，選單只剩一個選項、值不會變，就再也選不回內建模型。
const demoSelect = document.getElementById('demoProduct');
function markCustomProduct(fileName) {
  let opt = demoSelect.querySelector('option[value="__custom"]');
  if (!opt) {
    opt = document.createElement('option');
    opt.value = '__custom';
    demoSelect.insertBefore(opt, demoSelect.firstChild);
  }
  opt.textContent = `（拖入）${fileName}`;
  demoSelect.value = '__custom';
}
function clearCustomProduct() {
  const opt = demoSelect.querySelector('option[value="__custom"]');
  if (opt) opt.remove();
}

// 內建商品：GLB 模型走載入器
// （模型檔在開發模式從 models/ 取得；打包後由 build.js 內嵌成 blob URL）
function loadDemoProduct(key) {
  const def = DEMO_PRODUCTS[key];
  if (!def) return Promise.reject(new Error('unknown product: ' + key));
  setLoadMsg('');
  clearCustomProduct();
  if (def.build) {
    setProduct(def.build());
    return Promise.resolve();
  }
  const url = (window.__EMBED_MODELS && window.__EMBED_MODELS[def.file]) || def.file;
  showLoading(true);
  return new Promise((resolve, reject) => {
    loader.load(url, (gltf) => {
      setProduct(normalizeModel(gltf.scene));
      reportDiagnostics(gltf);
      resolve();
    }, undefined, (err) => {
      showLoading(false);
      setLoadMsg('⚠ 內建模型載入失敗：' + ((err && err.message) || err), true);
      reject(err);
    });
  });
}

document.getElementById('demoProduct').addEventListener('change', (e) => {
  loadDemoProduct(e.target.value).catch(() => {});
});

const dropzone = document.getElementById('dropzone');
window.addEventListener('dragover', (e) => { e.preventDefault(); dropzone.style.display = 'flex'; });
window.addEventListener('dragleave', (e) => { if (!e.relatedTarget) dropzone.style.display = 'none'; });
window.addEventListener('drop', (e) => {
  e.preventDefault();
  dropzone.style.display = 'none';
  if (e.dataTransfer.files.length) loadModelFiles(e.dataTransfer.files);
});

// 縮放/旋轉會改變幾何位置，需要重建 BVH——用 change（放開滑桿）觸發
const prodScale = document.getElementById('prodScale');
const prodRot = document.getElementById('prodRot');
prodScale.addEventListener('input', () => {
  document.getElementById('prodScaleV').textContent = num2(prodScale.value);
});
prodScale.addEventListener('change', () => {
  productGroup.scale.setScalar(parseFloat(prodScale.value));
  rebuildScene();
});
prodRot.addEventListener('input', () => {
  document.getElementById('prodRotV').textContent = deg(prodRot.value);
});
prodRot.addEventListener('change', () => {
  productGroup.rotation.y = THREE.MathUtils.degToRad(parseFloat(prodRot.value));
  rebuildScene();
});

// ---------- 材質編輯 ----------
// glTF 載入器只在有對應擴充時才給 MeshPhysicalMaterial，一般是 MeshStandardMaterial。
// path tracer 讀得到 transmission / clearcoat / sheen 等屬性，但光柵化預覽要 Physical 才畫得出來，
// 所以載入時統一升級。換掉材質物件之後必須 rebuildScene（setProduct 會做）；
// 之後只改數值，呼叫 updateMaterials() 就夠了。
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

// 同一幀內多次調整只上傳一次（updateMaterials 會重傳貼圖陣列，貼圖多的模型不便宜）
let matDirty = false;
function markMaterialsDirty() {
  if (matDirty) return;
  matDirty = true;
  requestAnimationFrame(() => {
    matDirty = false;
    if (pathTracer._materials) pathTracer.updateMaterials();
  });
}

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
  scene.backgroundIntensity = v;
  pathTracer.updateEnvironment();
});
document.getElementById('cycColor').addEventListener('input', (e) => {
  cycMat.color.set(e.target.value);
  pathTracer.updateMaterials();
});
bindSlider('cycRough', num2, (v) => {
  cycMat.roughness = v;
  pathTracer.updateMaterials();
});


bindSlider('bounces', (v) => `${v}`, (v) => {
  pathTracer.bounces = v;
  pathTracer.reset();
});
bindSlider('resScale', num2, (v) => {
  pathTracer.renderScale = v;
  pathTracer.reset();
});
bindSlider('exposure', num2, (v) => {
  renderer.toneMappingExposure = v;
});

// ---------- 渲染模式 UI ----------
function syncRenderModeRows() {
  const toon = render2D.mode === 'toon';
  for (const id of ['rowToonBands', 'rowToonOutline', 'rowToonColor']) {
    document.getElementById(id).style.display = toon ? '' : 'none';
  }
  // 互動預覽只有 path tracing 才用得到
  const ptOnly = render2D.mode === 'pt';
  document.getElementById('previewMode').closest('.row').style.display = ptOnly ? '' : 'none';
}
document.getElementById('renderMode').addEventListener('change', (e) => {
  render2D.mode = e.target.value;
  if (render2D.mode === 'pt') pathTracer.reset();  // 切回來要重新累積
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

// ---------- 互動預覽 UI ----------
function syncPreviewRows() {
  // 預覽解析度只對低解析度追蹤有意義
  document.getElementById('rowLowRes').style.display = preview.mode === 'lowres' ? '' : 'none';
}
document.getElementById('previewMode').addEventListener('change', (e) => {
  preview.mode = e.target.value;
  applyPreviewMode();
  syncPreviewRows();
});
bindSlider('lowResScale', num2, (v) => {
  preview.lowResScale = v;
  applyPreviewMode();
});
bindSlider('fadeDur', (v) => `${Math.round(v)}`, (v) => {
  preview.fade = v;
  applyPreviewMode();
});
syncPreviewRows();

// ---------- 鏡頭 UI ----------
bindSlider('focalLen', (v) => `${Math.round(v)}mm`, (v) => { lens.focalLength = v; applyLens(); });
bindSlider('fStop', (v) => `f/${(+v).toFixed(1)}`, (v) => { lens.fStop = v; applyLens(); });
bindSlider('focusDist', num2, (v) => {
  lens.focusDistance = v;
  // 手動調整對焦環就等於關掉自動對焦，否則下一次轉視角就被蓋掉
  if (lens.autoFocus) {
    lens.autoFocus = false;
    document.getElementById('autoFocusChk').checked = false;
  }
  applyLens();
});
bindSlider('bladeRot', deg, (v) => { lens.bladeRotation = v; applyLens(); });
bindSlider('anamorphic', num2, (v) => { lens.anamorphic = v; applyLens(); });
bindSlider('distortK1', num3, (v) => { lens.k1 = v; applyLens(); });
document.getElementById('dofChk').addEventListener('change', (e) => {
  lens.dof = e.target.checked;
  applyLens();
});
document.getElementById('autoFocusChk').addEventListener('change', (e) => {
  lens.autoFocus = e.target.checked;
  if (syncAutoFocus()) applyLens();
});
document.getElementById('blades').addEventListener('change', (e) => {
  lens.blades = parseInt(e.target.value, 10);
  applyLens();
});

document.getElementById('btnPause').addEventListener('click', (e) => {
  paused = !paused;
  e.target.textContent = paused ? '繼續渲染' : '暫停渲染';
});
document.getElementById('btnReset').addEventListener('click', () => pathTracer.reset());
document.getElementById('btnView').addEventListener('click', () => {
  camera.position.set(1.8, 1.25, 3.2);
  controls.target.set(0, 0.45, 0);
  controls.update();
  pathTracer.updateCamera();
});
// ---------- 輸出：PNG（螢幕所見）與 DNG（線性 RAW） ----------
// PNG 存的是畫面：已色調映射、8-bit、亮部已壓縮。
// DNG 存的是 path tracer 累積緩衝裡「色調映射之前」的 32-bit 浮點輻射值，
// 亮部保留額外寬容度，可以在 Lightroom / Camera Raw 用曝光與高光還原救回來。
// （NEF 是 Nikon 專有的感光元件馬賽克格式，渲染輸出寫不出合法的 NEF；
//   DNG 的 LinearRaw 才是規格允許、給已去馬賽克 RGB 用的 RAW 容器。）

function downloadBlob(blob, name) {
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
  pathTracer.renderSample(); // 重繪一次乾淨畫面，照片裡不含燈光圖示
  renderer.domElement.toBlob((b) => downloadBlob(b, `studio-${stamp()}.png`), 'image/png');
});

// 讀回累積緩衝：FloatType RGBA，內容已是各取樣的平均值（線性、未映射）
function captureLinearRGB() {
  const target = pathTracer._pathTracer && pathTracer._pathTracer.target;
  if (!target) throw new Error('找不到 path tracer 的累積緩衝');
  const w = target.width, h = target.height;
  const src = new Float32Array(w * h * 4);
  renderer.readRenderTargetPixels(target, 0, 0, w, h, src);
  return { w, h, src };
}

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
    e(272, TT.ASCII, ascii('Path Tracer')),
    e(273, TT.LONG, [0]),                 // StripOffsets：排版後填入
    e(274, TT.SHORT, [1]),                // Orientation
    e(277, TT.SHORT, [3]),                // SamplesPerPixel
    e(278, TT.LONG, [h]),                 // RowsPerStrip
    e(279, TT.LONG, [imageBytes]),        // StripByteCounts
    e(284, TT.SHORT, [1]),                // PlanarConfiguration：交錯
    e(305, TT.ASCII, ascii('Virtual Studio (three-gpu-pathtracer)')),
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
      const { w, h, src } = captureLinearRGB();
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
// image gen model 沒辦法從單張圖可靠地換角度，但也不需要——角度由 path tracer 決定。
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
  const prevCyc = cyclorama.visible;

  scene.background = null; // 背景清成 0，這樣「沒有幾何」可以被明確辨認
  if (kind === 'mask') cyclorama.visible = false;
  scene.overrideMaterial = isDepth ? aovDepthMat : (kind === 'normal' ? aovNormalMat : aovMaskMat);

  renderer.setRenderTarget(rt);
  renderer.setClearColor(0x000000, 1);
  renderer.clear();
  renderer.render(scene, camera);

  const buf = isDepth ? new Float32Array(w * h * 4) : new Uint8Array(w * h * 4);
  renderer.readRenderTargetPixels(rt, 0, 0, w, h, buf);

  scene.overrideMaterial = null;
  scene.background = prevBg;
  cyclorama.visible = prevCyc;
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
    if (lens.k1 !== 0) text += '　⚠ 鏡頭畸變不為 0，條件圖不會畸變、與成品會有偏差';
    msg.textContent = text;
    msg.style.color = lens.k1 !== 0 ? '#e8a13c' : 'var(--dim)';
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
  camera.setFocalLength(lens.focalLength);
  camera.updateProjectionMatrix();
  pathTracer.updateCamera();
}
// 防抖動：拖曳視窗大小時不要每一格都重置取樣累積
let resizeTimer = 0;
window.addEventListener('resize', () => {
  clearTimeout(resizeTimer);
  resizeTimer = setTimeout(resize, 150);
});

// ---------- 一般渲染（光柵化）與卡通著色 ----------
// Toon 本質上是光柵化的技法：把連續的光照量化成幾個色階，再加描邊。
// Path tracing 算的是物理正確的光傳輸，沒有「卡通」這種東西，
// 所以這裡是另一條渲染路徑，而不是疊在 path tracing 結果上的濾鏡。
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
      gradientMap: gradientMap || buildGradientMap(render2D.bands),
      side: src.side !== undefined ? src.side : THREE.FrontSide,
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
      vec3 p = position + normalize(normal) * uThickness;
      gl_Position = projectionMatrix * modelViewMatrix * vec4(p, 1.0);
    }`,
  fragmentShader: /* glsl */`
    uniform vec3 uColor;
    void main() { gl_FragColor = vec4(uColor, 1.0); }`,
  side: THREE.BackSide,
});

function eachSceneMesh(fn) {
  scene.traverse((o) => { if (o.isMesh && o.material) fn(o); });
}

function renderRaster(toon) {
  renderer.setRenderTarget(null);
  renderer.clear();

  if (toon) {
    // 第一趟：外推的背面，形成輪廓
    outlineMat.uniforms.uThickness.value = render2D.outline;
    outlineMat.uniforms.uColor.value.set(render2D.outlineColor);
    scene.overrideMaterial = outlineMat;
    renderer.render(scene, camera);
    scene.overrideMaterial = null;

    // 第二趟：卡通著色的正面，疊在輪廓之上
    const swapped = [];
    eachSceneMesh((o) => { swapped.push([o, o.material]); o.material = toonMaterial(o.material); });
    renderer.autoClear = false;
    renderer.render(scene, camera);
    renderer.autoClear = true;
    for (const [o, mat] of swapped) o.material = mat;
  } else {
    renderer.render(scene, camera);
  }

  if (showHelpers) {
    renderer.autoClear = false;
    renderer.clearDepth();
    renderer.render(overlayScene, camera);
    renderer.autoClear = true;
  }
}

function animate() {
  requestAnimationFrame(animate);
  controls.update();

  if (render2D.mode !== 'pt') {
    renderRaster(render2D.mode === 'toon');
    statusEl.innerHTML = render2D.mode === 'toon'
      ? `卡通著色　|　${render2D.bands} 階　|　燈：${lights.filter(l => l.enabled).length} 盞`
      : `一般渲染（光柵化）　|　燈：${lights.filter(l => l.enabled).length} 盞`;
    return;
  }

  if (!paused) {
    pathTracer.renderSample();
    if (showHelpers) {
      // 燈光圖示與拖曳箭頭畫在 path tracing 結果上層
      renderer.autoClear = false;
      renderer.clearDepth();
      renderer.render(overlayScene, camera);
      renderer.autoClear = true;
    }
  }
  statusEl.innerHTML = pathTracer.isCompiling
    ? '首次啟動：編譯 shader 中…（約幾秒）'
    : `取樣數：${Math.floor(pathTracer.samples)}　|　燈：${lights.filter(l => l.enabled).length} 盞`;
}

// ---------- 啟動 ----------
resize();

// 預設雙燈：主燈（左前上方偏暖）＋補光（右側較弱偏冷）
createLight('softbox', { azimuth: -38, elevation: 45, distance: 2.2, intensity: 8, kelvin: 5300, width: 1.2, height: 1.2 });
createLight('softbox', { azimuth: 55, elevation: 18, distance: 2.6, intensity: 2.5, kelvin: 7000, width: 1.4, height: 1.0 });
selectLight(lights[0]);

applyLens(); // 用 mm 設定視角，並依景深開關決定要不要編譯景深程式碼
syncAutoFocus();

rebuildScene();
animate();

// 預載內建香水瓶模型；萬一檔案不在就退回程式生成的戒指，畫面不會開天窗
// 失敗時不放替代品，錯誤訊息會顯示在面板上（場景仍有背景牆可打光）
loadDemoProduct('perfumeGlb').catch(() => {});


// 除錯用
window.__studio = {
  THREE, pathTracer, scene, camera, renderer, lights, helperMap, tc, overlayScene,
  lens, applyLens, syncAutoFocus, renderAOV, aovToCanvas, preview, applyPreviewMode,
  render2D, renderRaster, buildGradientMap,
  DEMO_PRODUCTS, loadDemoProduct, productGroup,
  getMatList: () => matList, selectMaterial, getSelectedMat: () => selectedMat,
  captureLinearRGB, linearToU16, encodeLinearDNG,
  getSelected: () => selected,
};
