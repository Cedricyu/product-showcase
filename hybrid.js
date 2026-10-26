// 混合式渲染器：光柵化 G-buffer + 自寫 shader 的 BVH 光線追蹤
//
// 與 three-gpu-pathtracer 的差別：那個是單體式的，整張圖在一個 shader 裡算完，
// 拿不到分項結果。這裡走的是遊戲引擎的路——先光柵化出幾何資訊，
// 再針對特定效果（陰影、反射、AO）發射光線，最後合成。
// 好處是可以只對需要的部分付出光追成本，壞處是每一項都要自己寫。
//
// 注意：WebGL2 沒有硬體光追，BVH 走訪是 shader 裡的軟體實作，
// 而且 three-mesh-bvh 只提供 first-hit、沒有 any-hit 提早結束，
// 所以陰影光線比硬體光追貴得多。
import * as THREE from 'three';
import { FullScreenQuad } from 'three/addons/postprocessing/Pass.js';
import {
  MeshBVH, MeshBVHUniformStruct, StaticGeometryGenerator,
  shaderStructs, shaderIntersectFunction, SAH,
} from 'three-mesh-bvh';

// ---------- G-buffer ----------
// 三張輸出：
//   0  albedo.rgb  + roughness.a
//   1  世界法線.rgb + metalness.a
//   2  世界座標.rgb + 是否有幾何.a   ← 光線的起點，直接存比從深度反推穩
// 用 ShaderMaterial（非 Raw）：three 會自動補上 #version、position / normal
// 與各矩陣的宣告，也會把 attribute/varying 轉成 GLSL3 的 in/out。
// GLSL3 下 three 不會注入自己的 location 0 輸出，所以 MRT 宣告不會衝突。
const GBUFFER_VERT = /* glsl */`
  out vec3 vWorldPos;
  out vec3 vWorldNormal;
  void main() {
    vec4 wp = modelMatrix * vec4(position, 1.0);
    vWorldPos = wp.xyz;
    vWorldNormal = normalize(mat3(modelMatrix) * normal);
    gl_Position = projectionMatrix * viewMatrix * wp;
  }`;

const GBUFFER_FRAG = /* glsl */`
  precision highp float;
  in vec3 vWorldPos;
  in vec3 vWorldNormal;
  uniform vec3 uAlbedo;
  uniform float uRoughness;
  uniform float uMetalness;
  layout(location = 0) out vec4 gAlbedo;
  layout(location = 1) out vec4 gNormal;
  layout(location = 2) out vec4 gPosition;
  void main() {
    // 背面時把法線翻過來，否則背光面的光照會全黑
    vec3 n = normalize(vWorldNormal);
    if (!gl_FrontFacing) n = -n;
    gAlbedo = vec4(uAlbedo, uRoughness);
    gNormal = vec4(n, uMetalness);
    gPosition = vec4(vWorldPos, 1.0);
  }`;

// G-buffer 檢視：把離屏的幾何資料畫到螢幕，用來確認每個通道是否正確
const DEBUG_FRAG = /* glsl */`
  precision highp float;
  in vec2 vUv;
  uniform sampler2D tAlbedo;
  uniform sampler2D tNormal;
  uniform sampler2D tPosition;
  uniform int uMode;
  uniform vec3 uBoundsMin;
  uniform vec3 uBoundsSize;
  out vec4 outColor;
  void main() {
    vec4 a = texture(tAlbedo, vUv);
    vec4 n = texture(tNormal, vUv);
    vec4 p = texture(tPosition, vUv);
    vec3 c;
    if (uMode == 0)      c = a.rgb;                                  // 基礎色
    else if (uMode == 1) c = n.xyz * 0.5 + 0.5;                      // 世界法線
    else if (uMode == 2) c = (p.xyz - uBoundsMin) / max(uBoundsSize, vec3(1e-4)); // 世界座標
    else if (uMode == 3) c = vec3(a.a);                              // 粗糙度
    else                 c = vec3(n.a);                              // 金屬度
    if (p.a < 0.5) c = vec3(0.04);                                   // 沒有幾何的地方
    outColor = vec4(c, 1.0);
  }`;

const DEBUG_VERT = /* glsl */`
  out vec2 vUv;
  void main() { vUv = uv; gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0); }`;

export const DEBUG_MODES = ['基礎色', '世界法線', '世界座標', '粗糙度', '金屬度'];

export class HybridRenderer {
  constructor(renderer) {
    this.renderer = renderer;
    this.bvh = null;
    this.bvhUniforms = new MeshBVHUniformStruct();
    this.gBuffer = null;
    this._size = [0, 0];
    this._gbufMats = new Map(); // 原材質 → G-buffer 材質
    this._meshes = [];
    this.bounds = new THREE.Box3();

    this._debugMat = new THREE.ShaderMaterial({
      glslVersion: THREE.GLSL3,
      uniforms: {
        tAlbedo: { value: null }, tNormal: { value: null }, tPosition: { value: null },
        uMode: { value: 0 },
        uBoundsMin: { value: new THREE.Vector3() },
        uBoundsSize: { value: new THREE.Vector3(1, 1, 1) },
      },
      vertexShader: DEBUG_VERT,
      fragmentShader: DEBUG_FRAG,
      depthTest: false, depthWrite: false,
    });
    this._quad = new FullScreenQuad(this._debugMat);
  }

  // 畫出指定的 G-buffer 通道（含一次 G-buffer 更新）
  renderDebug(scene, camera, mode) {
    this.renderGBuffer(scene, camera);
    const u = this._debugMat.uniforms;
    u.tAlbedo.value = this.gBuffer.textures[0];
    u.tNormal.value = this.gBuffer.textures[1];
    u.tPosition.value = this.gBuffer.textures[2];
    u.uMode.value = mode;
    u.uBoundsMin.value.copy(this.bounds.min);
    u.uBoundsSize.value.subVectors(this.bounds.max, this.bounds.min);
    const r = this.renderer;
    r.setRenderTarget(null);
    const auto = r.autoClear;
    r.autoClear = false;
    this._quad.render(r);
    r.autoClear = auto;
  }

  // 把整個場景合併成一份幾何並建 BVH。幾何有變動才需要重跑。
  setScene(scene) {
    const meshes = [];
    scene.traverse((o) => {
      if (o.isMesh && o.visible && o.geometry && o.material && !o.material.isFogVolumeMaterial) {
        meshes.push(o);
      }
    });
    this._meshes = meshes;
    if (!meshes.length) { this.bvh = null; return { triangles: 0 }; }

    const gen = new StaticGeometryGenerator(meshes);
    gen.attributes = ['position', 'normal'];
    const merged = gen.generate();
    // 合併後的幾何帶有多個 group，MeshBVH 會為每個 group 建一個根，
    // 但 MeshBVHUniformStruct 只吃單根。清掉 group 讓它建成一棵樹。
    merged.clearGroups();
    this.bvh = new MeshBVH(merged, { strategy: SAH, maxLeafTris: 1 });
    this.bvhUniforms.updateFrom(this.bvh);
    merged.computeBoundingBox();
    this.bounds.copy(merged.boundingBox); // 世界座標檢視要用它正規化
    const tris = merged.index ? merged.index.count / 3 : merged.attributes.position.count / 3;
    this._merged = merged;
    return { triangles: Math.round(tris) };
  }

  setSize(w, h) {
    if (this._size[0] === w && this._size[1] === h) return;
    if (this.gBuffer) this.gBuffer.dispose();
    // count: 3 → MRT。要 FloatType，世界座標的精度 8-bit 完全不夠。
    this.gBuffer = new THREE.WebGLRenderTarget(w, h, {
      count: 3,
      type: THREE.FloatType,
      format: THREE.RGBAFormat,
      minFilter: THREE.NearestFilter,
      magFilter: THREE.NearestFilter,
      depthBuffer: true,
    });
    this._size = [w, h];
  }

  // 每個網格換上帶有自身材質參數的 G-buffer 材質
  _gbufferMaterial(src) {
    let m = this._gbufMats.get(src);
    if (!m) {
      m = new THREE.ShaderMaterial({
        glslVersion: THREE.GLSL3,
        vertexShader: GBUFFER_VERT,
        fragmentShader: GBUFFER_FRAG,
        uniforms: {
          uAlbedo: { value: (src.color || new THREE.Color(1, 1, 1)).clone() },
          uRoughness: { value: src.roughness !== undefined ? src.roughness : 1 },
          uMetalness: { value: src.metalness !== undefined ? src.metalness : 0 },
        },
        side: src.side !== undefined ? src.side : THREE.FrontSide,
      });
      this._gbufMats.set(src, m);
    } else {
      // 材質參數可能被 UI 改過，每次同步
      if (src.color) m.uniforms.uAlbedo.value.copy(src.color);
      if (src.roughness !== undefined) m.uniforms.uRoughness.value = src.roughness;
      if (src.metalness !== undefined) m.uniforms.uMetalness.value = src.metalness;
    }
    return m;
  }

  renderGBuffer(scene, camera) {
    const r = this.renderer;
    const swapped = [];
    for (const mesh of this._meshes) {
      swapped.push([mesh, mesh.material]);
      mesh.material = this._gbufferMaterial(mesh.material);
    }
    const prevTarget = r.getRenderTarget();
    const prevBg = scene.background;
    scene.background = null; // 背景交給合成階段處理，G-buffer 只要幾何
    r.setRenderTarget(this.gBuffer);
    r.setClearColor(0x000000, 0);
    r.clear();
    r.render(scene, camera);
    scene.background = prevBg;
    r.setRenderTarget(prevTarget);
    for (const [mesh, mat] of swapped) mesh.material = mat;
  }

  dispose() {
    if (this.gBuffer) this.gBuffer.dispose();
    for (const m of this._gbufMats.values()) m.dispose();
    this._gbufMats.clear();
    if (this._merged) this._merged.dispose();
    this._quad.dispose();
    this._debugMat.dispose();
  }
}

export { shaderStructs, shaderIntersectFunction };
