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
  out vec2 vUv;
  void main() {
    vec4 wp = modelMatrix * vec4(position, 1.0);
    vWorldPos = wp.xyz;
    vWorldNormal = normalize(mat3(modelMatrix) * normal);
    vUv = uv;
    gl_Position = projectionMatrix * viewMatrix * wp;
  }`;

const GBUFFER_FRAG = /* glsl */`
  precision highp float;
  in vec3 vWorldPos;
  in vec3 vWorldNormal;
  in vec2 vUv;
  uniform vec3 uAlbedo;
  uniform float uRoughness;
  uniform float uMetalness;
  uniform sampler2D uMap;
  uniform sampler2D uRoughnessMap;
  uniform sampler2D uMetalnessMap;
  uniform sampler2D uNormalMap;
  uniform vec4 uHasMap;        // x=基礎色 y=粗糙度 z=金屬度 w=法線
  uniform vec2 uNormalScale;
  uniform float uMapIsSRGB;
  layout(location = 0) out vec4 gAlbedo;
  layout(location = 1) out vec4 gNormal;
  layout(location = 2) out vec4 gPosition;

  vec3 srgbToLinear(vec3 c) {
    return mix(c / 12.92, pow((c + 0.055) / 1.055, vec3(2.4)), step(vec3(0.04045), c));
  }

  // 用螢幕空間導數推出切線座標系，這樣不需要模型帶 tangent 屬性
  vec3 perturbNormal(vec3 N, vec3 P, vec2 uvc, vec3 mapN) {
    vec3 q0 = dFdx(P), q1 = dFdy(P);
    vec2 st0 = dFdx(uvc), st1 = dFdy(uvc);
    vec3 S = q0 * st1.y - q1 * st0.y;
    vec3 T = -q0 * st1.x + q1 * st0.x;
    if (dot(S, S) < 1e-12 || dot(T, T) < 1e-12) return N;
    S = normalize(S - N * dot(N, S));
    T = normalize(cross(N, S));
    return normalize(mat3(S, T, N) * mapN);
  }

  void main() {
    vec3 albedo = uAlbedo;
    if (uHasMap.x > 0.5) {
      vec4 t = texture(uMap, vUv);
      albedo *= uMapIsSRGB > 0.5 ? srgbToLinear(t.rgb) : t.rgb;
    }
    // glTF 的 ORM 慣例：粗糙度在 G、金屬度在 B
    float rough = uRoughness * (uHasMap.y > 0.5 ? texture(uRoughnessMap, vUv).g : 1.0);
    float metal = uMetalness * (uHasMap.z > 0.5 ? texture(uMetalnessMap, vUv).b : 1.0);

    // 背面時把法線翻過來，否則背光面的光照會全黑
    vec3 n = normalize(vWorldNormal);
    if (!gl_FrontFacing) n = -n;
    if (uHasMap.w > 0.5) {
      vec3 mapN = texture(uNormalMap, vUv).xyz * 2.0 - 1.0;
      mapN.xy *= uNormalScale;
      n = perturbNormal(n, vWorldPos, vUv, mapN);
    }

    gAlbedo = vec4(albedo, rough);
    gNormal = vec4(n, metal);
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

const MAX_LIGHTS = 8;

// 直接光照 + RT 陰影。
// 每盞燈每幀射一根陰影光線，面光源在燈面上隨機取樣——單幀會有雜訊，
// 靠時域累積收斂成軟陰影。這就是「少量射線 + 時域累積」的做法。
const LIGHTING_FRAG = /* glsl */`
  precision highp float;
  precision highp isampler2D;
  precision highp usampler2D;

  ${shaderStructs}
  ${shaderIntersectFunction}

  in vec2 vUv;
  uniform BVH bvh;
  uniform sampler2D tAlbedo;
  uniform sampler2D tNormal;
  uniform sampler2D tPosition;
  uniform sampler2D tHistory;
  uniform vec3 uCameraPos;
  uniform vec3 uAmbient;
  uniform float uFrame;        // 累積到第幾幀，用於混合比例與亂數種子
  uniform int uLightCount;
  uniform int uLightType[${MAX_LIGHTS}];     // 0=面光 1=聚光 2=點光
  uniform vec3 uLightPos[${MAX_LIGHTS}];
  uniform vec3 uLightColor[${MAX_LIGHTS}];   // 顏色 × 強度
  uniform vec3 uLightU[${MAX_LIGHTS}];       // 面光：半寬軸；聚光：照射方向
  uniform vec3 uLightV[${MAX_LIGHTS}];       // 面光：半高軸
  uniform vec4 uLightParams[${MAX_LIGHTS}];  // 聚光：x=cos(角度) y=柔邊；面光：x=面積
  out vec4 outColor;

  const float PI = 3.141592653589793;

  // 每像素每幀都要不同的亂數，否則累積不會收斂
  float hash(vec3 p) {
    p = fract(p * vec3(443.897, 441.423, 437.195));
    p += dot(p, p.yzx + 19.19);
    return fract((p.x + p.y) * p.z);
  }

  bool occluded(vec3 origin, vec3 dir, float maxDist) {
    uvec4 fi; vec3 fn; vec3 bc; float side; float dist;
    // 沒有 any-hit 可用，只能做完整的最近交點查詢
    bool hit = bvhIntersectFirstHit(bvh, origin, dir, fi, fn, bc, side, dist);
    return hit && dist < maxDist - 1e-3;
  }

  // GGX 高光
  float distributionGGX(float NdotH, float rough) {
    float a = rough * rough;
    float a2 = a * a;
    float d = NdotH * NdotH * (a2 - 1.0) + 1.0;
    return a2 / max(PI * d * d, 1e-7);
  }
  float geometrySmith(float NdotV, float NdotL, float rough) {
    float k = (rough + 1.0) * (rough + 1.0) / 8.0;
    float gv = NdotV / (NdotV * (1.0 - k) + k);
    float gl = NdotL / (NdotL * (1.0 - k) + k);
    return gv * gl;
  }

  void main() {
    vec4 pos4 = texture(tPosition, vUv);
    vec4 alb4 = texture(tAlbedo, vUv);
    vec4 nrm4 = texture(tNormal, vUv);

    vec3 result;
    if (pos4.w < 0.5) {
      result = uAmbient;                       // 沒有幾何：當作環境
    } else {
      vec3 P = pos4.xyz;
      vec3 N = normalize(nrm4.xyz);
      vec3 albedo = alb4.rgb;
      float rough = clamp(alb4.a, 0.04, 1.0);
      float metal = clamp(nrm4.a, 0.0, 1.0);
      vec3 V = normalize(uCameraPos - P);
      float NdotV = max(dot(N, V), 1e-4);
      vec3 F0 = mix(vec3(0.04), albedo, metal);
      vec3 diffCol = albedo * (1.0 - metal);

      vec3 sum = uAmbient * albedo;
      float seed = hash(P * 13.7 + uFrame * 0.618);

      for (int i = 0; i < ${MAX_LIGHTS}; i++) {
        if (i >= uLightCount) break;

        vec3 Lp = uLightPos[i];
        vec3 radiance = uLightColor[i];
        int type = uLightType[i];

        if (type == 0) {
          // 面光：在燈面上隨機取一點，單根光線
          float r1 = hash(P * 7.3 + uFrame + float(i) * 3.1) * 2.0 - 1.0;
          float r2 = hash(P * 11.9 + uFrame * 1.7 + float(i) * 5.7) * 2.0 - 1.0;
          Lp = Lp + uLightU[i] * r1 + uLightV[i] * r2;
        }

        vec3 toL = Lp - P;
        float distL = length(toL);
        vec3 L = toL / max(distL, 1e-5);
        float NdotL = dot(N, L);
        if (NdotL <= 0.0) continue;

        float atten = 1.0 / max(distL * distL, 1e-4);
        if (type == 0) {
          // 面光的朝向衰減：光面背對著色點時不該照到
          vec3 lightN = normalize(cross(uLightU[i], uLightV[i]));
          float cosL = abs(dot(lightN, -L));
          atten *= cosL * uLightParams[i].x;      // × 面積，等於 pdf=1/面積 的蒙地卡羅估計
        } else if (type == 1) {
          float cosAngle = dot(normalize(uLightU[i]), -L);
          float cosCut = uLightParams[i].x;
          float pen = max(uLightParams[i].y, 1e-3);
          atten *= smoothstep(cosCut, mix(cosCut, 1.0, pen), cosAngle);
        }
        if (atten <= 0.0) continue;

        // 沿法線推開一點再發射，避免自我遮蔽造成的痘斑
        vec3 origin = P + N * 1e-3 + L * 1e-4;
        if (occluded(origin, L, distL)) continue;

        vec3 H = normalize(V + L);
        float NdotH = max(dot(N, H), 0.0);
        float VdotH = max(dot(V, H), 0.0);
        vec3 F = F0 + (1.0 - F0) * pow(1.0 - VdotH, 5.0);
        float D = distributionGGX(NdotH, rough);
        float G = geometrySmith(NdotV, NdotL, rough);
        vec3 spec = (D * G * F) / max(4.0 * NdotV * NdotL, 1e-5);
        vec3 kd = (vec3(1.0) - F);
        sum += (kd * diffCol / PI + spec) * radiance * NdotL * atten;
      }
      result = sum;
    }

    // 時域累積：與歷史畫面做 1/(n+1) 的移動平均
    vec3 prev = texture(tHistory, vUv).rgb;
    float w = 1.0 / (uFrame + 1.0);
    outColor = vec4(mix(prev, result, w), 1.0);
  }`;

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

    const arr = (n, f) => Array.from({ length: n }, f);
    this._lightMat = new THREE.ShaderMaterial({
      glslVersion: THREE.GLSL3,
      uniforms: {
        bvh: { value: this.bvhUniforms },
        tAlbedo: { value: null }, tNormal: { value: null }, tPosition: { value: null },
        tHistory: { value: null },
        uCameraPos: { value: new THREE.Vector3() },
        uAmbient: { value: new THREE.Color(0.05, 0.05, 0.06) },
        uFrame: { value: 0 },
        uLightCount: { value: 0 },
        uLightType: { value: arr(MAX_LIGHTS, () => 0) },
        uLightPos: { value: arr(MAX_LIGHTS, () => new THREE.Vector3()) },
        uLightColor: { value: arr(MAX_LIGHTS, () => new THREE.Vector3()) },
        uLightU: { value: arr(MAX_LIGHTS, () => new THREE.Vector3()) },
        uLightV: { value: arr(MAX_LIGHTS, () => new THREE.Vector3()) },
        uLightParams: { value: arr(MAX_LIGHTS, () => new THREE.Vector4()) },
      },
      vertexShader: DEBUG_VERT,
      fragmentShader: LIGHTING_FRAG,
      depthTest: false, depthWrite: false,
    });
    this._lightQuad = new FullScreenQuad(this._lightMat);

    // 把累積結果色調映射後輸出到畫布
    this._outMat = new THREE.ShaderMaterial({
      glslVersion: THREE.GLSL3,
      uniforms: { tSrc: { value: null }, uExposure: { value: 1 } },
      vertexShader: DEBUG_VERT,
      fragmentShader: /* glsl */`
        precision highp float;
        in vec2 vUv;
        uniform sampler2D tSrc;
        uniform float uExposure;
        out vec4 outColor;
        vec3 aces(vec3 x) {
          return clamp((x * (2.51 * x + 0.03)) / (x * (2.43 * x + 0.59) + 0.14), 0.0, 1.0);
        }
        void main() {
          vec3 c = texture(tSrc, vUv).rgb * uExposure;
          outColor = vec4(pow(aces(c), vec3(1.0 / 2.2)), 1.0);
        }`,
      depthTest: false, depthWrite: false,
    });
    this._outQuad = new FullScreenQuad(this._outMat);

    this.accum = [null, null];
    this.frame = 0;
  }

  reset() { this.frame = 0; }

  // 從場景抓燈，轉成 shader 要的格式
  _collectLights(scene) {
    const u = this._lightMat.uniforms;
    let n = 0;
    const right = new THREE.Vector3(), up = new THREE.Vector3(), dir = new THREE.Vector3();
    scene.traverse((o) => {
      if (n >= MAX_LIGHTS || !o.visible || !o.isLight) return;
      const intensity = o.intensity;
      if (!(intensity > 0)) return;
      o.updateMatrixWorld();
      u.uLightPos.value[n].setFromMatrixPosition(o.matrixWorld);
      u.uLightColor.value[n].set(o.color.r * intensity, o.color.g * intensity, o.color.b * intensity);

      if (o.isRectAreaLight) {
        right.setFromMatrixColumn(o.matrixWorld, 0).normalize().multiplyScalar(o.width / 2);
        up.setFromMatrixColumn(o.matrixWorld, 1).normalize().multiplyScalar(o.height / 2);
        u.uLightType.value[n] = 0;
        u.uLightU.value[n].copy(right);
        u.uLightV.value[n].copy(up);
        u.uLightParams.value[n].set(o.width * o.height, 0, 0, 0);
      } else if (o.isSpotLight) {
        dir.setFromMatrixPosition(o.target.matrixWorld).sub(u.uLightPos.value[n]).normalize();
        u.uLightType.value[n] = 1;
        u.uLightU.value[n].copy(dir);
        u.uLightParams.value[n].set(Math.cos(o.angle), o.penumbra, 0, 0);
      } else if (o.isPointLight) {
        u.uLightType.value[n] = 2;
        u.uLightParams.value[n].set(0, 0, 0, 0);
      } else {
        return; // 其他燈型（環境光等）不在這裡處理
      }
      n++;
    });
    u.uLightCount.value = n;
    return n;
  }

  _ensureAccum(w, h) {
    if (this.accum[0] && this.accum[0].width === w && this.accum[0].height === h) return;
    for (const t of this.accum) if (t) t.dispose();
    const opts = { type: THREE.FloatType, format: THREE.RGBAFormat, minFilter: THREE.NearestFilter, magFilter: THREE.NearestFilter };
    this.accum = [new THREE.WebGLRenderTarget(w, h, opts), new THREE.WebGLRenderTarget(w, h, opts)];
    this.frame = 0;
  }

  // 一幀：G-buffer（只在第一幀）→ 光照 + 陰影 → 累積 → 輸出
  render(scene, camera, exposure = 1) {
    const r = this.renderer;
    const w = r.domElement.width, h = r.domElement.height;
    if (!w || !h) return;
    this.setSize(w, h);
    this._ensureAccum(w, h);

    // 幾何與視角沒變時不必重畫 G-buffer；累積歸零代表場景或視角動過
    if (this.frame === 0) {
      this.renderGBuffer(scene, camera);
      // 歷史緩衝也要清掉，否則第一幀會跟舊畫面混在一起
      const prevRT = r.getRenderTarget();
      r.setRenderTarget(this.accum[0]);
      r.setClearColor(0x000000, 0);
      r.clear();
      r.setRenderTarget(prevRT);
    }

    this._collectLights(scene);
    const u = this._lightMat.uniforms;
    u.bvh.value = this.bvhUniforms;
    u.tAlbedo.value = this.gBuffer.textures[0];
    u.tNormal.value = this.gBuffer.textures[1];
    u.tPosition.value = this.gBuffer.textures[2];
    u.tHistory.value = this.accum[0].texture;
    u.uCameraPos.value.setFromMatrixPosition(camera.matrixWorld);
    u.uFrame.value = this.frame;

    r.setRenderTarget(this.accum[1]);
    this._lightQuad.render(r);
    this.accum.reverse();                 // ping-pong
    this.frame++;

    this._outMat.uniforms.tSrc.value = this.accum[0].texture;
    this._outMat.uniforms.uExposure.value = exposure;
    r.setRenderTarget(null);
    const auto = r.autoClear;
    r.autoClear = false;
    this._outQuad.render(r);
    r.autoClear = auto;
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

  // 沒有貼圖時綁這張，避免為了有無貼圖編出多份 shader
  _white() {
    if (!this._whiteTex) {
      this._whiteTex = new THREE.DataTexture(new Uint8Array([255, 255, 255, 255]), 1, 1);
      this._whiteTex.needsUpdate = true;
    }
    return this._whiteTex;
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
          uAlbedo: { value: new THREE.Color(1, 1, 1) },
          uRoughness: { value: 1 },
          uMetalness: { value: 0 },
          uMap: { value: this._white() },
          uRoughnessMap: { value: this._white() },
          uMetalnessMap: { value: this._white() },
          uNormalMap: { value: this._white() },
          uHasMap: { value: new THREE.Vector4() },
          uNormalScale: { value: new THREE.Vector2(1, 1) },
          uMapIsSRGB: { value: 1 },
        },
        side: src.side !== undefined ? src.side : THREE.FrontSide,
      });
      this._gbufMats.set(src, m);
    }
    // 材質參數與貼圖可能被 UI 或換模型改過，每次同步
    const u = m.uniforms;
    u.uAlbedo.value.copy(src.color || new THREE.Color(1, 1, 1));
    u.uRoughness.value = src.roughness !== undefined ? src.roughness : 1;
    u.uMetalness.value = src.metalness !== undefined ? src.metalness : 0;
    u.uMap.value = src.map || this._white();
    u.uRoughnessMap.value = src.roughnessMap || this._white();
    u.uMetalnessMap.value = src.metalnessMap || this._white();
    u.uNormalMap.value = src.normalMap || this._white();
    u.uHasMap.value.set(src.map ? 1 : 0, src.roughnessMap ? 1 : 0, src.metalnessMap ? 1 : 0, src.normalMap ? 1 : 0);
    if (src.normalScale) u.uNormalScale.value.copy(src.normalScale);
    // 自訂 shader 不會自動做色彩空間轉換，要自己判斷
    u.uMapIsSRGB.value = (src.map && src.map.colorSpace === THREE.SRGBColorSpace) ? 1 : 0;
    m.side = src.side !== undefined ? src.side : THREE.FrontSide;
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
    if (this._whiteTex) this._whiteTex.dispose();
    this._quad.dispose();
    this._debugMat.dispose();
    this._lightQuad.dispose();
    this._lightMat.dispose();
    this._outQuad.dispose();
    this._outMat.dispose();
    for (const t of this.accum) if (t) t.dispose();
  }
}

export { shaderStructs, shaderIntersectFunction };
