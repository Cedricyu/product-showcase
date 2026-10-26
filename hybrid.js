// 混合式渲染器：光柵化 G-buffer + 自寫 shader 的 BVH 光線追蹤
//
// 與 three-gpu-pathtracer 的差別：那個是單體式的，整張圖在一個 shader 裡算完，
// 拿不到分項結果。這裡走的是遊戲引擎的路——先光柵化出幾何資訊，
// 再針對特定效果（陰影、反射、間接光）發射光線，最後合成。
//
// 限制：WebGL2 沒有硬體光追，BVH 走訪是 shader 裡的軟體實作；
// three-mesh-bvh 只提供 first-hit、沒有 any-hit 提早結束，所以陰影光線偏貴。
// 次級光線（反射／間接光）擊中點只能取到頂點層級的基礎色，
// 沒有貼圖與完整 BRDF，所以次級彈射是近似的。
import * as THREE from 'three';
import { FullScreenQuad } from 'three/addons/postprocessing/Pass.js';
import {
  MeshBVH, MeshBVHUniformStruct, StaticGeometryGenerator, FloatVertexAttributeTexture,
  shaderStructs, shaderIntersectFunction, SAH,
} from 'three-mesh-bvh';

const MAX_LIGHTS = 8;

// ---------- G-buffer ----------
// 四張輸出：
//   0  albedo.rgb  + roughness.a
//   1  世界法線.rgb + metalness.a
//   2  世界座標.rgb + 是否有幾何.a   ← 光線的起點，直接存比從深度反推穩
//   3  自發光.rgb   + 環境遮蔽.a
const GBUFFER_VERT = /* glsl */`
  out vec3 vWorldPos;
  out vec3 vWorldNormal;
  out vec2 vUv;
  out vec2 vUv2;
  void main() {
    vec4 wp = modelMatrix * vec4(position, 1.0);
    vWorldPos = wp.xyz;
    vWorldNormal = normalize(mat3(modelMatrix) * normal);
    vUv = uv;
    #ifdef HAS_UV2
      vUv2 = uv2;
    #else
      vUv2 = uv;
    #endif
    gl_Position = projectionMatrix * viewMatrix * wp;
  }`;

const GBUFFER_FRAG = /* glsl */`
  precision highp float;
  in vec3 vWorldPos;
  in vec3 vWorldNormal;
  in vec2 vUv;
  in vec2 vUv2;
  uniform vec3 uAlbedo;
  uniform float uRoughness;
  uniform float uMetalness;
  uniform vec3 uEmissive;
  uniform sampler2D uMap;
  uniform sampler2D uRoughnessMap;
  uniform sampler2D uMetalnessMap;
  uniform sampler2D uNormalMap;
  uniform sampler2D uAoMap;
  uniform sampler2D uEmissiveMap;
  uniform vec4 uHasMap;        // x=基礎色 y=粗糙度 z=金屬度 w=法線
  uniform vec2 uHasMap2;       // x=環境遮蔽 y=自發光
  uniform vec2 uNormalScale;
  uniform float uAoIntensity;
  uniform float uMapIsSRGB;
  layout(location = 0) out vec4 gAlbedo;
  layout(location = 1) out vec4 gNormal;
  layout(location = 2) out vec4 gPosition;
  layout(location = 3) out vec4 gEmissive;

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

    float ao = 1.0;
    if (uHasMap2.x > 0.5) ao = mix(1.0, texture(uAoMap, vUv2).r, uAoIntensity);
    vec3 emissive = uEmissive;
    if (uHasMap2.y > 0.5) emissive *= srgbToLinear(texture(uEmissiveMap, vUv).rgb);

    gAlbedo = vec4(albedo, rough);
    gNormal = vec4(n, metal);
    gPosition = vec4(vWorldPos, 1.0);
    gEmissive = vec4(emissive, ao);
  }`;

const FS_VERT = /* glsl */`
  out vec2 vUv;
  void main() { vUv = uv; gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0); }`;

// G-buffer 檢視：把離屏的幾何資料畫到螢幕，用來確認每個通道是否正確
const DEBUG_FRAG = /* glsl */`
  precision highp float;
  in vec2 vUv;
  uniform sampler2D tAlbedo;
  uniform sampler2D tNormal;
  uniform sampler2D tPosition;
  uniform sampler2D tEmissive;
  uniform int uMode;
  uniform vec3 uBoundsMin;
  uniform vec3 uBoundsSize;
  out vec4 outColor;
  void main() {
    vec4 a = texture(tAlbedo, vUv);
    vec4 n = texture(tNormal, vUv);
    vec4 p = texture(tPosition, vUv);
    vec4 e = texture(tEmissive, vUv);
    vec3 c;
    if (uMode == 0)      c = a.rgb;
    else if (uMode == 1) c = n.xyz * 0.5 + 0.5;
    else if (uMode == 2) c = (p.xyz - uBoundsMin) / max(uBoundsSize, vec3(1e-4));
    else if (uMode == 3) c = vec3(a.a);
    else if (uMode == 4) c = vec3(n.a);
    else                 c = vec3(e.a);
    if (p.a < 0.5) c = vec3(0.04);
    outColor = vec4(c, 1.0);
  }`;

export const DEBUG_MODES = ['基礎色', '世界法線', '世界座標', '粗糙度', '金屬度', '環境遮蔽'];

// ---------- 光照：直接光 + RT 陰影 + RT 反射 + 一次彈射間接光 ----------
const LIGHTING_FRAG = /* glsl */`
  precision highp float;
  precision highp isampler2D;
  precision highp usampler2D;

  ${shaderStructs}
  ${shaderIntersectFunction}

  in vec2 vUv;
  uniform BVH bvh;
  uniform sampler2D tVertexAlbedo;   // 合併幾何的逐頂點基礎色，給次級光線用
  uniform sampler2D tAlbedo;
  uniform sampler2D tNormal;
  uniform sampler2D tPosition;
  uniform sampler2D tEmissive;
  uniform sampler2D tHistory;
  uniform sampler2D tEnv;
  uniform float uEnvIntensity;
  uniform float uHasEnv;
  uniform vec3 uCameraPos;
  uniform vec3 uAmbient;
  uniform float uFrame;
  uniform float uReflectCutoff;      // 粗糙度超過這個值就不發射反射光線
  uniform float uGIStrength;
  uniform int uLightCount;
  uniform int uLightType[${MAX_LIGHTS}];
  uniform vec3 uLightPos[${MAX_LIGHTS}];
  uniform vec3 uLightColor[${MAX_LIGHTS}];
  uniform vec3 uLightU[${MAX_LIGHTS}];
  uniform vec3 uLightV[${MAX_LIGHTS}];
  uniform vec4 uLightParams[${MAX_LIGHTS}];
  out vec4 outColor;

  const float PI = 3.141592653589793;

  float hash(vec3 p) {
    p = fract(p * vec3(443.897, 441.423, 437.195));
    p += dot(p, p.yzx + 19.19);
    return fract((p.x + p.y) * p.z);
  }

  vec3 sampleEnv(vec3 dir) {
    if (uHasEnv < 0.5) return uAmbient;
    vec2 uv = vec2(atan(dir.z, dir.x) * 0.15915494 + 0.5, asin(clamp(dir.y, -1.0, 1.0)) * 0.31830989 + 0.5);
    return texture(tEnv, uv).rgb * uEnvIntensity;
  }

  bool traceRay(vec3 origin, vec3 dir, out vec3 hitPos, out vec3 hitNormal, out vec3 hitAlbedo) {
    uvec4 fi; vec3 fn; vec3 bc; float side; float dist;
    if (!bvhIntersectFirstHit(bvh, origin, dir, fi, fn, bc, side, dist)) return false;
    hitPos = origin + dir * dist;
    hitNormal = normalize(fn) * side;
    // 次級光線只拿得到頂點層級的基礎色——沒有貼圖、沒有完整 BRDF
    hitAlbedo = textureSampleBarycoord(tVertexAlbedo, bc, fi.xyz).rgb;
    return true;
  }

  bool occluded(vec3 origin, vec3 dir, float maxDist) {
    uvec4 fi; vec3 fn; vec3 bc; float side; float dist;
    // 沒有 any-hit 可用，只能做完整的最近交點查詢
    bool hit = bvhIntersectFirstHit(bvh, origin, dir, fi, fn, bc, side, dist);
    return hit && dist < maxDist - 1e-3;
  }

  float distributionGGX(float NdotH, float rough) {
    float a = rough * rough;
    float a2 = a * a;
    float d = NdotH * NdotH * (a2 - 1.0) + 1.0;
    return a2 / max(PI * d * d, 1e-7);
  }
  float geometrySmith(float NdotV, float NdotL, float rough) {
    float k = (rough + 1.0) * (rough + 1.0) / 8.0;
    return (NdotV / (NdotV * (1.0 - k) + k)) * (NdotL / (NdotL * (1.0 - k) + k));
  }

  // 以 N 為軸的餘弦加權半球取樣
  vec3 cosineHemisphere(vec3 N, float r1, float r2) {
    float phi = 2.0 * PI * r1;
    float cosT = sqrt(1.0 - r2);
    float sinT = sqrt(r2);
    vec3 up = abs(N.y) < 0.999 ? vec3(0.0, 1.0, 0.0) : vec3(1.0, 0.0, 0.0);
    vec3 T = normalize(cross(up, N));
    vec3 B = cross(N, T);
    return normalize(T * (cos(phi) * sinT) + B * (sin(phi) * sinT) + N * cosT);
  }

  // 某個位置被所有燈直接照到的輻照度（給次級擊中點用的簡化版，不再射陰影線）
  vec3 directAt(vec3 P, vec3 N) {
    vec3 sum = vec3(0.0);
    for (int i = 0; i < ${MAX_LIGHTS}; i++) {
      if (i >= uLightCount) break;
      vec3 toL = uLightPos[i] - P;
      float d = length(toL);
      vec3 L = toL / max(d, 1e-5);
      float ndl = max(dot(N, L), 0.0);
      if (ndl <= 0.0) continue;
      float atten = 1.0 / max(d * d, 1e-4);
      if (uLightType[i] == 0) atten *= uLightParams[i].x;
      sum += uLightColor[i] * ndl * atten;
    }
    return sum;
  }

  void main() {
    vec4 pos4 = texture(tPosition, vUv);
    vec4 alb4 = texture(tAlbedo, vUv);
    vec4 nrm4 = texture(tNormal, vUv);
    vec4 emi4 = texture(tEmissive, vUv);

    vec3 result;
    if (pos4.w < 0.5) {
      // 沒有幾何：直接看環境
      vec3 dir = normalize(vec3(vUv * 2.0 - 1.0, -1.0));
      result = sampleEnv(normalize(mat3(1.0) * dir));
    } else {
      vec3 P = pos4.xyz;
      vec3 N = normalize(nrm4.xyz);
      vec3 albedo = alb4.rgb;
      float rough = clamp(alb4.a, 0.04, 1.0);
      float metal = clamp(nrm4.a, 0.0, 1.0);
      float ao = emi4.a;
      vec3 V = normalize(uCameraPos - P);
      float NdotV = max(dot(N, V), 1e-4);
      vec3 F0 = mix(vec3(0.04), albedo, metal);
      vec3 diffCol = albedo * (1.0 - metal);

      float seed = hash(P * 13.7 + uFrame * 0.618);
      vec3 sum = emi4.rgb;

      // ---- 直接光 + RT 陰影 ----
      for (int i = 0; i < ${MAX_LIGHTS}; i++) {
        if (i >= uLightCount) break;
        vec3 Lp = uLightPos[i];
        int type = uLightType[i];
        if (type == 0) {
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
          vec3 lightN = normalize(cross(uLightU[i], uLightV[i]));
          atten *= abs(dot(lightN, -L)) * uLightParams[i].x;
        } else if (type == 1) {
          float cosAngle = dot(normalize(uLightU[i]), -L);
          float cosCut = uLightParams[i].x;
          float pen = max(uLightParams[i].y, 1e-3);
          atten *= smoothstep(cosCut, mix(cosCut, 1.0, pen), cosAngle);
        }
        if (atten <= 0.0) continue;

        vec3 origin = P + N * 1e-3 + L * 1e-4;
        if (occluded(origin, L, distL)) continue;

        vec3 H = normalize(V + L);
        float NdotH = max(dot(N, H), 0.0);
        float VdotH = max(dot(V, H), 0.0);
        vec3 F = F0 + (1.0 - F0) * pow(1.0 - VdotH, 5.0);
        float D = distributionGGX(NdotH, rough);
        float G = geometrySmith(NdotV, NdotL, rough);
        vec3 spec = (D * G * F) / max(4.0 * NdotV * NdotL, 1e-5);
        sum += ((1.0 - F) * diffCol / PI + spec) * uLightColor[i] * NdotL * atten;
      }

      // ---- 間接光：每幀一根餘弦加權彈射，靠時域累積收斂 ----
      if (uGIStrength > 0.0) {
        float g1 = hash(P * 3.3 + uFrame * 2.1);
        float g2 = hash(P * 5.9 + uFrame * 1.3 + 7.7);
        vec3 gd = cosineHemisphere(N, g1, g2);
        vec3 hp, hn, ha;
        vec3 bounce;
        if (traceRay(P + N * 1e-3, gd, hp, hn, ha)) {
          bounce = ha * (directAt(hp, hn) + sampleEnv(hn) * 0.5);
        } else {
          bounce = sampleEnv(gd);
        }
        sum += diffCol * bounce * uGIStrength * ao;
      } else {
        sum += diffCol * sampleEnv(N) * ao;
      }

      // ---- 反射：夠光滑才發射光線，粗糙面退回環境 ----
      vec3 R = reflect(-V, N);
      vec3 F = F0 + (1.0 - F0) * pow(1.0 - NdotV, 5.0);
      vec3 refl;
      if (rough <= uReflectCutoff) {
        vec3 hp, hn, ha;
        if (traceRay(P + N * 1e-3, R, hp, hn, ha)) {
          refl = ha * (directAt(hp, hn) + sampleEnv(hn) * 0.5);
        } else {
          refl = sampleEnv(R);
        }
      } else {
        refl = sampleEnv(R);     // 粗糙面用環境近似，不值得射光線
      }
      sum += refl * F * ao;

      result = sum;
    }

    // 時域累積：與歷史畫面做 1/(n+1) 的移動平均
    vec3 prev = texture(tHistory, vUv).rgb;
    outColor = vec4(mix(prev, result, 1.0 / (uFrame + 1.0)), 1.0);
  }`;

export class HybridRenderer {
  constructor(renderer) {
    this.renderer = renderer;
    this.bvh = null;
    this.bvhUniforms = new MeshBVHUniformStruct();
    this.vertexAlbedo = new FloatVertexAttributeTexture();
    this.gBuffer = null;
    this._size = [0, 0];
    this._gbufMats = new Map();
    this._meshes = [];
    this.bounds = new THREE.Box3();
    this.accum = [null, null];
    this.frame = 0;
    this.settings = { reflectCutoff: 0.35, gi: 1.0 };

    this._debugMat = new THREE.ShaderMaterial({
      glslVersion: THREE.GLSL3,
      uniforms: {
        tAlbedo: { value: null }, tNormal: { value: null },
        tPosition: { value: null }, tEmissive: { value: null },
        uMode: { value: 0 },
        uBoundsMin: { value: new THREE.Vector3() },
        uBoundsSize: { value: new THREE.Vector3(1, 1, 1) },
      },
      vertexShader: FS_VERT, fragmentShader: DEBUG_FRAG,
      depthTest: false, depthWrite: false,
    });
    this._quad = new FullScreenQuad(this._debugMat);

    const arr = (n, f) => Array.from({ length: n }, f);
    this._lightMat = new THREE.ShaderMaterial({
      glslVersion: THREE.GLSL3,
      uniforms: {
        bvh: { value: this.bvhUniforms },
        tVertexAlbedo: { value: this.vertexAlbedo },
        tAlbedo: { value: null }, tNormal: { value: null },
        tPosition: { value: null }, tEmissive: { value: null },
        tHistory: { value: null },
        tEnv: { value: null },
        uEnvIntensity: { value: 1 },
        uHasEnv: { value: 0 },
        uCameraPos: { value: new THREE.Vector3() },
        uAmbient: { value: new THREE.Color(0.05, 0.05, 0.06) },
        uFrame: { value: 0 },
        uReflectCutoff: { value: 0.35 },
        uGIStrength: { value: 1 },
        uLightCount: { value: 0 },
        uLightType: { value: arr(MAX_LIGHTS, () => 0) },
        uLightPos: { value: arr(MAX_LIGHTS, () => new THREE.Vector3()) },
        uLightColor: { value: arr(MAX_LIGHTS, () => new THREE.Vector3()) },
        uLightU: { value: arr(MAX_LIGHTS, () => new THREE.Vector3()) },
        uLightV: { value: arr(MAX_LIGHTS, () => new THREE.Vector3()) },
        uLightParams: { value: arr(MAX_LIGHTS, () => new THREE.Vector4()) },
      },
      vertexShader: FS_VERT, fragmentShader: LIGHTING_FRAG,
      depthTest: false, depthWrite: false,
    });
    this._lightQuad = new FullScreenQuad(this._lightMat);

    this._outMat = new THREE.ShaderMaterial({
      glslVersion: THREE.GLSL3,
      uniforms: { tSrc: { value: null }, uExposure: { value: 1 } },
      vertexShader: FS_VERT,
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
  }

  reset() { this.frame = 0; }

  _white() {
    if (!this._whiteTex) {
      this._whiteTex = new THREE.DataTexture(new Uint8Array([255, 255, 255, 255]), 1, 1);
      this._whiteTex.needsUpdate = true;
    }
    return this._whiteTex;
  }

  // 合併場景建 BVH，並把每個網格的基礎色烤成逐頂點屬性——
  // 次級光線擊中時只能靠這個拿到材質顏色，BVH 本身不帶材質資訊。
  setScene(scene) {
    const meshes = [];
    scene.traverse((o) => {
      if (o.isMesh && o.visible && o.geometry && o.material && !o.material.isFogVolumeMaterial) meshes.push(o);
    });
    this._meshes = meshes;
    if (!meshes.length) { this.bvh = null; return { triangles: 0 }; }

    const gen = new StaticGeometryGenerator(meshes);
    gen.attributes = ['position', 'normal'];
    const merged = gen.generate();

    // 趁 clearGroups 之前，用 group 的 materialIndex 把基礎色寫進頂點
    const vCount = merged.attributes.position.count;
    const colors = new Float32Array(vCount * 3);
    colors.fill(0.8);
    const idx = merged.index;
    const groups = merged.groups && merged.groups.length
      ? merged.groups
      : [{ start: 0, count: idx ? idx.count : vCount, materialIndex: 0 }];
    for (const g of groups) {
      const src = meshes[g.materialIndex] || meshes[0];
      const c = (src && src.material && src.material.color) || new THREE.Color(0.8, 0.8, 0.8);
      const end = g.start + g.count;
      for (let i = g.start; i < end; i++) {
        const vi = idx ? idx.getX(i) : i;
        colors[vi * 3] = c.r; colors[vi * 3 + 1] = c.g; colors[vi * 3 + 2] = c.b;
      }
    }
    this.vertexAlbedo.updateFrom(new THREE.BufferAttribute(colors, 3, false));

    // MeshBVHUniformStruct 只吃單根，多個 group 會建成多根
    merged.clearGroups();
    this.bvh = new MeshBVH(merged, { strategy: SAH, maxLeafTris: 1 });
    this.bvhUniforms.updateFrom(this.bvh);
    merged.computeBoundingBox();
    this.bounds.copy(merged.boundingBox);

    if (this._merged) this._merged.dispose();
    this._merged = merged;
    const tris = idx ? idx.count / 3 : vCount / 3;
    return { triangles: Math.round(tris) };
  }

  setSize(w, h) {
    if (this._size[0] === w && this._size[1] === h) return;
    if (this.gBuffer) this.gBuffer.dispose();
    this.gBuffer = new THREE.WebGLRenderTarget(w, h, {
      count: 4, type: THREE.FloatType, format: THREE.RGBAFormat,
      minFilter: THREE.NearestFilter, magFilter: THREE.NearestFilter, depthBuffer: true,
    });
    this._size = [w, h];
    this.frame = 0;
  }

  _gbufferMaterial(src) {
    let m = this._gbufMats.get(src);
    if (!m) {
      m = new THREE.ShaderMaterial({
        glslVersion: THREE.GLSL3,
        vertexShader: GBUFFER_VERT, fragmentShader: GBUFFER_FRAG,
        uniforms: {
          uAlbedo: { value: new THREE.Color(1, 1, 1) },
          uRoughness: { value: 1 }, uMetalness: { value: 0 },
          uEmissive: { value: new THREE.Color(0, 0, 0) },
          uMap: { value: this._white() }, uRoughnessMap: { value: this._white() },
          uMetalnessMap: { value: this._white() }, uNormalMap: { value: this._white() },
          uAoMap: { value: this._white() }, uEmissiveMap: { value: this._white() },
          uHasMap: { value: new THREE.Vector4() },
          uHasMap2: { value: new THREE.Vector2() },
          uNormalScale: { value: new THREE.Vector2(1, 1) },
          uAoIntensity: { value: 1 },
          uMapIsSRGB: { value: 1 },
        },
      });
      this._gbufMats.set(src, m);
    }
    const u = m.uniforms;
    u.uAlbedo.value.copy(src.color || new THREE.Color(1, 1, 1));
    u.uRoughness.value = src.roughness !== undefined ? src.roughness : 1;
    u.uMetalness.value = src.metalness !== undefined ? src.metalness : 0;
    if (src.emissive) u.uEmissive.value.copy(src.emissive).multiplyScalar(src.emissiveIntensity || 1);
    else u.uEmissive.value.setRGB(0, 0, 0);
    u.uMap.value = src.map || this._white();
    u.uRoughnessMap.value = src.roughnessMap || this._white();
    u.uMetalnessMap.value = src.metalnessMap || this._white();
    u.uNormalMap.value = src.normalMap || this._white();
    u.uAoMap.value = src.aoMap || this._white();
    u.uEmissiveMap.value = src.emissiveMap || this._white();
    u.uHasMap.value.set(src.map ? 1 : 0, src.roughnessMap ? 1 : 0, src.metalnessMap ? 1 : 0, src.normalMap ? 1 : 0);
    u.uHasMap2.value.set(src.aoMap ? 1 : 0, src.emissiveMap ? 1 : 0);
    if (src.normalScale) u.uNormalScale.value.copy(src.normalScale);
    u.uAoIntensity.value = src.aoMapIntensity !== undefined ? src.aoMapIntensity : 1;
    // 自訂 shader 不會自動做色彩空間轉換，要自己判斷
    u.uMapIsSRGB.value = (src.map && src.map.colorSpace === THREE.SRGBColorSpace) ? 1 : 0;
    m.side = src.side !== undefined ? src.side : THREE.FrontSide;
    m.defines = src.aoMap && this._hasUv2(src) ? { HAS_UV2: '' } : {};
    return m;
  }

  _hasUv2(src) { return false; } // 多數 glTF 的 aoMap 共用第一組 UV

  renderGBuffer(scene, camera) {
    const r = this.renderer;
    const swapped = [];
    for (const mesh of this._meshes) {
      swapped.push([mesh, mesh.material]);
      mesh.material = this._gbufferMaterial(mesh.material);
    }
    const prevTarget = r.getRenderTarget();
    const prevBg = scene.background;
    scene.background = null;
    r.setRenderTarget(this.gBuffer);
    r.setClearColor(0x000000, 0);
    r.clear();
    r.render(scene, camera);
    scene.background = prevBg;
    r.setRenderTarget(prevTarget);
    for (const [mesh, mat] of swapped) mesh.material = mat;
  }

  renderDebug(scene, camera, mode) {
    this.renderGBuffer(scene, camera);
    const u = this._debugMat.uniforms;
    u.tAlbedo.value = this.gBuffer.textures[0];
    u.tNormal.value = this.gBuffer.textures[1];
    u.tPosition.value = this.gBuffer.textures[2];
    u.tEmissive.value = this.gBuffer.textures[3];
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
      } else return;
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

  render(scene, camera, exposure = 1) {
    const r = this.renderer;
    const w = r.domElement.width, h = r.domElement.height;
    if (!w || !h) return;
    this.setSize(w, h);
    this._ensureAccum(w, h);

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
    u.tVertexAlbedo.value = this.vertexAlbedo;
    u.tAlbedo.value = this.gBuffer.textures[0];
    u.tNormal.value = this.gBuffer.textures[1];
    u.tPosition.value = this.gBuffer.textures[2];
    u.tEmissive.value = this.gBuffer.textures[3];
    u.tHistory.value = this.accum[0].texture;
    u.uCameraPos.value.setFromMatrixPosition(camera.matrixWorld);
    u.uFrame.value = this.frame;
    u.uReflectCutoff.value = this.settings.reflectCutoff;
    u.uGIStrength.value = this.settings.gi;
    const env = scene.environment;
    u.tEnv.value = env || null;
    u.uHasEnv.value = env ? 1 : 0;
    u.uEnvIntensity.value = scene.environmentIntensity !== undefined ? scene.environmentIntensity : 1;

    r.setRenderTarget(this.accum[1]);
    this._lightQuad.render(r);
    this.accum.reverse();
    this.frame++;

    this._outMat.uniforms.tSrc.value = this.accum[0].texture;
    this._outMat.uniforms.uExposure.value = exposure;
    r.setRenderTarget(null);
    const auto = r.autoClear;
    r.autoClear = false;
    this._outQuad.render(r);
    r.autoClear = auto;
  }

  dispose() {
    if (this.gBuffer) this.gBuffer.dispose();
    for (const m of this._gbufMats.values()) m.dispose();
    this._gbufMats.clear();
    if (this._merged) this._merged.dispose();
    if (this._whiteTex) this._whiteTex.dispose();
    this._quad.dispose(); this._debugMat.dispose();
    this._lightQuad.dispose(); this._lightMat.dispose();
    this._outQuad.dispose(); this._outMat.dispose();
    for (const t of this.accum) if (t) t.dispose();
  }
}
