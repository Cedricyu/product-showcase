// 即時攝影棚渲染器：光柵化 + 多格平均。
//
// three 的 RectAreaLight 只有打光、沒有陰影，環境光也不會被物體遮住。這裡的做法：
//   柔光箱陰影  每盞柔光箱配一盞不發光的聚光燈當「陰影探針」，每格在燈面上換一個位置，
//               平均起來就是柔邊半影（取樣範圍由 softness 決定）
//   環境遮蔽    一盞不發光的平行光每格換一個隨機方向，平均起來就是環境光被擋住的比例
//   反鋸齒      每格把畫面偏移不到一個像素
// 移動中每次都重畫開頭同樣的 burst 格取平均，靜止後從那裡接著累積到 SAMPLES 格就停止繪製。
// 兩種情況用的是同一串取樣，所以拖曳與放開時影子不會變樣，只會越來越細緻。
// 平均結果是線性浮點，DNG 直接讀它。
import * as THREE from 'three';
import { FullScreenQuad } from 'three/addons/postprocessing/Pass.js';

export const SAMPLES = 72;
const BURSTS = [12, 6];    // 移動中一次畫幾格；跟不上就降一級，之後不再升回去，免得影子忽粗忽細
const SHADOW_GAP = 0.004;  // 影子與物體的間隙（公尺），太小表面會出現條紋，太大物體像浮著
const MAX_SHADOWS = 5;     // 貼圖單元有上限（多數裝置 16），超過的燈照樣打光但不投影

// ---------- 著色器修改 ----------
// 第 i 盞柔光箱的探針就是第 i 盞聚光燈（探針先加進場景，three 依序編號）
const chunk = THREE.ShaderChunk;
const SHADOW_ARGS = (map, s, c) => `${map}[ i ], ${s}[ i ].shadowMapSize, 1.0, ${s}[ i ].shadowBias, ${s}[ i ].shadowRadius, ${c}[ i ]`;
chunk.lights_fragment_begin = chunk.lights_fragment_begin.replace('rectAreaLight = rectAreaLights[ i ];', `rectAreaLight = rectAreaLights[ i ];
		#if defined( USE_SHADOWMAP ) && ( UNROLLED_LOOP_INDEX < NUM_SPOT_LIGHT_SHADOWS )
			if ( receiveShadow ) {
				float seen = getShadow( ${SHADOW_ARGS('spotShadowMap', 'spotLightShadows', 'vSpotLightCoord')} );
				rectAreaLight.color *= seen;
				#ifdef STAGE
					// 只算朝著燈的面，展示台背光的側面才不會跟著變黑
					float facing = smoothstep( 0.0, 0.2, dot( geometryNormal, normalize( rectAreaLight.position - geometryPosition ) ) );
					stageShade *= 1.0 - ( 1.0 - seen ) * facing * ( spotLightShadows[ i ].shadowIntensity - 1.0 );
				#endif
			}
		#endif`);
// 影子濃度：商品落在展示台與地面（STAGE）上的影子，連補光和環境光也一起壓暗。
// 照物理算，大燈加補光加環境光會把影子沖到看不見。探針的 shadowIntensity 借來傳這盞燈的濃度（1 + 濃度），
// 地面的 ShadowMaterial 也讀它，所以那邊要夾在 1 以內
chunk.shadowmask_pars_fragment = chunk.shadowmask_pars_fragment.replace('spotLight.shadowIntensity', 'min( spotLight.shadowIntensity, 1.0 )');
chunk.lights_fragment_begin = '\nfloat stageShade = 1.0;\n' + chunk.lights_fragment_begin;
// 方向在整個球面上均勻取樣：未被遮住時 4·max(N·L,0) 的平均剛好是 1。
// shadowIntensity 只拿來當開關（移動中為 0）
chunk.lights_fragment_end = `
#ifdef STAGE
	reflectedLight.directDiffuse *= stageShade;
	reflectedLight.directSpecular *= stageShade;
	#if defined( RE_IndirectDiffuse )
		irradiance *= stageShade;
		iblIrradiance *= stageShade;
	#endif
#endif
#if defined( USE_SHADOWMAP ) && defined( RE_IndirectDiffuse ) && NUM_DIR_LIGHT_SHADOWS > 0
	if ( receiveShadow && directionalLightShadows[ 0 ].shadowIntensity > 0.0 ) {
		float ao = 4.0 * max( dot( geometryNormal, directionalLights[ 0 ].direction ), 0.0 );
		if ( ao > 0.0 ) ao *= getShadow( ${SHADOW_ARGS('directionalShadowMap', 'directionalLightShadows', 'vDirectionalShadowCoord').replaceAll('[ i ]', '[ 0 ]')} );
		irradiance *= ao;
		#if defined( RE_IndirectSpecular )
			iblIrradiance *= ao;
			radiance *= ao;
		#endif
	}
#endif
` + chunk.lights_fragment_end;

// Halton 低差異序列：比亂數更快收斂
const halton = (i, b) => { let f = 1, r = 0; while (i > 0) { f /= b; r += f * (i % b); i = Math.floor(i / b); } return r; };

// 環境遮蔽的方向：每 12 格是兩個正八面體（六軸各取正反兩向），之後各組再隨機轉個角度。
// 各方向互相平衡，所以沒被擋住的面亮度不會隨格數起伏；角度挑過，前 6 格單獨用也接近平衡
const AXES = [
  [-0.2036, -0.4425, -0.8734],
  [-0.1061, -0.8768, 0.4690],
  [-0.9733, 0.1881, 0.1316],
  [-0.5604, -0.7845, -0.2658],
  [0.6576, -0.6165, 0.4330],
  [-0.5035, 0.0678, 0.8613],
].map((p) => new THREE.Vector3(...p).normalize());
function skyDirection(n, out) {
  out.copy(AXES[(n % 12) >> 1]).multiplyScalar(n % 2 ? -1 : 1);
  if (n < 12) return out;
  const k = Math.floor(n / 12), u = halton(k, 2), a = 2 * Math.PI * halton(k, 3), b = 2 * Math.PI * halton(k, 5);
  const q = new THREE.Quaternion(Math.sqrt(1 - u) * Math.sin(a), Math.sqrt(1 - u) * Math.cos(a), Math.sqrt(u) * Math.sin(b), Math.sqrt(u) * Math.cos(b));
  return out.applyQuaternion(q);
}

// 上亮下暗的漸層環境（攝影棚天光）。每列同色也不能縮窄：three 以寬度決定預濾波的解析度，太窄會整張變黑
export function gradientEnvironment(top, bottom, exponent = 2) {
  const w = 512, h = 256, data = new Uint16Array(w * h * 4), a = new THREE.Color(top), b = new THREE.Color(bottom), c = new THREE.Color();
  for (let y = 0; y < h; y++) {
    const t = Math.sin(((y + 0.5) / h - 0.5) * Math.PI) * 0.5 + 0.5;
    c.lerpColors(b, a, t ** exponent);
    const px = [c.r, c.g, c.b, 1].map(THREE.DataUtils.toHalfFloat);
    for (let x = 0; x < w; x++) data.set(px, (y * w + x) * 4);
  }
  const tex = new THREE.DataTexture(data, w, h, THREE.RGBAFormat, THREE.HalfFloatType, THREE.EquirectangularReflectionMapping);
  tex.minFilter = tex.magFilter = THREE.LinearFilter;
  tex.needsUpdate = true;
  return tex;
}

export class StudioRenderer {
  constructor(renderer, scene, camera) {
    Object.assign(this, { renderer, scene, camera, samples: 0, burst: 0, slow: 0, idle: 16, splat: null, softness: 0.25, density: 0.7 });
    renderer.shadowMap.enabled = true;
    renderer.shadowMap.type = THREE.PCFShadowMap;
    this.probes = new THREE.Group();
    scene.add(this.probes);          // 必須比使用者的燈先加進場景，編號才對得上
    this.sky = new THREE.DirectionalLight(0x000000, 0);
    this.setupShadow(this.sky, 1024);
    Object.assign(this.sky.shadow.camera, { left: -2, right: 2, top: 2, bottom: -2, near: 0.1, far: 12 });
    this.sky.shadow.bias = -SHADOW_GAP / 12;
    this.sky.shadow.radius = 4; // 邊緣放軟，各方向的影子疊起來才沒有層次痕跡
    scene.add(this.sky, this.sky.target);
    this.center = new THREE.Vector3(0, 0.45, 0);

    this.live = new THREE.WebGLRenderTarget(1, 1, { type: THREE.HalfFloatType }); // 反鋸齒靠多格平均
    this.sum = new THREE.WebGLRenderTarget(1, 1, { type: renderer.extensions.has('EXT_float_blend') ? THREE.FloatType : THREE.HalfFloatType, depthBuffer: false,
      minFilter: THREE.NearestFilter, magFilter: THREE.NearestFilter });
    this.blend = new FullScreenQuad(new THREE.ShaderMaterial({
      uniforms: { map: { value: this.live.texture }, w: { value: 1 } },
      vertexShader: 'varying vec2 vUv; void main() { vUv = uv; gl_Position = vec4( position.xy, 0.0, 1.0 ); }',
      fragmentShader: 'uniform sampler2D map; uniform float w; varying vec2 vUv; void main() { gl_FragColor = vec4( min( texture2D( map, vUv ).rgb, vec3( 100.0 ) ), w ); }',
      transparent: true, depthTest: false, depthWrite: false, toneMapped: false,
    }));
    this.output = new FullScreenQuad(new THREE.ShaderMaterial({
      uniforms: { map: { value: null } },
      vertexShader: 'varying vec2 vUv; void main() { vUv = uv; gl_Position = vec4( position.xy, 0.0, 1.0 ); }',
      fragmentShader: `uniform sampler2D map; varying vec2 vUv;
        void main() { gl_FragColor = vec4( texture2D( map, vUv ).rgb, 1.0 );
          #include <tonemapping_fragment>
          #include <colorspace_fragment>
        }`,
      depthTest: false, depthWrite: false,
    }));
  }

  invalidate() { this.samples = 0; }

  setupShadow(L, size) {
    L.castShadow = true;
    L.shadow.mapSize.set(size, size);
    L.shadow.normalBias = 0.008;
  }

  // 聚光燈的深度是非線性的，固定的 bias 換算成距離會差好幾倍（燈在 2 公尺外時曾達 12 公分，
  // 接觸陰影整個不見），所以依燈到商品的距離換算
  fitShadow(L) {
    const c = L.shadow.camera, d = Math.max(0.2, L.position.distanceTo(this.center));
    c.near = Math.max(0.05, d - 2); c.far = d + 12;
    c.updateProjectionMatrix();
    L.shadow.bias = (-SHADOW_GAP * c.far * c.near) / ((c.far - c.near) * d * d);
  }

  // 燈光增減或開關後呼叫：重新配對探針。柔光箱優先拿陰影名額，因為編號必須從 0 開始連續
  syncLights(lights) {
    this.lights = lights;
    const boxes = lights.filter((l) => l.type === 'softbox' && l.enabled);
    const want = Math.min(boxes.length, MAX_SHADOWS);
    while (this.probes.children.length > want * 2) { const o = this.probes.children[this.probes.children.length - 1]; this.probes.remove(o); if (o.isLight) o.dispose(); }
    while (this.probes.children.length < want * 2) {
      const s = new THREE.SpotLight(0x000000, 1, 0, THREE.MathUtils.degToRad(50), 0.3, 2);
      this.setupShadow(s, 1024);
      this.probes.add(s.target, s);
    }
    this.pairs = boxes.slice(0, want).map((def, i) => ({ def, probe: this.probes.children[i * 2 + 1] }));
    let left = MAX_SHADOWS - boxes.length;
    for (const l of lights) {
      if (l.type === 'softbox') continue;
      const on = l.enabled && left-- > 0;
      if (on && !l.obj.castShadow) this.setupShadow(l.obj, 1024);
      l.obj.castShadow = on;
    }
    this.invalidate();
  }

  // 第 n 格的燈面位置與環境光方向。卡通模式只畫一格，用燈面中心
  jitter(n, toon) {
    const v = new THREE.Vector3();
    const power = ({ def }) => (def.intensity * def.width * def.height) / Math.max(0.1, def.obj.position.distanceToSquared(this.center));
    const key = Math.max(...(this.pairs || []).map(power), 1e-6);
    (this.pairs || []).forEach((pair, i) => {
      const { def, probe } = pair;
      probe.shadow.intensity = toon ? 1 : 1 + this.density * (power(pair) / key); // 主燈的影子最濃，補光按比例
      // softness 1 = 整個燈面都取樣，影子和真實攝影棚一樣柔；大燈靠近小商品時會柔到看不見，所以預設只取中間一塊
      const k = toon ? 0 : this.softness, a = k * (((halton(n + 1, 2) + i * 0.37) % 1) - 0.5), b = k * (((halton(n + 1, 3) + i * 0.61) % 1) - 0.5);
      probe.position.copy(v.set(a * def.width, b * def.height, 0).applyQuaternion(def.obj.quaternion).add(def.obj.position));
      probe.target.position.copy(this.center);
      probe.shadow.radius = toon ? 4 : 1.5;
      this.fitShadow(probe);
      // 卡通材質不吃面光源，改由探針本身打光（輝度 × 面積，色階沒有漸層所以壓低一些）
      probe.color.copy(def.obj.color).multiplyScalar(toon ? 0.55 * def.intensity * def.width * def.height : 0);
    });
    for (const l of this.lights || []) if (l.type !== 'softbox' && l.obj.castShadow) this.fitShadow(l.obj);
    this.sky.target.position.copy(this.center);
    skyDirection(n, this.sky.position).multiplyScalar(6).add(this.center);
    this.sky.shadow.intensity = toon ? 0 : 1;
    // 透明材質：只在一部分的格子投影，平均起來就是半透明的影子
    this.scene.traverse((o) => {
      if (!o.isMesh || o.userData.noShadow) return;
      const m = Array.isArray(o.material) ? o.material[0] : o.material;
      o.castShadow = (m.transparent ? m.opacity : 1) * (1 - 0.7 * (m.transmission || 0)) > (toon ? 0.5 : ((n + 0.5) * 0.618034) % 1);
      o.receiveShadow = true;
      for (const q of [o.material].flat()) q.shadowSide = THREE.DoubleSide; // 預設只畫背面，圓底的東西接觸點會漏光
    });
  }

  resize() {
    const s = this.renderer.getDrawingBufferSize(new THREE.Vector2());
    if (s.x === this.live.width && s.y === this.live.height) return;
    this.live.setSize(s.x, s.y); this.sum.setSize(s.x, s.y);
    this.invalidate();
  }

  // 多畫一格並計入平均；已經累積夠了就不做事
  accumulate() {
    const { renderer: r, camera, live, sum, samples: n } = this;
    this.resize();
    if (n >= SAMPLES) return;
    this.jitter(n, false);
    const { splat } = this;
    if (splat) { // splat 自己投影，替身網格就不投了
      splat.anchor.updateWorldMatrix(true, false);
      splat.caster.matrix.copy(splat.anchor.matrixWorld);
      splat.seed.value = (n * 0.618034) % 1;
      if (!splat.heavy) { splat.standIn.castShadow = false; this.scene.add(splat.caster); }
    }
    // 像素偏移用另一組序列，才不會跟燈面位置連動
    camera.setViewOffset(live.width, live.height, ((n + 0.5) * 0.7548777) % 1 - 0.5, ((n + 0.5) * 0.5698403) % 1 - 0.5, live.width, live.height);
    r.setRenderTarget(live);
    r.render(this.scene, camera);
    if (splat) {
      if (splat.lit) splat.shade(r, this.scene, camera, n);
      this.scene.remove(splat.caster);
    }
    camera.clearViewOffset();
    this.blend.material.uniforms.w.value = 1 / (n + 1);
    const ac = r.autoClear;
    r.autoClear = n === 0;
    r.setRenderTarget(sum);
    this.blend.render(r);
    r.autoClear = ac;
    r.setRenderTarget(null);
    this.samples++;
  }

  settle() { do this.accumulate(); while (this.samples < SAMPLES); }

  present() {
    const r = this.renderer;
    this.output.material.uniforms.map.value = this.sum.texture;
    r.setRenderTarget(null);
    this.output.render(r);
    if (this.splat) this.splat.render(r, this.camera);
  }

  render() {
    this.resize();
    const moving = this.samples === 0, now = performance.now(), dt = now - this.last;
    this.last = now;
    if (this.samples >= SAMPLES) this.idle = Math.min(100, this.idle * 0.9 + dt * 0.1); // 沒在算的時候的間隔（分頁在背景時會被限速）
    if (moving && this.moved && dt < 500) { // 連續移動時才看得出跟不跟得上
      this.slow = dt > Math.max(34, this.idle * 1.6) ? this.slow + 1 : 0;
      if (this.slow > 10 && this.burst < BURSTS.length - 1) { this.burst++; this.slow = 0; }
    }
    this.moved = moving;
    do this.accumulate(); while (moving && this.samples < BURSTS[this.burst]);
    this.present();
  }

  // 平均結果（線性、色調映射前）。splat 是已顯影的顏色，反轉回線性疊上去
  readLinear() {
    this.settle();
    const w = this.sum.width, h = this.sum.height, src = new Float32Array(w * h * 4);
    if (this.sum.texture.type === THREE.FloatType) this.renderer.readRenderTargetPixels(this.sum, 0, 0, w, h, src);
    else {
      const half = new Uint16Array(w * h * 4);
      this.renderer.readRenderTargetPixels(this.sum, 0, 0, w, h, half);
      for (let i = 0; i < src.length; i++) src[i] = THREE.DataUtils.fromHalfFloat(half[i]);
    }
    if (this.splat) this.splat.overLinear(this.renderer, this.camera, src, w, h);
    return { w, h, src };
  }
}
