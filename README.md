# 虛擬攝影棚 — Ray Tracing 打光模擬

在瀏覽器裡模擬商品攝影棚：丟入商品模型、擺放攝影燈，
用 GPU path tracing（three-gpu-pathtracer）計算真實的光線反彈——
柔光箱的漸層陰影、玻璃折射、金屬反射都是物理正確的。

## 啟動

```bash
npm start        # 同時啟動攝影棚與 ComfyUI
```

Windows 也可以直接雙擊 `start.bat`。

`start.js` 會一併帶起兩個服務，輸出用 `[studio]` / `[comfy]` 前綴區分，Ctrl+C 一次關掉兩個：

| 服務 | 位址 |
|------|------|
| 虛擬攝影棚 | http://localhost:8080 |
| ComfyUI | http://localhost:8188 |

ComfyUI 的位置會自動尋找（`~/ComfyUI`、`../ComfyUI`、`~/Desktop/ComfyUI`、`C:\ComfyUI`），
也可以用環境變數指定：

```bash
COMFY_PATH=D:\AI\ComfyUI npm start
COMFY_PORT=8189 PORT=3000 npm start
```

**找不到 ComfyUI 也能跑**——只啟動攝影棚，AI 生成功能停用，其餘功能不受影響。
只想開攝影棚的話用 `npm run serve`。

開發模式的相依套件（three.js 等）走 CDN import map（見 `index.html` 底部），
所以改 `main.js` / `index.html` 之後**重新整理瀏覽器就看得到**，不需要任何打包步驟。
需要網路；換 three 版本時記得 import map 和 package.json 一起改。

### 安裝 ComfyUI

```bash
git clone --depth 1 https://github.com/comfyanonymous/ComfyUI.git ~/ComfyUI
cd ~/ComfyUI && python -m venv venv
venv\Scripts\pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu128
venv\Scripts\pip install -r requirements.txt
```

CUDA 版本要對應顯卡與**驅動**：RTX 50 系列（Blackwell, sm_120）需要 cu128 以上；
cu130 另外需要 580 以上的驅動，驅動不夠會出現 `cudaErrorNotSupported`。
用 `nvidia-smi` 看驅動支援到哪個 CUDA 版本。

模型放這兩個位置（8 GB VRAM 建議用 SD1.5 系）：

- `models/checkpoints/` — inpainting 專用 checkpoint
- `models/controlnet/` — depth 版 ControlNet

## 建置離線單檔版

```bash
npm install      # 第一次需要（抓 esbuild 和 three，用於打包與內嵌解碼器）
npm run build    # 產生 standalone.html（約 7.6 MB，含內建模型）
```

`standalone.html` 是完全自足的單一檔案：不需要伺服器、不需要網路、
直接雙擊就能開。Draco / KTX2 / Meshopt 解碼器與 `models/` 底下的 GLB
都以 base64 內嵌在裡面，方便分享給別人。

想加更多內建商品：把 `.glb` 丟進 `models/`，在 `main.js` 的 `DEMO_PRODUCTS`
加一行 `{ name: '顯示名稱', file: 'models/檔名.glb' }`，再到 `index.html`
的下拉選單補一個 `<option>` 即可；重新 `npm run build` 就會一起內嵌。

## AI 生成（ComfyUI 串接）

面板最下方的「AI 生成」可以把算好的圖直接送進本機 ComfyUI，做「保留商品、只重畫周圍」的加工
（例如在周圍加裝飾、換場景）。

```bash
# 先啟動 ComfyUI（預設 127.0.0.1:8188），再啟動本專案
npm start
```

`serve.js` 會把 `/comfy/*` 反向代理到 ComfyUI，所以**不需要**替 ComfyUI 加 `--enable-cors-header`。
換位址用環境變數：`COMFY_URL=http://127.0.0.1:8189 npm start`。

運作方式：

1. 上傳三張圖到 ComfyUI：成品 PNG、遮罩、深度圖（都用目前鏡頭、像素對齊）
2. 組出 inpaint 工作流送進 `/prompt`：
   - 遮罩經 `InvertMask` 反轉 → 重畫的是**周圍**，商品本身受保護不動
   - 深度圖進 `ControlNetApplyAdvanced` → 鎖住空間關係，透視不會跑掉
3. 輪詢 `/history/{id}`，取回圖片顯示並可下載

模型清單是連線時從 ComfyUI 的 `/object_info` 讀你**實際安裝**的東西，不寫死任何模型名稱。
沒安裝 ControlNet 也能跑，只是會退回純遮罩重繪並跳提示。

此功能需要伺服器，離線的 `standalone.html` 用不了。

### 不想用內建串接？直接拿工作流檔

`comfyui/` 底下有現成的工作流，手動匯出三張圖後拖進 ComfyUI 就能用，
不需要跑本專案的伺服器：

- `comfyui/virtual-studio-inpaint.json`——UI 格式，拖進畫布
- `comfyui/virtual-studio-inpaint-api.json`——API 格式，送 `/prompt`

細節見 [comfyui/README.md](comfyui/README.md)。

## 功能

- **商品模型**：把 `.glb` 拖進畫面即可載入（`.gltf` 請連同貼圖與 `.bin` 整批一起拖）。
  支援 Draco / KTX2 / Meshopt 壓縮；載入後自動置中、落地、縮放，並顯示網格／材質／貼圖數量診斷。
- **示範商品**：開啟就自動載入 `models/perfume-bottle.glb`（內建香水瓶模型，含完整 PBR 貼圖）。
  拖入自己的模型後，選單會多一個「（拖入）檔名」項目，隨時可以選回內建那顆。
- **燈光**：柔光箱（面光源）、聚光燈、點光源，數量不限。
  點畫面中的燈光圖示選取、拖曳箭頭直接移動位置，或用滑桿調整
  水平角度／仰角／距離／強度／色溫（2000K–10000K）；柔光箱可調尺寸、聚光燈可調光束角度與柔邊。
- **環境與背景**：環境天光強度、無縫弧形背景牆（cyclorama）的顏色與粗糙度。
- **鏡頭**：用的是 `PhysicalCamera`（真實鏡頭模型），不只是針孔。
  - *焦距*：18–200mm，就是現實中的數字（35mm 片幅）。長焦會壓縮透視並裁切構圖。
  - *景深*：關閉時 `fStop = Infinity`，`bokehSize` 為 0，函式庫會關掉 `FEATURE_DOF`，
    連景深程式碼都不編譯——是真正的針孔，沒有額外成本。
  - *光圈*：f/0.7–f/22。散景大小 = 焦距 ÷ f 值（公釐），場景以公尺為單位。
  - *對焦距離*：預設自動對焦到商品（跟著 OrbitControls 的目標點）；
    一旦手動轉對焦環就會自動關掉自動對焦。
  - *光圈葉片*：0 = 圓形散景；5–9 葉會產生對應的多邊形散景，可再調旋轉角度。
  - *變形比*：不是 1 時散景拉成橢圓，模擬變形寬螢幕鏡頭。
  - *鏡頭畸變*：Brown-Conrady 徑向模型，正值 = 桶狀（廣角鏡典型）、負值 = 枕狀（望遠鏡典型）。
    作用在**光線產生階段**（`patchLensDistortion()` 直接修補函式庫著色器裡的 NDC），
    不是事後扭曲畫面，所以不會重新取樣、不會損失邊緣畫質，散景也會跟著一起變形。
    範圍限制在 ±0.15：k1 再更負時 `r(1+k1r²)` 會在 `r > 1/√(3|k1|)` 之後轉為遞減，
    角落光線往回摺、畫面出現鏡像（NDC 角落半徑是 √2，安全上限為 1/6）。
    燈光位置圖示是光柵化畫的、不會跟著畸變，畸變拉大時圖示位置會與畫面略有偏差。

  開啟景深會增加雜訊、拖慢收斂，這是取樣光圈面積的必然代價。
- **渲染**：光線反彈數、解析度比例、曝光；畫面靜止時持續累積取樣、雜訊逐漸消失。
  沒有降噪後處理——畫面上就是 path tracing 的原始結果，要乾淨就讓它多跑一會兒。
- **輸出**：
  - *PNG*：所見即所得（已色調映射、8-bit、不含燈光圖示）。
  - *DNG（線性 RAW）*：取的是累積緩衝裡**色調映射前**的 32-bit 浮點輻射值，
    寫成符合規格的 Linear Raw DNG（未壓縮 16-bit RGB、sRGB 原色、D65）。
    線性 1.0 對應 8192，白點之上另有 3 EV 亮部空間（`BaselineExposure` 已補回），
    所以過曝的亮部可以在 Lightroom / Camera Raw 拉回來。
    不含燈光圖示；請等取樣收斂再輸出。
  - *AI 生成條件圖*：深度圖、法線圖、遮罩，用目前鏡頭與畫布尺寸算，與 PNG 成品像素對齊。
    給 image gen model 鎖住這個角度用——`depth` 與 `normal` 是 ControlNet 的標準條件輸入，
    遮罩（主體白、背景黑）用來去背或局部重繪。
    深度是線性視距、正規化後近=白遠=黑，匯出時會顯示實際範圍。
    這幾張是**光柵化**的，不會套用鏡頭畸變；`k1` 不為 0 時會與成品有偏差，介面會提示。

  > 為什麼不是 NEF：NEF 是 Nikon 專有格式，內容是特定機型感光元件的 Bayer 馬賽克資料，
  > 還帶加密的 MakerNotes。渲染器沒有感光元件，寫不出合法的 NEF。
  > DNG 的 LinearRaw 就是規格為「已去馬賽克的 RGB」準備的 RAW 容器，才是正確做法。

## 程式導覽（都在 `main.js`，由上而下）

| 區段 | 內容 |
|------|------|
| 基本場景 | renderer、相機、OrbitControls、漸層環境光 |
| 攝影棚背景 | `makeCycloramaGeometry()` 弧形背景牆幾何 |
| 示範商品 | `buildDemoProduct()`、`setProduct()`、模型自動置中縮放 |
| Path Tracer | `WebGLPathTracer` 設定、`rebuildScene()`（幾何變動時重建 BVH） |
| 燈光系統 | 燈的資料結構、`createLight()` / `applyLight()`、色溫轉色 |
| 燈光位置圖示與拖曳 | 覆蓋層場景、TransformControls gizmo、點選選取 |
| 燈光 UI / 商品 UI | 面板 DOM 生成、模型載入（多檔、壓縮格式、載入診斷） |
| 環境 / 渲染 UI | 滑桿綁定、暫停、存檔 PNG |

改動之後要注意的規則：**燈光**的改動呼叫 `pathTracer.updateLights()`、
**材質**呼叫 `updateMaterials()`、**環境**呼叫 `updateEnvironment()`、
**幾何位置／增刪物件**才需要 `rebuildScene()`（成本最高）。

## 檔案

```
index.html       版面與 UI（CDN import map 在底部）
main.js          所有邏輯
models/          內建 GLB 模型（放進來的 .glb 建置時會自動內嵌進單檔版）
serve.js         開發用靜態伺服器（node serve.js，PORT 環境變數可改埠）
build.js         打包 standalone.html
standalone.html  建置產物（離線單檔版）
```
