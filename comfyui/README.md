# ComfyUI 工作流

保留商品、只重畫周圍（在商品四周加裝飾、換場景），透視與空間關係不會跑掉。

| 檔案 | 用途 |
|------|------|
| `virtual-studio-inpaint.json` | **UI 格式**——直接拖進 ComfyUI 畫布，可以看圖、可以改 |
| `virtual-studio-inpaint-api.json` | **API 格式**——`POST /prompt` 用，給程式呼叫 |

## 用法

1. 在虛擬攝影棚匯出三張圖（三張像素已對齊）：
   - 「儲存 PNG」→ 成品圖
   - 「遮罩」→ 商品白、背景黑
   - 「深度圖」→ 近白遠黑
2. 把 `virtual-studio-inpaint.json` 拖進 ComfyUI 畫布。
3. 三個載入節點各自上傳對應的圖：

   | 節點 | 放哪張 |
   |------|--------|
   | `LoadImage`（左上，綠色） | 成品 PNG |
   | `LoadImageMask` | 遮罩（channel 保持 `red`） |
   | `LoadImage`（左下，綠色） | 深度圖 |

4. 在 `CheckpointLoaderSimple` 和 `ControlNetLoader` 選你自己安裝的模型
   （初次載入這兩個節點會是紅色，因為裡面填的是佔位文字，選一下就好）。
5. 改提示詞，按 Queue Prompt。

## 這張圖在做什麼

```
遮罩（商品白）─→ InvertMask ─→ 周圍白 ─┐
成品 PNG ─────────────────────────────┴─→ VAEEncodeForInpaint ─→ KSampler ─→ 輸出
深度圖 ──→ ControlNetApplyAdvanced ─────────────────↗
```

兩個關鍵：

- **`InvertMask`**：匯出的遮罩是「商品白、背景黑」，反轉後變成「周圍白」。
  `VAEEncodeForInpaint` 只重畫白色區域，所以**商品本身完全不動**。
- **深度圖進 ControlNet**：鎖住空間關係，AI 生成的裝飾會落在正確的透視上，
  不會出現漂浮或比例錯亂。

## 參數建議

| 參數 | 建議 | 說明 |
|------|------|------|
| `denoise` | 0.8–0.95 | 只重畫背景，可以放大膽。接縫明顯時調低 |
| ControlNet `strength` | 0.6–1.0 | 越高越貼合原始幾何 |
| `grow_mask_by` | 6 | 遮罩外擴幾個像素，讓接縫過渡自然 |
| `cfg` | 6–8 | |

8 GB VRAM 建議用 SD1.5 系的 **inpainting 專用** checkpoint，比一般模型的接縫乾淨很多，
速度也撐得住。SDXL 在 8 GB 跑得動但要靠 offload，會明顯變慢。

ControlNet 要選 **depth** 版本，且要和 checkpoint 同代（SD1.5 的 ControlNet 不能配 SDXL）。

## 注意

- 鏡頭畸變（`k1`）不為 0 時，條件圖是光柵化畫的、不會畸變，會與成品有偏差——
  要用這套流程時建議把畸變保持 0。
- 這兩個檔案是程式生成的，來源腳本在對話紀錄裡；要改結構的話直接改 JSON 或重新產生皆可。
