# models/

放內建 GLB 模型的地方。`build.js` 會把這裡的 `.glb` 以 base64 內嵌進 `standalone.html`。

## 為什麼這裡是空的

`.gitignore` 排除了 `*.glb`——模型檔多半是第三方素材，授權條款各異，
不適合連同程式碼一起散布。請自行放入你有權使用的模型。

## 加一個內建商品

1. 把 `.glb` 放進這個資料夾
2. `main.js` 的 `DEMO_PRODUCTS` 加一行：

   ```js
   myProduct: { name: '顯示名稱', file: 'models/檔名.glb' },
   ```

3. `index.html` 的 `#demoProduct` 下拉選單補一個 `<option value="myProduct">顯示名稱</option>`
4. `npm run build` 重新產生單檔版

## 預設商品

程式預設載入 `models/perfume-bottle.glb`。這個檔案不在版控裡，
所以 clone 之後第一次啟動會在面板顯示載入失敗訊息——放一個同名檔案，
或改掉 `DEMO_PRODUCTS` 的預設值即可。

模型可從 [Poly Haven](https://polyhaven.com/models)（CC0）、
Sketchfab 篩選 CC0/CC-BY、或 [Khronos glTF Sample Models](https://github.com/KhronosGroup/glTF-Sample-Assets) 取得。
