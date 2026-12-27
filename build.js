// 產生 standalone.html：把 main.js 打包進單一 HTML 檔。用法：npm run build
const fs = require('fs');
const path = require('path');
const esbuild = require('esbuild');

async function main() {
  await esbuild.build({
    entryPoints: [path.join(__dirname, 'main.js')],
    bundle: true,
    minify: true,
    format: 'iife',
    outfile: path.join(__dirname, 'dist', 'bundle.js'),
  });

  const html = fs.readFileSync(path.join(__dirname, 'index.html'), 'utf8');
  const bundle = fs.readFileSync(path.join(__dirname, 'dist', 'bundle.js'), 'utf8');
  if (bundle.includes('</script')) throw new Error('bundle 內含 </script>，內嵌會壞掉');

  const headPart = html.slice(html.indexOf('<title>'), html.indexOf('</style>') + '</style>'.length);
  const bodyPart = html.slice(html.indexOf('<div id="app">'), html.indexOf('<script type="importmap">')).trimEnd();

  const out = '<!DOCTYPE html>\n<html lang="zh-Hant">\n<head>\n' +
    '<meta charset="UTF-8">\n<meta name="viewport" content="width=device-width, initial-scale=1.0">\n' +
    headPart + '\n</head>\n<body>\n' + bodyPart + '\n' +
    '<script>\n' + bundle + '\n</script>\n' +
    '</body>\n</html>\n';

  const outFile = path.join(__dirname, 'standalone.html');
  fs.writeFileSync(outFile, out);
  if (process.argv.includes('--artifact')) artifact(out);
  console.log(`standalone.html 已產生（${(out.length / 1024 / 1024).toFixed(2)} MB）`);
}

// npm run build:artifact：Claude artifact 版（dist/artifact/index.html）。
// artifact 的頁面不能連外部網站，影片掃描的模型與求解器載不進來，所以只留攝影棚；也不存 PNG
function artifact(html) {
  const swap = (a, b) => { if (html.split(a).length !== 2) throw new Error('找不到要替換的文字：' + a); html = html.replace(a, () => b); };
  const hide = ['.btnrow:has(#btnScan)', '.btnrow:has(#btnSplat)', '#scanSection .body > .hint', '#btnSave', '.row:has(+ .btnrow #btnDepth)', '.btnrow:has(#btnDepth)', '#aovMsg', '#aovMsg + .hint',
    ...['Method', 'Motion', 'Solver', 'Laps', 'Dir', 'Count', 'Iters'].map((k) => `.row:has(#scan${k})`)];
  swap('</title>', '</title>\n<meta name="claude:search" content="虛擬攝影棚：在 3D 展示台上擺放柔光箱、聚光燈與點光源，即時看到柔和的影子。載入 Gaussian splat 檔（.ply、.splat）後可以重新打光、換背景、套濾鏡或切換卡通著色。Virtual photo studio, product lighting simulator, Gaussian splat viewer with relighting.">');
  swap('</style>', `  ${hide.join(', ')} { display: none; }\n</style>`);
  swap('即時打光模擬與影片 3D 掃描', '即時打光模擬，支援 Gaussian splat');
  swap('拖進畫面即可載入，拖入影片則進行 3D 掃描', '拖進畫面即可載入');
  swap('放開以載入 splat 或影片', '放開以載入 splat');
  swap('<summary>影片 3D 掃描</summary>', '<summary>Splat 調整</summary>');
  swap('儲存 splat（PLY）', '儲存 splat（PLY，zip）');
  swap('儲存 DNG（線性 RAW）', '儲存 DNG（線性 RAW，zip）');
  swap('<script>', '<script>window.STUDIO_HOSTED = true;</script>\n<script>');
  const out = path.join(__dirname, 'dist', 'artifact');
  fs.mkdirSync(out, { recursive: true });
  fs.writeFileSync(path.join(out, 'index.html'), html);
  console.log('dist/artifact/index.html 已產生');
}

main().catch((e) => { console.error(e); process.exit(1); });
