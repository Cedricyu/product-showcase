// 產生 standalone.html：把 main.js 打包、Draco/Basis 解碼器以 base64 內嵌，
// 輸出完全離線可用的單一 HTML 檔。用法：npm run build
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

  // 解碼器直接取自 three 套件內附的檔案，版本永遠跟 three 一致
  const libs = path.join(__dirname, 'node_modules', 'three', 'examples', 'jsm', 'libs');
  const decoderFiles = {
    'basis_transcoder.js': [path.join(libs, 'basis', 'basis_transcoder.js'), 'text/javascript'],
    'basis_transcoder.wasm': [path.join(libs, 'basis', 'basis_transcoder.wasm'), 'application/wasm'],
    'draco_wasm_wrapper.js': [path.join(libs, 'draco', 'gltf', 'draco_wasm_wrapper.js'), 'text/javascript'],
    'draco_decoder.wasm': [path.join(libs, 'draco', 'gltf', 'draco_decoder.wasm'), 'application/wasm'],
  };

  let decoders = '(function(){\n' +
    'function blobUrl(b64, type){ var bin = atob(b64); var arr = new Uint8Array(bin.length); ' +
    'for (var i = 0; i < bin.length; i++) arr[i] = bin.charCodeAt(i); ' +
    'return URL.createObjectURL(new Blob([arr], { type: type })); }\n' +
    'window.__EMBED_DECODERS = {\n';
  for (const [name, [file, type]] of Object.entries(decoderFiles)) {
    decoders += `'${name}': blobUrl('${fs.readFileSync(file).toString('base64')}', '${type}'),\n`;
  }
  decoders += '};\n';

  // 內建模型：models/ 底下的 GLB 也一起內嵌，離線單檔版才有預載商品
  decoders += 'window.__EMBED_MODELS = {\n';
  const modelsDir = path.join(__dirname, 'models');
  const modelFiles = fs.existsSync(modelsDir)
    ? fs.readdirSync(modelsDir).filter((f) => /\.glb$/i.test(f))
    : [];
  for (const name of modelFiles) {
    const bytes = fs.readFileSync(path.join(modelsDir, name));
    console.log(`  內嵌模型 models/${name}（${(bytes.length / 1024 / 1024).toFixed(2)} MB）`);
    decoders += `'models/${name}': blobUrl('${bytes.toString('base64')}', 'model/gltf-binary'),\n`;
  }
  decoders += '};\n})();\n';

  const html = fs.readFileSync(path.join(__dirname, 'index.html'), 'utf8');
  const bundle = fs.readFileSync(path.join(__dirname, 'dist', 'bundle.js'), 'utf8');
  if (bundle.includes('</script')) throw new Error('bundle 內含 </script>，內嵌會壞掉');

  const headPart = html.slice(html.indexOf('<title>'), html.indexOf('</style>') + '</style>'.length);
  const bodyPart = html.slice(html.indexOf('<div id="app">'), html.indexOf('<script type="importmap">')).trimEnd();

  const out = '<!DOCTYPE html>\n<html lang="zh-Hant">\n<head>\n' +
    '<meta charset="UTF-8">\n<meta name="viewport" content="width=device-width, initial-scale=1.0">\n' +
    headPart + '\n</head>\n<body>\n' + bodyPart + '\n' +
    '<script>\n' + decoders + '\n</script>\n<script>\n' + bundle + '\n</script>\n' +
    '</body>\n</html>\n';

  const outFile = path.join(__dirname, 'standalone.html');
  fs.writeFileSync(outFile, out);
  console.log(`standalone.html 已產生（${(out.length / 1024 / 1024).toFixed(2)} MB）`);
}

main().catch((e) => { console.error(e); process.exit(1); });
