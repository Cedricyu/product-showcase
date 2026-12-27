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
  console.log(`standalone.html 已產生（${(out.length / 1024 / 1024).toFixed(2)} MB）`);
}

main().catch((e) => { console.error(e); process.exit(1); });
