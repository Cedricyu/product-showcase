// 一鍵啟動：虛擬攝影棚 + ComfyUI
// 用法：npm start
// ComfyUI 位置可用 COMFY_PATH 環境變數指定，否則自動尋找常見位置。
// 找不到 ComfyUI 時只啟動攝影棚（AI 生成功能會停用，其餘照常運作）。
const { spawn } = require('child_process');
const fs = require('fs');
const path = require('path');
const os = require('os');

const STUDIO_PORT = process.env.PORT || 8080;
const COMFY_PORT = process.env.COMFY_PORT || 8188;

const CANDIDATES = [
  process.env.COMFY_PATH,
  path.join(os.homedir(), 'ComfyUI'),
  path.join(__dirname, '..', 'ComfyUI'),
  path.join(os.homedir(), 'Desktop', 'ComfyUI'),
  'C:\\ComfyUI',
].filter(Boolean);

function findComfy() {
  for (const dir of CANDIDATES) {
    if (!fs.existsSync(path.join(dir, 'main.py'))) continue;
    // 優先用 venv 裡的 python，沒有就退回系統 python
    const venv = process.platform === 'win32'
      ? path.join(dir, 'venv', 'Scripts', 'python.exe')
      : path.join(dir, 'venv', 'bin', 'python');
    return { dir, python: fs.existsSync(venv) ? venv : (process.platform === 'win32' ? 'python' : 'python3') };
  }
  return null;
}

const COLORS = { studio: '\x1b[36m', comfy: '\x1b[35m', warn: '\x1b[33m', reset: '\x1b[0m' };
function prefixed(name, color, stream) {
  let buf = '';
  stream.on('data', (chunk) => {
    buf += chunk.toString();
    const lines = buf.split('\n');
    buf = lines.pop();
    for (const line of lines) {
      if (line.trim()) console.log(`${color}[${name}]${COLORS.reset} ${line}`);
    }
  });
}

const children = [];
function launch(name, color, cmd, args, opts) {
  const child = spawn(cmd, args, { ...opts, stdio: ['ignore', 'pipe', 'pipe'] });
  prefixed(name, color, child.stdout);
  prefixed(name, color, child.stderr);
  child.on('error', (e) => console.log(`${COLORS.warn}[${name}] 啟動失敗：${e.message}${COLORS.reset}`));
  child.on('exit', (code) => {
    console.log(`${color}[${name}]${COLORS.reset} 已結束（代碼 ${code}）`);
    if (name === 'studio') shutdown(); // 攝影棚掛了就整組收掉
  });
  children.push(child);
  return child;
}

let shuttingDown = false;
function shutdown() {
  if (shuttingDown) return;
  shuttingDown = true;
  console.log('\n關閉中…');
  for (const c of children) {
    if (c.exitCode === null) {
      // Windows 上子行程會再開孫行程，要整棵砍掉
      if (process.platform === 'win32') {
        spawn('taskkill', ['/pid', String(c.pid), '/f', '/t'], { stdio: 'ignore' });
      } else {
        c.kill('SIGTERM');
      }
    }
  }
  setTimeout(() => process.exit(0), 800);
}
process.on('SIGINT', shutdown);
process.on('SIGTERM', shutdown);

// ---- 啟動 ----
const comfy = findComfy();
if (comfy) {
  console.log(`${COLORS.comfy}[comfy]${COLORS.reset} 使用 ${comfy.dir}`);
  launch('comfy', COLORS.comfy, comfy.python, ['main.py', '--port', String(COMFY_PORT)], { cwd: comfy.dir });
} else {
  console.log(`${COLORS.warn}[comfy] 找不到 ComfyUI，只啟動攝影棚。${COLORS.reset}`);
  console.log(`${COLORS.warn}        找過：${CANDIDATES.join('、')}${COLORS.reset}`);
  console.log(`${COLORS.warn}        可用 COMFY_PATH 指定位置，或見 README 的安裝說明。${COLORS.reset}`);
}

launch('studio', COLORS.studio, process.execPath, [path.join(__dirname, 'serve.js')], {
  cwd: __dirname,
  env: { ...process.env, PORT: String(STUDIO_PORT), COMFY_URL: `http://127.0.0.1:${COMFY_PORT}` },
});

console.log(`\n  攝影棚  http://localhost:${STUDIO_PORT}`);
if (comfy) console.log(`  ComfyUI http://localhost:${COMFY_PORT}（首次啟動要等十幾秒）`);
console.log('  Ctrl+C 同時關閉兩個服務\n');
