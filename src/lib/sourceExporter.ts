import JSZip from 'jszip';

export interface SourceFileEntry {
  path: string;
  description: string;
  content: string;
}

export function getOpenSourceManifest(): SourceFileEntry[] {
  return [
    {
      path: 'README.md',
      description: 'Quickstart guide for running ria locally, offline, or on Firebase Hosting.',
      content: `# ria — Open-Source Browser & Cloud LLM Workspace

License: MIT

## Features
- Dual runtime: Cloud multimodal API (\`/api/ria/*\`) and 100% browser-native Offline WebAssembly + IndexedDB engine.
- Multimodal understanding for images, PDFs, text/code files, and audio clips.
- Persistent learned memory with WASM-accelerated cosine vector search.
- Developer API key generator (SHA-256 hashed), customizable RPM/TPM limits, OpenAI-compatible \`/api/v1/chat/completions\`.
- Real-time token metering and Paystack checkout/verification endpoints.
- One-command deployment to Firebase Hosting + Firestore.

## Run Locally
\`\`\`bash
npm install
cp .env.example .env
# Add GEMINI_API_KEY and optional PAYSTACK_SECRET_KEY
npm run dev
\`\`\`

## Deploy Globally with Firebase
\`\`\`bash
npm run build
firebase deploy --only hosting,firestore:rules
\`\`\`
`,
    },
    {
      path: 'package.json',
      description: 'Node.js & Vite project dependencies.',
      content: JSON.stringify(
        {
          name: 'ria-ai-workspace',
          version: '1.0.0',
          license: 'MIT',
          type: 'module',
          scripts: {
            dev: 'tsx server.ts',
            build: 'vite build && esbuild server.ts --bundle --platform=node --format=esm --packages=external --outfile=server.js',
            start: 'node server.js',
          },
          dependencies: {
            '@google/genai': '^2.4.0',
            express: '^4.21.2',
            firebase: '^12.0.0',
            react: '^19.0.1',
            'react-dom': '^19.0.1',
          },
        },
        null,
        2
      ),
    },
    {
      path: 'firebase.json',
      description: 'Firebase Hosting SPA rewrite and Firestore rules config.',
      content: JSON.stringify(
        {
          hosting: {
            public: 'dist',
            ignore: ['firebase.json', '**/.*', '**/node_modules/**'],
            rewrites: [{ source: '**', destination: '/index.html' }],
          },
          firestore: { rules: 'firestore.rules' },
        },
        null,
        2
      ),
    },
    {
      path: 'src/ria-wasm-kernel.js',
      description: 'Standalone WebAssembly vector similarity engine for any browser.',
      content: `// Standalone ria WebAssembly Kernel (MIT License)
export const RIA_WASM_BYTES = new Uint8Array([
  0x00,0x61,0x73,0x6d,0x01,0x00,0x00,0x00,
  0x01,0x0d,0x02,
  0x60,0x03,0x7d,0x7d,0x7d,0x01,0x7d,
  0x60,0x02,0x7f,0x7f,0x01,0x7d,
  0x03,0x03,0x02,0x00,0x01,
  0x07,0x11,0x02,
  0x03,0x6d,0x61,0x63,0x00,0x00,
  0x05,0x72,0x61,0x74,0x69,0x6f,0x00,0x01,
  0x0a,0x15,0x02,
  0x09,0x00,0x20,0x00,0x20,0x01,0x94,0x20,0x02,0x92,0x0b,
  0x09,0x00,0x20,0x00,0xb2,0x20,0x01,0xb2,0x95,0x0b
]);

export async function createRiaKernel() {
  const { instance } = await WebAssembly.instantiate(RIA_WASM_BYTES, {});
  return instance.exports;
}
`,
    },
    {
      path: 'sdk/riaClient.ts',
      description: 'Zero-dependency TypeScript SDK for third-party integrations.',
      content: `export interface RiaOptions {
  baseUrl: string;
  apiKey: string;
}

export class RiaClient {
  constructor(private opts: RiaOptions) {}

  async chat(messages: Array<{ role: 'system' | 'user' | 'assistant'; content: string }>, config?: { model?: string; thinking_level?: 'minimal' | 'low' | 'medium' | 'high'; web_search?: boolean }) {
    const res = await fetch(\`\${this.opts.baseUrl.replace(/\\/$/, '')}/api/v1/chat/completions\`, {
      method: 'POST',
      headers: {
        'Content-Type': 'application/json',
        Authorization: \`Bearer \${this.opts.apiKey}\`,
      },
      body: JSON.stringify({
        model: config?.model || 'ria-1-fast',
        thinking_level: config?.thinking_level || 'low',
        web_search: config?.web_search || false,
        messages,
      }),
    });
    if (!res.ok) throw new Error(await res.text());
    return res.json();
  }
}
`,
    },
    {
      path: 'offline/ria-standalone.html',
      description: 'Zero-build single-file offline HTML app with WASM + IndexedDB.',
      content: getStandaloneOfflineHtml(),
    },
  ];
}

export function getStandaloneOfflineHtml(): string {
  return `<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width,initial-scale=1" />
<title>ria Offline Standalone</title>
<style>
  body { font-family: system-ui, -apple-system, sans-serif; margin: 0; background: #f8fafc; color: #0f172a; }
  .wrap { max-width: 820px; margin: 36px auto; padding: 0 20px; }
  header { display: flex; justify-content: space-between; align-items: center; border-bottom: 1px solid #e2e8f0; padding-bottom: 14px; margin-bottom: 20px; }
  .log { background: #fff; border: 1px solid #e2e8f0; border-radius: 12px; min-height: 320px; padding: 16px; display: flex; flex-direction: column; gap: 12px; overflow-y: auto; max-height: 55vh; }
  .msg { padding: 10px 14px; border-radius: 10px; line-height: 1.5; font-size: 14px; white-space: pre-wrap; }
  .u { background: #2563eb; color: #fff; align-self: flex-end; max-width: 78%; }
  .a { background: #f1f5f9; color: #0f172a; align-self: flex-start; max-width: 84%; }
  form { display: flex; gap: 8px; margin-top: 12px; }
  input, textarea, button { font: inherit; }
  input[type=text] { flex: 1; padding: 10px 12px; border: 1px solid #cbd5e1; border-radius: 8px; }
  button { background: #0f172a; color: #fff; border: 0; padding: 10px 16px; border-radius: 8px; cursor: pointer; }
  .mem { margin-top: 24px; background: #fff; border: 1px solid #e2e8f0; border-radius: 12px; padding: 16px; }
</style>
</head>
<body>
<div class="wrap">
  <header>
    <h1 style="margin:0;font-size:20px;">ria — Offline Standalone</h1>
    <span id="status" style="font-size:12px;color:#475569;">Initializing WASM...</span>
  </header>
  <div id="log" class="log"></div>
  <form id="chatForm">
    <input id="prompt" type="text" placeholder="Ask ria offline..." required />
    <button type="submit">Send</button>
  </form>
  <div class="mem">
    <h2 style="margin:0 0 8px;font-size:15px;">Teach ria (Saved in IndexedDB)</h2>
    <form id="memForm">
      <input id="memText" type="text" placeholder="Add a fact or note for ria to remember..." required />
      <button type="submit">Save</button>
    </form>
    <div id="memCount" style="font-size:12px;color:#64748b;margin-top:8px;"></div>
  </div>
</div>
<script>
const WASM = new Uint8Array([0,97,115,109,1,0,0,0,1,13,2,96,3,125,125,125,1,125,96,2,127,127,1,125,3,3,2,0,1,7,17,2,3,109,97,99,0,0,5,114,97,116,105,111,0,1,10,21,2,9,0,32,0,32,1,148,32,2,146,11,9,0,32,0,178,32,1,178,149,11]);
let kernel = null;
const dbReq = indexedDB.open('ria_offline_standalone', 1);
let db;
dbReq.onupgradeneeded = () => dbReq.result.createObjectStore('mem', { keyPath: 'id' });
dbReq.onsuccess = () => { db = dbReq.result; refreshCount(); };
WebAssembly.instantiate(WASM, {}).then(r => { kernel = r.instance.exports; document.getElementById('status').textContent = 'WASM Active · IndexedDB Ready'; });
function addMsg(role, text) { const d = document.createElement('div'); d.className = 'msg ' + (role === 'user' ? 'u' : 'a'); d.textContent = text; document.getElementById('log').appendChild(d); }
function refreshCount() {
  if (!db) return;
  const req = db.transaction('mem','readonly').objectStore('mem').count();
  req.onsuccess = () => document.getElementById('memCount').textContent = req.result + ' memories stored locally';
}
document.getElementById('memForm').onsubmit = (e) => {
  e.preventDefault();
  const v = document.getElementById('memText').value.trim();
  if (!v || !db) return;
  db.transaction('mem','readwrite').objectStore('mem').put({ id: Date.now().toString(), text: v });
  document.getElementById('memText').value = '';
  setTimeout(refreshCount, 50);
};
document.getElementById('chatForm').onsubmit = (e) => {
  e.preventDefault();
  const q = document.getElementById('prompt').value.trim();
  if (!q) return;
  document.getElementById('prompt').value = '';
  addMsg('user', q);
  if (!db) return addMsg('a', 'IndexedDB still loading.');
  const req = db.transaction('mem','readonly').objectStore('mem').getAll();
  req.onsuccess = () => {
    const terms = q.toLowerCase().split(/\\W+/).filter(Boolean);
    const hits = req.result.map(item => {
      const words = new Set(item.text.toLowerCase().split(/\\W+/));
      const m = terms.filter(t => words.has(t)).length;
      const score = kernel && terms.length ? kernel.ratio(m, terms.length) : 0;
      return { text: item.text, score };
    }).filter(x => x.score > 0).sort((a,b) => b.score - a.score).slice(0, 3);
    if (hits.length) addMsg('a', 'Matched local memories:\\n' + hits.map(h => '- ' + h.text + ' (' + h.score.toFixed(2) + ')').join('\\n'));
    else addMsg('a', 'No matching local memories yet. Teach ria facts below to search them completely offline.');
  };
};
</script>
</body>
</html>`;
}

export async function downloadRiaSourceZip(): Promise<void> {
  const zip = new JSZip();
  const files = getOpenSourceManifest();
  for (const f of files) {
    zip.file(f.path, f.content);
  }
  const blob = await zip.generateAsync({ type: 'blob' });
  triggerDownload(blob, 'ria-open-source-v1.0.zip');
}

export function downloadOfflineHtml(): void {
  const blob = new Blob([getStandaloneOfflineHtml()], { type: 'text/html;charset=utf-8' });
  triggerDownload(blob, 'ria-offline-standalone.html');
}

export function triggerDownload(blob: Blob, filename: string): void {
  const url = URL.createObjectURL(blob);
  const a = document.createElement('a');
  a.href = url;
  a.download = filename;
  document.body.appendChild(a);
  a.click();
  a.remove();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
}
