import JSZip from 'jszip';
import {
  STARTER_TRAINING_CORPUS,
  trainRiaBrain,
  type RiaBrainWeights,
} from './riaBrain';

export interface SourceFileEntry {
  path: string;
  description: string;
  content: string;
}

export interface ExportResult {
  url: string;
  filename: string;
  sizeBytes: number;
  version: string;
  weightsVersion?: string;
  fileCount?: number;
}

let cachedFallbackWeights: RiaBrainWeights | null = null;

function getEmbeddedWeights(weights?: RiaBrainWeights | null): RiaBrainWeights {
  if (
    weights &&
    Array.isArray(weights.W1) &&
    weights.W1.length > 0 &&
    Array.isArray(weights.knowledge)
  ) {
    return weights;
  }
  if (!cachedFallbackWeights) {
    cachedFallbackWeights = trainRiaBrain(
      STARTER_TRAINING_CORPUS.map((s, idx) => ({
        id: `starter_${idx}`,
        kind: s.kind,
        intent: s.intent,
        prompt: s.prompt,
        response: s.response,
        source: 'starter' as const,
      })),
      {
        version: '1.0.0-starter',
        epochs: 35,
        learningRate: 0.04,
      }
    );
  }
  return cachedFallbackWeights;
}

function buildCompactWeightsPayload(weights: RiaBrainWeights): RiaBrainWeights {
  return {
    version: weights.version,
    architecture: weights.architecture,
    optimizer: weights.optimizer || 'adam',
    vocab: (weights.vocab || []).slice(0, 2200),
    intents: weights.intents || ['general'],
    inputDim: weights.inputDim || 128,
    hiddenDim: weights.hiddenDim || 48,
    W1: weights.W1,
    b1: weights.b1,
    W2: weights.W2,
    b2: weights.b2,
    ngrams: weights.ngrams || {},
    trigrams: weights.trigrams || {},
    dictionary: weights.dictionary || {},
    synonyms: weights.synonyms,
    knowledge: weights.knowledge || [],
    trainingStats: {
      ...weights.trainingStats,
      lossHistory: (weights.trainingStats?.lossHistory || []).slice(-12),
    },
  };
}

function serializeWeightsForHtml(weights: RiaBrainWeights): string {
  // Escape closing script tags and Unicode line separators so embedded JSON always parses cleanly
  return JSON.stringify(weights)
    .replace(/<\//g, '<\\/')
    .replace(/\u2028/g, '\\u2028')
    .replace(/\u2029/g, '\\u2029');
}

export function getOpenSourceManifest(
  weights?: RiaBrainWeights | null,
  displayVersion?: string
): SourceFileEntry[] {
  const activeWeights = buildCompactWeightsPayload(getEmbeddedWeights(weights));
  const effectiveVersion = (displayVersion && displayVersion.trim()) || activeWeights.version;
  const weightsFilename = `weights/ria-core-v${activeWeights.version}-weights.json`;

  return [
    {
      path: 'README.md',
      description: 'Quickstart guide for running ria locally, offline, or on Netlify/Render/Firebase.',
      content: `# ria — Open-Source Browser & Cloud LLM Workspace

License: MIT
Release Version: v${effectiveVersion}
Bundled Weights: ria-core v${activeWeights.version} (${activeWeights.trainingStats.parameterCount.toLocaleString()} params, ${activeWeights.knowledge.length} trained entries, ${Object.keys(activeWeights.dictionary || {}).length} dictionary terms)

## Features
- Dual runtime: Cloud Brain API (\`/api/brain/chat\`) and 100% browser-native Offline WebAssembly + IndexedDB engine.
- Bundled neural weights inside \`${weightsFilename}\` and \`offline/ria-standalone.html\`.
- Persistent learned memory with WASM-accelerated cosine vector search.
- Developer API key generator (SHA-256 hashed), customizable RPM/TPM limits, OpenAI-compatible \`/api/v1/chat/completions\`.
- Real-time token metering and Paystack checkout/verification endpoints.
- One-command deployment to Render + Netlify proxy or Firebase Hosting.

## Run Locally
\`\`\`bash
npm install
cp .env.example .env
npm run dev
\`\`\`

## Offline Standalone Usage
Open \`offline/ria-standalone.html\` in any browser or Android/iOS WebView. Trained \`ria-core\` neural weights, vocabulary, dictionary, and n-grams are embedded directly inside the HTML file.
`,
    },
    {
      path: weightsFilename,
      description: `Trained ria-core v${activeWeights.version} neural MLP weights, dictionary, synonyms, and knowledge index.`,
      content: JSON.stringify(activeWeights, null, 2),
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
            express: '^4.21.2',
            firebase: '^12.0.0',
            'firebase-admin': '^13.0.0',
            jszip: '^3.10.1',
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
        model: config?.model || 'ria-core',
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
      description: `Single-file offline HTML with embedded ria-core v${activeWeights.version} neural weights + IndexedDB.`,
      content: getStandaloneOfflineHtml(activeWeights),
    },
  ];
}

export function getStandaloneOfflineHtml(weights?: RiaBrainWeights | null): string {
  const payload = buildCompactWeightsPayload(getEmbeddedWeights(weights));
  const serializedWeights = serializeWeightsForHtml(payload);
  const dictCount = Object.keys(payload.dictionary || {}).length;
  const qaCount = (payload.knowledge || []).length;
  const paramCount = payload.trainingStats?.parameterCount || (payload.W1.length + payload.b1.length + payload.W2.length + payload.b2.length);

  return `<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width,initial-scale=1" />
<title>ria Offline Standalone (v${payload.version})</title>
<style>
  :root { color-scheme: light dark; }
  * { box-sizing: border-box; }
  body { font-family: system-ui, -apple-system, sans-serif; margin: 0; background: #f8fafc; color: #0f172a; }
  .wrap { max-width: 820px; margin: 24px auto; padding: 0 16px; }
  header { display: flex; flex-wrap: wrap; justify-content: space-between; align-items: center; gap: 8px; border-bottom: 1px solid #e2e8f0; padding-bottom: 12px; margin-bottom: 14px; }
  .badge { font-size: 12px; color: #1d4ed8; background: #eff6ff; border: 1px solid #bfdbfe; padding: 4px 10px; border-radius: 8px; }
  .meta { font-size: 12px; color: #475569; margin-bottom: 12px; display: flex; flex-wrap: wrap; justify-content: space-between; align-items: center; gap: 8px; }
  .log { background: #fff; border: 1px solid #e2e8f0; border-radius: 12px; min-height: 290px; padding: 14px; display: flex; flex-direction: column; gap: 10px; overflow-y: auto; max-height: 52vh; }
  .msg { padding: 10px 14px; border-radius: 10px; line-height: 1.5; font-size: 14px; white-space: pre-wrap; word-break: break-word; }
  .u { background: #2563eb; color: #fff; align-self: flex-end; max-width: 80%; }
  .a { background: #f1f5f9; color: #0f172a; align-self: flex-start; max-width: 88%; }
  .sub { font-size: 11px; color: #64748b; margin-top: 4px; }
  form { display: flex; gap: 8px; margin-top: 12px; }
  input, button, label.btn { font: inherit; }
  input[type=text] { flex: 1; padding: 10px 12px; border: 1px solid #cbd5e1; border-radius: 8px; background: #fff; color: #0f172a; min-width: 0; }
  button, label.btn { background: #0f172a; color: #fff; border: 0; padding: 10px 15px; border-radius: 8px; cursor: pointer; font-size: 13px; white-space: nowrap; }
  label.btn { background: #ffffff; color: #0f172a; border: 1px solid #cbd5e1; padding: 6px 10px; font-size: 12px; }
  .mem { margin-top: 18px; background: #fff; border: 1px solid #e2e8f0; border-radius: 12px; padding: 14px; }
  @media (prefers-color-scheme: dark) {
    body { background: #0b0f17; color: #f1f5f9; }
    header, .log, .mem { border-color: #1e293b; }
    .log, .mem { background: #111827; }
    .a { background: #1e293b; color: #f1f5f9; }
    input[type=text] { background: #0f172a; border-color: #334155; color: #f8fafc; }
    label.btn { background: #1e293b; color: #f1f5f9; border-color: #334155; }
    .badge { background: #172554; color: #93c5fd; border-color: #1e40af; }
    .meta, .sub { color: #94a3b8; }
  }
</style>
</head>
<body>
<div class="wrap">
  <header>
    <div>
      <h1 style="margin:0;font-size:19px;">ria — Offline Standalone</h1>
      <div id="modelMeta" style="font-size:12px;color:#64748b;margin-top:2px;">ria-core v${payload.version} · ${paramCount.toLocaleString()} params · ${qaCount} QA · ${dictCount} dict terms</div>
    </div>
    <span id="status" class="badge">Weights Loaded · Starting Engine</span>
  </header>
  <div class="meta">
    <span>Runs 100% offline using embedded neural MLP weights + dictionary + local memory.</span>
    <label class="btn">Load .json weights<input id="weightsFile" type="file" accept=".json,application/json" style="display:none;" /></label>
  </div>
  <div id="log" class="log"></div>
  <form id="chatForm">
    <input id="prompt" type="text" placeholder="Ask ria offline (questions, definitions, coding, math)..." required />
    <button type="submit">Send</button>
  </form>
  <div class="mem">
    <h2 style="margin:0 0 8px;font-size:15px;">Teach ria (Saved locally)</h2>
    <form id="memForm">
      <input id="memText" type="text" placeholder="Add a fact or note for ria to remember..." required />
      <button type="submit">Save</button>
    </form>
    <div id="memCount" style="font-size:12px;color:#64748b;margin-top:8px;">Loading local memory...</div>
  </div>
</div>
<script id="ria-weights" type="application/json">${serializedWeights}</script>
<script>
(function() {
  var statusEl = document.getElementById('status');
  var metaEl = document.getElementById('modelMeta');
  var logEl = document.getElementById('log');
  var memCountEl = document.getElementById('memCount');
  var BRAIN = null;
  var kernel = null;
  var db = null;
  var localMemories = [];

  try {
    BRAIN = JSON.parse(document.getElementById('ria-weights').textContent || 'null');
  } catch (err) {
    BRAIN = null;
  }

  function updateMeta() {
    if (!BRAIN) {
      metaEl.textContent = 'No weights parsed';
      return;
    }
    var dictN = Object.keys(BRAIN.dictionary || {}).length;
    var qaN = (BRAIN.knowledge || []).length;
    var paramN = (BRAIN.trainingStats && BRAIN.trainingStats.parameterCount) || ((BRAIN.W1 || []).length + (BRAIN.W2 || []).length);
    metaEl.textContent = 'ria-core v' + (BRAIN.version || '1.0') + ' · ' + Number(paramN).toLocaleString() + ' params · ' + qaN + ' QA · ' + dictN + ' dict terms';
  }
  updateMeta();

  var WASM = new Uint8Array([0,97,115,109,1,0,0,0,1,13,2,96,3,125,125,125,1,125,96,2,127,127,1,125,3,3,2,0,1,7,17,2,3,109,97,99,0,0,5,114,97,116,105,111,0,1,10,21,2,9,0,32,0,32,1,148,32,2,146,11,9,0,32,0,178,32,1,178,149,11]);
  if (typeof WebAssembly !== 'undefined' && WebAssembly.instantiate) {
    WebAssembly.instantiate(WASM, {}).then(function(r) {
      kernel = r.instance.exports;
      statusEl.textContent = 'Neural Weights + WASM Active';
    }).catch(function() {
      statusEl.textContent = 'Neural Weights Active (JS Mode)';
    });
  } else {
    statusEl.textContent = 'Neural Weights Active (JS Mode)';
  }

  function loadFallbackMemories() {
    try {
      var raw = localStorage.getItem('ria_offline_mem');
      return raw ? JSON.parse(raw) : [];
    } catch (e) { return []; }
  }
  function saveFallbackMemories(list) {
    try { localStorage.setItem('ria_offline_mem', JSON.stringify(list)); } catch (e) {}
  }

  function refreshMemories() {
    if (db) {
      try {
        var req = db.transaction('mem', 'readonly').objectStore('mem').getAll();
        req.onsuccess = function() {
          localMemories = req.result || [];
          memCountEl.textContent = localMemories.length + ' personal memories stored + ' + ((BRAIN && BRAIN.knowledge && BRAIN.knowledge.length) || 0) + ' trained QA entries loaded';
        };
        req.onerror = function() {
          localMemories = loadFallbackMemories();
          memCountEl.textContent = localMemories.length + ' local memories + ' + ((BRAIN && BRAIN.knowledge && BRAIN.knowledge.length) || 0) + ' trained QA entries';
        };
        return;
      } catch (e) {}
    }
    localMemories = loadFallbackMemories();
    memCountEl.textContent = localMemories.length + ' local memories + ' + ((BRAIN && BRAIN.knowledge && BRAIN.knowledge.length) || 0) + ' trained QA entries loaded';
  }

  try {
    if (typeof indexedDB !== 'undefined') {
      var dbReq = indexedDB.open('ria_offline_standalone', 1);
      dbReq.onupgradeneeded = function() { dbReq.result.createObjectStore('mem', { keyPath: 'id' }); };
      dbReq.onsuccess = function() { db = dbReq.result; refreshMemories(); };
      dbReq.onerror = function() { refreshMemories(); };
    } else {
      refreshMemories();
    }
  } catch (e) {
    refreshMemories();
  }

  document.getElementById('weightsFile').onchange = function(e) {
    var f = e.target.files && e.target.files[0];
    if (!f) return;
    var reader = new FileReader();
    reader.onload = function() {
      try {
        var parsed = JSON.parse(String(reader.result || '{}'));
        if (!parsed || !Array.isArray(parsed.W1) || !Array.isArray(parsed.knowledge)) {
          throw new Error('Invalid ria-core weights JSON');
        }
        BRAIN = parsed;
        docIndex = buildKnowledgeVectors();
        updateMeta();
        addMsg('assistant', 'Loaded new neural weights: ria-core v' + (parsed.version || 'custom') + ' (' + parsed.knowledge.length + ' QA items).');
      } catch (err) {
        addMsg('assistant', 'Could not load JSON weights file: ' + (err && err.message ? err.message : 'invalid JSON'));
      }
    };
    reader.readAsText(f);
  };

  function tokenize(text) {
    return String(text || '').toLowerCase().replace(/[^a-z0-9_+.#]+/g, ' ').trim().split(/\\s+/).filter(Boolean);
  }

  function expandSynonyms(tokens, syns) {
    if (!syns) return tokens;
    var out = tokens.slice();
    var set = {};
    for (var i = 0; i < tokens.length; i++) set[tokens[i]] = true;
    for (var canon in syns) {
      if (set[canon]) continue;
      var alts = syns[canon] || [];
      for (var j = 0; j < alts.length; j++) {
        if (set[alts[j]]) { out.push(canon); set[canon] = true; break; }
      }
    }
    return out;
  }

  function fnv1a(str) {
    var h = 2166136261;
    for (var i = 0; i < str.length; i++) {
      h ^= str.charCodeAt(i);
      h = Math.imul(h, 16777619);
    }
    return h;
  }

  function hashVector(text, dim, syns) {
    var vec = new Float32Array(dim);
    var tokens = expandSynonyms(tokenize(text), syns);
    for (var i = 0; i < tokens.length; i++) {
      var tok = tokens[i];
      var uh = fnv1a(tok);
      vec[Math.abs(uh) % dim] += (uh & 1) ? 1.0 : 0.92;
      if (i + 1 < tokens.length) {
        var bg = tok + '_' + tokens[i + 1];
        vec[Math.abs(fnv1a(bg)) % dim] += 0.65;
      }
      if (dim >= 96 && tok.length >= 4) {
        var padded = '<' + tok + '>';
        for (var c = 0; c <= padded.length - 3 && c < 8; c++) {
          vec[Math.abs(fnv1a('c:' + padded.slice(c, c + 3))) % dim] += 0.25;
        }
      }
    }
    var norm = 0;
    for (var k = 0; k < dim; k++) norm += vec[k] * vec[k];
    var denom = Math.sqrt(norm) || 1;
    for (var k2 = 0; k2 < dim; k2++) vec[k2] /= denom;
    return vec;
  }

  function cosine(a, b) {
    var dot = 0;
    for (var i = 0; i < a.length && i < b.length; i++) {
      dot = kernel && kernel.mac ? kernel.mac(dot, a[i], b[i]) : dot + a[i] * b[i];
    }
    return dot;
  }

  function predictIntent(q) {
    if (!BRAIN || !BRAIN.intents || !BRAIN.intents.length) return { intent: 'general', confidence: 0 };
    var dim = BRAIN.inputDim || 128;
    var hDim = BRAIN.hiddenDim || 48;
    var nInt = BRAIN.intents.length;
    var x = hashVector(q, dim, BRAIN.synonyms);
    var hid = new Float64Array(hDim);
    for (var h = 0; h < hDim; h++) {
      var sum = BRAIN.b1[h] || 0;
      var off = h * dim;
      for (var i = 0; i < dim; i++) sum += (BRAIN.W1[off + i] || 0) * x[i];
      hid[h] = sum > 0 ? sum : 0;
    }
    var logits = new Float64Array(nInt);
    var maxL = -Infinity;
    for (var o = 0; o < nInt; o++) {
      var s = BRAIN.b2[o] || 0;
      var oOff = o * hDim;
      for (var j = 0; j < hDim; j++) s += (BRAIN.W2[oOff + j] || 0) * hid[j];
      logits[o] = s;
      if (s > maxL) maxL = s;
    }
    var sumExp = 0;
    var bestIdx = 0;
    var bestProb = 0;
    var probs = new Float64Array(nInt);
    for (var p = 0; p < nInt; p++) { probs[p] = Math.exp(logits[p] - maxL); sumExp += probs[p]; }
    for (var p2 = 0; p2 < nInt; p2++) {
      var pr = probs[p2] / (sumExp || 1);
      if (pr > bestProb) { bestProb = pr; bestIdx = p2; }
    }
    return { intent: BRAIN.intents[bestIdx] || 'general', confidence: bestProb };
  }

  function buildKnowledgeVectors() {
    if (!BRAIN || !BRAIN.knowledge) return [];
    var dim = BRAIN.inputDim || 128;
    return BRAIN.knowledge.map(function(k) {
      var txt = (k.prompt || '') + ' ' + (k.intent || '') + ' ' + String(k.response || '').slice(0, 220);
      return {
        item: k,
        vec: hashVector(txt, dim, BRAIN.synonyms),
        words: tokenize(txt)
      };
    });
  }
  var docIndex = buildKnowledgeVectors();

  function lookupDictionary(q) {
    if (!BRAIN || !BRAIN.dictionary) return null;
    var dict = BRAIN.dictionary;
    var lower = q.toLowerCase().trim();
    var m = lower.match(/^(?:what is|what's|define|definition of|meaning of|explain)\\s+([a-z0-9_.-]{2,32})\\??$/);
    if (m && dict[m[1]]) return { term: m[1], def: dict[m[1]] };
    var toks = tokenize(lower);
    if (toks.length === 1 && dict[toks[0]]) return { term: toks[0], def: dict[toks[0]] };
    if (toks.length <= 4) {
      for (var i = 0; i < toks.length; i++) {
        if (dict[toks[i]]) return { term: toks[i], def: dict[toks[i]] };
      }
    }
    return null;
  }

  function trySimpleMath(q) {
    var clean = q.toLowerCase().replace(/^calculate\\s+|^what is\\s+|=\\s*\\?*$/g, '').trim();
    if (!/^[0-9.+\\-*/()%\\s]{3,40}$/.test(clean) || !/[+\\-*/%]/.test(clean)) return null;
    try {
      var val = Function('"use strict"; return (' + clean + ')')();
      if (typeof val === 'number' && isFinite(val)) return clean + ' = ' + val;
    } catch (e) {}
    return null;
  }

  function inferOffline(q) {
    var mathRes = trySimpleMath(q);
    if (mathRes) return { text: mathRes, meta: 'Offline Arithmetic' };

    var dim = (BRAIN && BRAIN.inputDim) || 128;
    var qVec = hashVector(q, dim, BRAIN && BRAIN.synonyms);
    var qToks = tokenize(q);

    // 1. Check taught local memories first
    var bestMem = null;
    var bestMemScore = 0;
    for (var mIdx = 0; mIdx < localMemories.length; mIdx++) {
      var memText = localMemories[mIdx].text || '';
      var mVec = hashVector(memText, dim, BRAIN && BRAIN.synonyms);
      var mToks = tokenize(memText);
      var mOverlap = 0;
      for (var t = 0; t < qToks.length; t++) if (mToks.indexOf(qToks[t]) !== -1) mOverlap++;
      var mScore = cosine(qVec, mVec) * 0.65 + (qToks.length ? (mOverlap / qToks.length) * 0.35 : 0);
      if (mScore > bestMemScore) { bestMemScore = mScore; bestMem = memText; }
    }
    if (bestMem && bestMemScore >= 0.38) {
      return { text: bestMem, meta: 'Local Taught Memory (' + Math.round(bestMemScore * 100) + '% match)' };
    }

    // 2. Neural MLP + trained knowledge lookup
    var pred = predictIntent(q);
    var bestDoc = null;
    var bestScore = 0;
    for (var i = 0; i < docIndex.length; i++) {
      var d = docIndex[i];
      var cos = cosine(qVec, d.vec);
      var ov = 0;
      for (var j = 0; j < qToks.length; j++) if (d.words.indexOf(qToks[j]) !== -1) ov++;
      var ovScore = qToks.length ? ov / qToks.length : 0;
      var intentBonus = d.item.intent === pred.intent ? 0.14 : 0;
      var total = cos * 0.52 + ovScore * 0.34 + intentBonus;
      if (total > bestScore) { bestScore = total; bestDoc = d.item; }
    }

    // 3. Dictionary fallback or high-confidence knowledge match
    var dictHit = lookupDictionary(q);
    if (dictHit && (!bestDoc || bestScore < 0.42)) {
      return {
        text: '**' + dictHit.term + '**: ' + dictHit.def,
        meta: 'Embedded Dictionary · intent: ' + pred.intent + ' (' + Math.round(pred.confidence * 100) + '%)',
      };
    }

    if (bestDoc && bestScore >= 0.24) {
      var extra = dictHit ? '\\n\\nDefinition (' + dictHit.term + '): ' + dictHit.def : '';
      return {
        text: bestDoc.response + extra,
        meta: 'ria-core v' + BRAIN.version + ' · intent: ' + pred.intent + ' (' + Math.round(pred.confidence * 100) + '%) · match ' + Math.round(bestScore * 100) + '%',
      };
    }

    // 4. N-gram continuation fallback
    if (BRAIN && BRAIN.ngrams) {
      var seed = qToks[qToks.length - 1];
      var nextList = seed && BRAIN.ngrams[seed];
      if (nextList && nextList.length) {
        var words = [seed];
        var curr = seed;
        for (var step = 0; step < 18; step++) {
          var bgKey = words.length >= 2 ? words[words.length - 2] + ' ' + curr : null;
          var cands = (bgKey && BRAIN.trigrams && BRAIN.trigrams[bgKey]) || BRAIN.ngrams[curr];
          if (!cands || !cands.length) break;
          curr = cands[0][0];
          words.push(curr);
        }
        return {
          text: 'Based on my local n-gram weights: ' + words.join(' ') + '.',
          meta: 'Offline N-gram Fallback · intent: ' + pred.intent,
        };
      }
    }

    return {
      text: 'I do not have a high-confidence match in my embedded weights yet (' + Math.round(bestScore * 100) + '%). Teach me below or load an updated ria-core weights JSON file above.',
      meta: 'ria-core v' + ((BRAIN && BRAIN.version) || 'offline'),
    };
  }

  function addMsg(role, text, meta) {
    var d = document.createElement('div');
    d.className = 'msg ' + (role === 'user' ? 'u' : 'a');
    d.textContent = text;
    if (meta) {
      var s = document.createElement('div');
      s.className = 'sub';
      s.textContent = meta;
      d.appendChild(s);
    }
    logEl.appendChild(d);
    logEl.scrollTop = logEl.scrollHeight;
  }

  addMsg('assistant', 'Hello! I am running offline on embedded ria-core v' + ((BRAIN && BRAIN.version) || 'starter') + ' neural weights with ' + ((BRAIN && BRAIN.knowledge && BRAIN.knowledge.length) || 0) + ' trained entries and ' + Object.keys((BRAIN && BRAIN.dictionary) || {}).length + ' dictionary definitions.', 'Ready offline · zero internet needed');

  document.getElementById('memForm').onsubmit = function(e) {
    e.preventDefault();
    var el = document.getElementById('memText');
    var v = el.value.trim();
    if (!v) return;
    var item = { id: Date.now().toString(), text: v };
    el.value = '';
    if (db) {
      try {
        db.transaction('mem', 'readwrite').objectStore('mem').put(item);
      } catch (err) {
        var list = loadFallbackMemories();
        list.push(item);
        saveFallbackMemories(list);
      }
    } else {
      var list2 = loadFallbackMemories();
      list2.push(item);
      saveFallbackMemories(list2);
    }
    setTimeout(refreshMemories, 60);
  };

  document.getElementById('chatForm').onsubmit = function(e) {
    e.preventDefault();
    var promptEl = document.getElementById('prompt');
    var q = promptEl.value.trim();
    if (!q) return;
    promptEl.value = '';
    addMsg('user', q);
    var res = inferOffline(q);
    addMsg('assistant', res.text, res.meta);
  };
})();
</script>
</body>
</html>`;
}

export async function downloadRiaSourceZip(
  weights?: RiaBrainWeights | null,
  displayVersion?: string
): Promise<ExportResult> {
  const activeWeights = buildCompactWeightsPayload(getEmbeddedWeights(weights));
  const effectiveVersion = (displayVersion && displayVersion.trim()) || activeWeights.version;
  const files = getOpenSourceManifest(activeWeights, effectiveVersion);
  const zip = new JSZip();
  for (const f of files) {
    zip.file(f.path, f.content);
  }
  // Use STORE compression for instant, reliable zip generation across mobile Chrome / WebViews
  const blob = await zip.generateAsync({
    type: 'blob',
    compression: 'STORE',
    mimeType: 'application/zip',
  });
  const filename = `ria-open-source-v${effectiveVersion}.zip`;
  const url = triggerDownload(blob, filename);
  return {
    url,
    filename,
    sizeBytes: blob.size,
    version: effectiveVersion,
    weightsVersion: activeWeights.version,
    fileCount: files.length,
  };
}

export function downloadOfflineHtml(
  weights?: RiaBrainWeights | null,
  displayVersion?: string
): ExportResult {
  const activeWeights = buildCompactWeightsPayload(getEmbeddedWeights(weights));
  const effectiveVersion = (displayVersion && displayVersion.trim()) || activeWeights.version;
  const html = getStandaloneOfflineHtml(activeWeights);
  const blob = new Blob([html], { type: 'text/html;charset=utf-8' });
  const filename = `ria-offline-v${effectiveVersion}.html`;
  const url = triggerDownload(blob, filename);
  return {
    url,
    filename,
    sizeBytes: blob.size,
    version: effectiveVersion,
    weightsVersion: activeWeights.version,
  };
}

export function triggerDownload(blob: Blob, filename: string): string {
  const url = URL.createObjectURL(blob);
  const a = document.createElement('a');
  a.href = url;
  a.download = filename;
  a.rel = 'noopener';
  a.style.display = 'none';
  document.body.appendChild(a);
  a.click();
  setTimeout(() => {
    a.remove();
  }, 1500);
  // Keep blob URL valid for 2 minutes so slow mobile browsers or manual fallback taps work cleanly
  setTimeout(() => URL.revokeObjectURL(url), 120_000);
  return url;
}
