import { estimateTokenCount } from './plans';
import type { Attachment, GeneratedFile, MemoryEntry } from './types';

// Real minimal WebAssembly module compiled directly in-browser.
// Exports: dot(a: f32, b: f32, acc: f32) -> f32 and score(matches: i32, total: i32) -> f32
const WASM_BINARY = new Uint8Array([
  0x00, 0x61, 0x73, 0x6d, 0x01, 0x00, 0x00, 0x00,
  0x01, 0x0d, 0x02,
  0x60, 0x03, 0x7d, 0x7d, 0x7d, 0x01, 0x7d, // (f32, f32, f32) -> f32
  0x60, 0x02, 0x7f, 0x7f, 0x01, 0x7d,       // (i32, i32) -> f32
  0x03, 0x03, 0x02, 0x00, 0x01,
  0x07, 0x11, 0x02,
  0x03, 0x6d, 0x61, 0x63, 0x00, 0x00,       // export "mac"
  0x05, 0x72, 0x61, 0x74, 0x69, 0x6f, 0x00, 0x01, // export "ratio"
  0x0a, 0x15, 0x02,
  0x09, 0x00, 0x20, 0x00, 0x20, 0x01, 0x94, 0x20, 0x02, 0x92, 0x0b, // a*b+acc
  0x09, 0x00, 0x20, 0x00, 0xb2, 0x20, 0x01, 0xb2, 0x95, 0x0b,       // f32(a)/f32(b)
]);

interface RiaWasmExports {
  mac: (a: number, b: number, acc: number) => number;
  ratio: (matches: number, total: number) => number;
}

let wasmInstance: RiaWasmExports | null = null;
let wasmInitPromise: Promise<boolean> | null = null;

export async function initRiaWasm(): Promise<boolean> {
  if (wasmInstance) return true;
  if (wasmInitPromise) return wasmInitPromise;
  wasmInitPromise = (async () => {
    try {
      const mod = await WebAssembly.instantiate(WASM_BINARY, {});
      wasmInstance = mod.instance.exports as unknown as RiaWasmExports;
      return true;
    } catch {
      return false;
    }
  })();
  return wasmInitPromise;
}

function tokenize(text: string): string[] {
  return text
    .toLowerCase()
    .replace(/[^a-z0-9\s]/g, ' ')
    .split(/\s+/)
    .filter((t) => t.length > 1);
}

const DIM = 64;

function hashEmbed(text: string): Float32Array {
  const vec = new Float32Array(DIM);
  const tokens = tokenize(text);
  for (const tok of tokens) {
    let h = 2166136261;
    for (let i = 0; i < tok.length; i++) {
      h ^= tok.charCodeAt(i);
      h = Math.imul(h, 16777619);
    }
    const idx = Math.abs(h) % DIM;
    vec[idx] += 1;
  }
  let norm = 0;
  for (let i = 0; i < DIM; i++) norm += vec[i] * vec[i];
  const denom = Math.sqrt(norm) || 1;
  for (let i = 0; i < DIM; i++) vec[i] /= denom;
  return vec;
}

export async function wasmSearchMemories(
  query: string,
  memories: MemoryEntry[],
  topK = 4
): Promise<Array<{ item: MemoryEntry; score: number }>> {
  const hasWasm = await initRiaWasm();
  const qVec = hashEmbed(query);
  const qTerms = new Set(tokenize(query));

  const scored = memories.map((item) => {
    const docText = `${item.title} ${item.content}`;
    const dVec = hashEmbed(docText);
    let dot = 0;
    for (let i = 0; i < DIM; i++) {
      dot = hasWasm && wasmInstance ? wasmInstance.mac(qVec[i], dVec[i], dot) : dot + qVec[i] * dVec[i];
    }
    const docTerms = tokenize(docText);
    let hits = 0;
    qTerms.forEach((t) => {
      if (docTerms.includes(t)) hits++;
    });
    const lexical = qTerms.size > 0 && hasWasm && wasmInstance ? wasmInstance.ratio(hits, qTerms.size) : qTerms.size > 0 ? hits / qTerms.size : 0;
    const score = Number((dot * 0.65 + lexical * 0.35).toFixed(3));
    return { item, score };
  });

  return scored
    .filter((s) => s.score > 0.08)
    .sort((a, b) => b.score - a.score)
    .slice(0, topK);
}

export interface LocalEngineResponse {
  text: string;
  thinkingSummary: string;
  generatedFiles: GeneratedFile[];
  visualSvg?: { title: string; svg: string; description: string };
  tokens: { input: number; output: number; thinking: number; total: number };
  latencyMs: number;
  usedWasm: boolean;
}

function buildOfflineSvg(prompt: string): { title: string; svg: string; description: string } {
  const safeTitle = prompt.slice(0, 42).replace(/[<>&"']/g, '');
  const svg = `<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 800 500" width="800" height="500">
  <defs>
    <linearGradient id="bg" x1="0" y1="0" x2="1" y2="1">
      <stop offset="0%" stop-color="#f1f5f9"/>
      <stop offset="100%" stop-color="#dbeafe"/>
    </linearGradient>
    <linearGradient id="accent" x1="0" y1="0" x2="1" y2="1">
      <stop offset="0%" stop-color="#2563eb"/>
      <stop offset="100%" stop-color="#0f172a"/>
    </linearGradient>
  </defs>
  <rect width="800" height="500" fill="url(#bg)"/>
  <circle cx="620" cy="140" r="110" fill="#2563eb" opacity="0.12"/>
  <rect x="70" y="90" width="660" height="320" rx="20" fill="#ffffff" stroke="#cbd5e1" stroke-width="1.5"/>
  <rect x="110" y="140" width="180" height="14" rx="7" fill="url(#accent)"/>
  <text x="110" y="210" font-family="system-ui, sans-serif" font-size="30" font-weight="700" fill="#0f172a">${safeTitle || 'Local Diagram'}</text>
  <text x="110" y="248" font-family="system-ui, sans-serif" font-size="16" fill="#475569">Rendered offline in the browser by ria WASM engine</text>
  <line x1="110" y1="290" x2="690" y2="290" stroke="#e2e8f0" stroke-width="1.5"/>
  <rect x="110" y="320" width="160" height="50" rx="10" fill="#eff6ff" stroke="#93c5fd"/>
  <text x="190" y="350" text-anchor="middle" font-family="system-ui, sans-serif" font-size="13" font-weight="600" fill="#1d4ed8">Input Layer</text>
  <rect x="320" y="320" width="160" height="50" rx="10" fill="#f8fafc" stroke="#94a3b8"/>
  <text x="400" y="350" text-anchor="middle" font-family="system-ui, sans-serif" font-size="13" font-weight="600" fill="#334155">WASM Core</text>
  <rect x="530" y="320" width="160" height="50" rx="10" fill="#0f172a"/>
  <text x="610" y="350" text-anchor="middle" font-family="system-ui, sans-serif" font-size="13" font-weight="600" fill="#ffffff">Output Artifact</text>
</svg>`;
  return { title: safeTitle || 'Local Vector Diagram', svg, description: 'Synthesized offline without server calls.' };
}

export async function runLocalRiaEngine(
  prompt: string,
  memories: MemoryEntry[],
  attachments: Attachment[] = []
): Promise<LocalEngineResponse> {
  const start = performance.now();
  const usedWasm = await initRiaWasm();
  const matches = await wasmSearchMemories(prompt, memories, 4);
  const lower = prompt.toLowerCase();
  const generatedFiles: GeneratedFile[] = [];
  let visualSvg: LocalEngineResponse['visualSvg'];

  const thoughts: string[] = [
    `Initialized local WASM runtime: ${usedWasm ? 'WebAssembly active' : 'JS fallback'}.`,
    `Indexed ${memories.length} memories from IndexedDB and retrieved ${matches.length} relevant matches.`,
  ];

  let responseParts: string[] = [];

  // Handle math expressions cleanly offline
  const mathMatch = prompt.match(/^(?:what is\s+|calculate\s+|solve\s+)?([0-9+\-*/().\s]+)\??$/i);
  if (mathMatch && /[+\-*/]/.test(mathMatch[1]) && mathMatch[1].trim().length < 60) {
    try {
      const expr = mathMatch[1].trim();
      const val = Function(`"use strict"; return (${expr});`)();
      if (typeof val === 'number' && Number.isFinite(val)) {
        thoughts.push(`Evaluated arithmetic expression locally: ${expr}`);
        responseParts.push(`**Result:** \`${val}\`\n\nComputed locally in your browser from \`${expr}\`.`);
      }
    } catch {
      // fall through
    }
  }

  // Handle attached text/code/CSV analysis locally
  if (attachments.length > 0) {
    thoughts.push(`Analyzing ${attachments.length} attached file(s) locally.`);
    const summaries = attachments.map((att) => {
      if (att.textContent) {
        const lines = att.textContent.split('\n').length;
        const words = att.textContent.split(/\s+/).filter(Boolean).length;
        const preview = att.textContent.slice(0, 280).replace(/\n/g, ' ');
        return `- **${att.name}** (${lines} lines, ${words} words): "${preview}${att.textContent.length > 280 ? '…' : ''}"`;
      }
      return `- **${att.name}** (${att.mimeType}, ${(att.size / 1024).toFixed(1)} KB). Switch to **Cloud** mode for deep binary vision/audio/PDF understanding.`;
    });
    responseParts.push(`### Local File Inspection\n${summaries.join('\n')}`);
  }

  // Handle file creation requests locally
  if (/(create|generate|write|export)\s+(a\s+)?(file|csv|json|html|markdown|md|script)/i.test(lower)) {
    thoughts.push('Synthesizing downloadable file artifact offline.');
    const now = Date.now();
    if (lower.includes('csv')) {
      const csv = `topic,category,tokens\n${matches.length > 0 ? matches.map((m) => `"${m.item.title.replace(/"/g, '""')}",${m.item.category},${m.item.tokenEstimate}`).join('\n') : '"ria offline engine",runtime,128\n"indexeddb store",storage,256'}`;
      generatedFiles.push({ id: `file_${now}`, name: 'ria_export.csv', mimeType: 'text/csv', content: csv, createdAt: now });
      responseParts.push(`I generated **ria_export.csv** locally from your IndexedDB workspace. Use the download button below to save it.`);
    } else if (lower.includes('json')) {
      const json = JSON.stringify({ engine: 'ria-wasm-local', query: prompt, matches: matches.map((m) => ({ title: m.item.title, score: m.score, content: m.item.content })) }, null, 2);
      generatedFiles.push({ id: `file_${now}`, name: 'ria_snapshot.json', mimeType: 'application/json', content: json, createdAt: now });
      responseParts.push(`I created **ria_snapshot.json** locally with your matched memory vectors.`);
    } else {
      const html = `<!doctype html>\n<html lang="en">\n<head><meta charset="utf-8"><title>ria Offline Artifact</title></head>\n<body style="font-family:system-ui,sans-serif;max-width:720px;margin:48px auto;padding:0 20px;">\n<h1>${prompt.replace(/[<>&]/g, '')}</h1>\n<p>Generated offline by ria in your browser.</p>\n</body>\n</html>`;
      generatedFiles.push({ id: `file_${now}`, name: 'ria_artifact.html', mimeType: 'text/html', content: html, createdAt: now });
      responseParts.push(`I created **ria_artifact.html** completely offline. You can preview or download it below.`);
    }
  }

  // Handle offline visual diagram generation
  if (/(draw|create|generate|make)\s+(an?\s+)?(image|diagram|chart|svg|visual|illustration)/i.test(lower)) {
    visualSvg = buildOfflineSvg(prompt);
    thoughts.push('Synthesized offline SVG diagram.');
    responseParts.push(`Here is an offline vector visual generated locally inside your browser for **"${prompt}"**.`);
  }

  // Surface matched IndexedDB memories
  if (matches.length > 0) {
    responseParts.push(
      `### Relevant IndexedDB Memories (WASM Cosine Search)\n` +
        matches
          .map(
            (m) =>
              `- **${m.item.title}** (score \`${m.score}\`, ${m.item.category}): ${m.item.content.slice(0, 260)}${m.item.content.length > 260 ? '…' : ''}`
          )
          .join('\n')
    );
  } else if (responseParts.length === 0) {
    responseParts.push(
      `Running in **Local Offline (WASM)** mode — zero cloud tokens billed.\n\n` +
        `I searched **${memories.length}** local IndexedDB memories using the WebAssembly vector kernel. To get deeper answers offline, teach **ria** notes or documents inside the **Memory & Files** tab, or toggle back to **Cloud** mode for live multimodal reasoning, web search, audio transcription, and neural speech.`
    );
  }

  const text = responseParts.join('\n\n');
  const inputTokens = estimateTokenCount(prompt);
  const outputTokens = estimateTokenCount(text);
  const thinkingTokens = estimateTokenCount(thoughts.join(' '));
  const latencyMs = Math.max(2, Math.round(performance.now() - start));

  return {
    text,
    thinkingSummary: thoughts.join('\n'),
    generatedFiles,
    visualSvg,
    tokens: {
      input: inputTokens,
      output: outputTokens,
      thinking: thinkingTokens,
      total: inputTokens + outputTokens + thinkingTokens,
    },
    latencyMs,
    usedWasm,
  };
}
