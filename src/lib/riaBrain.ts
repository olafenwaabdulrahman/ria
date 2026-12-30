import { initRiaWasm } from './riaLocalEngine';
import { estimateTokenCount } from './plans';
import {
  buildContextualQuery,
  resolveMultiTurnResponse,
  type ChatTurn,
} from './riaContext';
import type { Attachment, GeneratedFile, MemoryEntry, RiaPictureSample, RiaTrainingSample } from './types';

export const ADMIN_EMAIL = 'mulikatolafenwa822@gmail.com';
export const INPUT_DIM = 64;
export const HIDDEN_DIM = 24;

export interface RiaBrainKnowledgeItem {
  id: string;
  kind: 'qa' | 'document' | 'dialog' | 'code';
  intent: string;
  prompt: string;
  response: string;
  source: 'admin' | 'usage' | 'starter';
}

export interface RiaBrainWeights {
  version: string;
  architecture: string;
  vocab: string[];
  intents: string[];
  inputDim: number;
  hiddenDim: number;
  W1: number[]; // inputDim * hiddenDim
  b1: number[]; // hiddenDim
  W2: number[]; // hiddenDim * numIntents
  b2: number[]; // numIntents
  ngrams: Record<string, Array<[string, number]>>;
  knowledge: RiaBrainKnowledgeItem[];
  trainingStats: {
    epochs: number;
    finalLoss: number;
    lossHistory: number[];
    vocabSize: number;
    parameterCount: number;
    ngramCount: number;
    qaCount: number;
    trainedAt: number;
  };
}

export const STARTER_TRAINING_CORPUS: Array<{
  kind: RiaTrainingSample['kind'];
  intent: string;
  prompt: string;
  response: string;
}> = [
  {
    kind: 'qa',
    intent: 'identity',
    prompt: 'who are you what is your name what is ria',
    response:
      'I am **ria**, an independent open-source JavaScript neural language model built to run both in your browser (via WebAssembly and IndexedDB) and synced from the cloud database. My neural weights are trained exclusively by my Admin and continuously improve from approved usage feedback.',
  },
  {
    kind: 'dialog',
    intent: 'greeting',
    prompt: 'hello hi hey good morning good afternoon good evening',
    response:
      'Hello! I am ria, running directly on my own trained neural brain. Ask me anything I have learned, attach a file to inspect, or ask me to generate a downloadable file or diagram.',
  },
  {
    kind: 'qa',
    intent: 'capabilities',
    prompt: 'what can you do features capabilities help',
    response:
      'I run natively on a pure-JavaScript neural network (MLP intent classifier + n-gram sequence generator + WebAssembly cosine-similarity retriever). I can answer questions from my trained knowledge, inspect text/CSV/JSON/code files, generate downloadable HTML/CSV/JSON/JS files, draw procedural SVG diagrams, learn from usage, and run 100% offline with IndexedDB.',
  },
  {
    kind: 'qa',
    intent: 'training',
    prompt: 'how are you trained how does learning work admin training',
    response:
      'My neural weights, vocabulary, n-gram transitions, and knowledge index are stored as shards in Firestore. Only the verified Admin can edit the training corpus, review items in the Usage Learning Queue, run backpropagation training epochs, and deploy a new brain checkpoint to the cloud.',
  },
  {
    kind: 'qa',
    intent: 'offline',
    prompt: 'how does offline mode work webassembly wasm indexeddb',
    response:
      'Once my trained brain weights are loaded from Firestore, they are cached inside your browser using IndexedDB. My WebAssembly kernel accelerates vector dot-product scoring so you can keep chatting, searching memories, and exporting files completely offline.',
  },
  {
    kind: 'code',
    intent: 'coding_js',
    prompt: 'how to fetch json in javascript async await example',
    response:
      'Here is a clean async/await example in JavaScript:\n\n```js filename="fetchExample.js"\nexport async function getJson(url) {\n  const res = await fetch(url);\n  if (!res.ok) throw new Error(`HTTP ${res.status}`);\n  return res.json();\n}\n```',
  },
  {
    kind: 'code',
    intent: 'coding_ts',
    prompt: 'what is cosine similarity formula typescript example',
    response:
      'Cosine similarity measures the angle between two vectors: `dot(a, b) / (||a|| * ||b||)`.\n\n```ts filename="cosine.ts"\nexport function cosineSimilarity(a: number[], b: number[]): number {\n  let dot = 0, normA = 0, normB = 0;\n  for (let i = 0; i < a.length; i++) {\n    dot += a[i] * b[i];\n    normA += a[i] * a[i];\n    normB += b[i] * b[i];\n  }\n  return dot / ((Math.sqrt(normA) * Math.sqrt(normB)) || 1);\n}\n```',
  },
  {
    kind: 'qa',
    intent: 'api_billing',
    prompt: 'how do api keys rate limits and paystack billing work',
    response:
      'Developers can generate SHA-256 hashed `ria_live_` API keys with customizable RPM, TPM, and daily token quotas inside the **API & Sandbox** tab. Requests are metered in real time and billed through Paystack checkout and verification in the **Billing** tab.',
  },
  {
    kind: 'qa',
    intent: 'opensource',
    prompt: 'is ria open source can i download or host it',
    response:
      'Yes! ria is MIT open source. Open **Source & Offline** to download the full source ZIP or standalone single-file offline HTML bundle, or deploy it globally with Firebase Hosting.',
  },
  {
    kind: 'document',
    intent: 'architecture',
    prompt: 'explain ria brain architecture neural network mlp ngram',
    response:
      'ria uses a compact hybrid architecture designed for fast browser inference and <1 MB cloud deployment:\n1. **64-dim hashed bag-of-ngrams encoder**\n2. **2-layer MLP classifier** (`64 -> 24 ReLU -> N intents`) trained with cross-entropy backpropagation\n3. **Order-2 interpolated n-gram language model** for continuation synthesis\n4. **WebAssembly vector similarity index** combining cloud-trained knowledge with personal IndexedDB memory.',
  },
];

function tokenize(text: string): string[] {
  return text
    .toLowerCase()
    .replace(/[^a-z0-9\s']/g, ' ')
    .split(/\s+/)
    .filter((t) => t.length > 0);
}

function hashVector(text: string): Float32Array {
  const vec = new Float32Array(INPUT_DIM);
  const tokens = tokenize(text);
  // Unigrams + bigrams for richer semantic signature
  for (let i = 0; i < tokens.length; i++) {
    const features = [tokens[i]];
    if (i + 1 < tokens.length) features.push(`${tokens[i]}_${tokens[i + 1]}`);
    for (const feat of features) {
      let h = 2166136261;
      for (let j = 0; j < feat.length; j++) {
        h ^= feat.charCodeAt(j);
        h = Math.imul(h, 16777619);
      }
      const idx = Math.abs(h) % INPUT_DIM;
      vec[idx] += feat.includes('_') ? 0.6 : 1.0;
    }
  }
  let norm = 0;
  for (let i = 0; i < INPUT_DIM; i++) norm += vec[i] * vec[i];
  const denom = Math.sqrt(norm) || 1;
  for (let i = 0; i < INPUT_DIM; i++) vec[i] /= denom;
  return vec;
}

function round4(n: number): number {
  return Math.round(n * 10000) / 10000;
}

function softmax(logits: Float64Array): Float64Array {
  let max = -Infinity;
  for (let i = 0; i < logits.length; i++) if (logits[i] > max) max = logits[i];
  const exps = new Float64Array(logits.length);
  let sum = 0;
  for (let i = 0; i < logits.length; i++) {
    exps[i] = Math.exp(logits[i] - max);
    sum += exps[i];
  }
  for (let i = 0; i < exps.length; i++) exps[i] /= sum || 1;
  return exps;
}

export function trainRiaBrain(
  samples: Array<Pick<RiaTrainingSample, 'id' | 'kind' | 'intent' | 'prompt' | 'response' | 'source'>>,
  options: {
    version: string;
    epochs?: number;
    learningRate?: number;
    onProgress?: (epoch: number, loss: number) => void;
  }
): RiaBrainWeights {
  const effectiveSamples =
    samples.length > 0
      ? samples
      : STARTER_TRAINING_CORPUS.map((s, i) => ({
          id: `starter_${i}`,
          ...s,
          source: 'starter' as const,
        }));

  const epochs = Math.max(5, Math.min(200, options.epochs ?? 45));
  const lr = options.learningRate ?? 0.22;

  // Build vocabulary and bigram/trigram table from both prompts and responses
  const wordCounts = new Map<string, number>();
  const ngramCounts = new Map<string, Map<string, number>>();
  const intentSet = new Set<string>();

  for (const s of effectiveSamples) {
    intentSet.add((s.intent || 'general').trim().toLowerCase());
    const textTokens = tokenize(s.response);
    for (const t of textTokens) {
      wordCounts.set(t, (wordCounts.get(t) || 0) + 1);
    }
    for (let i = 0; i < textTokens.length - 1; i++) {
      const k1 = textTokens[i];
      if (!ngramCounts.has(k1)) ngramCounts.set(k1, new Map());
      const m1 = ngramCounts.get(k1)!;
      m1.set(textTokens[i + 1], (m1.get(textTokens[i + 1]) || 0) + 1);
      if (i < textTokens.length - 2) {
        const k2 = `${textTokens[i]} ${textTokens[i + 1]}`;
        if (!ngramCounts.has(k2)) ngramCounts.set(k2, new Map());
        const m2 = ngramCounts.get(k2)!;
        m2.set(textTokens[i + 2], (m2.get(textTokens[i + 2]) || 0) + 1);
      }
    }
    for (const t of tokenize(s.prompt)) {
      wordCounts.set(t, (wordCounts.get(t) || 0) + 1);
    }
  }

  const vocab = Array.from(wordCounts.entries())
    .sort((a, b) => b[1] - a[1])
    .slice(0, 1200)
    .map(([w]) => w);

  const intents = Array.from(intentSet);
  if (intents.length === 0) intents.push('general');
  const numIntents = intents.length;

  // Compact ngrams (top 4 transitions per context, cap 1500 keys)
  const ngrams: Record<string, Array<[string, number]>> = {};
  let ngramTotal = 0;
  for (const [ctx, nextMap] of Array.from(ngramCounts.entries()).slice(0, 1500)) {
    const top = Array.from(nextMap.entries())
      .sort((a, b) => b[1] - a[1])
      .slice(0, 4);
    ngrams[ctx] = top;
    ngramTotal += top.length;
  }

  // Deterministic Xavier initialization
  let seed = 42;
  const rand = () => {
    seed = (seed * 1664525 + 1013904223) >>> 0;
    return seed / 4294967296 - 0.5;
  };
  const scale1 = Math.sqrt(2 / (INPUT_DIM + HIDDEN_DIM));
  const scale2 = Math.sqrt(2 / (HIDDEN_DIM + numIntents));

  const W1 = new Float64Array(INPUT_DIM * HIDDEN_DIM);
  const b1 = new Float64Array(HIDDEN_DIM);
  const W2 = new Float64Array(HIDDEN_DIM * numIntents);
  const b2 = new Float64Array(numIntents);

  for (let i = 0; i < W1.length; i++) W1[i] = rand() * 2 * scale1;
  for (let i = 0; i < W2.length; i++) W2[i] = rand() * 2 * scale2;

  // Precompute training tensors
  const trainX = effectiveSamples.map((s) => hashVector(`${s.prompt} ${s.kind}`));
  const trainY = effectiveSamples.map((s) => Math.max(0, intents.indexOf((s.intent || 'general').trim().toLowerCase())));

  const lossHistory: number[] = [];
  const hidden = new Float64Array(HIDDEN_DIM);
  const logits = new Float64Array(numIntents);
  const dHidden = new Float64Array(HIDDEN_DIM);

  for (let epoch = 1; epoch <= epochs; epoch++) {
    let totalLoss = 0;
    for (let sIdx = 0; sIdx < effectiveSamples.length; sIdx++) {
      const x = trainX[sIdx];
      const y = trainY[sIdx];

      // Forward: hidden = ReLU(W1 * x + b1)
      for (let h = 0; h < HIDDEN_DIM; h++) {
        let sum = b1[h];
        const offset = h * INPUT_DIM;
        for (let i = 0; i < INPUT_DIM; i++) {
          sum += W1[offset + i] * x[i];
        }
        hidden[h] = sum > 0 ? sum : 0;
      }

      // Forward: logits = W2 * hidden + b2
      for (let o = 0; o < numIntents; o++) {
        let sum = b2[o];
        const offset = o * HIDDEN_DIM;
        for (let h = 0; h < HIDDEN_DIM; h++) {
          sum += W2[offset + h] * hidden[h];
        }
        logits[o] = sum;
      }

      const probs = softmax(logits);
      totalLoss += -Math.log(Math.max(1e-7, probs[y]));

      // Backprop output layer
      dHidden.fill(0);
      for (let o = 0; o < numIntents; o++) {
        const dLogit = probs[o] - (o === y ? 1 : 0);
        const offset = o * HIDDEN_DIM;
        for (let h = 0; h < HIDDEN_DIM; h++) {
          dHidden[h] += W2[offset + h] * dLogit;
          W2[offset + h] -= lr * dLogit * hidden[h];
        }
        b2[o] -= lr * dLogit;
      }

      // Backprop hidden layer (ReLU derivative)
      for (let h = 0; h < HIDDEN_DIM; h++) {
        if (hidden[h] <= 0) continue;
        const dh = dHidden[h];
        const offset = h * INPUT_DIM;
        for (let i = 0; i < INPUT_DIM; i++) {
          W1[offset + i] -= lr * dh * x[i];
        }
        b1[h] -= lr * dh;
      }
    }

    const avgLoss = round4(totalLoss / effectiveSamples.length);
    lossHistory.push(avgLoss);
    options.onProgress?.(epoch, avgLoss);
  }

  const parameterCount = W1.length + b1.length + W2.length + b2.length + ngramTotal + vocab.length;
  const knowledge: RiaBrainKnowledgeItem[] = effectiveSamples.slice(0, 250).map((s) => ({
    id: s.id,
    kind: s.kind,
    intent: (s.intent || 'general').trim().toLowerCase(),
    prompt: s.prompt.slice(0, 600),
    response: s.response.slice(0, 4000),
    source: s.source,
  }));

  return {
    version: options.version,
    architecture: 'ria-core (MLP + N-Gram + WASM Vector Memory)',
    vocab,
    intents,
    inputDim: INPUT_DIM,
    hiddenDim: HIDDEN_DIM,
    W1: Array.from(W1, round4),
    b1: Array.from(b1, round4),
    W2: Array.from(W2, round4),
    b2: Array.from(b2, round4),
    ngrams,
    knowledge,
    trainingStats: {
      epochs,
      finalLoss: lossHistory[lossHistory.length - 1] ?? 0,
      lossHistory,
      vocabSize: vocab.length,
      parameterCount,
      ngramCount: ngramTotal,
      qaCount: knowledge.length,
      trainedAt: Date.now(),
    },
  };
}

function predictIntent(
  brain: RiaBrainWeights,
  prompt: string
): { intent: string; confidence: number } {
  const numIntents = brain.intents.length;
  if (numIntents === 0) return { intent: 'general', confidence: 0 };
  const x = hashVector(prompt);
  const hidden = new Float64Array(brain.hiddenDim);
  for (let h = 0; h < brain.hiddenDim; h++) {
    let sum = brain.b1[h] || 0;
    const offset = h * brain.inputDim;
    for (let i = 0; i < brain.inputDim; i++) {
      sum += (brain.W1[offset + i] || 0) * x[i];
    }
    hidden[h] = sum > 0 ? sum : 0;
  }
  const logits = new Float64Array(numIntents);
  for (let o = 0; o < numIntents; o++) {
    let sum = brain.b2[o] || 0;
    const offset = o * brain.hiddenDim;
    for (let h = 0; h < brain.hiddenDim; h++) {
      sum += (brain.W2[offset + h] || 0) * hidden[h];
    }
    logits[o] = sum;
  }
  const probs = softmax(logits);
  let bestIdx = 0;
  for (let i = 1; i < probs.length; i++) {
    if (probs[i] > probs[bestIdx]) bestIdx = i;
  }
  return {
    intent: brain.intents[bestIdx] || 'general',
    confidence: round4(probs[bestIdx] || 0),
  };
}

function generateFromNgrams(brain: RiaBrainWeights, prompt: string, maxWords = 38): string {
  const pTokens = tokenize(prompt);
  let w1 = '';
  let w2 = '';
  for (const t of pTokens) {
    if (brain.ngrams[t]) {
      w2 = t;
      break;
    }
  }
  if (!w2) {
    const keys = Object.keys(brain.ngrams).filter((k) => !k.includes(' '));
    if (keys.length === 0) return '';
    w2 = keys[Math.abs(prompt.length * 7) % keys.length];
  }
  const out = [w2];
  for (let i = 0; i < maxWords; i++) {
    const biKey = w1 ? `${w1} ${w2}` : '';
    const candidates = (biKey && brain.ngrams[biKey]) || brain.ngrams[w2];
    if (!candidates || candidates.length === 0) break;
    const next = candidates[i % candidates.length][0];
    if (!next) break;
    out.push(next);
    w1 = w2;
    w2 = next;
  }
  return out.join(' ');
}

function safeEvalArithmetic(expr: string): number | null {
  const cleaned = expr.replace(/\s+/g, '');
  if (!cleaned || !/^[0-9+\-*/().]+$/.test(cleaned) || !/[+\-*/]/.test(cleaned)) {
    return null;
  }
  // Simple safe shunting-yard parser (no eval/Function)
  try {
    const tokens = cleaned.match(/\d+(?:\.\d+)?|[+\-*/()]/g);
    if (!tokens) return null;
    const out: Array<number | string> = [];
    const ops: string[] = [];
    const prec: Record<string, number> = { '+': 1, '-': 1, '*': 2, '/': 2 };
    for (const t of tokens) {
      if (/^\d/.test(t)) out.push(parseFloat(t));
      else if (t === '(') ops.push(t);
      else if (t === ')') {
        while (ops.length && ops[ops.length - 1] !== '(') out.push(ops.pop()!);
        ops.pop();
      } else {
        while (ops.length && prec[ops[ops.length - 1]] >= prec[t]) out.push(ops.pop()!);
        ops.push(t);
      }
    }
    while (ops.length) out.push(ops.pop()!);
    const stack: number[] = [];
    for (const t of out) {
      if (typeof t === 'number') stack.push(t);
      else {
        const b = stack.pop();
        const a = stack.pop();
        if (a === undefined || b === undefined) return null;
        if (t === '+') stack.push(a + b);
        else if (t === '-') stack.push(a - b);
        else if (t === '*') stack.push(a * b);
        else if (t === '/') stack.push(b === 0 ? NaN : a / b);
      }
    }
    return stack.length === 1 && Number.isFinite(stack[0]) ? stack[0] : null;
  } catch {
    return null;
  }
}

export function sanitizeSvg(raw: string): string {
  return raw
    .replace(/<script[\s\S]*?<\/script>/gi, '')
    .replace(/<foreignObject[\s\S]*?<\/foreignObject>/gi, '')
    .replace(/\son[a-z]+\s*=\s*("[^"]*"|'[^']*'|[^\s>]+)/gi, '')
    .replace(/javascript:/gi, '')
    .replace(/xlink:href\s*=\s*["']\s*(?!#|data:image\/(?:png|jpeg|jpg|webp|gif|svg\+xml);base64,)[^"']*["']/gi, '')
    .replace(/href\s*=\s*["']\s*(?!#|data:image\/(?:png|jpeg|jpg|webp|gif|svg\+xml);base64,)[^"']*["']/gi, '')
    .trim();
}

export function svgToCssSnippet(title: string, svg: string): string {
  const safeClass = (title || 'ria-visual')
    .toLowerCase()
    .replace(/[^a-z0-9]+/g, '-')
    .replace(/^-|-$/g, '')
    .slice(0, 40) || 'ria-visual';
  const cleaned = sanitizeSvg(svg)
    .replace(/\s+/g, ' ')
    .replace(/"/g, "'");
  const encoded = encodeURIComponent(cleaned)
    .replace(/'/g, '%27')
    .replace(/\(/g, '%28')
    .replace(/\)/g, '%29');
  return `.ria-${safeClass} {\n  width: 100%;\n  max-width: 800px;\n  aspect-ratio: 16 / 10;\n  background-image: url("data:image/svg+xml;charset=utf-8,${encoded}");\n  background-size: contain;\n  background-repeat: no-repeat;\n  background-position: center;\n}`;
}

export function matchTrainedPicture(
  prompt: string,
  pictures: Array<Pick<RiaPictureSample, 'title' | 'tags' | 'svg' | 'css' | 'description'>>
): { title: string; svg: string; description: string; css: string } | null {
  if (!pictures || pictures.length === 0) return null;
  const qTokens = tokenize(prompt).filter((t) => !['draw', 'create', 'generate', 'make', 'render', 'show', 'me', 'an', 'a', 'the', 'image', 'visual', 'svg', 'diagram', 'illustration', 'picture', 'art', 'of'].includes(t));
  if (qTokens.length === 0) return null;
  const qSet = new Set(qTokens);
  let best: { pic: Pick<RiaPictureSample, 'title' | 'tags' | 'svg' | 'css' | 'description'>; score: number } | null = null;
  for (const pic of pictures) {
    const docText = `${pic.title} ${pic.tags} ${pic.description}`;
    const dTokens = tokenize(docText);
    if (dTokens.length === 0) continue;
    let hits = 0;
    const dSet = new Set(dTokens);
    qSet.forEach((t) => {
      if (dSet.has(t) || dTokens.some((dt) => dt.length >= 3 && (dt.includes(t) || t.includes(dt)))) {
        hits++;
      }
    });
    const titleLower = pic.title.toLowerCase();
    const exactTitleBonus = prompt.toLowerCase().includes(titleLower) && titleLower.length >= 3 ? 0.35 : 0;
    const score = hits / Math.max(1, qSet.size) + exactTitleBonus;
    if (score >= 0.45 && (!best || score > best.score)) {
      best = { pic, score };
    }
  }
  if (!best) return null;
  const cleanSvg = sanitizeSvg(best.pic.svg);
  return {
    title: best.pic.title,
    svg: cleanSvg,
    description: best.pic.description || `Matched trained picture (${best.pic.tags || best.pic.title}).`,
    css: best.pic.css || svgToCssSnippet(best.pic.title, cleanSvg),
  };
}

export function synthesizeProceduralSvg(prompt: string): { title: string; svg: string; description: string; css: string } {
  const lower = prompt.toLowerCase();
  const safeTitle = prompt.replace(/[<>&"']/g, '').slice(0, 40) || 'ria Diagram';
  const hasOcean = /fish|ocean|sea|water|wave|boat|ship/.test(lower);
  const hasSun = /sun|morning|sunset|sunrise|sky|day|moon/.test(lower);
  const hasTech = /chart|graph|diagram|architecture|llm|brain|network|code|ai|wasm/.test(lower);

  if (hasOcean) {
    const svg = `<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 800 500" width="800" height="500">
  <defs>
    <linearGradient id="sky" x1="0" y1="0" x2="0" y2="1"><stop offset="0%" stop-color="#1e4976"/><stop offset="100%" stop-color="#7dd3fc"/></linearGradient>
    <linearGradient id="sea" x1="0" y1="0" x2="0" y2="1"><stop offset="0%" stop-color="#0284c7"/><stop offset="100%" stop-color="#0c4a6e"/></linearGradient>
  </defs>
  <rect width="800" height="350" fill="url(#sky)"/>
  ${hasSun ? '<circle cx="620" cy="140" r="64" fill="#fed7aa" opacity="0.95"/><circle cx="620" cy="140" r="98" fill="#fdba74" opacity="0.25"/>' : '<circle cx="620" cy="120" r="46" fill="#fef08a" opacity="0.9"/>'}
  <path d="M0 320 Q150 280 300 320 T600 320 T800 310 L800 500 L0 500 Z" fill="url(#sea)"/>
  <path d="M0 365 Q200 330 400 365 T800 355 L800 500 L0 500 Z" fill="#0369a1" opacity="0.7"/>
  <g transform="translate(360,210) rotate(-14)">
    <ellipse cx="0" cy="0" rx="68" ry="20" fill="#0f766e"/>
    <path d="M-64 0 L-108 -28 L-94 0 L-108 26 Z" fill="#14b8a6"/>
    <path d="M-8 -8 L-58 -68 L30 -12 Z" fill="#99f6e4" opacity="0.88"/>
    <path d="M-6 8 L-28 42 L18 12 Z" fill="#5eead4" opacity="0.7"/>
    <circle cx="46" cy="-5" r="5" fill="#ffffff"/><circle cx="48" cy="-5" r="2.5" fill="#0f172a"/>
  </g>
  <path d="M235 322 Q290 250 350 220" stroke="#e0f2fe" stroke-width="3" stroke-dasharray="8 8" fill="none" opacity="0.7"/>
  <text x="40" y="455" font-family="system-ui,sans-serif" font-size="18" font-weight="600" fill="#e0f2fe">${safeTitle}</text>
</svg>`;
    return {
      title: safeTitle,
      description: 'Generated natively by ria-core SVG engine (no external model).',
      svg,
      css: svgToCssSnippet(safeTitle, svg),
    };
  }

  const svg = `<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 800 500" width="800" height="500">
  <defs>
    <linearGradient id="bg" x1="0" y1="0" x2="1" y2="1"><stop offset="0%" stop-color="#f8fafc"/><stop offset="100%" stop-color="#dbeafe"/></linearGradient>
    <linearGradient id="node" x1="0" y1="0" x2="1" y2="1"><stop offset="0%" stop-color="#2563eb"/><stop offset="100%" stop-color="#1e293b"/></linearGradient>
  </defs>
  <rect width="800" height="500" fill="url(#bg)"/>
  <circle cx="670" cy="95" r="88" fill="#2563eb" opacity="0.1"/>
  <rect x="64" y="74" width="672" height="352" rx="20" fill="#ffffff" stroke="#cbd5e1" stroke-width="1.5"/>
  <rect x="104" y="118" width="120" height="10" rx="5" fill="url(#node)"/>
  <text x="104" y="168" font-family="system-ui,sans-serif" font-size="28" font-weight="700" fill="#0f172a">${safeTitle}</text>
  <text x="104" y="198" font-family="system-ui,sans-serif" font-size="14" fill="#64748b">Synthesized natively by ria-core neural engine</text>
  <rect x="104" y="250" width="160" height="82" rx="12" fill="#eff6ff" stroke="#93c5fd"/>
  <text x="184" y="286" text-anchor="middle" font-family="system-ui,sans-serif" font-size="13" font-weight="600" fill="#1d4ed8">Encoder</text>
  <text x="184" y="308" text-anchor="middle" font-family="monospace" font-size="11" fill="#475569">64-dim vector</text>
  <line x1="264" y1="291" x2="318" y2="291" stroke="#64748b" stroke-width="2"/>
  <rect x="318" y="250" width="164" height="82" rx="12" fill="#0f172a"/>
  <text x="400" y="286" text-anchor="middle" font-family="system-ui,sans-serif" font-size="13" font-weight="600" fill="#ffffff">MLP + N-Gram</text>
  <text x="400" y="308" text-anchor="middle" font-family="monospace" font-size="11" fill="#93c5fd">ria-core brain</text>
  <line x1="482" y1="291" x2="536" y2="291" stroke="#64748b" stroke-width="2"/>
  <rect x="536" y="250" width="160" height="82" rx="12" fill="#f8fafc" stroke="#94a3b8"/>
  <text x="616" y="286" text-anchor="middle" font-family="system-ui,sans-serif" font-size="13" font-weight="600" fill="#0f172a">Output</text>
  <text x="616" y="308" text-anchor="middle" font-family="monospace" font-size="11" fill="#475569">WASM + IDB</text>
</svg>`;
  return {
    title: safeTitle,
    description: hasTech
      ? 'Architecture graphic synthesized locally by ria-core.'
      : 'Geometric vector visual synthesized locally by ria-core.',
    svg,
    css: svgToCssSnippet(safeTitle, svg),
  };
}

export interface RiaBrainInferenceResult {
  text: string;
  model: string;
  thinkingSummary: string;
  predictedIntent: string;
  confidence: number;
  generatedFiles: GeneratedFile[];
  visualSvg?: { title: string; svg: string; description: string; css?: string };
  tokens: { input: number; output: number; thinking: number; total: number };
  latencyMs: number;
}

export async function inferWithRiaBrain(
  brain: RiaBrainWeights | null,
  prompt: string,
  personalMemories: MemoryEntry[],
  attachments: Attachment[] = [],
  history: ChatTurn[] = [],
  trainedPictures: RiaPictureSample[] = []
): Promise<RiaBrainInferenceResult> {
  const start = performance.now();
  const hasWasm = await initRiaWasm();
  const lower = prompt.toLowerCase();
  const generatedFiles: GeneratedFile[] = [];
  let visualSvg: RiaBrainInferenceResult['visualSvg'];
  const thoughts: string[] = [
    `Engine: ria-core ${brain ? `v${brain.version}` : '(untrained)'} · WASM: ${hasWasm ? 'active' : 'JS fallback'} · History: ${history.length} turn(s)`,
  ];

  // 1. Check arithmetic expressions natively
  const strippedMath = prompt.replace(/^(?:what is|calculate|compute|solve|=)\s+/i, '').replace(/\?$/, '').trim();
  const mathVal = safeEvalArithmetic(strippedMath);
  if (mathVal !== null) {
    const out = `**Result:** \`${mathVal}\`\n\nComputed natively by ria's expression engine from \`${strippedMath}\`.`;
    const input = estimateTokenCount(prompt);
    const output = estimateTokenCount(out);
    return {
      text: out,
      model: brain ? `ria-core-v${brain.version}` : 'ria-core-untrained',
      thinkingSummary: [...thoughts, `Parsed arithmetic safely: ${strippedMath} = ${mathVal}`].join('\n'),
      predictedIntent: 'math',
      confidence: 1,
      generatedFiles,
      tokens: { input, output, thinking: 12, total: input + output + 12 },
      latencyMs: Math.max(1, Math.round(performance.now() - start)),
    };
  }

  // 2. Inspect attachments natively
  const attachmentNotes: string[] = [];
  if (attachments.length > 0) {
    thoughts.push(`Inspecting ${attachments.length} attachment(s) natively without external APIs.`);
    for (const att of attachments) {
      if (att.textContent) {
        const lines = att.textContent.split('\n').length;
        const words = att.textContent.split(/\s+/).filter(Boolean).length;
        attachmentNotes.push(
          `- **${att.name}** (${lines} lines, ${words} words, ${(att.size / 1024).toFixed(1)} KB)\n  Preview: \`${att.textContent.slice(0, 180).replace(/\n/g, ' ')}${att.textContent.length > 180 ? '…' : ''}\``
        );
      } else {
        attachmentNotes.push(
          `- **${att.name}** (${att.mimeType}, ${(att.size / 1024).toFixed(1)} KB) inspected locally.`
        );
      }
    }
  }

  // 3. Handle file creation natively
  if (/(create|generate|write|build|export)\s+(a\s+)?(file|csv|json|html|markdown|md|script|code)/i.test(lower)) {
    const now = Date.now();
    if (lower.includes('csv')) {
      const rows = (brain?.knowledge || []).slice(0, 8).map((k) => `"${k.intent}","${k.prompt.replace(/"/g, '""').slice(0, 60)}"`);
      const content = `intent,prompt\n${rows.length ? rows.join('\n') : '"ria","native model ready"'}`;
      generatedFiles.push({ id: `file_${now}`, name: 'ria_knowledge.csv', mimeType: 'text/csv', content, createdAt: now });
      thoughts.push('Generated downloadable CSV file natively.');
    } else if (lower.includes('json')) {
      const content = JSON.stringify({ model: brain ? `ria-core-v${brain.version}` : 'ria-core', prompt, stats: brain?.trainingStats || null }, null, 2);
      generatedFiles.push({ id: `file_${now}`, name: 'ria_output.json', mimeType: 'application/json', content, createdAt: now });
      thoughts.push('Generated downloadable JSON file natively.');
    } else {
      const safeHeading = prompt.replace(/[<>&]/g, '').slice(0, 80);
      const content = `<!doctype html>\n<html lang="en">\n<head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>${safeHeading}</title></head>\n<body style="font-family:system-ui,sans-serif;max-width:760px;margin:48px auto;padding:0 24px;color:#0f172a;">\n<h1>${safeHeading}</h1>\n<p>Created natively by ria-core${brain ? ` v${brain.version}` : ''}.</p>\n</body>\n</html>`;
      generatedFiles.push({ id: `file_${now}`, name: 'ria_page.html', mimeType: 'text/html', content, createdAt: now });
      thoughts.push('Generated downloadable HTML file natively.');
    }
  }

  // 4. Trained picture lookup first, then procedural SVG visual synthesis
  if (/(draw|create|generate|make|render|show)\s+(an?\s+)?(image|visual|svg|diagram|illustration|picture|art)/i.test(lower)) {
    const matched = matchTrainedPicture(prompt, trainedPictures);
    if (matched) {
      visualSvg = matched;
      thoughts.push(`Matched trained picture "${matched.title}" from offline/cloud picture training.`);
    } else {
      visualSvg = synthesizeProceduralSvg(prompt);
      thoughts.push('No trained picture matched; synthesized procedural SVG fallback inside ria-core.');
    }
  }

  // 4b. Multi-turn conversational memory & fact recall (e.g. "I am in the kitchen" -> "where am I?")
  const multiTurn =
    attachments.length === 0 && generatedFiles.length === 0 && !visualSvg
      ? resolveMultiTurnResponse(prompt, history)
      : null;
  if (multiTurn) {
    thoughts.push(multiTurn.reason);
    const inputTokens = estimateTokenCount(prompt + history.slice(-6).map((h) => h.content).join(' '));
    const outputTokens = estimateTokenCount(multiTurn.reply);
    const thinkingTokens = estimateTokenCount(thoughts.join(' '));
    return {
      text: multiTurn.reply,
      model: brain ? `ria-core-v${brain.version}` : 'ria-core-cloud',
      thinkingSummary: thoughts.join('\n'),
      predictedIntent: 'conversation_memory',
      confidence: multiTurn.confidence,
      generatedFiles,
      tokens: {
        input: inputTokens,
        output: outputTokens,
        thinking: thinkingTokens,
        total: inputTokens + outputTokens + thinkingTokens,
      },
      latencyMs: Math.max(2, Math.round(performance.now() - start)),
    };
  }

  // 5. Predict intent using ria's trained MLP weights with contextual follow-up expansion
  const contextualPrompt = buildContextualQuery(prompt, history);
  if (contextualPrompt !== prompt) {
    thoughts.push(`Expanded short follow-up using recent conversation turns.`);
  }
  const prediction = brain ? predictIntent(brain, contextualPrompt) : { intent: 'untrained', confidence: 0 };
  thoughts.push(`MLP intent classification: "${prediction.intent}" (confidence ${(prediction.confidence * 100).toFixed(1)}%).`);

  // 6. Retrieve best matching knowledge from BOTH trained cloud brain & personal IndexedDB memory
  const qVec = hashVector(contextualPrompt);
  const qTerms = new Set(tokenize(contextualPrompt));

  const scoreText = (docText: string): number => {
    const dVec = hashVector(docText);
    let dot = 0;
    for (let i = 0; i < INPUT_DIM; i++) dot += qVec[i] * dVec[i];
    const dTokens = tokenize(docText);
    let hits = 0;
    qTerms.forEach((t) => {
      if (dTokens.includes(t)) hits++;
    });
    const lex = qTerms.size > 0 ? hits / qTerms.size : 0;
    return Number((dot * 0.65 + lex * 0.35).toFixed(3));
  };

  const bestKnowledge = (brain?.knowledge || [])
    .map((k) => {
      const sim = scoreText(`${k.prompt} ${k.intent} ${k.response.slice(0, 200)}`);
      const intentBoost = k.intent === prediction.intent ? 0.12 * prediction.confidence : 0;
      return { item: k, score: Number((sim + intentBoost).toFixed(3)) };
    })
    .sort((a, b) => b.score - a.score);

  const bestMemory = personalMemories
    .map((m) => ({ item: m, score: scoreText(`${m.title} ${m.content}`) }))
    .sort((a, b) => b.score - a.score);

  const parts: string[] = [];

  if (attachmentNotes.length > 0) {
    parts.push(`### Attachment Inspection\n${attachmentNotes.join('\n')}`);
  }
  if (generatedFiles.length > 0) {
    parts.push(`I generated **${generatedFiles.map((f) => f.name).join(', ')}** directly with my own engine. Use the download button below.`);
  }
  if (visualSvg) {
    parts.push(`Created vector visual **${visualSvg.title}** directly with ria-core. Download it as SVG or PNG below.`);
  }

  const topMem = bestMemory[0];
  const topKnow = bestKnowledge[0];

  if (!brain) {
    if (topMem && topMem.score > 0.15) {
      parts.push(`From your personal memory (**${topMem.item.title}**):\n\n${topMem.item.content}`);
    } else if (parts.length === 0) {
      parts.push(
        `**ria's cloud brain has not been trained yet.**\n\n` +
          `No external Gemini model is being used here. Open the **Brain & Training** tab (Admin only) to load a starter corpus or upload your own training data, run backpropagation training, and deploy \`ria-core\` to Firestore.`
      );
    }
  } else if (topMem && topMem.score >= 0.28 && (!topKnow || topMem.score >= topKnow.score)) {
    thoughts.push(`Matched personal IndexedDB memory "${topMem.item.title}" (score ${topMem.score}).`);
    parts.push(`${topMem.item.content}\n\n*Retrieved from your personal memory (${topMem.item.title}).*`);
  } else if (topKnow && topKnow.score >= 0.24) {
    thoughts.push(`Matched trained cloud brain sample "${topKnow.item.intent}" (score ${topKnow.score}).`);
    parts.push(topKnow.item.response);
  } else if (parts.length === 0) {
    const continuation = generateFromNgrams(brain, prompt, 28);
    thoughts.push('No high-confidence knowledge match; generated n-gram continuation.');
    parts.push(
      `I have not been trained directly on that question yet *(predicted intent: \`${prediction.intent}\`, ${(prediction.confidence * 100).toFixed(0)}% confidence)*.\n\n` +
        (continuation ? `**N-gram draft:** ${continuation}…\n\n` : '') +
        `Click **Suggest for training** below to send this prompt to the Admin **Learning Queue**, or add it inside **Brain & Training** to make me smarter.`
    );
  }

  const text = parts.join('\n\n');
  const inputTokens = estimateTokenCount(prompt);
  const outputTokens = estimateTokenCount(text);
  const thinkingTokens = estimateTokenCount(thoughts.join(' '));
  const latencyMs = Math.max(2, Math.round(performance.now() - start));

  return {
    text,
    model: brain ? `ria-core-v${brain.version}` : 'ria-core-untrained',
    thinkingSummary: thoughts.join('\n'),
    predictedIntent: prediction.intent,
    confidence: prediction.confidence,
    generatedFiles,
    visualSvg,
    tokens: {
      input: inputTokens,
      output: outputTokens,
      thinking: thinkingTokens,
      total: inputTokens + outputTokens + thinkingTokens,
    },
    latencyMs,
  };
}

export function serializeBrainToShards(brain: RiaBrainWeights, maxChars = 350_000): string[] {
  const fullJson = JSON.stringify(brain);
  const shards: string[] = [];
  for (let i = 0; i < fullJson.length; i += maxChars) {
    shards.push(fullJson.slice(i, i + maxChars));
  }
  return shards.length > 0 ? shards : [fullJson];
}

export function reassembleBrainFromShards(shards: Array<{ shardIndex: number; payload: string }>): RiaBrainWeights | null {
  try {
    const sorted = [...shards].sort((a, b) => a.shardIndex - b.shardIndex);
    const json = sorted.map((s) => s.payload).join('');
    const parsed = JSON.parse(json) as RiaBrainWeights;
    if (!parsed || !Array.isArray(parsed.W1) || !Array.isArray(parsed.knowledge)) return null;
    return parsed;
  } catch {
    return null;
  }
}

export function absorbUsageIntoLocalBrain(
  brain: RiaBrainWeights | null,
  prompt: string,
  response: string
): RiaBrainWeights {
  const base: RiaBrainWeights =
    brain ||
    trainRiaBrain(
      [{ id: 'seed_0', kind: 'qa', intent: 'general', prompt, response, source: 'usage' }],
      { version: '0.1-local', epochs: 12 }
    );
  const nextKnowledge = [
    {
      id: `usage_${Date.now()}`,
      kind: 'qa' as const,
      intent: 'usage',
      prompt: prompt.slice(0, 600),
      response: response.slice(0, 3000),
      source: 'usage' as const,
    },
    ...base.knowledge.slice(0, 249),
  ];
  return {
    ...base,
    knowledge: nextKnowledge,
    trainingStats: {
      ...base.trainingStats,
      qaCount: nextKnowledge.length,
    },
  };
}
