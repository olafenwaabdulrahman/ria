import { initRiaWasm } from './riaLocalEngine';
import { estimateTokenCount } from './plans';
import {
  buildContextualQuery,
  resolveMultiTurnResponse,
  type ChatTurn,
} from './riaContext';
import { analyzeFileContent } from './riaMultimodal';
import {
  editAttachedFile,
  fastTokenize,
  synthesizeCreativeFile,
  synthesizeCreativeSvg,
  synthesizeIntelligentResponse,
  thinkingToTemperature,
  understandPrompt,
} from './riaThinking';
import { buildDictionaryWeights, normalizeSynonyms } from './riaDictionary';
import type {
  Attachment,
  GeneratedFile,
  MemoryEntry,
  RiaPictureSample,
  RiaTrainingSample,
  ThinkingLevel,
} from './types';

export const ADMIN_EMAILS = [
  'mulikatolafenwa822@gmail.com',
  'olafenwaabdulrahman@gmail.com',
] as const;
export const ADMIN_EMAIL = ADMIN_EMAILS[0];

export function isAdminEmail(email?: string | null): boolean {
  if (!email) return false;
  const normalized = email.trim().toLowerCase();
  return (ADMIN_EMAILS as readonly string[]).includes(normalized);
}

export const INPUT_DIM = 128;
export const HIDDEN_DIM = 48;

export interface RiaBrainKnowledgeItem {
  id: string;
  kind: 'qa' | 'document' | 'dialog' | 'code';
  intent: string;
  prompt: string;
  response: string;
  source: 'admin' | 'usage' | 'starter';
}

export interface RiaBrainEvalMetrics {
  accuracy: number;
  top3Accuracy: number;
  macroF1: number;
  avgConfidence: number;
  unknownRate: number;
  totalSamples: number;
  perIntent: Array<{ intent: string; count: number; correct: number; accuracy: number }>;
}

export interface RiaBrainWeights {
  version: string;
  architecture: string;
  optimizer?: 'adam' | 'sgd';
  vocab: string[];
  intents: string[];
  inputDim: number;
  hiddenDim: number;
  W1: number[]; // inputDim * hiddenDim
  b1: number[]; // hiddenDim
  W2: number[]; // hiddenDim * numIntents
  b2: number[]; // numIntents
  ngrams: Record<string, Array<[string, number]>>;
  trigrams?: Record<string, Array<[string, number]>>;
  dictionary?: Record<string, string>;
  synonyms?: Record<string, string[]>;
  knowledge: RiaBrainKnowledgeItem[];
  trainingStats: {
    epochs: number;
    finalLoss: number;
    lossHistory: number[];
    vocabSize: number;
    parameterCount: number;
    ngramCount: number;
    qaCount: number;
    dictionaryCount?: number;
    evalAccuracy?: number;
    evalTop3?: number;
    evalMacroF1?: number;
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
      'I am **ria**, an independent open-source JavaScript neural language model built to run both in your browser (via WebAssembly and IndexedDB) and synced from the cloud. My neural weights are trained by my Admin and keep learning from approved corrections and new topics.',
  },
  {
    kind: 'dialog',
    intent: 'greeting',
    prompt: 'hello hi hey good morning good afternoon good evening',
    response:
      'Hello! I am ria, running directly on my own trained neural brain. Ask me a question, share an image or file to analyze, or ask me to create a file or visual.',
  },
  {
    kind: 'qa',
    intent: 'capabilities',
    prompt: 'what can you do features capabilities help',
    response:
      'I combine a pure-JavaScript neural intent classifier, trigram/bigram temperature-sampled generation, and fast vector retrieval. I can reason across turns, inspect uploaded images (dimensions, palette, brightness, detail, SVG structure) and files (CSV, JSON, code, Markdown), create tailored HTML/CSS/JS/TS/JSON/CSV/MD files and SVG/PNG visuals, and run fully offline with IndexedDB.',
  },
  {
    kind: 'qa',
    intent: 'training',
    prompt: 'how are you trained how does learning work admin training',
    response:
      'My neural weights, vocabulary, n-gram transitions, and knowledge index are compiled by the Admin inside the **Training Platform**. Whenever I encounter a prompt I do not understand well yet, it is queued privately for the Admin to teach me so I handle it accurately in the future.',
  },
  {
    kind: 'qa',
    intent: 'offline',
    prompt: 'how does offline mode work webassembly wasm indexeddb',
    response:
      'Once my trained brain weights are loaded, they are cached inside your browser using IndexedDB. My WebAssembly kernel accelerates vector dot-product scoring so you can keep chatting, searching memories, analyzing files, and creating exports completely offline.',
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
    prompt: 'how do api keys rate limits and billing work',
    response:
      'Developers can generate SHA-256 hashed `ria_live_` API keys with customizable RPM, TPM, and daily token quotas inside the **API & Sandbox** tab. Serverless endpoints validate keys automatically and track live request and token usage.',
  },
  {
    kind: 'qa',
    intent: 'opensource',
    prompt: 'is ria open source can i download or host it',
    response:
      'Yes! ria is MIT open source. Open **Source & Offline** to download the full source ZIP or standalone single-file offline HTML bundle, or deploy it globally on Netlify or Firebase Hosting.',
  },
  {
    kind: 'document',
    intent: 'architecture',
    prompt: 'explain ria brain architecture neural network mlp ngram',
    response:
      'ria uses a fast hybrid architecture designed for browser speed and portable cloud storage:\n1. **64-dim hashed bag-of-ngrams encoder** with cached document vectors\n2. **2-layer MLP classifier** (`64 -> 24 ReLU -> N intents`) trained with cross-entropy backpropagation\n3. **Order-3 trigram + order-2 bigram generator** with temperature and top-p sampling for varied phrasing\n4. **Multimodal analyzer & synthesizer** for images, CSV/JSON/code files, and creative SVG/HTML output.',
  },
];

// Fast in-memory vector cache so repeated inference skips re-hashing the knowledge base
interface CachedBrainIndex {
  knowledgeLength: number;
  version: string;
  docVecs: Float32Array[];
  docTokenSets: Set<string>[];
  vocabSet: Set<string>;
}
const brainIndexCache = new WeakMap<RiaBrainWeights, CachedBrainIndex>();

function getBrainIndex(brain: RiaBrainWeights): CachedBrainIndex {
  const existing = brainIndexCache.get(brain);
  if (
    existing &&
    existing.knowledgeLength === brain.knowledge.length &&
    existing.version === brain.version
  ) {
    return existing;
  }
  const dim = brain.inputDim || INPUT_DIM;
  const docVecs: Float32Array[] = [];
  const docTokenSets: Set<string>[] = [];
  for (const k of brain.knowledge) {
    const docText = `${k.prompt} ${k.intent} ${k.response.slice(0, 220)}`;
    docVecs.push(hashVector(docText, dim, brain.synonyms));
    docTokenSets.push(new Set(fastTokenize(docText)));
  }
  const index: CachedBrainIndex = {
    knowledgeLength: brain.knowledge.length,
    version: brain.version,
    docVecs,
    docTokenSets,
    vocabSet: new Set(brain.vocab || []),
  };
  brainIndexCache.set(brain, index);
  return index;
}

function tokenize(text: string): string[] {
  return fastTokenize(text);
}

function expandWithSynonyms(tokens: string[], synonyms?: Record<string, string[]>): string[] {
  if (!synonyms) return tokens;
  const out = [...tokens];
  const tokenSet = new Set(tokens);
  for (const [canonical, alts] of Object.entries(synonyms)) {
    if (tokenSet.has(canonical)) continue;
    if (alts.some((alt) => tokenSet.has(alt))) {
      out.push(canonical);
      tokenSet.add(canonical);
    }
  }
  return out;
}

function fnv1aHash(str: string): number {
  let h = 2166136261;
  for (let j = 0; j < str.length; j++) {
    h ^= str.charCodeAt(j);
    h = Math.imul(h, 16777619);
  }
  return h;
}

function hashVector(
  text: string,
  dim: number = INPUT_DIM,
  synonyms?: Record<string, string[]>
): Float32Array {
  const vec = new Float32Array(dim);
  const tokens = expandWithSynonyms(tokenize(text), synonyms);
  for (let i = 0; i < tokens.length; i++) {
    const tok = tokens[i];
    // Signed feature hashing (unigrams)
    const uh = fnv1aHash(tok);
    vec[Math.abs(uh) % dim] += uh & 1 ? 1.0 : 0.92;
    // Word bigrams
    if (i + 1 < tokens.length) {
      const bg = `${tok}_${tokens[i + 1]}`;
      vec[Math.abs(fnv1aHash(bg)) % dim] += 0.65;
    }
    // Character 3-grams for typo/morphology resilience on dim >= 96
    if (dim >= 96 && tok.length >= 4) {
      const padded = `<${tok}>`;
      for (let c = 0; c <= padded.length - 3 && c < 8; c++) {
        const cg = `c:${padded.slice(c, c + 3)}`;
        vec[Math.abs(fnv1aHash(cg)) % dim] += 0.25;
      }
    }
  }
  let norm = 0;
  for (let i = 0; i < dim; i++) norm += vec[i] * vec[i];
  const denom = Math.sqrt(norm) || 1;
  for (let i = 0; i < dim; i++) vec[i] /= denom;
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
    customDictionary?: Record<string, string>;
    synonyms?: Record<string, string[]>;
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
  // Adam converges cleanly with smaller LR; scale user LR smoothly if they kept older SGD value like 0.22
  const rawLr = options.learningRate ?? 0.04;
  const baseLr = rawLr > 0.12 ? Math.min(0.06, rawLr * 0.2) : Math.max(0.002, rawLr);
  const weightDecay = 0.0005;
  const beta1 = 0.9;
  const beta2 = 0.999;
  const eps = 1e-8;
  const cleanSynonyms = normalizeSynonyms(options.synonyms);

  const wordCounts = new Map<string, number>();
  const ngramCounts = new Map<string, Map<string, number>>();
  const trigramCounts = new Map<string, Map<string, number>>();
  const intentSet = new Set<string>();

  for (const s of effectiveSamples) {
    intentSet.add((s.intent || 'general').trim().toLowerCase());
    const textTokens = tokenize(s.response);
    for (const t of textTokens) {
      wordCounts.set(t, (wordCounts.get(t) || 0) + 1);
    }
    for (let i = 0; i < textTokens.length - 1; i++) {
      const k1 = textTokens[i];
      let m1 = ngramCounts.get(k1);
      if (!m1) {
        m1 = new Map();
        ngramCounts.set(k1, m1);
      }
      m1.set(textTokens[i + 1], (m1.get(textTokens[i + 1]) || 0) + 1);

      if (i < textTokens.length - 2) {
        const k2 = `${textTokens[i]} ${textTokens[i + 1]}`;
        let m2 = trigramCounts.get(k2);
        if (!m2) {
          m2 = new Map();
          trigramCounts.set(k2, m2);
        }
        m2.set(textTokens[i + 2], (m2.get(textTokens[i + 2]) || 0) + 1);
      }
    }
    for (const t of tokenize(s.prompt)) {
      wordCounts.set(t, (wordCounts.get(t) || 0) + 1);
    }
  }

  const vocab = Array.from(wordCounts.entries())
    .sort((a, b) => b[1] - a[1])
    .slice(0, 2200)
    .map(([w]) => w);

  const intents = Array.from(intentSet);
  if (intents.length === 0) intents.push('general');
  const numIntents = intents.length;

  const ngrams: Record<string, Array<[string, number]>> = {};
  let ngramTotal = 0;
  for (const [ctx, nextMap] of Array.from(ngramCounts.entries()).slice(0, 1400)) {
    const top = Array.from(nextMap.entries())
      .sort((a, b) => b[1] - a[1])
      .slice(0, 5);
    ngrams[ctx] = top;
    ngramTotal += top.length;
  }

  const trigrams: Record<string, Array<[string, number]>> = {};
  for (const [ctx, nextMap] of Array.from(trigramCounts.entries()).slice(0, 1200)) {
    const top = Array.from(nextMap.entries())
      .sort((a, b) => b[1] - a[1])
      .slice(0, 4);
    trigrams[ctx] = top;
    ngramTotal += top.length;
  }

  // Deterministic He/Xavier initialization for ReLU hidden layer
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

  // Adam first & second moment buffers
  const mW1 = new Float64Array(W1.length);
  const vW1 = new Float64Array(W1.length);
  const mb1 = new Float64Array(b1.length);
  const vb1 = new Float64Array(b1.length);
  const mW2 = new Float64Array(W2.length);
  const vW2 = new Float64Array(W2.length);
  const mb2 = new Float64Array(b2.length);
  const vb2 = new Float64Array(b2.length);

  for (let i = 0; i < W1.length; i++) W1[i] = rand() * 2 * scale1;
  for (let i = 0; i < W2.length; i++) W2[i] = rand() * 2 * scale2;

  const trainX = effectiveSamples.map((s) => hashVector(`${s.prompt} ${s.kind}`, INPUT_DIM, cleanSynonyms));
  const trainY = effectiveSamples.map((s) => Math.max(0, intents.indexOf((s.intent || 'general').trim().toLowerCase())));

  const lossHistory: number[] = [];
  const hidden = new Float64Array(HIDDEN_DIM);
  const logits = new Float64Array(numIntents);
  const dHidden = new Float64Array(HIDDEN_DIM);
  const gW1 = new Float64Array(W1.length);
  const gb1 = new Float64Array(b1.length);
  const gW2 = new Float64Array(W2.length);
  const gb2 = new Float64Array(b2.length);

  const adamStep = (
    param: Float64Array,
    grad: Float64Array,
    m: Float64Array,
    v: Float64Array,
    t: number,
    lrT: number,
    decay: number
  ) => {
    const invSamples = 1 / effectiveSamples.length;
    const bc1 = 1 - Math.pow(beta1, t);
    const bc2 = 1 - Math.pow(beta2, t);
    for (let i = 0; i < param.length; i++) {
      const g = grad[i] * invSamples + decay * param[i];
      m[i] = beta1 * m[i] + (1 - beta1) * g;
      v[i] = beta2 * v[i] + (1 - beta2) * g * g;
      const mHat = m[i] / bc1;
      const vHat = v[i] / bc2;
      param[i] -= (lrT * mHat) / (Math.sqrt(vHat) + eps);
    }
  };

  for (let epoch = 1; epoch <= epochs; epoch++) {
    let totalLoss = 0;
    gW1.fill(0);
    gb1.fill(0);
    gW2.fill(0);
    gb2.fill(0);

    for (let sIdx = 0; sIdx < effectiveSamples.length; sIdx++) {
      const x = trainX[sIdx];
      const y = trainY[sIdx];

      for (let h = 0; h < HIDDEN_DIM; h++) {
        let sum = b1[h];
        const offset = h * INPUT_DIM;
        for (let i = 0; i < INPUT_DIM; i++) {
          sum += W1[offset + i] * x[i];
        }
        hidden[h] = sum > 0 ? sum : 0;
      }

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

      dHidden.fill(0);
      for (let o = 0; o < numIntents; o++) {
        const dLogit = probs[o] - (o === y ? 1 : 0);
        const offset = o * HIDDEN_DIM;
        for (let h = 0; h < HIDDEN_DIM; h++) {
          dHidden[h] += W2[offset + h] * dLogit;
          gW2[offset + h] += dLogit * hidden[h];
        }
        gb2[o] += dLogit;
      }

      for (let h = 0; h < HIDDEN_DIM; h++) {
        if (hidden[h] <= 0) continue;
        const dh = dHidden[h];
        const offset = h * INPUT_DIM;
        for (let i = 0; i < INPUT_DIM; i++) {
          gW1[offset + i] += dh * x[i];
        }
        gb1[h] += dh;
      }
    }

    // Cosine learning-rate annealing
    const lrT = baseLr * (0.15 + 0.85 * 0.5 * (1 + Math.cos((Math.PI * (epoch - 1)) / Math.max(1, epochs))));
    adamStep(W1, gW1, mW1, vW1, epoch, lrT, weightDecay);
    adamStep(b1, gb1, mb1, vb1, epoch, lrT, 0);
    adamStep(W2, gW2, mW2, vW2, epoch, lrT, weightDecay);
    adamStep(b2, gb2, mb2, vb2, epoch, lrT, 0);

    const avgLoss = round4(totalLoss / effectiveSamples.length);
    lossHistory.push(avgLoss);
    options.onProgress?.(epoch, avgLoss);
  }

  const dictionary = buildDictionaryWeights(effectiveSamples, options.customDictionary);
  const dictCount = Object.keys(dictionary).length;
  const parameterCount = W1.length + b1.length + W2.length + b2.length + ngramTotal + vocab.length + dictCount;
  const knowledge: RiaBrainKnowledgeItem[] = effectiveSamples.slice(0, 350).map((s) => ({
    id: s.id,
    kind: s.kind,
    intent: (s.intent || 'general').trim().toLowerCase(),
    prompt: s.prompt.slice(0, 600),
    response: s.response.slice(0, 4000),
    source: s.source,
  }));

  const brain: RiaBrainWeights = {
    version: options.version,
    architecture: 'ria-core v3 (128→48 MLP · Adam · Char3 + Trigram + Dict)',
    optimizer: 'adam',
    vocab,
    intents,
    inputDim: INPUT_DIM,
    hiddenDim: HIDDEN_DIM,
    W1: Array.from(W1, round4),
    b1: Array.from(b1, round4),
    W2: Array.from(W2, round4),
    b2: Array.from(b2, round4),
    ngrams,
    trigrams,
    dictionary,
    synonyms: Object.keys(cleanSynonyms).length > 0 ? cleanSynonyms : undefined,
    knowledge,
    trainingStats: {
      epochs,
      finalLoss: lossHistory[lossHistory.length - 1] ?? 0,
      lossHistory,
      vocabSize: vocab.length,
      parameterCount,
      ngramCount: ngramTotal,
      qaCount: knowledge.length,
      dictionaryCount: dictCount,
      trainedAt: Date.now(),
    },
  };

  const evalRes = evaluateRiaBrain(brain, effectiveSamples);
  brain.trainingStats.evalAccuracy = evalRes.accuracy;
  brain.trainingStats.evalTop3 = evalRes.top3Accuracy;
  brain.trainingStats.evalMacroF1 = evalRes.macroF1;
  return brain;
}

function predictIntent(
  brain: RiaBrainWeights,
  prompt: string
): { intent: string; confidence: number; topPredictions: Array<{ intent: string; prob: number }> } {
  const numIntents = brain.intents.length;
  if (numIntents === 0) return { intent: 'general', confidence: 0, topPredictions: [] };
  const dim = brain.inputDim || INPUT_DIM;
  const hiddenDim = brain.hiddenDim || HIDDEN_DIM;
  const x = hashVector(prompt, dim, brain.synonyms);
  const hidden = new Float64Array(hiddenDim);
  for (let h = 0; h < hiddenDim; h++) {
    let sum = brain.b1[h] || 0;
    const offset = h * dim;
    for (let i = 0; i < dim; i++) {
      sum += (brain.W1[offset + i] || 0) * x[i];
    }
    hidden[h] = sum > 0 ? sum : 0;
  }
  const logits = new Float64Array(numIntents);
  for (let o = 0; o < numIntents; o++) {
    let sum = brain.b2[o] || 0;
    const offset = o * hiddenDim;
    for (let h = 0; h < hiddenDim; h++) {
      sum += (brain.W2[offset + h] || 0) * hidden[h];
    }
    logits[o] = sum;
  }
  const probs = softmax(logits);
  const ranked = Array.from(probs, (p, i) => ({
    intent: brain.intents[i] || 'general',
    prob: round4(p),
  })).sort((a, b) => b.prob - a.prob);
  const best = ranked[0] || { intent: 'general', prob: 0 };
  return {
    intent: best.intent,
    confidence: best.prob,
    topPredictions: ranked.slice(0, 3),
  };
}

/**
 * Evaluates a trained ria brain against a labeled sample set to produce a pre-deploy
 * accuracy, top-3 accuracy, macro-F1, and unknown-rate scorecard.
 */
export function evaluateRiaBrain(
  brain: RiaBrainWeights | null,
  samples: Array<Pick<RiaTrainingSample, 'intent' | 'prompt' | 'kind'>>
): RiaBrainEvalMetrics {
  const effective =
    samples.length > 0
      ? samples
      : STARTER_TRAINING_CORPUS.map((s) => ({ intent: s.intent, prompt: s.prompt, kind: s.kind }));
  if (!brain || effective.length === 0) {
    return {
      accuracy: 0,
      top3Accuracy: 0,
      macroF1: 0,
      avgConfidence: 0,
      unknownRate: 1,
      totalSamples: effective.length,
      perIntent: [],
    };
  }
  let correct = 0;
  let top3Correct = 0;
  let confSum = 0;
  let unknownCount = 0;
  const stats = new Map<string, { tp: number; fp: number; fn: number; count: number }>();
  const ensure = (intent: string) => {
    let e = stats.get(intent);
    if (!e) {
      e = { tp: 0, fp: 0, fn: 0, count: 0 };
      stats.set(intent, e);
    }
    return e;
  };

  for (const s of effective) {
    const expected = (s.intent || 'general').trim().toLowerCase();
    const pred = predictIntent(brain, `${s.prompt} ${s.kind || ''}`);
    const expEntry = ensure(expected);
    expEntry.count++;
    confSum += pred.confidence;
    if (pred.confidence < 0.28) unknownCount++;

    if (pred.intent === expected) {
      correct++;
      expEntry.tp++;
    } else {
      expEntry.fn++;
      ensure(pred.intent).fp++;
    }
    if (pred.topPredictions.some((t) => t.intent === expected)) {
      top3Correct++;
    }
  }

  const perIntent: RiaBrainEvalMetrics['perIntent'] = [];
  let f1Sum = 0;
  let f1Denom = 0;
  for (const [intent, st] of stats.entries()) {
    if (st.count === 0) continue;
    const prec = st.tp + st.fp > 0 ? st.tp / (st.tp + st.fp) : 0;
    const rec = st.tp + st.fn > 0 ? st.tp / (st.tp + st.fn) : 0;
    const f1 = prec + rec > 0 ? (2 * prec * rec) / (prec + rec) : 0;
    f1Sum += f1;
    f1Denom++;
    perIntent.push({
      intent,
      count: st.count,
      correct: st.tp,
      accuracy: round4(st.tp / st.count),
    });
  }
  perIntent.sort((a, b) => a.accuracy - b.accuracy || b.count - a.count);

  return {
    accuracy: round4(correct / effective.length),
    top3Accuracy: round4(top3Correct / effective.length),
    macroF1: round4(f1Denom > 0 ? f1Sum / f1Denom : 0),
    avgConfidence: round4(confSum / effective.length),
    unknownRate: round4(unknownCount / effective.length),
    totalSamples: effective.length,
    perIntent,
  };
}

/**
 * Exports an Int8-quantized Hugging Face Hub package JSON ready for upload to
 * repositories such as Olafenwa/ria-core-1 (dramatically smaller weights footprint).
 */
export function buildHuggingFaceInt8Package(brain: RiaBrainWeights): {
  filename: string;
  json: string;
  originalBytes: number;
  quantizedBytes: number;
} {
  const quantizeArray = (arr: number[]): { scale: number; data: number[] } => {
    let maxAbs = 0;
    for (let i = 0; i < arr.length; i++) {
      const a = Math.abs(arr[i]);
      if (a > maxAbs) maxAbs = a;
    }
    const scale = maxAbs > 0 ? maxAbs / 127 : 1;
    return {
      scale: Number(scale.toFixed(6)),
      data: arr.map((v) => Math.max(-127, Math.min(127, Math.round(v / scale)))),
    };
  };

  const originalBytes = new TextEncoder().encode(JSON.stringify(brain)).length;
  const payload = {
    format: 'ria-core-int8-v1',
    model_id: `ria-core-v${brain.version}`,
    architecture: brain.architecture,
    optimizer: brain.optimizer || 'adam',
    inputDim: brain.inputDim,
    hiddenDim: brain.hiddenDim,
    intents: brain.intents,
    vocab: brain.vocab,
    weightsInt8: {
      W1: quantizeArray(brain.W1),
      b1: quantizeArray(brain.b1),
      W2: quantizeArray(brain.W2),
      b2: quantizeArray(brain.b2),
    },
    ngrams: brain.ngrams,
    trigrams: brain.trigrams,
    dictionary: brain.dictionary,
    synonyms: brain.synonyms,
    knowledge: brain.knowledge,
    trainingStats: brain.trainingStats,
  };
  const json = JSON.stringify(payload);
  return {
    filename: `ria-core-v${brain.version}-hf-int8.json`,
    json,
    originalBytes,
    quantizedBytes: new TextEncoder().encode(json).length,
  };
}

function safeEvalArithmetic(expr: string): number | null {
  const cleaned = expr.replace(/\s+/g, '');
  if (!cleaned || !/^[0-9+\-*/().]+$/.test(cleaned) || !/[+\-*/]/.test(cleaned)) {
    return null;
  }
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

export function synthesizeProceduralSvg(
  prompt: string,
  options?: { seed?: number; learnedWords?: string[] }
): { title: string; svg: string; description: string; css: string } {
  const creative = synthesizeCreativeSvg(prompt, options);
  const cleanSvg = sanitizeSvg(creative.svg);
  return {
    title: creative.title,
    description: creative.description,
    svg: cleanSvg,
    css: svgToCssSnippet(creative.title, cleanSvg),
  };
}

export interface RiaBrainInferenceResult {
  text: string;
  model: string;
  thinkingSummary: string;
  predictedIntent: string;
  confidence: number;
  isUnknown: boolean;
  strategy?: string;
  temperature?: number;
  generatedFiles: GeneratedFile[];
  visualSvg?: { title: string; svg: string; description: string; css?: string };
  tokens: { input: number; output: number; thinking: number; total: number };
  latencyMs: number;
}

export interface RiaInferenceOptions {
  thinkingLevel?: ThinkingLevel;
  temperature?: number;
  seed?: number;
}

export async function inferWithRiaBrain(
  brain: RiaBrainWeights | null,
  prompt: string,
  personalMemories: MemoryEntry[],
  attachments: Attachment[] = [],
  history: ChatTurn[] = [],
  trainedPictures: RiaPictureSample[] = [],
  options: RiaInferenceOptions = {}
): Promise<RiaBrainInferenceResult> {
  const start = performance.now();
  const hasWasm = await initRiaWasm();
  const thinkingLevel: ThinkingLevel = options.thinkingLevel || 'medium';
  const temperature = options.temperature ?? thinkingToTemperature(thinkingLevel);
  const understanding = understandPrompt(prompt);
  const generatedFiles: GeneratedFile[] = [];
  let visualSvg: RiaBrainInferenceResult['visualSvg'];
  const thoughts: string[] = [
    `Engine: ria-core ${brain ? `v${brain.version}` : '(untrained)'} · WASM: ${hasWasm ? 'active' : 'JS'} · Temp: ${temperature.toFixed(2)} (${thinkingLevel})`,
  ];

  // 1. Safe arithmetic
  const strippedMath = prompt.replace(/^(?:what is|calculate|compute|solve|=)\s+/i, '').replace(/\?$/, '').trim();
  const mathVal = safeEvalArithmetic(strippedMath);
  if (mathVal !== null) {
    const out = `**Result:** \`${mathVal}\`\n\nComputed natively by ria from \`${strippedMath}\`.`;
    const input = estimateTokenCount(prompt);
    const output = estimateTokenCount(out);
    return {
      text: out,
      model: brain ? `ria-core-v${brain.version}` : 'ria-core-untrained',
      thinkingSummary: [...thoughts, `Evaluated arithmetic safely: ${strippedMath} = ${mathVal}`].join('\n'),
      predictedIntent: 'math',
      confidence: 1,
      isUnknown: false,
      strategy: 'exact_match',
      temperature,
      generatedFiles,
      tokens: { input, output, thinking: 10, total: input + output + 10 },
      latencyMs: Math.max(1, Math.round(performance.now() - start)),
    };
  }

  // 2. Multimodal attachment understanding (images + structured files)
  const attachmentSections: string[] = [];
  if (attachments.length > 0) {
    thoughts.push(`Analyzing ${attachments.length} attachment(s) natively in browser.`);
    for (const att of attachments) {
      if (att.kind === 'image' && att.imageAnalysis) {
        const ia = att.imageAnalysis;
        const swatches = ia.dominantColors
          .slice(0, 4)
          .map((c) => `${c.name} (\`${c.hex}\`, ${c.share}%)`)
          .join(', ');
        attachmentSections.push(
          `- **${att.name}** — ${ia.orientation} ${ia.isSvg ? 'vector SVG' : 'image'}, **${ia.width}×${ia.height}px** (${ia.aspectRatio})\n` +
            `  Tone: ${ia.brightnessLabel} (${Math.round(ia.brightness * 100)}% luminance), ${ia.detailDensity} detail, contrast ${Math.round(ia.contrast * 100)}%\n` +
            `  Palette: ${swatches}` +
            (ia.svgSummary
              ? `\n  SVG elements: ${ia.svgSummary.shapes} shape(s), ${ia.svgSummary.paths} path(s), ${ia.svgSummary.gradients} gradient(s)` +
                (ia.svgSummary.texts.length ? ` · Text: "${ia.svgSummary.texts.join('", "')}"` : '')
              : '')
        );
      } else if (att.textContent) {
        const analysis = analyzeFileContent(att.name, att.textContent, att.mimeType);
        const detailLines = analysis.details.length
          ? `\n  ${analysis.details.join('\n  ')}`
          : '';
        attachmentSections.push(`- **${att.name}** — ${analysis.summary}${detailLines}`);
      } else {
        attachmentSections.push(
          `- **${att.name}** (${att.mimeType}, ${(att.size / 1024).toFixed(1)} KB) inspected locally.`
        );
      }
    }
  }

  // 3. Edit attached files OR create new tailored files
  let editedSummary = '';
  for (const att of attachments) {
    if (att.textContent) {
      const edited = editAttachedFile(
        prompt,
        { name: att.name, mimeType: att.mimeType, content: att.textContent },
        brain
      );
      if (edited) {
        generatedFiles.push({
          id: `file_${Date.now()}_${generatedFiles.length}`,
          name: edited.name,
          mimeType: edited.mimeType,
          content: edited.content,
          createdAt: Date.now(),
        });
        editedSummary = editedSummary ? `${editedSummary}\n${edited.summary}` : edited.summary;
        thoughts.push(`Edited attached file "${att.name}" -> "${edited.name}".`);
        break;
      }
    }
  }
  if (generatedFiles.length === 0 && understanding.intentType === 'file_gen') {
    const file = synthesizeCreativeFile(prompt, brain, { seed: options.seed });
    generatedFiles.push({
      id: `file_${Date.now()}`,
      name: file.name,
      mimeType: file.mimeType,
      content: file.content,
      createdAt: Date.now(),
    });
    thoughts.push(`Synthesized tailored file "${file.name}" (${file.mimeType}) from prompt intent and learned context.`);
  }
  if (editedSummary) {
    attachmentSections.push(editedSummary);
  }

  // 4. Trained picture lookup or creative SVG generation
  if (understanding.intentType === 'visual_gen') {
    const matched = matchTrainedPicture(prompt, trainedPictures);
    if (matched) {
      visualSvg = matched;
      thoughts.push(`Matched trained picture "${matched.title}".`);
    } else {
      visualSvg = synthesizeProceduralSvg(prompt, { seed: options.seed, learnedWords: brain?.vocab });
      thoughts.push('Composed new SVG visual creatively from prompt topics and color cues.');
    }
  }

  // 5. Multi-turn conversational fact recall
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
      isUnknown: false,
      strategy: 'exact_match',
      temperature,
      generatedFiles,
      tokens: {
        input: inputTokens,
        output: outputTokens,
        thinking: thinkingTokens,
        total: inputTokens + outputTokens + thinkingTokens,
      },
      latencyMs: Math.max(1, Math.round(performance.now() - start)),
    };
  }

  // 6. Fast cached MLP intent classification + vector similarity retrieval
  const contextualPrompt = buildContextualQuery(prompt, history);
  const prediction = brain
    ? predictIntent(brain, contextualPrompt)
    : { intent: 'untrained', confidence: 0, topPredictions: [] };
  const top3Label = prediction.topPredictions
    .slice(0, 3)
    .map((p) => `${p.intent} ${(p.prob * 100).toFixed(0)}%`)
    .join(', ');
  thoughts.push(
    `MLP intent: "${prediction.intent}" (${(prediction.confidence * 100).toFixed(1)}%)${top3Label ? ` · top: [${top3Label}]` : ''}.`
  );

  const dim = brain?.inputDim || INPUT_DIM;
  const qVec = hashVector(contextualPrompt, dim, brain?.synonyms);
  const qTerms = new Set(expandWithSynonyms(tokenize(contextualPrompt), brain?.synonyms));

  const scoreCached = (dVec: Float32Array, dTokenSet: Set<string>): number => {
    let dot = 0;
    const len = Math.min(qVec.length, dVec.length);
    for (let i = 0; i < len; i++) dot += qVec[i] * dVec[i];
    let hits = 0;
    qTerms.forEach((t) => {
      if (dTokenSet.has(t)) hits++;
    });
    const lex = qTerms.size > 0 ? hits / qTerms.size : 0;
    return dot * 0.62 + lex * 0.38;
  };

  let rankedKnowledge: Array<{ item: RiaBrainKnowledgeItem; score: number }> = [];
  if (brain && brain.knowledge.length > 0) {
    const idx = getBrainIndex(brain);
    rankedKnowledge = brain.knowledge
      .map((item, i) => {
        const sim = scoreCached(idx.docVecs[i], idx.docTokenSets[i]);
        const intentBoost = item.intent === prediction.intent ? 0.1 * prediction.confidence : 0;
        return { item, score: Number((sim + intentBoost).toFixed(3)) };
      })
      .sort((a, b) => b.score - a.score);
  }

  const bestMemory = personalMemories
    .map((m) => {
      const txt = `${m.title} ${m.content}`;
      return { item: m, score: scoreCached(hashVector(txt, dim, brain?.synonyms), new Set(tokenize(txt))) };
    })
    .sort((a, b) => b.score - a.score)[0];

  const parts: string[] = [];
  let isUnknown = false;
  let confidence = prediction.confidence;
  let strategy: string = 'exact_match';

  if (attachmentSections.length > 0) {
    parts.push(`### File & Image Understanding\n${attachmentSections.join('\n')}`);
  }
  if (generatedFiles.length > 0) {
    parts.push(`Created **${generatedFiles.map((f) => f.name).join(', ')}** tailored to your prompt. Use the download card below to save it.`);
  }
  if (visualSvg) {
    parts.push(`Created visual **${visualSvg.title}**. Download it as SVG, PNG, or copy the CSS snippet below.`);
  }

  const topKnow = rankedKnowledge[0];
  if (generatedFiles.length === 0 && !visualSvg) {
    if (bestMemory && bestMemory.score >= 0.3 && (!topKnow || bestMemory.score >= topKnow.score)) {
      thoughts.push(`Matched personal memory "${bestMemory.item.title}" (${bestMemory.score.toFixed(2)}).`);
      parts.push(`${bestMemory.item.content}\n\n*From your personal memory (${bestMemory.item.title}).*`);
      confidence = Math.min(0.95, bestMemory.score + 0.15);
    } else if (attachments.length === 0) {
      const creative = synthesizeIntelligentResponse({
        prompt,
        understanding,
        brain,
        rankedKnowledge,
        predictedIntent: prediction.intent,
        intentConfidence: prediction.confidence,
        thinkingLevel,
        temperature,
        seed: options.seed,
      });
      thoughts.push(...creative.reasoningSteps);
      parts.push(creative.text);
      confidence = creative.confidence;
      isUnknown = creative.isUnknown;
      strategy = creative.strategy;
    } else {
      confidence = 0.88;
      strategy = 'exact_match';
    }
  } else {
    confidence = 0.9;
  }

  const text = parts.join('\n\n');
  const inputTokens = estimateTokenCount(prompt);
  const outputTokens = estimateTokenCount(text);
  const thinkingTokens = estimateTokenCount(thoughts.join(' '));
  const latencyMs = Math.max(1, Math.round(performance.now() - start));

  return {
    text,
    model: brain ? `ria-core-v${brain.version}` : 'ria-core-untrained',
    thinkingSummary: thoughts.join('\n'),
    predictedIntent: prediction.intent,
    confidence,
    isUnknown,
    strategy,
    temperature,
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

/**
 * Estimates full JSON size vs Int8-quantized weight footprint so Admin can see
 * when to move weights beyond Firestore's 1 MB document limit.
 */
export function estimateBrainStorageStats(brain: RiaBrainWeights | null): {
  jsonBytes: number;
  quantizedEstimateBytes: number;
  firestoreDocLimitBytes: number;
  pctOfSingleDoc: number;
  recommendExternalStorage: boolean;
} {
  const limit = 1_048_576; // 1 MiB Firestore document cap
  if (!brain) {
    return {
      jsonBytes: 0,
      quantizedEstimateBytes: 0,
      firestoreDocLimitBytes: limit,
      pctOfSingleDoc: 0,
      recommendExternalStorage: false,
    };
  }
  const jsonBytes = new TextEncoder().encode(JSON.stringify(brain)).length;
  // Approximate savings when W1/W2 float arrays are stored as Int8 binary
  const floatChars = brain.W1.length * 7 + brain.W2.length * 7;
  const int8Bytes = Math.ceil((brain.W1.length + brain.W2.length) * 1.34);
  const quantizedEstimateBytes = Math.max(128, jsonBytes - floatChars + int8Bytes);
  const pct = Math.round((jsonBytes / limit) * 100);
  return {
    jsonBytes,
    quantizedEstimateBytes,
    firestoreDocLimitBytes: limit,
    pctOfSingleDoc: pct,
    recommendExternalStorage: jsonBytes >= 650_000,
  };
}

/**
 * Compacts model weights for Render 512MB RAM headroom by pruning low-frequency
 * n-gram/trigram edges, capping vocabulary & dictionary tables, and rounding floats.
 */
export function compactRiaBrain(
  brain: RiaBrainWeights,
  opts: { maxVocab?: number; maxNgrams?: number; maxTrigrams?: number; maxPerKey?: number; maxDict?: number } = {}
): { brain: RiaBrainWeights; beforeBytes: number; afterBytes: number; savedBytes: number } {
  const beforeBytes = new TextEncoder().encode(JSON.stringify(brain)).length;
  const maxVocab = opts.maxVocab ?? 1200;
  const maxNgrams = opts.maxNgrams ?? 900;
  const maxTrigrams = opts.maxTrigrams ?? 750;
  const maxPerKey = opts.maxPerKey ?? 5;
  const maxDict = opts.maxDict ?? 140;

  const pruneTable = (
    table: Record<string, Array<[string, number]>> | undefined,
    limit: number
  ): Record<string, Array<[string, number]>> => {
    if (!table) return {};
    const entries = Object.entries(table)
      .map(([k, list]) => {
        const trimmed = list
          .filter(([, cnt]) => cnt >= 1)
          .sort((a, b) => b[1] - a[1])
          .slice(0, maxPerKey);
        const total = trimmed.reduce((s, [, cnt]) => s + cnt, 0);
        return { k, trimmed, total };
      })
      .filter((e) => e.trimmed.length > 0)
      .sort((a, b) => b.total - a.total)
      .slice(0, limit);
    const out: Record<string, Array<[string, number]>> = {};
    for (const e of entries) out[e.k] = e.trimmed;
    return out;
  };

  const ngrams = pruneTable(brain.ngrams, maxNgrams);
  const trigrams = pruneTable(brain.trigrams, maxTrigrams);
  const dictEntries = Object.entries(brain.dictionary || {}).slice(0, maxDict);
  const dictionary = Object.fromEntries(dictEntries);
  const r3 = (v: number) => Math.round(v * 1000) / 1000;

  const compacted: RiaBrainWeights = {
    ...brain,
    vocab: brain.vocab.slice(0, maxVocab),
    W1: brain.W1.map(r3),
    b1: brain.b1.map(r3),
    W2: brain.W2.map(r3),
    b2: brain.b2.map(r3),
    ngrams,
    trigrams,
    dictionary,
    trainingStats: {
      ...brain.trainingStats,
      vocabSize: Math.min(brain.vocab.length, maxVocab),
      ngramCount: Object.values(ngrams).reduce((s, list) => s + list.length, 0),
      dictionaryCount: dictEntries.length,
    },
  };
  const afterBytes = new TextEncoder().encode(JSON.stringify(compacted)).length;
  return {
    brain: compacted,
    beforeBytes,
    afterBytes,
    savedBytes: Math.max(0, beforeBytes - afterBytes),
  };
}

/**
 * Fast incremental auto-learning: updates knowledge, vocabulary, and bigram/trigram
 * transition counts in O(tokens) without running full backpropagation on every turn.
 */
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

  // Skip memorizing uncertainty fallbacks so the brain never learns its own "I don't know"
  if (/outside what i have been strongly trained on|still learning about/i.test(response)) {
    return base;
  }

  const nextVocab = [...(base.vocab || [])];
  const vocabSet = new Set(nextVocab);
  const tokens = fastTokenize(`${prompt} ${response}`);
  for (const t of tokens) {
    if (t.length >= 2 && !vocabSet.has(t) && nextVocab.length < 2200) {
      vocabSet.add(t);
      nextVocab.push(t);
    }
  }

  const nextNgrams: Record<string, Array<[string, number]>> = { ...(base.ngrams || {}) };
  const rTokens = fastTokenize(response);
  for (let i = 0; i < Math.min(80, rTokens.length - 1); i++) {
    const k = rTokens[i];
    const nxt = rTokens[i + 1];
    const list = nextNgrams[k] ? [...nextNgrams[k]] : [];
    const hit = list.find((p) => p[0] === nxt);
    if (hit) hit[1] += 1;
    else if (list.length < 5) list.push([nxt, 1]);
    nextNgrams[k] = list;
  }

  const nextKnowledge = [
    {
      id: `usage_${Date.now()}`,
      kind: 'qa' as const,
      intent: 'usage',
      prompt: prompt.slice(0, 600),
      response: response.slice(0, 3000),
      source: 'usage' as const,
    },
    ...base.knowledge.slice(0, 349),
  ];

  return {
    ...base,
    vocab: nextVocab,
    ngrams: nextNgrams,
    knowledge: nextKnowledge,
    trainingStats: {
      ...base.trainingStats,
      vocabSize: nextVocab.length,
      qaCount: nextKnowledge.length,
    },
  };
}
