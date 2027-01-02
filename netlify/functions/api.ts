import crypto from 'node:crypto';
import fs from 'node:fs';
import path from 'node:path';
import { GoogleGenAI } from '@google/genai';
import { z } from 'zod';
import {
  buildContextualQuery,
  resolveMultiTurnResponse,
  type ChatTurn,
} from '../../src/lib/riaContext';
import { analyzeFileContent, type ImageAnalysis } from '../../src/lib/riaMultimodal';
import {
  editAttachedFile,
  synthesizeCreativeFile,
  synthesizeCreativeSvg,
  synthesizeIntelligentResponse,
  thinkingToTemperature,
  understandPrompt,
} from '../../src/lib/riaThinking';

interface NetlifyEvent {
  httpMethod: string;
  path: string;
  rawUrl?: string;
  headers: Record<string, string | undefined>;
  body: string | null;
  isBase64Encoded?: boolean;
}

interface NetlifyResponse {
  statusCode: number;
  headers: Record<string, string>;
  body: string;
}

interface BrainKnowledgeItem {
  intent: string;
  prompt: string;
  response: string;
}

interface BrainSnapshot {
  version: string;
  vocab?: string[];
  ngrams?: Record<string, Array<[string, number]>>;
  trigrams?: Record<string, Array<[string, number]>>;
  dictionary?: Record<string, string>;
  synonyms?: Record<string, string[]>;
  knowledge: BrainKnowledgeItem[];
  fetchedAt: number;
}

interface PictureSample {
  id: string;
  title: string;
  tags: string;
  svg: string;
  css: string;
  description: string;
}

interface RegisteredKey {
  keyHash: string;
  keyPrefix: string;
  ownerId: string;
  rpmLimit: number;
  tpmLimit: number;
  dailyTokenLimit: number;
  status: 'active' | 'revoked';
}

const CORS_HEADERS: Record<string, string> = {
  'Access-Control-Allow-Origin': '*',
  'Access-Control-Allow-Headers': 'Content-Type, Authorization, X-Requested-With',
  'Access-Control-Allow-Methods': 'GET, POST, DELETE, OPTIONS',
};

const apiKeyRegistry = new Map<string, RegisteredKey>();
let cachedBrain: BrainSnapshot | null = null;
let cachedPictures: { items: PictureSample[]; fetchedAt: number } | null = null;

function jsonResponse(statusCode: number, data: unknown): NetlifyResponse {
  return {
    statusCode,
    headers: { ...CORS_HEADERS, 'Content-Type': 'application/json; charset=utf-8' },
    body: JSON.stringify(data),
  };
}

function sha256Hex(raw: string): string {
  return crypto.createHash('sha256').update(raw).digest('hex');
}

function matchesHashTimingSafe(candidateHex: string, targetHex: string): boolean {
  const a = Buffer.from(candidateHex, 'hex');
  const b = Buffer.from(targetHex, 'hex');
  if (a.length !== b.length) return false;
  return crypto.timingSafeEqual(a, b);
}

function getEnvKeyHashes(): string[] {
  const raw = process.env.RIA_API_KEYS || '';
  return raw
    .split(',')
    .map((s) => s.trim())
    .filter(Boolean)
    .map((entry) => (/^[a-f0-9]{64}$/i.test(entry) ? entry.toLowerCase() : sha256Hex(entry)));
}

function estimateTokens(str: string): number {
  return str ? Math.max(1, Math.ceil(str.length / 4)) : 0;
}

function sanitizeSvg(raw: string): string {
  return raw
    .replace(/<script[\s\S]*?<\/script>/gi, '')
    .replace(/<foreignObject[\s\S]*?<\/foreignObject>/gi, '')
    .replace(/\son[a-z]+\s*=\s*("[^"]*"|'[^']*'|[^\s>]+)/gi, '')
    .replace(/javascript:/gi, '')
    .trim();
}

function loadFirebaseConfig(): { projectId: string; databaseId: string } {
  const envProject = process.env.FIREBASE_PROJECT_ID;
  const envDb = process.env.FIREBASE_DATABASE_ID;
  if (envProject && envDb) {
    return { projectId: envProject, databaseId: envDb };
  }
  const candidates = [
    path.resolve(process.cwd(), 'firebase-applet-config.json'),
    path.resolve(process.cwd(), '..', '..', 'firebase-applet-config.json'),
  ];
  for (const file of candidates) {
    try {
      if (fs.existsSync(file)) {
        const parsed = JSON.parse(fs.readFileSync(file, 'utf8')) as {
          projectId?: string;
          firestoreDatabaseId?: string;
        };
        if (parsed.projectId && parsed.firestoreDatabaseId) {
          return { projectId: parsed.projectId, databaseId: parsed.firestoreDatabaseId };
        }
      }
    } catch {
      // Try next candidate
    }
  }
  return {
    projectId: 'gen-lang-client-0543446963',
    databaseId: 'ai-studio-78d70e61-5b49-4c50-9997-f8fd5dbf4409',
  };
}

interface FirestoreField {
  stringValue?: string;
  integerValue?: string;
  doubleValue?: number;
  booleanValue?: boolean;
  arrayValue?: { values?: FirestoreField[] };
  mapValue?: { fields?: Record<string, FirestoreField> };
}

function strField(fields: Record<string, FirestoreField> | undefined, key: string): string {
  return fields?.[key]?.stringValue ?? '';
}

function numField(fields: Record<string, FirestoreField> | undefined, key: string): number {
  const f = fields?.[key];
  if (!f) return 0;
  if (typeof f.doubleValue === 'number') return f.doubleValue;
  if (f.integerValue !== undefined) return Number(f.integerValue) || 0;
  return 0;
}

function boolField(fields: Record<string, FirestoreField> | undefined, key: string): boolean {
  return Boolean(fields?.[key]?.booleanValue);
}

function strMapField(fields: Record<string, FirestoreField> | undefined, key: string): Record<string, string> {
  const raw = fields?.[key]?.mapValue?.fields;
  if (!raw || typeof raw !== 'object') return {};
  const out: Record<string, string> = {};
  for (const [k, v] of Object.entries(raw)) {
    if (typeof v?.stringValue === 'string') out[k.toLowerCase().trim().slice(0, 64)] = v.stringValue.trim().slice(0, 420);
  }
  return out;
}

function synMapField(fields: Record<string, FirestoreField> | undefined, key: string): Record<string, string[]> {
  const raw = fields?.[key]?.mapValue?.fields;
  if (!raw || typeof raw !== 'object') return {};
  const out: Record<string, string[]> = {};
  for (const [k, v] of Object.entries(raw)) {
    const vals = v?.arrayValue?.values;
    if (Array.isArray(vals)) {
      const list = vals
        .map((item) => item?.stringValue?.toLowerCase().trim().slice(0, 48))
        .filter((s): s is string => Boolean(s && s.length >= 2));
      if (list.length > 0) out[k.toLowerCase().trim().slice(0, 48)] = list;
    }
  }
  return out;
}

function compareModelVersions(a: string, b: string): number {
  const segA = a.replace(/^v/i, '').split(/[^0-9]+/).filter(Boolean).map(Number);
  const segB = b.replace(/^v/i, '').split(/[^0-9]+/).filter(Boolean).map(Number);
  const len = Math.max(segA.length, segB.length);
  for (let i = 0; i < len; i++) {
    const na = segA[i] || 0;
    const nb = segB[i] || 0;
    if (na !== nb) return na - nb;
  }
  return a.localeCompare(b);
}

function isAllowedHfHost(hostname: string): boolean {
  const h = hostname.toLowerCase();
  return (
    h === 'huggingface.co' ||
    h === 'cdn-lfs.huggingface.co' ||
    h === 'cdn-lfs-us-1.huggingface.co' ||
    h.endsWith('.hf.co')
  );
}

async function fetchHfWeights(weightsUrl: string): Promise<string | null> {
  let currentUrl = weightsUrl.trim();
  for (let hops = 0; hops < 4; hops++) {
    let parsed: URL;
    try {
      parsed = new URL(currentUrl);
    } catch {
      return null;
    }
    if (parsed.protocol !== 'https:' || !isAllowedHfHost(parsed.hostname)) return null;
    const res = await fetch(parsed.toString(), {
      redirect: 'manual',
      signal: AbortSignal.timeout(10_000),
      headers: { Accept: 'application/json' },
    });
    if (res.status >= 300 && res.status < 400) {
      const loc = res.headers.get('location');
      if (!loc) return null;
      currentUrl = new URL(loc, parsed).toString();
      continue;
    }
    if (!res.ok) return null;
    const len = Number(res.headers.get('content-length') || '0');
    if (Number.isFinite(len) && len > 60 * 1024 * 1024) return null;
    return await res.text();
  }
  return null;
}

async function hydrateNetlifyDictionary(base: string, target: BrainSnapshot): Promise<void> {
  try {
    const dictRes = await fetch(`${base}/riaDictionary/global`, { signal: AbortSignal.timeout(5000) });
    if (!dictRes.ok) return;
    const dictDoc = (await dictRes.json()) as { fields?: Record<string, FirestoreField> };
    const entries = strMapField(dictDoc.fields, 'entries');
    const syn = synMapField(dictDoc.fields, 'synonyms');
    target.dictionary = { ...(target.dictionary || {}), ...entries };
    if (Object.keys(syn).length > 0) {
      target.synonyms = { ...(target.synonyms || {}), ...syn };
    }
  } catch {
    // Optional dictionary doc
  }
}

async function fetchPublicBrain(): Promise<BrainSnapshot | null> {
  if (cachedBrain && Date.now() - cachedBrain.fetchedAt < 60_000) {
    return cachedBrain;
  }
  try {
    const { projectId, databaseId } = loadFirebaseConfig();
    const base = `https://firestore.googleapis.com/v1/projects/${encodeURIComponent(projectId)}/databases/${encodeURIComponent(databaseId)}/documents`;

    let fields: Record<string, FirestoreField> | undefined;
    try {
      const qRes = await fetch(`${base}:runQuery`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          structuredQuery: {
            from: [{ collectionId: 'riaBrain' }],
            where: {
              fieldFilter: {
                field: { fieldPath: 'isPublic' },
                op: 'EQUAL',
                value: { booleanValue: true },
              },
            },
            limit: 25,
          },
        }),
        signal: AbortSignal.timeout(7000),
      });
      if (qRes.ok) {
        const rows = (await qRes.json()) as Array<{
          document?: { name?: string; updateTime?: string; fields?: Record<string, FirestoreField> };
        }>;
        const candidates = rows
          .map((r) => r.document)
          .filter((d): d is NonNullable<typeof d> => Boolean(d?.fields && boolField(d.fields, 'isPublic')));
        if (candidates.length > 0) {
          candidates.sort((a, b) => {
            const verCmp = compareModelVersions(
              strField(b.fields, 'version') || '0.0.0',
              strField(a.fields, 'version') || '0.0.0'
            );
            if (verCmp !== 0) return verCmp;
            const tA = Date.parse(a.updateTime || '') || 0;
            const tB = Date.parse(b.updateTime || '') || 0;
            if (tB !== tA) return tB - tA;
            return (b.name || '').endsWith('/global') ? 1 : -1;
          });
          fields = candidates[0]?.fields;
        }
      }
    } catch {
      // Fall back to riaBrain/global below
    }

    if (!fields) {
      const manifestRes = await fetch(`${base}/riaBrain/global`, { signal: AbortSignal.timeout(7000) });
      if (!manifestRes.ok) return cachedBrain;
      const manifestDoc = (await manifestRes.json()) as { fields?: Record<string, FirestoreField> };
      fields = manifestDoc.fields;
    }

    if (!fields || !boolField(fields, 'isPublic')) return cachedBrain;

    const version = strField(fields, 'version') || '1.0.0';
    const storageBackend = strField(fields, 'storageBackend');
    const weightsUrl = strField(fields, 'weightsUrl');

    type RawAssembledBrain = {
      vocab?: string[];
      ngrams?: Record<string, Array<[string, number]>>;
      trigrams?: Record<string, Array<[string, number]>>;
      dictionary?: Record<string, string>;
      synonyms?: Record<string, string[]>;
      knowledge?: Array<{ intent?: string; prompt?: string; response?: string }>;
    };
    let assembled: RawAssembledBrain | null = null;

    if (storageBackend === 'huggingface' && weightsUrl) {
      const hfRaw = await fetchHfWeights(weightsUrl);
      if (hfRaw) {
        try {
          assembled = JSON.parse(hfRaw) as RawAssembledBrain;
        } catch {
          assembled = null;
        }
      }
    }

    if (!assembled || !Array.isArray(assembled.knowledge)) {
      const shardCount = Math.min(20, Math.max(1, numField(fields, 'shardCount') || 1));
      const safeVer = version.trim().replace(/[^a-zA-Z0-9_-]/g, '_');

      const parts: string[] = [];
      for (let i = 0; i < shardCount; i++) {
        let shardRes = await fetch(`${base}/riaBrainShards/v_${safeVer}_shard_${i}`, {
          signal: AbortSignal.timeout(7000),
        });
        if (!shardRes.ok && i === 0) {
          shardRes = await fetch(`${base}/riaBrainShards/shard_0`, { signal: AbortSignal.timeout(7000) });
        }
        if (!shardRes.ok) continue;
        const shardDoc = (await shardRes.json()) as { fields?: Record<string, FirestoreField> };
        const payload = strField(shardDoc.fields, 'payload');
        if (payload) parts.push(payload);
      }

      if (parts.length === 0) return cachedBrain;
      assembled = JSON.parse(parts.join('')) as RawAssembledBrain;
    }

    if (!assembled || !Array.isArray(assembled.knowledge)) return cachedBrain;

    const nextBrain: BrainSnapshot = {
      version,
      vocab: Array.isArray(assembled.vocab) ? assembled.vocab.slice(0, 1800) : [],
      ngrams: assembled.ngrams && typeof assembled.ngrams === 'object' ? assembled.ngrams : {},
      trigrams: assembled.trigrams && typeof assembled.trigrams === 'object' ? assembled.trigrams : {},
      dictionary: assembled.dictionary && typeof assembled.dictionary === 'object' ? assembled.dictionary : {},
      synonyms: assembled.synonyms && typeof assembled.synonyms === 'object' ? assembled.synonyms : {},
      knowledge: assembled.knowledge.slice(0, 350).map((k) => ({
        intent: String(k.intent || 'general').slice(0, 64),
        prompt: String(k.prompt || '').slice(0, 600),
        response: String(k.response || '').slice(0, 4000),
      })),
      fetchedAt: Date.now(),
    };
    await hydrateNetlifyDictionary(base, nextBrain);
    cachedBrain = nextBrain;
    return cachedBrain;
  } catch {
    return cachedBrain;
  }
}

async function fetchPublicPictures(): Promise<PictureSample[]> {
  if (cachedPictures && Date.now() - cachedPictures.fetchedAt < 60_000) {
    return cachedPictures.items;
  }
  try {
    const { projectId, databaseId } = loadFirebaseConfig();
    const docRoot = `https://firestore.googleapis.com/v1/projects/${encodeURIComponent(projectId)}/databases/${encodeURIComponent(databaseId)}/documents`;
    const res = await fetch(`${docRoot}:runQuery`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        structuredQuery: {
          from: [{ collectionId: 'riaPictureTraining' }],
          where: {
            fieldFilter: {
              field: { fieldPath: 'isPublic' },
              op: 'EQUAL',
              value: { booleanValue: true },
            },
          },
          limit: 50,
        },
      }),
      signal: AbortSignal.timeout(7000),
    });
    if (!res.ok) return cachedPictures?.items ?? [];
    const rows = (await res.json()) as Array<{
      document?: { name?: string; fields?: Record<string, FirestoreField> };
    }>;
    const items: PictureSample[] = [];
    for (const row of rows) {
      const docItem = row.document;
      const f = docItem?.fields;
      if (!docItem || !f || !boolField(f, 'isPublic')) continue;
      const svg = sanitizeSvg(strField(f, 'svg'));
      if (!svg.includes('<svg')) continue;
      items.push({
        id: (docItem.name || '').split('/').pop() || `pic_${items.length}`,
        title: strField(f, 'title') || 'Untitled',
        tags: strField(f, 'tags'),
        svg,
        css: strField(f, 'css'),
        description: strField(f, 'description'),
      });
    }
    cachedPictures = { items, fetchedAt: Date.now() };
    return items;
  } catch {
    return cachedPictures?.items ?? [];
  }
}

async function verifyApiKeyInFirestore(keyHash: string): Promise<RegisteredKey | null> {
  if (!/^[a-f0-9]{64}$/.test(keyHash)) return null;
  try {
    const { projectId, databaseId } = loadFirebaseConfig();
    const url = `https://firestore.googleapis.com/v1/projects/${encodeURIComponent(projectId)}/databases/${encodeURIComponent(databaseId)}/documents/apiKeyLookup/${keyHash}`;
    const res = await fetch(url);
    if (!res.ok) return null;
    const docData = (await res.json()) as { fields?: Record<string, FirestoreField> };
    const f = docData.fields;
    if (!f) return null;
    return {
      keyHash,
      keyPrefix: strField(f, 'keyPrefix') || 'ria_live_',
      ownerId: strField(f, 'ownerId') || 'user',
      rpmLimit: Math.max(1, numField(f, 'rpmLimit') || 60),
      tpmLimit: Math.max(100, numField(f, 'tpmLimit') || 120000),
      dailyTokenLimit: Math.max(1000, numField(f, 'dailyTokenLimit') || 1000000),
      status: strField(f, 'status') === 'revoked' ? 'revoked' : 'active',
    };
  } catch {
    return null;
  }
}

async function recordApiKeyUsageInFirestore(opts: {
  keyHash: string;
  promptTokens: number;
  outputTokens: number;
  model: string;
  latencyMs: number;
}): Promise<void> {
  if (!/^[a-f0-9]{64}$/.test(opts.keyHash)) return;
  try {
    const { projectId, databaseId } = loadFirebaseConfig();
    const docName = `projects/${projectId}/databases/${databaseId}/documents/apiKeyLookup/${opts.keyHash}`;
    const url = `https://firestore.googleapis.com/v1/projects/${encodeURIComponent(projectId)}/databases/${encodeURIComponent(databaseId)}/documents:commit`;
    const pTok = Math.max(0, Math.min(200000, Math.round(opts.promptTokens)));
    const oTok = Math.max(0, Math.min(100000, Math.round(opts.outputTokens)));
    const tTok = Math.max(0, Math.min(250000, pTok + oTok));
    const lat = Math.max(0, Math.min(300000, Math.round(opts.latencyMs)));
    const safeModel = String(opts.model || 'ria-core').slice(0, 64);

    const res = await fetch(url, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        writes: [
          {
            update: {
              name: docName,
              fields: {
                lastModel: { stringValue: safeModel },
                lastLatencyMs: { integerValue: String(lat) },
              },
            },
            updateMask: { fieldPaths: ['lastModel', 'lastLatencyMs'] },
            updateTransforms: [
              { fieldPath: 'totalRequests', increment: { integerValue: '1' } },
              { fieldPath: 'totalTokens', increment: { integerValue: String(tTok) } },
              { fieldPath: 'inputTokens', increment: { integerValue: String(pTok) } },
              { fieldPath: 'outputTokens', increment: { integerValue: String(oTok) } },
              { fieldPath: 'lastUsedAt', setToServerValue: 'REQUEST_TIME' },
              { fieldPath: 'updatedAt', setToServerValue: 'REQUEST_TIME' },
            ],
            currentDocument: { exists: true },
          },
        ],
      }),
    });
    if (!res.ok) {
      console.warn('API key usage commit skipped:', res.status, await res.text().catch(() => ''));
    }
  } catch (err) {
    console.warn('API key usage commit failed:', err);
  }
}

function matchPicture(prompt: string, pool: PictureSample[]): PictureSample | null {
  if (pool.length === 0) return null;
  const stop = new Set(['draw', 'create', 'generate', 'make', 'render', 'show', 'me', 'an', 'a', 'the', 'image', 'visual', 'svg', 'diagram', 'illustration', 'picture', 'art', 'of']);
  const norm = (s: string) => s.toLowerCase().replace(/[^a-z0-9\s]/g, ' ').split(/\s+/).filter(Boolean);
  const qTokens = norm(prompt).filter((t) => !stop.has(t));
  if (qTokens.length === 0) return null;
  const qSet = new Set(qTokens);
  let best: { pic: PictureSample; score: number } | null = null;
  for (const pic of pool) {
    const dTokens = norm(`${pic.title} ${pic.tags} ${pic.description}`);
    if (dTokens.length === 0) continue;
    const dSet = new Set(dTokens);
    let hits = 0;
    qSet.forEach((t) => {
      if (dSet.has(t) || dTokens.some((dt) => dt.length >= 3 && (dt.includes(t) || t.includes(dt)))) hits++;
    });
    const bonus = prompt.toLowerCase().includes(pic.title.toLowerCase()) && pic.title.length >= 3 ? 0.35 : 0;
    const score = hits / Math.max(1, qSet.size) + bonus;
    if (score >= 0.45 && (!best || score > best.score)) best = { pic, score };
  }
  return best ? best.pic : null;
}

function scoreLocalTokens(query: string, doc: string): number {
  const norm = (s: string) => s.toLowerCase().replace(/[^a-z0-9\s]/g, ' ').split(/\s+/).filter(Boolean);
  const qSet = new Set(norm(query));
  const dSet = new Set(norm(doc));
  if (qSet.size === 0 || dSet.size === 0) return 0;
  let hits = 0;
  qSet.forEach((t) => {
    if (dSet.has(t)) hits++;
  });
  return hits / Math.sqrt(qSet.size * dSet.size);
}

function safeEvalArithmetic(expr: string): number | null {
  const cleaned = expr.replace(/\s+/g, '');
  if (!cleaned || !/^[0-9+\-*/().]+$/.test(cleaned) || !/[+\-*/]/.test(cleaned)) return null;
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

function getHeader(headers: Record<string, string | undefined>, name: string): string {
  const target = name.toLowerCase();
  for (const [k, v] of Object.entries(headers)) {
    if (k.toLowerCase() === target && v) return v;
  }
  return '';
}

function normalizeApiPath(rawPath: string): string {
  const stripped = rawPath
    .replace(/^\/\.netlify\/functions\/api/, '')
    .replace(/^\/api/, '');
  const clean = stripped.startsWith('/') ? stripped : `/${stripped}`;
  return clean.replace(/\/+$/, '') || '/';
}

const V1ContentPartSchema = z.union([
  z.string(),
  z.array(z.object({ type: z.string(), text: z.string().optional() })),
]);

const V1ChatSchema = z
  .object({
    model: z.string().default('ria-core'),
    messages: z
      .array(
        z.object({
          role: z.enum(['system', 'user', 'assistant', 'developer', 'tool']),
          content: V1ContentPartSchema.nullable().optional(),
        })
      )
      .min(1)
      .max(60),
    stream: z.boolean().optional(),
    temperature: z.number().min(0).max(2).optional(),
    thinking_level: z.enum(['minimal', 'low', 'medium', 'high']).optional(),
    web_search: z.boolean().optional(),
  })
  .passthrough();

function extractMessageText(content: string | Array<{ type: string; text?: string }> | null | undefined): string {
  if (typeof content === 'string') return content;
  if (Array.isArray(content)) {
    return content
      .filter((p) => p && typeof p.text === 'string')
      .map((p) => p.text!)
      .join('\n');
  }
  return '';
}

function buildCompletionResponse(opts: {
  id: string;
  model: string;
  content: string;
  stream?: boolean;
  promptTokens: number;
  outputTokens: number;
  riaMeta: Record<string, unknown>;
}): NetlifyResponse {
  const created = Math.floor(Date.now() / 1000);
  if (opts.stream) {
    const chunk1 = {
      id: opts.id,
      object: 'chat.completion.chunk',
      created,
      model: opts.model,
      choices: [{ index: 0, delta: { role: 'assistant', content: opts.content }, finish_reason: null }],
    };
    const chunk2 = {
      id: opts.id,
      object: 'chat.completion.chunk',
      created,
      model: opts.model,
      choices: [{ index: 0, delta: {}, finish_reason: 'stop' }],
    };
    return {
      statusCode: 200,
      headers: {
        ...CORS_HEADERS,
        'Content-Type': 'text/event-stream; charset=utf-8',
        'Cache-Control': 'no-cache, no-transform',
      },
      body: `data: ${JSON.stringify(chunk1)}\n\ndata: ${JSON.stringify(chunk2)}\n\ndata: [DONE]\n\n`,
    };
  }
  return jsonResponse(200, {
    id: opts.id,
    object: 'chat.completion',
    created,
    model: opts.model,
    choices: [{ index: 0, message: { role: 'assistant', content: opts.content }, finish_reason: 'stop' }],
    usage: {
      prompt_tokens: opts.promptTokens,
      completion_tokens: opts.outputTokens,
      total_tokens: opts.promptTokens + opts.outputTokens,
    },
    ria_meta: opts.riaMeta,
  });
}

export async function handler(event: NetlifyEvent): Promise<NetlifyResponse> {
  if (event.httpMethod === 'OPTIONS') {
    return { statusCode: 204, headers: CORS_HEADERS, body: '' };
  }

  const route = normalizeApiPath(event.path || '/');
  const rawBody = event.body
    ? event.isBase64Encoded
      ? Buffer.from(event.body, 'base64').toString('utf8')
      : event.body
    : '';
  let body: Record<string, unknown> = {};
  if (rawBody) {
    try {
      body = JSON.parse(rawBody) as Record<string, unknown>;
    } catch {
      return jsonResponse(400, { error: { message: 'Invalid JSON body.', type: 'invalid_request_error' } });
    }
  }

  // Health
  if (event.httpMethod === 'GET' && route === '/health') {
    return jsonResponse(200, {
      ok: true,
      runtime: 'netlify-functions',
      geminiConfigured: Boolean(process.env.GEMINI_API_KEY),
      paystackConfigured: Boolean(process.env.PAYSTACK_SECRET_KEY),
      apiKeysConfigured: getEnvKeyHashes().length > 0 || apiKeyRegistry.size > 0,
      timestamp: new Date().toISOString(),
    });
  }

  // Brain sync & status
  if (event.httpMethod === 'GET' && route === '/brain/status') {
    const brain = await fetchPublicBrain();
    const pics = await fetchPublicPictures();
    return jsonResponse(200, {
      deployed: Boolean(brain),
      version: brain?.version || null,
      knowledgeCount: brain?.knowledge.length || 0,
      pictureCount: pics.length,
    });
  }

  if (event.httpMethod === 'POST' && (route === '/brain/sync' || route === '/brain/pictures-sync')) {
    if (route === '/brain/sync' && typeof body.version === 'string' && Array.isArray(body.knowledge)) {
      cachedBrain = {
        version: body.version.slice(0, 32),
        vocab: Array.isArray(body.vocab) ? (body.vocab as string[]).slice(0, 1800) : cachedBrain?.vocab || [],
        ngrams: body.ngrams && typeof body.ngrams === 'object' ? (body.ngrams as Record<string, Array<[string, number]>>) : cachedBrain?.ngrams || {},
        trigrams: body.trigrams && typeof body.trigrams === 'object' ? (body.trigrams as Record<string, Array<[string, number]>>) : cachedBrain?.trigrams || {},
        dictionary: body.dictionary && typeof body.dictionary === 'object' ? (body.dictionary as Record<string, string>) : cachedBrain?.dictionary || {},
        synonyms: body.synonyms && typeof body.synonyms === 'object' ? (body.synonyms as Record<string, string[]>) : cachedBrain?.synonyms || {},
        knowledge: (body.knowledge as Array<{ intent?: string; prompt?: string; response?: string }>)
          .slice(0, 350)
          .map((k) => ({
            intent: String(k.intent || 'general').slice(0, 64),
            prompt: String(k.prompt || '').slice(0, 600),
            response: String(k.response || '').slice(0, 4000),
          })),
        fetchedAt: Date.now(),
      };
    }
    return jsonResponse(200, { ok: true });
  }

  // Key register/revoke (warm container compatibility)
  if (event.httpMethod === 'POST' && route === '/keys/register') {
    const keyHash = String(body.keyHash || '');
    if (/^[a-f0-9]{64}$/.test(keyHash)) {
      apiKeyRegistry.set(keyHash, {
        keyHash,
        keyPrefix: String(body.keyPrefix || 'ria_live_').slice(0, 24),
        ownerId: String(body.ownerId || 'user').slice(0, 128),
        rpmLimit: Number(body.rpmLimit || 60),
        tpmLimit: Number(body.tpmLimit || 120000),
        dailyTokenLimit: Number(body.dailyTokenLimit || 1000000),
        status: body.status === 'revoked' ? 'revoked' : 'active',
      });
    }
    return jsonResponse(200, { ok: true });
  }

  if (event.httpMethod === 'DELETE' && route.startsWith('/keys/')) {
    const keyHash = route.slice('/keys/'.length);
    const existing = apiKeyRegistry.get(keyHash);
    if (existing) existing.status = 'revoked';
    return jsonResponse(200, { ok: true });
  }

  // Cloud Brain Chat (public — supports guest sessions without sign-in)
  if (event.httpMethod === 'POST' && route === '/brain/chat') {
    const startedAt = Date.now();
    const message = String(body.message || '').trim();
    if (!message) {
      return jsonResponse(400, { error: 'Message is required.' });
    }
    const rawHistory = Array.isArray(body.history) ? (body.history as Array<{ role?: string; content?: string }>) : [];
    const history: ChatTurn[] = rawHistory
      .filter((h) => (h.role === 'user' || h.role === 'assistant') && typeof h.content === 'string')
      .map((h) => ({ role: h.role as 'user' | 'assistant', content: String(h.content) }));
    const memories = Array.isArray(body.memories)
      ? (body.memories as Array<{ title?: string; content?: string }>)
      : [];
    const attachments = Array.isArray(body.attachments)
      ? (body.attachments as Array<{
          name?: string;
          mimeType?: string;
          size?: number;
          kind?: string;
          textContent?: string;
          imageAnalysis?: ImageAnalysis;
        }>)
      : [];
    const thinkingLevel = (
      body.thinkingLevel === 'minimal' ||
      body.thinkingLevel === 'low' ||
      body.thinkingLevel === 'high'
        ? body.thinkingLevel
        : 'medium'
    ) as 'minimal' | 'low' | 'medium' | 'high';
    const temperature =
      typeof body.temperature === 'number' && Number.isFinite(body.temperature)
        ? Math.max(0.05, Math.min(1.5, body.temperature))
        : thinkingToTemperature(thinkingLevel);

    const [brain, pictures] = await Promise.all([fetchPublicBrain(), fetchPublicPictures()]);
    const modelName = brain ? `ria-core-v${brain.version}` : 'ria-core-cloud';
    const understanding = understandPrompt(message);
    const thoughts: string[] = [
      `Cloud Brain: ${modelName} · Intent: ${understanding.intentType} · Temp: ${temperature.toFixed(2)} (${thinkingLevel})`,
    ];

    const strippedMath = message.replace(/^(?:what is|calculate|compute|solve|=)\s+/i, '').replace(/\?$/, '').trim();
    const mathVal = safeEvalArithmetic(strippedMath);
    if (mathVal !== null) {
      const text = `**Result:** \`${mathVal}\`\n\nComputed natively by ria Cloud Brain from \`${strippedMath}\`.`;
      const input = estimateTokens(message);
      const output = estimateTokens(text);
      return jsonResponse(200, {
        text,
        model: modelName,
        thinkingSummary: [...thoughts, `Evaluated arithmetic: ${strippedMath} = ${mathVal}`].join('\n'),
        confidence: 1,
        isUnknown: false,
        strategy: 'exact_match',
        generatedFiles: [],
        tokens: { input, output, thinking: 8, total: input + output + 8 },
        latencyMs: Math.max(1, Date.now() - startedAt),
      });
    }

    const parts: string[] = [];
    const generatedFiles: Array<{ id: string; name: string; mimeType: string; content: string; createdAt: number }> = [];

    if (attachments.length > 0) {
      const attNotes: string[] = [];
      for (const att of attachments) {
        const name = String(att.name || 'file');
        if (att.imageAnalysis) {
          const ia = att.imageAnalysis;
          const swatches = (ia.dominantColors || [])
            .slice(0, 4)
            .map((c) => `${c.name} (\`${c.hex}\`, ${c.share}%)`)
            .join(', ');
          attNotes.push(
            `- **${name}** — ${ia.orientation} ${ia.isSvg ? 'vector SVG' : 'image'}, **${ia.width}×${ia.height}px** (${ia.aspectRatio})\n` +
              `  Tone: ${ia.brightnessLabel} (${Math.round(ia.brightness * 100)}% luminance), ${ia.detailDensity} detail\n` +
              `  Palette: ${swatches}`
          );
        } else if (att.textContent) {
          const fa = analyzeFileContent(name, att.textContent, String(att.mimeType || ''));
          attNotes.push(`- **${name}** — ${fa.summary}${fa.details.length ? `\n  ${fa.details.join('\n  ')}` : ''}`);
        } else {
          attNotes.push(`- **${name}** (${att.mimeType || 'file'}, ${((att.size || 0) / 1024).toFixed(1)} KB)`);
        }
      }
      parts.push(`### File & Image Understanding\n${attNotes.join('\n')}`);
      thoughts.push(`Analyzed ${attachments.length} attachment(s).`);
    }

    for (const att of attachments) {
      if (att.textContent) {
        const edited = editAttachedFile(
          message,
          { name: String(att.name || 'file.txt'), mimeType: String(att.mimeType || 'text/plain'), content: att.textContent },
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
          parts.push(`${edited.summary} Use the download or preview button below.`);
          thoughts.push(`Edited attached file "${att.name || 'file'}" -> "${edited.name}".`);
          break;
        }
      }
    }

    if (generatedFiles.length === 0 && understanding.intentType === 'file_gen') {
      const created = synthesizeCreativeFile(message, brain);
      generatedFiles.push({
        id: `file_${Date.now()}`,
        name: created.name,
        mimeType: created.mimeType,
        content: created.content,
        createdAt: Date.now(),
      });
      parts.push(`Created **${created.name}** tailored to your prompt. Use the download button below.`);
      thoughts.push(`Synthesized downloadable file "${created.name}".`);
    }

    let visualSvg: { title: string; svg: string; description: string; css?: string } | undefined;
    if (understanding.intentType === 'visual_gen') {
      const matched = matchPicture(message, pictures);
      if (matched) {
        visualSvg = {
          title: matched.title,
          svg: matched.svg,
          description: matched.description || `Matched trained picture (${matched.tags || matched.title}).`,
          css: matched.css || undefined,
        };
        thoughts.push(`Matched trained picture "${matched.title}".`);
        parts.push(`Here is the trained visual **${matched.title}**. Download it as SVG, PNG, or copy its CSS below.`);
      } else {
        const created = synthesizeCreativeSvg(message, { learnedWords: brain?.vocab });
        const cleanSvg = sanitizeSvg(created.svg);
        visualSvg = { title: created.title, svg: cleanSvg, description: created.description };
        thoughts.push('Composed new SVG visual creatively from prompt.');
        parts.push(`Created visual **${created.title}**. Download it as SVG or PNG below.`);
      }
    }

    if (attachments.length === 0 && generatedFiles.length === 0 && !visualSvg) {
      const multiTurn = resolveMultiTurnResponse(message, history);
      if (multiTurn) {
        const input = estimateTokens(message + history.slice(-6).map((h) => h.content).join(' '));
        const output = estimateTokens(multiTurn.reply);
        const thinking = estimateTokens(multiTurn.reason);
        return jsonResponse(200, {
          text: multiTurn.reply,
          model: modelName,
          thinkingSummary: [...thoughts, multiTurn.reason].join('\n'),
          confidence: multiTurn.confidence,
          isUnknown: false,
          strategy: 'exact_match',
          generatedFiles: [],
          tokens: { input, output, thinking, total: input + output + thinking },
          latencyMs: Math.max(1, Date.now() - startedAt),
        });
      }
    }

    let confidence = 0.85;
    let isUnknown = false;
    let strategy = 'exact_match';

    if (!visualSvg && generatedFiles.length === 0) {
      const contextualQuery = buildContextualQuery(message, history);
      const bestMem = memories
        .map((m) => ({ m, score: scoreLocalTokens(contextualQuery, `${m.title || ''} ${m.content || ''}`) }))
        .sort((a, b) => b.score - a.score)[0];
      const rankedKnow = brain
        ? brain.knowledge
            .map((k) => ({ item: k, score: scoreLocalTokens(contextualQuery, `${k.prompt} ${k.intent} ${k.response.slice(0, 220)}`) }))
            .sort((a, b) => b.score - a.score)
        : [];

      if (bestMem && bestMem.score >= 0.3 && (!rankedKnow[0] || bestMem.score >= rankedKnow[0].score)) {
        thoughts.push(`Matched memory "${bestMem.m.title}".`);
        parts.push(`${bestMem.m.content}\n\n*Retrieved from your memory (${bestMem.m.title}).*`);
        confidence = Math.min(0.95, bestMem.score + 0.15);
      } else if (attachments.length === 0) {
        const creative = synthesizeIntelligentResponse({
          prompt: message,
          understanding,
          brain,
          rankedKnowledge: rankedKnow,
          thinkingLevel,
          temperature,
        });
        thoughts.push(...creative.reasoningSteps);
        parts.push(creative.text);
        confidence = creative.confidence;
        isUnknown = creative.isUnknown;
        strategy = creative.strategy;
      }
    }

    const text = parts.join('\n\n');
    const input = estimateTokens(message + history.slice(-4).map((h) => h.content).join(' '));
    const output = estimateTokens(text);
    const thinking = estimateTokens(thoughts.join(' '));
    return jsonResponse(200, {
      text,
      model: modelName,
      thinkingSummary: thoughts.join('\n'),
      confidence,
      isUnknown,
      strategy,
      generatedFiles,
      visualSvg,
      tokens: { input, output, thinking, total: input + output + thinking },
      latencyMs: Math.max(1, Date.now() - startedAt),
    });
  }

  // OpenAI-compatible GET /api/v1/models
  if (event.httpMethod === 'GET' && route === '/v1/models') {
    const brain = await fetchPublicBrain();
    const created = Math.floor(Date.now() / 1000);
    const models = [
      { id: 'ria-core', object: 'model', created, owned_by: 'ria' },
      { id: 'ria-1-fast', object: 'model', created, owned_by: 'ria' },
      { id: 'ria-1-lite', object: 'model', created, owned_by: 'ria' },
    ];
    if (brain?.version) {
      models.push({ id: `ria-core-v${brain.version}`, object: 'model', created, owned_by: 'ria' });
    }
    return jsonResponse(200, { object: 'list', data: models });
  }

  if (event.httpMethod === 'GET' && route.startsWith('/v1/models/')) {
    const requested = decodeURIComponent(route.slice('/v1/models/'.length));
    const brain = await fetchPublicBrain();
    const allowed = ['ria-core', 'ria-1-fast', 'ria-1-lite', ...(brain?.version ? [`ria-core-v${brain.version}`] : [])];
    if (!allowed.includes(requested)) {
      return jsonResponse(404, { error: { message: `Model "${requested}" not found.`, type: 'invalid_request_error' } });
    }
    return jsonResponse(200, { id: requested, object: 'model', created: Math.floor(Date.now() / 1000), owned_by: 'ria' });
  }

  // OpenAI-compatible POST /api/v1/chat/completions
  if (event.httpMethod === 'POST' && route === '/v1/chat/completions') {
    const authHeader = getHeader(event.headers, 'authorization');
    if (!authHeader.startsWith('Bearer ria_live_')) {
      return jsonResponse(401, {
        error: { message: 'Missing or invalid Bearer API key. Expected format: Bearer ria_live_...', type: 'auth_error' },
      });
    }
    const rawKey = authHeader.slice('Bearer '.length).trim();
    const keyHash = sha256Hex(rawKey);
    const envAuthorized = getEnvKeyHashes().some((h) => matchesHashTimingSafe(keyHash, h));
    const lookupRecord = envAuthorized ? null : await verifyApiKeyInFirestore(keyHash);
    const reg = lookupRecord || apiKeyRegistry.get(keyHash);

    if (lookupRecord) {
      apiKeyRegistry.set(keyHash, lookupRecord);
    }

    if (!envAuthorized && (!reg || reg.status !== 'active')) {
      return jsonResponse(reg?.status === 'revoked' ? 403 : 401, {
        error: {
          message: reg?.status === 'revoked'
            ? 'API key has been revoked.'
            : 'Invalid or unrecognized API key. Generate a key in ria under API & Sandbox and try again.',
          type: 'auth_error',
        },
      });
    }

    const parsed = V1ChatSchema.safeParse(body);
    if (!parsed.success) {
      return jsonResponse(400, { error: { message: 'Invalid request body.', type: 'invalid_request_error' } });
    }

    const normalizedMessages = parsed.data.messages.map((m) => ({
      role: m.role === 'developer' ? 'system' : m.role === 'tool' ? 'user' : m.role,
      content: extractMessageText(m.content),
    }));

    const promptText = normalizedMessages.map((m) => m.content).join('\n');
    const estPrompt = estimateTokens(promptText);
    const startedAt = Date.now();
    const reqId = `chatcmpl_${crypto.randomBytes(8).toString('hex')}`;
    const modelName = parsed.data.model || 'ria-core';

    if (modelName === 'ria-core' || modelName.startsWith('ria-core')) {
      const brain = await fetchPublicBrain();
      const lastUserIdx = [...normalizedMessages].map((m) => m.role).lastIndexOf('user');
      const lastUser = lastUserIdx >= 0 ? normalizedMessages[lastUserIdx].content : '';
      const historyTurns: ChatTurn[] = normalizedMessages
        .slice(0, Math.max(0, lastUserIdx))
        .filter((m): m is { role: 'user' | 'assistant'; content: string } => m.role !== 'system');

      const multiTurn = resolveMultiTurnResponse(lastUser, historyTurns);
      let content = '';
      if (multiTurn) {
        content = multiTurn.reply;
      } else {
        const understanding = understandPrompt(lastUser);
        const contextual = buildContextualQuery(lastUser, historyTurns);
        const ranked = brain
          ? brain.knowledge
              .map((k) => ({ item: k, score: scoreLocalTokens(contextual, `${k.prompt} ${k.intent} ${k.response.slice(0, 220)}`) }))
              .sort((a, b) => b.score - a.score)
          : [];
        const creative = synthesizeIntelligentResponse({
          prompt: lastUser,
          understanding,
          brain,
          rankedKnowledge: ranked,
          thinkingLevel: parsed.data.thinking_level || 'medium',
          temperature: parsed.data.temperature,
        });
        content = creative.text;
      }
      const outputTokens = estimateTokens(content);
      const latencyMs = Math.max(1, Date.now() - startedAt);
      const upstreamLabel = brain ? `ria-core-v${brain.version}` : 'ria-core-cloud';
      if (!envAuthorized) {
        await recordApiKeyUsageInFirestore({
          keyHash,
          promptTokens: estPrompt,
          outputTokens,
          model: upstreamLabel,
          latencyMs,
        });
      }
      return buildCompletionResponse({
        id: reqId,
        model: modelName,
        content,
        stream: parsed.data.stream,
        promptTokens: estPrompt,
        outputTokens,
        riaMeta: {
          key_prefix: rawKey.slice(0, 16),
          upstream_model: upstreamLabel,
          latency_ms: latencyMs,
          cost_usd: 0,
        },
      });
    }

    if (!process.env.GEMINI_API_KEY) {
      return jsonResponse(503, {
        error: { message: 'This model requires GEMINI_API_KEY in Netlify environment variables. Use "ria-core" for ria\'s own brain.', type: 'server_error' },
      });
    }

    const upstreamModel = modelName === 'ria-1-lite' ? 'gemini-3.5-flash-lite' : 'gemini-helium';
    const systemMsg = normalizedMessages.find((m) => m.role === 'system')?.content;
    const inputSteps = normalizedMessages
      .filter((m) => m.role !== 'system')
      .map((m) => ({
        type: m.role === 'user' ? 'user_input' : 'model_output',
        content: [{ type: 'text', text: m.content || ' ' }],
      }));

    try {
      const ai = new GoogleGenAI({ apiKey: process.env.GEMINI_API_KEY });
      const payload: Record<string, unknown> = {
        model: upstreamModel,
        input: inputSteps,
        system_instruction: systemMsg || 'You are ria, accessed via the ria Developer REST API.',
        generation_config: { thinking_level: parsed.data.thinking_level || 'low' },
        store: false,
      };
      if (parsed.data.web_search) payload.tools = [{ type: 'google_search' }];
      const interaction = await ai.interactions.create(payload as never);
      const content = interaction.output_text || '';
      const outputTokens = estimateTokens(content);
      const latencyMs = Math.max(1, Date.now() - startedAt);
      if (!envAuthorized) {
        await recordApiKeyUsageInFirestore({
          keyHash,
          promptTokens: estPrompt,
          outputTokens,
          model: upstreamModel,
          latencyMs,
        });
      }
      return buildCompletionResponse({
        id: reqId,
        model: modelName,
        content,
        stream: parsed.data.stream,
        promptTokens: estPrompt,
        outputTokens,
        riaMeta: {
          key_prefix: rawKey.slice(0, 16),
          upstream_model: upstreamModel,
          latency_ms: latencyMs,
          cost_usd: 0,
        },
      });
    } catch (err) {
      const message = err instanceof Error ? err.message : 'Upstream model request failed.';
      return jsonResponse(502, { error: { message, type: 'upstream_error' } });
    }
  }

  return jsonResponse(404, { error: { message: `API route not found: ${route}`, type: 'not_found_error' } });
}
