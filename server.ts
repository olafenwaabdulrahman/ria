import 'dotenv/config';
import express, { type NextFunction, type Request, type Response } from 'express';
import crypto from 'node:crypto';
import path from 'node:path';
import fs from 'node:fs';
import { GoogleGenAI } from '@google/genai';
import { z } from 'zod';
import {
  buildContextualQuery,
  resolveMultiTurnResponse,
  type ChatTurn,
} from './src/lib/riaContext.ts';
import { analyzeFileContent, type ImageAnalysis } from './src/lib/riaMultimodal.ts';
import {
  editAttachedFile,
  synthesizeCreativeFile,
  synthesizeCreativeSvg,
  synthesizeIntelligentResponse,
  thinkingToTemperature,
  understandPrompt,
} from './src/lib/riaThinking.ts';
import { consolidateBrainSnapshot, type PendingBridgeInsight } from './src/lib/riaConsolidation.ts';

const ADMIN_EMAILS = new Set([
  'mulikatolafenwa822@gmail.com',
  'olafenwaabdulrahman@gmail.com',
]);

const app = express();
const PORT = Number(process.env.PORT || 3000);
const IS_PROD = process.env.NODE_ENV === 'production';

app.set('trust proxy', 1);
app.disable('x-powered-by');

app.use((_req: Request, res: Response, next: NextFunction) => {
  res.setHeader('X-Content-Type-Options', 'nosniff');
  res.setHeader('Referrer-Policy', 'strict-origin-when-cross-origin');
  res.setHeader('Permissions-Policy', 'camera=(), geolocation=(), microphone=(self)');
  next();
});

app.use(express.json({ limit: '20mb' }));

// Lazy server-side Gemini SDK clients (avoids boot failures & idle RAM when GEMINI_API_KEY is unset)
const getApiKey = () => process.env.GEMINI_API_KEY || '';
let cachedAiClient: { key: string; client: GoogleGenAI } | null = null;
let cachedAudioClient: { key: string; client: GoogleGenAI } | null = null;

function getAiClient(): GoogleGenAI {
  const key = getApiKey();
  if (!cachedAiClient || cachedAiClient.key !== key) {
    cachedAiClient = {
      key,
      client: new GoogleGenAI({
        apiKey: key,
        httpOptions: { headers: { 'User-Agent': 'aistudio-build' } },
      }),
    };
  }
  return cachedAiClient.client;
}

function getAudioAiClient(): GoogleGenAI {
  const key = getApiKey();
  if (!cachedAudioClient || cachedAudioClient.key !== key) {
    cachedAudioClient = {
      key,
      client: new GoogleGenAI({
        apiKey: key,
        apiVersion: 'v1beta',
        httpOptions: { headers: { 'User-Agent': 'aistudio-build' } },
      }),
    };
  }
  return cachedAudioClient.client;
}

// Pricing rates (USD per 1M tokens)
const PRICING: Record<string, { input: number; output: number; thinking: number }> = {
  'gemini-helium': { input: 0.35, output: 1.4, thinking: 1.0 },
  'gemini-3.5-flash-lite': { input: 0.1, output: 0.4, thinking: 0.25 },
  'gemini-3.5-transcribe': { input: 0.5, output: 0.8, thinking: 0 },
  'gemini-3.8-flash-lite-tts': { input: 0.4, output: 1.6, thinking: 0 },
};

function calcCost(model: string, input: number, output: number, thinking: number): number {
  const r = PRICING[model] ?? PRICING['gemini-helium'];
  return Number(
    ((input / 1_000_000) * r.input + (output / 1_000_000) * r.output + (thinking / 1_000_000) * r.thinking).toFixed(6)
  );
}

function estimateTokens(str: string): number {
  return str ? Math.max(1, Math.ceil(str.length / 4)) : 0;
}

// In-memory rate-limit & registered developer key registry (hashed keys only, bounded for 512MB RAM)
interface RegisteredKey {
  keyHash: string;
  keyPrefix: string;
  ownerId: string;
  rpmLimit: number;
  tpmLimit: number;
  dailyTokenLimit: number;
  status: 'active' | 'revoked';
  requestTimestamps: number[];
  tokenBuckets: Array<{ ts: number; tokens: number }>;
  cachedAt: number;
}

const MAX_KEY_CACHE = 10_000;
const KEY_CACHE_TTL_MS = 60_000;
const NEG_KEY_CACHE_TTL_MS = 15_000;
const UPSTREAM_TIMEOUT_MS = 8_000;

const apiKeyRegistry = new Map<string, RegisteredKey>();
const negativeKeyCache = new Map<string, number>();
const inflightKeyLookups = new Map<string, Promise<RegisteredKey | null>>();
const KEY_CACHE_FILE = path.resolve(process.cwd(), '.ria_api_keys.json');

function evictOldestIfNeeded<K, V>(map: Map<K, V>, maxSize: number) {
  while (map.size >= maxSize) {
    const oldest = map.keys().next().value;
    if (oldest === undefined) break;
    map.delete(oldest);
  }
}

// Periodic cleanup prevents memory creep on long-lived Render / Cloud Run instances
setInterval(() => {
  const now = Date.now();
  const oneMinAgo = now - 60_000;
  for (const [hash, ts] of negativeKeyCache.entries()) {
    if (now - ts > NEG_KEY_CACHE_TTL_MS) negativeKeyCache.delete(hash);
  }
  for (const [hash, entry] of apiKeyRegistry.entries()) {
    entry.requestTimestamps = entry.requestTimestamps.filter((t) => t > oneMinAgo);
    entry.tokenBuckets = entry.tokenBuckets.filter((b) => b.ts > oneMinAgo);
    if (apiKeyRegistry.size > MAX_KEY_CACHE / 2 && now - entry.cachedAt > 10 * 60_000 && entry.requestTimestamps.length === 0) {
      apiKeyRegistry.delete(hash);
    }
  }
}, 60_000).unref();

function loadPersistedKeys() {
  try {
    if (!fs.existsSync(KEY_CACHE_FILE)) return;
    const raw = JSON.parse(fs.readFileSync(KEY_CACHE_FILE, 'utf8')) as Array<{
      keyHash: string;
      keyPrefix: string;
      ownerId: string;
      rpmLimit: number;
      tpmLimit: number;
      dailyTokenLimit: number;
      status: 'active' | 'revoked';
    }>;
    if (!Array.isArray(raw)) return;
    for (const k of raw) {
      if (k && /^[a-f0-9]{64}$/.test(k.keyHash)) {
        apiKeyRegistry.set(k.keyHash, {
          ...k,
          requestTimestamps: [],
          tokenBuckets: [],
          cachedAt: Date.now(),
        });
      }
    }
  } catch {
    // Ignore corrupted cache file
  }
}

function savePersistedKeys() {
  try {
    const serialized = Array.from(apiKeyRegistry.values()).map((k) => ({
      keyHash: k.keyHash,
      keyPrefix: k.keyPrefix,
      ownerId: k.ownerId,
      rpmLimit: k.rpmLimit,
      tpmLimit: k.tpmLimit,
      dailyTokenLimit: k.dailyTokenLimit,
      status: k.status,
    }));
    fs.writeFileSync(KEY_CACHE_FILE, JSON.stringify(serialized), 'utf8');
  } catch {
    // Ignore write failures in read-only runtimes
  }
}

loadPersistedKeys();

function sha256Hex(raw: string): string {
  return crypto.createHash('sha256').update(raw).digest('hex');
}

function getEnvKeyHashes(): string[] {
  const raw = process.env.RIA_API_KEYS || '';
  return raw
    .split(',')
    .map((s) => s.trim())
    .filter(Boolean)
    .map((entry) => (/^[a-f0-9]{64}$/i.test(entry) ? entry.toLowerCase() : sha256Hex(entry)));
}

function matchesHashTimingSafe(candidateHex: string, targetHex: string): boolean {
  const a = Buffer.from(candidateHex, 'hex');
  const b = Buffer.from(targetHex, 'hex');
  if (a.length !== b.length) return false;
  return crypto.timingSafeEqual(a, b);
}

function getFirebaseRestConfig(): { projectId: string; databaseId: string } {
  try {
    const cfgPath = path.resolve(process.cwd(), 'firebase-applet-config.json');
    if (fs.existsSync(cfgPath)) {
      const cfg = JSON.parse(fs.readFileSync(cfgPath, 'utf8')) as {
        projectId?: string;
        firestoreDatabaseId?: string;
      };
      if (cfg.projectId && cfg.firestoreDatabaseId) {
        return { projectId: cfg.projectId, databaseId: cfg.firestoreDatabaseId };
      }
    }
  } catch {
    // Fallback below
  }
  return {
    projectId: process.env.FIREBASE_PROJECT_ID || 'gen-lang-client-0543446963',
    databaseId: process.env.FIREBASE_DATABASE_ID || 'ai-studio-78d70e61-5b49-4c50-9997-f8fd5dbf4409',
  };
}

// ---------- Zero-IAM Firebase ID Token Verification (Google JWKS + node:crypto RS256) ----------
interface VerifiedFirebaseUser {
  uid: string;
  email: string;
  emailVerified: boolean;
}

interface JwkEntry {
  kid: string;
  kty: string;
  n: string;
  e: string;
  alg?: string;
}

const FIREBASE_JWKS_URL = 'https://www.googleapis.com/service_accounts/v1/jwk/securetoken@system.gserviceaccount.com';
let cachedJwks: { keys: Map<string, crypto.KeyObject>; expiresAt: number } | null = null;
let inflightJwksFetch: Promise<Map<string, crypto.KeyObject>> | null = null;

async function getFirebasePublicKeys(forceRefresh = false): Promise<Map<string, crypto.KeyObject>> {
  const now = Date.now();
  if (!forceRefresh && cachedJwks && now < cachedJwks.expiresAt) {
    return cachedJwks.keys;
  }
  if (inflightJwksFetch) return inflightJwksFetch;

  inflightJwksFetch = (async () => {
    try {
      const res = await fetch(FIREBASE_JWKS_URL, { signal: AbortSignal.timeout(UPSTREAM_TIMEOUT_MS) });
      if (!res.ok) throw new Error(`JWKS HTTP ${res.status}`);
      const cacheHeader = res.headers.get('cache-control') || '';
      const maxAgeMatch = cacheHeader.match(/max-age=(\d+)/i);
      const ttlMs = maxAgeMatch ? Math.min(3600_000, Math.max(60_000, Number(maxAgeMatch[1]) * 1000)) : 3600_000;
      const body = (await res.json()) as { keys?: JwkEntry[] };
      const map = new Map<string, crypto.KeyObject>();
      for (const jwk of body.keys ?? []) {
        if (!jwk.kid || jwk.kty !== 'RSA') continue;
        try {
          map.set(jwk.kid, crypto.createPublicKey({ key: jwk as unknown as crypto.JsonWebKey, format: 'jwk' }));
        } catch {
          // Skip malformed key
        }
      }
      cachedJwks = { keys: map, expiresAt: Date.now() + ttlMs };
      return map;
    } catch {
      return cachedJwks?.keys ?? new Map();
    } finally {
      inflightJwksFetch = null;
    }
  })();

  return inflightJwksFetch;
}

function decodeJwtPart<T>(segment: string): T | null {
  try {
    return JSON.parse(Buffer.from(segment, 'base64url').toString('utf8')) as T;
  } catch {
    return null;
  }
}

async function verifyFirebaseIdToken(req: Request): Promise<VerifiedFirebaseUser | null> {
  const header = req.headers.authorization || '';
  if (!header.startsWith('Bearer ')) return null;
  const token = header.slice(7).trim();
  // Never confuse developer ria_live_* API keys with Firebase ID tokens
  if (!token || token.startsWith('ria_live_')) return null;

  const parts = token.split('.');
  if (parts.length !== 3) return null;
  const [headerB64, payloadB64, sigB64] = parts;

  const jwtHeader = decodeJwtPart<{ alg?: string; kid?: string }>(headerB64);
  if (!jwtHeader || jwtHeader.alg !== 'RS256' || !jwtHeader.kid) return null;

  const payload = decodeJwtPart<{
    aud?: string;
    iss?: string;
    sub?: string;
    exp?: number;
    iat?: number;
    email?: string;
    email_verified?: boolean;
  }>(payloadB64);
  if (!payload) return null;

  const { projectId } = getFirebaseRestConfig();
  const nowSec = Math.floor(Date.now() / 1000);
  if (payload.aud !== projectId) return null;
  if (payload.iss !== `https://securetoken.google.com/${projectId}`) return null;
  if (typeof payload.sub !== 'string' || payload.sub.length === 0 || payload.sub.length > 128) return null;
  if (typeof payload.exp !== 'number' || payload.exp <= nowSec) return null;
  if (typeof payload.iat !== 'number' || payload.iat > nowSec + 60) return null;

  let keys = await getFirebasePublicKeys(false);
  let pubKey = keys.get(jwtHeader.kid);
  if (!pubKey) {
    keys = await getFirebasePublicKeys(true);
    pubKey = keys.get(jwtHeader.kid);
  }
  if (!pubKey) return null;

  try {
    const signedData = Buffer.from(`${headerB64}.${payloadB64}`, 'utf8');
    const signature = Buffer.from(sigB64, 'base64url');
    const valid = crypto.verify('RSA-SHA256', signedData, pubKey, signature);
    if (!valid) return null;
  } catch {
    return null;
  }

  return {
    uid: payload.sub,
    email: typeof payload.email === 'string' ? payload.email.toLowerCase() : '',
    emailVerified: payload.email_verified === true,
  };
}

function isAdminUser(user: VerifiedFirebaseUser | null): boolean {
  return Boolean(user && user.emailVerified && ADMIN_EMAILS.has(user.email.toLowerCase()));
}

async function requireVerifiedUser(req: Request, res: Response): Promise<VerifiedFirebaseUser | null> {
  const user = await verifyFirebaseIdToken(req);
  if (!user) {
    res.status(401).json({ error: 'Authentication required. Please sign in and retry.' });
    return null;
  }
  return user;
}

async function requireAdmin(req: Request, res: Response): Promise<VerifiedFirebaseUser | null> {
  const user = await requireVerifiedUser(req, res);
  if (!user) return null;
  if (!isAdminUser(user)) {
    res.status(403).json({ error: 'Admin privileges with verified email are required for this action.' });
    return null;
  }
  return user;
}

async function verifyApiKeyInFirestore(keyHash: string): Promise<RegisteredKey | null> {
  if (!/^[a-f0-9]{64}$/.test(keyHash)) return null;
  const inflight = inflightKeyLookups.get(keyHash);
  if (inflight) return inflight;

  const task = (async (): Promise<RegisteredKey | null> => {
    try {
      const { projectId, databaseId } = getFirebaseRestConfig();
      const url = `https://firestore.googleapis.com/v1/projects/${encodeURIComponent(projectId)}/databases/${encodeURIComponent(databaseId)}/documents/apiKeyLookup/${keyHash}`;
      const res = await fetch(url, { signal: AbortSignal.timeout(UPSTREAM_TIMEOUT_MS) });
      if (res.status === 404) {
        evictOldestIfNeeded(negativeKeyCache, MAX_KEY_CACHE);
        negativeKeyCache.set(keyHash, Date.now());
        return null;
      }
      if (!res.ok) return null;
      const data = (await res.json()) as {
        fields?: Record<string, { stringValue?: string; integerValue?: string; doubleValue?: number }>;
      };
      const f = data.fields;
      if (!f) return null;
      const num = (k: string, fallback: number) => {
        const v = f[k];
        if (!v) return fallback;
        if (typeof v.doubleValue === 'number') return v.doubleValue;
        if (v.integerValue !== undefined) return Number(v.integerValue) || fallback;
        return fallback;
      };
      negativeKeyCache.delete(keyHash);
      return {
        keyHash,
        keyPrefix: f.keyPrefix?.stringValue || 'ria_live_',
        ownerId: f.ownerId?.stringValue || 'user',
        rpmLimit: Math.max(1, num('rpmLimit', 60)),
        tpmLimit: Math.max(100, num('tpmLimit', 120000)),
        dailyTokenLimit: Math.max(1000, num('dailyTokenLimit', 1000000)),
        status: f.status?.stringValue === 'revoked' ? 'revoked' : 'active',
        requestTimestamps: [],
        tokenBuckets: [],
        cachedAt: Date.now(),
      };
    } catch {
      return null;
    } finally {
      inflightKeyLookups.delete(keyHash);
    }
  })();

  inflightKeyLookups.set(keyHash, task);
  return task;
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
    const { projectId, databaseId } = getFirebaseRestConfig();
    const docName = `projects/${projectId}/databases/${databaseId}/documents/apiKeyLookup/${opts.keyHash}`;
    const url = `https://firestore.googleapis.com/v1/projects/${encodeURIComponent(projectId)}/databases/${encodeURIComponent(databaseId)}/documents:commit`;
    const pTok = Math.max(0, Math.min(200000, Math.round(opts.promptTokens)));
    const oTok = Math.max(0, Math.min(100000, Math.round(opts.outputTokens)));
    const tTok = Math.max(0, Math.min(250000, pTok + oTok));
    const lat = Math.max(0, Math.min(300000, Math.round(opts.latencyMs)));
    const safeModel = String(opts.model || 'ria-core').slice(0, 64);

    await fetch(url, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      signal: AbortSignal.timeout(5_000),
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
  } catch {
    // Non-blocking telemetry failure
  }
}

function checkAndConsumeRateLimit(entry: RegisteredKey, estimatedPromptTokens: number): { allowed: boolean; reason?: string; remainingRpm: number } {
  const now = Date.now();
  const oneMinAgo = now - 60_000;
  entry.requestTimestamps = entry.requestTimestamps.filter((t) => t > oneMinAgo);
  entry.tokenBuckets = entry.tokenBuckets.filter((b) => b.ts > oneMinAgo);

  if (entry.requestTimestamps.length >= entry.rpmLimit) {
    return { allowed: false, reason: `RPM limit exceeded (${entry.rpmLimit} req/min).`, remainingRpm: 0 };
  }
  const usedTpm = entry.tokenBuckets.reduce((acc, b) => acc + b.tokens, 0);
  if (usedTpm + estimatedPromptTokens > entry.tpmLimit) {
    return { allowed: false, reason: `TPM limit exceeded (${entry.tpmLimit} tok/min).`, remainingRpm: Math.max(0, entry.rpmLimit - entry.requestTimestamps.length) };
  }
  entry.requestTimestamps.push(now);
  entry.tokenBuckets.push({ ts: now, tokens: estimatedPromptTokens });
  return { allowed: true, remainingRpm: Math.max(0, entry.rpmLimit - entry.requestTimestamps.length) };
}

function extractGeneratedFiles(markdown: string): Array<{ name: string; mimeType: string; content: string }> {
  const files: Array<{ name: string; mimeType: string; content: string }> = [];
  const regex = /```([a-zA-Z0-9_+-]+)?\s+(?:file|filename)=["']?([a-zA-Z0-9_.\-/]+)["']?\n([\s\S]*?)```/g;
  let match: RegExpExecArray | null;
  while ((match = regex.exec(markdown)) !== null) {
    const lang = (match[1] || 'txt').toLowerCase();
    const rawName = match[2].split('/').pop() || `artifact.${lang}`;
    const safeName = rawName.replace(/[^a-zA-Z0-9_.-]/g, '_');
    const content = match[3].trimEnd();
    const mimeMap: Record<string, string> = {
      js: 'application/javascript',
      ts: 'text/typescript',
      tsx: 'text/typescript',
      json: 'application/json',
      html: 'text/html',
      css: 'text/css',
      csv: 'text/csv',
      md: 'text/markdown',
      svg: 'image/svg+xml',
      py: 'text/x-python',
      sql: 'text/plain',
    };
    files.push({
      name: safeName,
      mimeType: mimeMap[lang] || 'text/plain',
      content,
    });
  }
  return files;
}

function formatInteractionError(err: unknown): { status: number; message: string } {
  const msg = err instanceof Error ? err.message : String(err);
  if (msg.includes('API_KEY_INVALID') || msg.includes('PERMISSION_DENIED') || msg.includes('403')) {
    return { status: 403, message: 'The Gemini API key was rejected. Please verify it in Settings > Secrets.' };
  }
  if (msg.includes('RESOURCE_EXHAUSTED') || msg.includes('429')) {
    return { status: 429, message: 'Rate limit or quota reached on the upstream model. Try again shortly or switch to local offline WASM mode.' };
  }
  if (msg.includes('NOT_FOUND') || msg.includes('404')) {
    return { status: 404, message: 'Requested model was not found on the upstream endpoint.' };
  }
  return { status: 500, message: msg || 'Model request failed.' };
}

// ---------- Health ----------
app.get('/api/health', (_req: Request, res: Response) => {
  const mem = process.memoryUsage();
  res.json({
    ok: true,
    uptimeSec: Math.round(process.uptime()),
    memoryMb: Math.round(mem.rss / (1024 * 1024)),
    brainLoaded: Boolean(serverBrain),
    brainVersion: serverBrain?.version || null,
    picturesLoaded: serverPictures.length,
    consolidationCycles: consolidationState.cycles,
    lastConsolidationAt: consolidationState.lastRunAt ? new Date(consolidationState.lastRunAt).toISOString() : null,
    geminiConfigured: Boolean(process.env.GEMINI_API_KEY),
    paystackConfigured: Boolean(process.env.PAYSTACK_SECRET_KEY),
    paystackPublicKey: process.env.PAYSTACK_PUBLIC_KEY || 'pk_live_744b0fe25fa9ba815187b596d19376cba7a9d3f0',
    timestamp: new Date().toISOString(),
  });
});

// ---------- Core ria Multimodal Chat ----------
const ChatBodySchema = z.object({
  message: z.string().min(1).max(40000),
  history: z
    .array(
      z.object({
        role: z.enum(['user', 'assistant']),
        content: z.string().max(24000),
      })
    )
    .max(30)
    .optional(),
  model: z.enum(['gemini-helium', 'gemini-3.5-flash-lite']).default('gemini-helium'),
  thinkingLevel: z.enum(['minimal', 'low', 'medium', 'high']).default('medium'),
  webSearch: z.boolean().default(false),
  memories: z
    .array(
      z.object({
        title: z.string().max(160),
        content: z.string().max(4000),
      })
    )
    .max(12)
    .optional(),
  attachments: z
    .array(
      z.object({
        name: z.string().max(200),
        mimeType: z.string().max(120),
        kind: z.enum(['image', 'audio', 'document', 'text']),
        dataBase64: z.string().max(16_000_000),
        textContent: z.string().max(40000).optional(),
      })
    )
    .max(5)
    .optional(),
  systemPrompt: z.string().max(4000).optional(),
});

// Legacy Gemini /api/ria/chat endpoint removed — ria runs natively via /api/brain/chat.

// ---------- Audio Transcription ----------
const TranscribeSchema = z.object({
  audioBase64: z.string().min(10).max(16_000_000),
  mimeType: z.string().min(3).max(80).default('audio/webm'),
});

app.post('/api/ria/transcribe', async (req: Request, res: Response) => {
  const parsed = TranscribeSchema.safeParse(req.body);
  if (!parsed.success) {
    res.status(400).json({ error: 'Invalid audio transcription payload.' });
    return;
  }
  if (!process.env.GEMINI_API_KEY) {
    res.status(503).json({ error: 'GEMINI_API_KEY is not configured.' });
    return;
  }
  const startedAt = Date.now();
  try {
    const interaction = await getAudioAiClient().interactions.create({
      model: 'gemini-3.5-transcribe',
      input: [
        { type: 'audio', data: parsed.data.audioBase64, mime_type: parsed.data.mimeType },
        { type: 'text', text: 'Transcribe this audio accurately without extra commentary.' },
      ],
      store: false,
    });
    const text = (interaction.output_text || '').trim();
    const inputTokens = Math.max(20, Math.ceil(parsed.data.audioBase64.length / 400));
    const outputTokens = estimateTokens(text);
    const costUsd = calcCost('gemini-3.5-transcribe', inputTokens, outputTokens, 0);
    res.json({
      text,
      model: 'gemini-3.5-transcribe',
      tokens: { input: inputTokens, output: outputTokens, thinking: 0, total: inputTokens + outputTokens },
      costUsd,
      latencyMs: Date.now() - startedAt,
    });
  } catch (err) {
    const { status, message } = formatInteractionError(err);
    res.status(status).json({ error: message });
  }
});

// ---------- Text-to-Speech ----------
const TtsSchema = z.object({
  text: z.string().min(1).max(3000),
  voice: z.enum(['Kore', 'Puck', 'Charon', 'Fenrir', 'Zephyr']).default('Kore'),
});

app.post('/api/ria/tts', async (req: Request, res: Response) => {
  const parsed = TtsSchema.safeParse(req.body);
  if (!parsed.success) {
    res.status(400).json({ error: 'Invalid TTS request payload.' });
    return;
  }
  if (!process.env.GEMINI_API_KEY) {
    res.status(503).json({ error: 'GEMINI_API_KEY is not configured.' });
    return;
  }
  const startedAt = Date.now();
  try {
    const interaction = await getAudioAiClient().interactions.create({
      model: 'gemini-3.8-flash-lite-tts',
      input: [
        {
          type: 'text',
          text: parsed.data.text,
          annotations: [{ type: 'speech_metadata', style: 'Clear, natural, articulate assistant voice' }],
        },
      ],
      response_format: { type: 'audio' },
      generation_config: {
        speech_config: [{ language: 'en-US', voice: parsed.data.voice }],
      },
      store: false,
    });
    const audio = interaction.output_audio;
    if (!audio?.data) {
      res.status(502).json({ error: 'No audio data returned by TTS model.' });
      return;
    }
    const inputTokens = estimateTokens(parsed.data.text);
    const outputTokens = Math.max(40, Math.ceil(audio.data.length / 800));
    res.json({
      audioDataUrl: `data:${audio.mime_type || 'audio/wav'};base64,${audio.data}`,
      model: 'gemini-3.8-flash-lite-tts',
      tokens: { input: inputTokens, output: outputTokens, thinking: 0, total: inputTokens + outputTokens },
      costUsd: calcCost('gemini-3.8-flash-lite-tts', inputTokens, outputTokens, 0),
      latencyMs: Date.now() - startedAt,
    });
  } catch (err) {
    const { status, message } = formatInteractionError(err);
    res.status(status).json({ error: message });
  }
});

// Legacy Gemini /api/ria/visual endpoint removed — ria generates visuals natively.

// ---------- Developer API Key Registry (hashed keys only) ----------
const RegisterKeySchema = z.object({
  keyHash: z.string().regex(/^[a-f0-9]{64}$/),
  keyPrefix: z.string().min(4).max(24),
  ownerId: z.string().min(1).max(128),
  rpmLimit: z.number().min(1).max(10000),
  tpmLimit: z.number().min(100).max(10000000),
  dailyTokenLimit: z.number().min(1000).max(500000000),
  status: z.enum(['active', 'revoked']).default('active'),
});

app.post('/api/keys/register', async (req: Request, res: Response) => {
  const user = await requireVerifiedUser(req, res);
  if (!user) return;
  const parsed = RegisterKeySchema.safeParse(req.body);
  if (!parsed.success) {
    res.status(400).json({ error: 'Invalid key registration payload.' });
    return;
  }
  if (parsed.data.ownerId !== user.uid && !isAdminUser(user)) {
    res.status(403).json({ error: 'You can only register API keys for your own account.' });
    return;
  }
  const existing = apiKeyRegistry.get(parsed.data.keyHash);
  if (existing && existing.ownerId !== user.uid && !isAdminUser(user)) {
    res.status(403).json({ error: 'Cannot overwrite an API key owned by another account.' });
    return;
  }
  evictOldestIfNeeded(apiKeyRegistry, MAX_KEY_CACHE);
  apiKeyRegistry.set(parsed.data.keyHash, {
    ...parsed.data,
    ownerId: isAdminUser(user) ? parsed.data.ownerId : user.uid,
    requestTimestamps: existing?.requestTimestamps ?? [],
    tokenBuckets: existing?.tokenBuckets ?? [],
    cachedAt: Date.now(),
  });
  negativeKeyCache.delete(parsed.data.keyHash);
  savePersistedKeys();
  res.json({ ok: true });
});

app.delete('/api/keys/:keyHash', async (req: Request, res: Response) => {
  const user = await requireVerifiedUser(req, res);
  if (!user) return;
  const keyHash = String(req.params.keyHash || '');
  if (!/^[a-f0-9]{64}$/.test(keyHash)) {
    res.status(400).json({ error: 'Invalid key hash.' });
    return;
  }
  const existing = apiKeyRegistry.get(keyHash);
  let ownerId = existing?.ownerId;
  if (!ownerId) {
    const fsEntry = await verifyApiKeyInFirestore(keyHash);
    ownerId = fsEntry?.ownerId;
  }
  if (ownerId && ownerId !== user.uid && !isAdminUser(user)) {
    res.status(403).json({ error: 'You can only revoke API keys owned by your account.' });
    return;
  }
  if (existing) {
    existing.status = 'revoked';
    existing.cachedAt = Date.now();
    savePersistedKeys();
  }
  negativeKeyCache.set(keyHash, Date.now());
  res.json({ ok: true });
});

// ---------- Server-Synced ria-core Brain Registry ----------
interface ServerBrainSnapshot {
  version: string;
  vocab?: string[];
  ngrams?: Record<string, Array<[string, number]>>;
  trigrams?: Record<string, Array<[string, number]>>;
  dictionary?: Record<string, string>;
  synonyms?: Record<string, string[]>;
  knowledge: Array<{ intent: string; prompt: string; response: string }>;
  updatedAt: number;
}
let serverBrain: ServerBrainSnapshot | null = null;

const MAX_PENDING_INSIGHTS = 25;
const MAX_DISMISSED_PROMPTS = 200;

const consolidationState: {
  cycles: number;
  lastRunAt: number;
  lastDurationMs: number;
  totalApproved: number;
  pendingInsights: PendingBridgeInsight[];
  dismissedPrompts: Set<string>;
  recentInsights: string[];
} = {
  cycles: 0,
  lastRunAt: 0,
  lastDurationMs: 0,
  totalApproved: 0,
  pendingInsights: [],
  dismissedPrompts: new Set<string>(),
  recentInsights: [],
};

const CONSOLIDATION_INTERVAL_MS = 10 * 60_000;
const CONSOLIDATION_COOLDOWN_MS = 30_000;

function serializeConsolidationState(includePending: boolean) {
  return {
    cycles: consolidationState.cycles,
    lastRunAt: consolidationState.lastRunAt || null,
    lastDurationMs: consolidationState.lastDurationMs,
    totalApproved: consolidationState.totalApproved,
    pendingInsightCount: consolidationState.pendingInsights.length,
    recentInsights: consolidationState.recentInsights,
    ...(includePending ? { pendingInsights: consolidationState.pendingInsights } : {}),
  };
}

function runServerConsolidation(maxNewBridges = 3) {
  if (!serverBrain || serverBrain.knowledge.length < 2) return null;
  const existingInsightPrompts = new Set<string>([
    ...consolidationState.pendingInsights.map((p) => p.prompt.toLowerCase().trim()),
    ...Array.from(consolidationState.dismissedPrompts),
  ]);
  const result = consolidateBrainSnapshot(serverBrain, {
    maxNewBridges,
    existingInsightPrompts,
    pictures: serverPictures,
  });
  consolidationState.cycles += 1;
  consolidationState.lastRunAt = Date.now();
  consolidationState.lastDurationMs = result.elapsedMs;
  if (result.newBridges.length > 0) {
    const existingIds = new Set(consolidationState.pendingInsights.map((p) => p.id));
    for (const bridge of result.newBridges) {
      if (existingIds.has(bridge.id)) continue;
      consolidationState.pendingInsights.unshift(bridge);
      existingIds.add(bridge.id);
    }
    if (consolidationState.pendingInsights.length > MAX_PENDING_INSIGHTS) {
      consolidationState.pendingInsights = consolidationState.pendingInsights.slice(0, MAX_PENDING_INSIGHTS);
    }
  }
  if (result.insights.length > 0) {
    consolidationState.recentInsights = [...result.insights, ...consolidationState.recentInsights].slice(0, 10);
  }
  return result;
}

// Gentle idle consolidation while the server is awake (proposes pending insights for Admin approval)
setInterval(() => {
  if (!serverBrain) return;
  try {
    runServerConsolidation(2);
  } catch {
    // Keep server healthy on unexpected consolidation errors
  }
}, CONSOLIDATION_INTERVAL_MS).unref();

interface ServerPictureSample {
  id: string;
  title: string;
  tags: string;
  svg: string;
  css: string;
  description: string;
}
let serverPictures: ServerPictureSample[] = [];
let serverPicturesFetchedAt = 0;
let inflightBrainFetch: Promise<ServerBrainSnapshot | null> | null = null;
let inflightPicturesFetch: Promise<ServerPictureSample[]> | null = null;
const BRAIN_REFRESH_TTL_MS = 60_000;

interface FirestoreRestField {
  stringValue?: string;
  integerValue?: string;
  doubleValue?: number;
  booleanValue?: boolean;
  arrayValue?: { values?: FirestoreRestField[] };
  mapValue?: { fields?: Record<string, FirestoreRestField> };
}

function fsStr(fields: Record<string, FirestoreRestField> | undefined, key: string): string {
  return fields?.[key]?.stringValue ?? '';
}
function fsNum(fields: Record<string, FirestoreRestField> | undefined, key: string): number {
  const f = fields?.[key];
  if (!f) return 0;
  if (typeof f.doubleValue === 'number') return f.doubleValue;
  if (f.integerValue !== undefined) return Number(f.integerValue) || 0;
  return 0;
}
function fsBool(fields: Record<string, FirestoreRestField> | undefined, key: string): boolean {
  return Boolean(fields?.[key]?.booleanValue);
}
function fsStrMap(fields: Record<string, FirestoreRestField> | undefined, key: string): Record<string, string> {
  const raw = fields?.[key]?.mapValue?.fields;
  if (!raw || typeof raw !== 'object') return {};
  const out: Record<string, string> = {};
  for (const [k, v] of Object.entries(raw)) {
    if (typeof v?.stringValue === 'string') out[k] = v.stringValue;
  }
  return out;
}
function fsSynMap(fields: Record<string, FirestoreRestField> | undefined, key: string): Record<string, string[]> {
  const raw = fields?.[key]?.mapValue?.fields;
  if (!raw || typeof raw !== 'object') return {};
  const out: Record<string, string[]> = {};
  for (const [k, v] of Object.entries(raw)) {
    const vals = v?.arrayValue?.values;
    if (Array.isArray(vals)) {
      const list = vals.map((item) => item?.stringValue).filter((s): s is string => typeof s === 'string' && s.length > 0);
      if (list.length > 0) out[k] = list;
    }
  }
  return out;
}

// ---------- Allowlisted Hugging Face Hub Weights Loader (SSRF & 512MB RAM guard) ----------
const MAX_EXTERNAL_WEIGHTS_BYTES = 180 * 1024 * 1024;
const HF_TIMEOUT_MS = 15_000;

function isAllowedHuggingFaceHost(hostname: string): boolean {
  const h = hostname.toLowerCase();
  return (
    h === 'huggingface.co' ||
    h === 'cdn-lfs.huggingface.co' ||
    h === 'cdn-lfs-us-1.huggingface.co' ||
    h.endsWith('.hf.co')
  );
}

async function fetchHuggingFaceWeights(weightsUrl: string): Promise<string | null> {
  let currentUrl = weightsUrl.trim();
  for (let hops = 0; hops < 4; hops++) {
    let parsed: URL;
    try {
      parsed = new URL(currentUrl);
    } catch {
      return null;
    }
    if (parsed.protocol !== 'https:' || !isAllowedHuggingFaceHost(parsed.hostname)) {
      return null;
    }
    const res = await fetch(parsed.toString(), {
      redirect: 'manual',
      signal: AbortSignal.timeout(HF_TIMEOUT_MS),
      headers: { Accept: 'application/json' },
    });
    if (res.status >= 300 && res.status < 400) {
      const loc = res.headers.get('location');
      if (!loc) return null;
      currentUrl = new URL(loc, parsed).toString();
      continue;
    }
    if (!res.ok) return null;
    const lenHeader = Number(res.headers.get('content-length') || '0');
    if (Number.isFinite(lenHeader) && lenHeader > MAX_EXTERNAL_WEIGHTS_BYTES) {
      console.warn(`Blocked Hugging Face weights exceeding ${MAX_EXTERNAL_WEIGHTS_BYTES} byte RAM safety cap.`);
      return null;
    }
    if (!res.body) return null;
    const reader = res.body.getReader();
    const chunks: Uint8Array[] = [];
    let totalBytes = 0;
    while (true) {
      const { done, value } = await reader.read();
      if (done) break;
      if (value) {
        totalBytes += value.byteLength;
        if (totalBytes > MAX_EXTERNAL_WEIGHTS_BYTES) {
          await reader.cancel();
          console.warn('Aborted Hugging Face weights stream exceeding RAM safety cap.');
          return null;
        }
        chunks.push(value);
      }
    }
    return Buffer.concat(chunks.map((c) => Buffer.from(c))).toString('utf8');
  }
  return null;
}

// ---------- Automatic Hugging Face Hub Auto-Commit & Cloud Brain Sync ----------
const DEFAULT_HF_REPO_ID = 'Olafenwa/ria-core-1';

function parseHfRepoId(rawRepoOrUrl?: string): string {
  const candidate = (rawRepoOrUrl || '').trim();
  if (candidate) {
    if (/^[a-zA-Z0-9._-]+\/[a-zA-Z0-9._-]+$/.test(candidate)) {
      return candidate;
    }
    try {
      const parsed = new URL(candidate);
      if (parsed.protocol === 'https:' && isAllowedHuggingFaceHost(parsed.hostname)) {
        const segs = parsed.pathname.split('/').filter(Boolean);
        if (segs.length >= 2 && /^[a-zA-Z0-9._-]+$/.test(segs[0]) && /^[a-zA-Z0-9._-]+$/.test(segs[1])) {
          return `${segs[0]}/${segs[1]}`;
        }
      }
    } catch {
      // Fallback below
    }
  }
  const envRepo = (process.env.HF_REPO_ID || '').trim();
  if (/^[a-zA-Z0-9._-]+\/[a-zA-Z0-9._-]+$/.test(envRepo)) return envRepo;
  return DEFAULT_HF_REPO_ID;
}

const hfSyncState: {
  repoId: string;
  lastSyncedAt: number | null;
  lastCommitUrl: string | null;
  lastStatus: 'idle' | 'syncing' | 'synced' | 'error' | 'unconfigured';
  lastError: string | null;
  lastSummary: string | null;
} = {
  repoId: parseHfRepoId(),
  lastSyncedAt: null,
  lastCommitUrl: null,
  lastStatus: process.env.HF_TOKEN?.trim() ? 'idle' : 'unconfigured',
  lastError: null,
  lastSummary: null,
};

let hfSyncTimer: ReturnType<typeof setTimeout> | null = null;
let inflightHfCommit: Promise<{ ok: boolean; error?: string; commitUrl?: string }> | null = null;
let latestFullWeightsOverride: string | null = null;
let latestInt8PackageOverride: string | null = null;

function getHfPublicStatus() {
  const configured = Boolean(process.env.HF_TOKEN && process.env.HF_TOKEN.trim().length > 5);
  return {
    configured,
    autoSyncEnabled: configured,
    repoId: hfSyncState.repoId,
    repoUrl: `https://huggingface.co/${hfSyncState.repoId}`,
    lastSyncedAt: hfSyncState.lastSyncedAt,
    lastCommitUrl: hfSyncState.lastCommitUrl,
    lastStatus: configured ? hfSyncState.lastStatus : ('unconfigured' as const),
    lastError: hfSyncState.lastError,
    lastSummary: hfSyncState.lastSummary,
  };
}

async function ensureHfRepoExists(repoId: string, token: string): Promise<void> {
  const [owner, name] = repoId.split('/');
  if (!owner || !name) return;
  try {
    await fetch('https://huggingface.co/api/repos/create', {
      method: 'POST',
      signal: AbortSignal.timeout(10_000),
      headers: {
        Authorization: `Bearer ${token}`,
        'Content-Type': 'application/json',
      },
      body: JSON.stringify({
        type: 'model',
        name,
        organization: owner,
        private: false,
      }),
    });
  } catch {
    // Repo likely already exists or belongs to personal user namespace
  }
}

async function commitServerBrainToHuggingFace(
  reason: string,
  opts?: { repoId?: string; fullWeightsJson?: string; int8PackageJson?: string }
): Promise<{ ok: boolean; error?: string; commitUrl?: string }> {
  const token = (process.env.HF_TOKEN || '').trim();
  if (opts?.repoId) hfSyncState.repoId = parseHfRepoId(opts.repoId);
  if (opts?.fullWeightsJson) latestFullWeightsOverride = opts.fullWeightsJson;
  if (opts?.int8PackageJson) latestInt8PackageOverride = opts.int8PackageJson;

  if (!token) {
    hfSyncState.lastStatus = 'unconfigured';
    hfSyncState.lastError = 'Set HF_TOKEN (with Hugging Face write access) in server secrets to enable automatic commits.';
    return { ok: false, error: hfSyncState.lastError };
  }

  if (inflightHfCommit) return inflightHfCommit;

  inflightHfCommit = (async () => {
    hfSyncState.lastStatus = 'syncing';
    hfSyncState.lastError = null;
    try {
      await Promise.all([ensureServerBrain(), ensureServerPictures()]);
      if (!serverBrain) {
        throw new Error('No Cloud Brain weights loaded yet to commit.');
      }

      const repoId = hfSyncState.repoId;
      const [owner, name] = repoId.split('/');
      if (!owner || !name) {
        throw new Error(`Invalid Hugging Face repository ID: ${repoId}`);
      }

      await ensureHfRepoExists(repoId, token);

      const version = serverBrain.version || '1.0.0';
      const canonicalWeightsJson =
        latestFullWeightsOverride ||
        JSON.stringify({
          version,
          architecture: 'ria-core-cloud-snapshot',
          vocab: serverBrain.vocab,
          ngrams: serverBrain.ngrams,
          trigrams: serverBrain.trigrams,
          dictionary: serverBrain.dictionary,
          synonyms: serverBrain.synonyms || {},
          knowledge: serverBrain.knowledge,
          updatedAt: serverBrain.updatedAt,
        });

      const dictPayloadJson = JSON.stringify(
        {
          version,
          entries: serverBrain.dictionary || {},
          synonyms: serverBrain.synonyms || {},
          updatedAt: Date.now(),
        },
        null,
        2
      );

      const picturesJson = JSON.stringify(serverPictures, null, 2);

      const configJson = JSON.stringify(
        {
          model_type: 'ria-core',
          architecture: '128x48 ReLU MLP + Adam + Trigram/Bigram + Dictionary',
          version,
          vocab_size: serverBrain.vocab?.length || 0,
          knowledge_count: serverBrain.knowledge.length,
          dictionary_count: Object.keys(serverBrain.dictionary || {}).length,
          synonym_groups: Object.keys(serverBrain.synonyms || {}).length,
          picture_count: serverPictures.length,
          updated_at: new Date().toISOString(),
        },
        null,
        2
      );

      const readmeMd = [
        `---`,
        `license: mit`,
        `tags:`,
        `- ria-core`,
        `- pure-js`,
        `- wasm`,
        `---`,
        `# ria-core (\`v${version}\`)`,
        ``,
        `Open-source pure-JS/WebAssembly neural workspace weights automatically synced from **ria Cloud Brain**.`,
        ``,
        `- **Version**: \`v${version}\``,
        `- **Vocabulary size**: ${serverBrain.vocab?.length || 0}`,
        `- **Knowledge concepts**: ${serverBrain.knowledge.length}`,
        `- **Dictionary definitions**: ${Object.keys(serverBrain.dictionary || {}).length}`,
        `- **Trained visual assets**: ${serverPictures.length}`,
        `- **Last sync trigger**: \`${reason}\` (${new Date().toISOString()})`,
        ``,
        `## Files`,
        `- \`ria-core-weights.json\` — Latest live Cloud Brain weights`,
        `- \`ria-core-v${version}-weights.json\` — Versioned checkpoint snapshot`,
        ...(latestInt8PackageOverride ? [`- \`ria-core-v${version}-hf-int8.json\` — Int8-quantized weights package`] : []),
        `- \`dictionary.json\` — Admin-curated dictionary & synonyms`,
        `- \`pictures.json\` — Public SVG/CSS trained visual assets`,
        ``,
      ].join('\n');

      const summary = `Sync ria-core v${version} (${reason})`;
      const fileEntries: Array<{ path: string; content: string }> = [
        { path: 'ria-core-weights.json', content: canonicalWeightsJson },
        { path: `ria-core-v${version}-weights.json`, content: canonicalWeightsJson },
        { path: 'dictionary.json', content: dictPayloadJson },
        { path: 'pictures.json', content: picturesJson },
        { path: 'config.json', content: configJson },
        { path: 'README.md', content: readmeMd },
      ];
      if (latestInt8PackageOverride) {
        fileEntries.push({
          path: `ria-core-v${version}-hf-int8.json`,
          content: latestInt8PackageOverride,
        });
      }

      const ndjsonLines = [
        JSON.stringify({ key: 'header', value: { summary } }),
        ...fileEntries.map((f) =>
          JSON.stringify({
            key: 'file',
            value: {
              path: f.path,
              encoding: 'base64',
              content: Buffer.from(f.content, 'utf8').toString('base64'),
            },
          })
        ),
      ].join('\n');

      const commitEndpoint = `https://huggingface.co/api/models/${encodeURIComponent(owner)}/${encodeURIComponent(name)}/commit/main`;
      const res = await fetch(commitEndpoint, {
        method: 'POST',
        signal: AbortSignal.timeout(25_000),
        headers: {
          Authorization: `Bearer ${token}`,
          'Content-Type': 'application/x-ndjson',
        },
        body: ndjsonLines,
      });

      if (!res.ok) {
        const errText = (await res.text().catch(() => '')).slice(0, 260);
        throw new Error(`Hugging Face Hub HTTP ${res.status}${errText ? `: ${errText}` : ''}`);
      }

      const data = (await res.json().catch(() => ({}))) as {
        commitUrl?: string;
        commitOid?: string;
      };
      const commitUrl =
        data.commitUrl ||
        (data.commitOid ? `https://huggingface.co/${repoId}/commit/${data.commitOid}` : `https://huggingface.co/${repoId}`);

      hfSyncState.lastSyncedAt = Date.now();
      hfSyncState.lastCommitUrl = commitUrl;
      hfSyncState.lastStatus = 'synced';
      hfSyncState.lastError = null;
      hfSyncState.lastSummary = summary;
      return { ok: true, commitUrl };
    } catch (err) {
      const msg = err instanceof Error ? err.message : 'Hugging Face commit failed.';
      hfSyncState.lastStatus = 'error';
      hfSyncState.lastError = msg;
      return { ok: false, error: msg };
    } finally {
      inflightHfCommit = null;
    }
  })();

  return inflightHfCommit;
}

function scheduleHuggingFaceSync(reason: string, delayMs = 6_000) {
  if (!process.env.HF_TOKEN?.trim()) return;
  if (hfSyncTimer) clearTimeout(hfSyncTimer);
  hfSyncTimer = setTimeout(() => {
    hfSyncTimer = null;
    void commitServerBrainToHuggingFace(reason).catch(() => {});
  }, delayMs);
}

function sanitizeDictionaryPayload(
  raw: unknown,
  maxEntries = 220
): Record<string, string> {
  if (!raw || typeof raw !== 'object' || Array.isArray(raw)) return {};
  const out: Record<string, string> = {};
  let count = 0;
  for (const [k, v] of Object.entries(raw as Record<string, unknown>)) {
    if (count >= maxEntries) break;
    const key = String(k || '').toLowerCase().trim().slice(0, 64);
    const val = String(v || '').trim().slice(0, 420);
    if (key.length >= 2 && val.length >= 6) {
      out[key] = val;
      count += 1;
    }
  }
  return out;
}

function sanitizeSynonymsPayload(
  raw: unknown,
  maxGroups = 240
): Record<string, string[]> {
  if (!raw || typeof raw !== 'object' || Array.isArray(raw)) return {};
  const out: Record<string, string[]> = {};
  let count = 0;
  for (const [k, v] of Object.entries(raw as Record<string, unknown>)) {
    if (count >= maxGroups || !Array.isArray(v)) continue;
    const key = String(k || '').toLowerCase().trim().slice(0, 48);
    const list = v
      .map((item) => String(item || '').toLowerCase().trim().slice(0, 48))
      .filter((s) => s.length >= 2)
      .slice(0, 20);
    if (key.length >= 2 && list.length > 0) {
      out[key] = list;
      count += 1;
    }
  }
  return out;
}

function hydrateServerBrainPayload(
  version: string,
  assembled: {
    vocab?: string[];
    ngrams?: Record<string, Array<[string, number]>>;
    trigrams?: Record<string, Array<[string, number]>>;
    dictionary?: Record<string, string>;
    synonyms?: Record<string, string[]>;
    knowledge?: Array<{ intent?: string; prompt?: string; response?: string }>;
  }
): ServerBrainSnapshot | null {
  if (!Array.isArray(assembled.knowledge)) return null;
  return {
    version: version.slice(0, 32),
    vocab: Array.isArray(assembled.vocab) ? assembled.vocab.slice(0, 2200) : [],
    ngrams: assembled.ngrams && typeof assembled.ngrams === 'object' ? assembled.ngrams : {},
    trigrams: assembled.trigrams && typeof assembled.trigrams === 'object' ? assembled.trigrams : {},
    dictionary: sanitizeDictionaryPayload(assembled.dictionary, 220),
    synonyms: sanitizeSynonymsPayload(assembled.synonyms, 240),
    knowledge: assembled.knowledge.slice(0, 380).map((k) => ({
      intent: String(k.intent || 'general').slice(0, 64),
      prompt: String(k.prompt || '').slice(0, 600),
      response: String(k.response || '').slice(0, 4000),
    })),
    updatedAt: Date.now(),
  };
}

async function hydrateGlobalDictionary(base: string, target: ServerBrainSnapshot): Promise<void> {
  try {
    const dictRes = await fetch(`${base}/riaDictionary/global`, {
      signal: AbortSignal.timeout(UPSTREAM_TIMEOUT_MS),
    });
    if (!dictRes.ok) return;
    const dictDoc = (await dictRes.json()) as { fields?: Record<string, FirestoreRestField> };
    const persistedEntries = sanitizeDictionaryPayload(fsStrMap(dictDoc.fields, 'entries'), 320);
    const persistedSyn = sanitizeSynonymsPayload(fsSynMap(dictDoc.fields, 'synonyms'), 240);
    target.dictionary = { ...(target.dictionary || {}), ...persistedEntries };
    if (Object.keys(persistedSyn).length > 0) {
      target.synonyms = { ...(target.synonyms || {}), ...persistedSyn };
    }
  } catch {
    // Optional dictionary doc
  }
}

function computeServerMemoryStats() {
  const mem = process.memoryUsage();
  const brainJsonBytes = serverBrain ? Buffer.byteLength(JSON.stringify(serverBrain), 'utf8') : 0;
  const pictureBytes = serverPictures.length > 0 ? Buffer.byteLength(JSON.stringify(serverPictures), 'utf8') : 0;
  return {
    rssMb: Number((mem.rss / (1024 * 1024)).toFixed(1)),
    heapUsedMb: Number((mem.heapUsed / (1024 * 1024)).toFixed(1)),
    renderLimitMb: 512,
    brainJsonBytes,
    pictureBytes,
    vocabSize: serverBrain?.vocab?.length || 0,
    ngramKeys: serverBrain?.ngrams ? Object.keys(serverBrain.ngrams).length : 0,
    trigramKeys: serverBrain?.trigrams ? Object.keys(serverBrain.trigrams).length : 0,
    dictionaryCount: serverBrain?.dictionary ? Object.keys(serverBrain.dictionary).length : 0,
  };
}

function pruneServerNgramTable(
  table: Record<string, Array<[string, number]>> | undefined,
  maxKeys: number,
  maxEdgesPerKey: number
): Record<string, Array<[string, number]>> {
  if (!table) return {};
  const entries = Object.entries(table)
    .map(([k, list]) => {
      const trimmed = list
        .filter(([, cnt]) => cnt >= 1)
        .sort((a, b) => b[1] - a[1])
        .slice(0, maxEdgesPerKey);
      const total = trimmed.reduce((s, [, cnt]) => s + cnt, 0);
      return { k, trimmed, total };
    })
    .filter((e) => e.trimmed.length > 0)
    .sort((a, b) => b.total - a.total)
    .slice(0, maxKeys);
  const out: Record<string, Array<[string, number]>> = {};
  for (const e of entries) out[e.k] = e.trimmed;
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

// Auto-hydrate latest published Cloud Brain from Hugging Face Hub or Firestore after Render cold starts / redeploys
async function ensureServerBrain(): Promise<ServerBrainSnapshot | null> {
  if (serverBrain && Date.now() - serverBrain.updatedAt < BRAIN_REFRESH_TTL_MS) {
    return serverBrain;
  }
  if (inflightBrainFetch) return inflightBrainFetch;

  inflightBrainFetch = (async (): Promise<ServerBrainSnapshot | null> => {
    try {
      const { projectId, databaseId } = getFirebaseRestConfig();
      const docRoot = `https://firestore.googleapis.com/v1/projects/${encodeURIComponent(projectId)}/databases/${encodeURIComponent(databaseId)}/documents`;
      const base = docRoot;

      let chosenFields: Record<string, FirestoreRestField> | undefined;
      try {
        const qRes = await fetch(`${docRoot}:runQuery`, {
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
          signal: AbortSignal.timeout(UPSTREAM_TIMEOUT_MS),
        });
        if (qRes.ok) {
          const rows = (await qRes.json()) as Array<{
            document?: { name?: string; updateTime?: string; fields?: Record<string, FirestoreRestField> };
          }>;
          const candidates = rows
            .map((r) => r.document)
            .filter((d): d is NonNullable<typeof d> => Boolean(d?.fields && fsBool(d.fields, 'isPublic')));
          if (candidates.length > 0) {
            candidates.sort((a, b) => {
              const verCmp = compareModelVersions(
                fsStr(b.fields, 'version') || '0.0.0',
                fsStr(a.fields, 'version') || '0.0.0'
              );
              if (verCmp !== 0) return verCmp;
              const tA = Date.parse(a.updateTime || '') || 0;
              const tB = Date.parse(b.updateTime || '') || 0;
              if (tB !== tA) return tB - tA;
              return (b.name || '').endsWith('/global') ? 1 : -1;
            });
            chosenFields = candidates[0]?.fields;
          }
        }
      } catch {
        // Fallback directly to riaBrain/global below
      }

      if (!chosenFields) {
        const manifestRes = await fetch(`${base}/riaBrain/global`, { signal: AbortSignal.timeout(UPSTREAM_TIMEOUT_MS) });
        if (!manifestRes.ok) return serverBrain;
        const manifestDoc = (await manifestRes.json()) as { fields?: Record<string, FirestoreRestField> };
        chosenFields = manifestDoc.fields;
      }

      const fields = chosenFields;
      if (!fields || !fsBool(fields, 'isPublic')) return serverBrain;

      const version = fsStr(fields, 'version') || '1.0.0';
      const storageBackend = fsStr(fields, 'storageBackend');
      const weightsUrl = fsStr(fields, 'weightsUrl');

      // Prefer allowlisted Hugging Face Hub URL when configured, with automatic Firestore fallback
      if (storageBackend === 'huggingface' && weightsUrl) {
        hfSyncState.repoId = parseHfRepoId(weightsUrl);
        const hfJson = await fetchHuggingFaceWeights(weightsUrl);
        if (hfJson) {
          try {
            const parsed = JSON.parse(hfJson) as {
              vocab?: string[];
              ngrams?: Record<string, Array<[string, number]>>;
              trigrams?: Record<string, Array<[string, number]>>;
              dictionary?: Record<string, string>;
              synonyms?: Record<string, string[]>;
              knowledge?: Array<{ intent?: string; prompt?: string; response?: string }>;
            };
            const hydrated = hydrateServerBrainPayload(version, parsed);
            if (hydrated) {
              await hydrateGlobalDictionary(base, hydrated);
              serverBrain = hydrated;
              return serverBrain;
            }
          } catch {
            // Fall through to Firestore shards
          }
        }
      }

      const shardCount = Math.min(20, Math.max(1, fsNum(fields, 'shardCount') || 1));
      const safeVer = version.trim().replace(/[^a-zA-Z0-9_-]/g, '_');

      const parts: string[] = [];
      for (let i = 0; i < shardCount; i++) {
        let shardRes = await fetch(`${base}/riaBrainShards/v_${safeVer}_shard_${i}`, {
          signal: AbortSignal.timeout(UPSTREAM_TIMEOUT_MS),
        });
        if (!shardRes.ok && i === 0) {
          shardRes = await fetch(`${base}/riaBrainShards/shard_0`, { signal: AbortSignal.timeout(UPSTREAM_TIMEOUT_MS) });
        }
        if (!shardRes.ok) continue;
        const shardDoc = (await shardRes.json()) as { fields?: Record<string, FirestoreRestField> };
        const payload = fsStr(shardDoc.fields, 'payload');
        if (payload) parts.push(payload);
      }

      if (parts.length === 0) return serverBrain;
      const assembled = JSON.parse(parts.join('')) as {
        vocab?: string[];
        ngrams?: Record<string, Array<[string, number]>>;
        trigrams?: Record<string, Array<[string, number]>>;
        dictionary?: Record<string, string>;
        synonyms?: Record<string, string[]>;
        knowledge?: Array<{ intent?: string; prompt?: string; response?: string }>;
      };
      const hydrated = hydrateServerBrainPayload(version, assembled);
      if (hydrated) {
        await hydrateGlobalDictionary(base, hydrated);
        if (storageBackend === 'huggingface' && weightsUrl) {
          hfSyncState.repoId = parseHfRepoId(weightsUrl);
        }
        serverBrain = hydrated;
      }
      return serverBrain;
    } catch {
      return serverBrain;
    } finally {
      inflightBrainFetch = null;
    }
  })();

  return inflightBrainFetch;
}

async function ensureServerPictures(): Promise<ServerPictureSample[]> {
  if (serverPicturesFetchedAt > 0 && Date.now() - serverPicturesFetchedAt < BRAIN_REFRESH_TTL_MS) {
    return serverPictures;
  }
  if (inflightPicturesFetch) return inflightPicturesFetch;

  inflightPicturesFetch = (async (): Promise<ServerPictureSample[]> => {
    try {
      const { projectId, databaseId } = getFirebaseRestConfig();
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
        signal: AbortSignal.timeout(UPSTREAM_TIMEOUT_MS),
      });
      if (!res.ok) return serverPictures;
      const rows = (await res.json()) as Array<{
        document?: { name?: string; fields?: Record<string, FirestoreRestField> };
      }>;
      const items: ServerPictureSample[] = [];
      for (const row of rows) {
        const docItem = row.document;
        const f = docItem?.fields;
        if (!docItem || !f || !fsBool(f, 'isPublic')) continue;
        const svg = serverSanitizeSvg(fsStr(f, 'svg')).slice(0, 250000);
        if (!svg.includes('<svg')) continue;
        items.push({
          id: (docItem.name || '').split('/').pop() || `pic_${items.length}`,
          title: fsStr(f, 'title').slice(0, 120) || 'Untitled',
          tags: fsStr(f, 'tags').slice(0, 500),
          svg,
          css: fsStr(f, 'css').slice(0, 350000),
          description: fsStr(f, 'description').slice(0, 400),
        });
      }
      serverPictures = items;
      serverPicturesFetchedAt = Date.now();
      return serverPictures;
    } catch {
      return serverPictures;
    } finally {
      inflightPicturesFetch = null;
    }
  })();

  return inflightPicturesFetch;
}

function serverSanitizeSvg(raw: string): string {
  return raw
    .replace(/<script[\s\S]*?<\/script>/gi, '')
    .replace(/<foreignObject[\s\S]*?<\/foreignObject>/gi, '')
    .replace(/\son[a-z]+\s*=\s*("[^"]*"|'[^']*'|[^\s>]+)/gi, '')
    .replace(/javascript:/gi, '')
    .trim();
}

function serverMatchPicture(prompt: string): ServerPictureSample | null {
  if (serverPictures.length === 0) return null;
  const stop = new Set(['draw', 'create', 'generate', 'make', 'render', 'show', 'me', 'an', 'a', 'the', 'image', 'visual', 'svg', 'diagram', 'illustration', 'picture', 'art', 'of']);
  const norm = (s: string) => s.toLowerCase().replace(/[^a-z0-9\s]/g, ' ').split(/\s+/).filter(Boolean);
  const qTokens = norm(prompt).filter((t) => !stop.has(t));
  if (qTokens.length === 0) return null;
  const qSet = new Set(qTokens);
  let best: { pic: ServerPictureSample; score: number } | null = null;
  for (const pic of serverPictures) {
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

app.post('/api/brain/sync', async (req: Request, res: Response) => {
  const admin = await requireAdmin(req, res);
  if (!admin) return;
  const body = req.body as {
    version?: string;
    force?: boolean;
    vocab?: string[];
    ngrams?: Record<string, Array<[string, number]>>;
    trigrams?: Record<string, Array<[string, number]>>;
    dictionary?: Record<string, string>;
    synonyms?: Record<string, string[]>;
    knowledge?: Array<{ intent?: string; prompt?: string; response?: string }>;
    fullWeightsJson?: string;
    int8PackageJson?: string;
    weightsUrl?: string;
  };
  if (!body || typeof body.version !== 'string' || !Array.isArray(body.knowledge)) {
    res.status(400).json({ error: 'Invalid brain sync payload.' });
    return;
  }
  if (!body.force && serverBrain && compareModelVersions(body.version, serverBrain.version) < 0) {
    res.json({
      ok: true,
      keptLatest: true,
      version: serverBrain.version,
      knowledgeCount: serverBrain.knowledge.length,
    });
    return;
  }
  const hydrated = hydrateServerBrainPayload(body.version, body);
  if (!hydrated) {
    res.status(400).json({ error: 'Invalid brain knowledge entries.' });
    return;
  }
  if (body.synonyms && typeof body.synonyms === 'object') {
    hydrated.synonyms = body.synonyms;
  }
  serverBrain = hydrated;
  if (typeof body.weightsUrl === 'string' && body.weightsUrl.trim()) {
    hfSyncState.repoId = parseHfRepoId(body.weightsUrl);
  }
  if (typeof body.fullWeightsJson === 'string' && body.fullWeightsJson.length <= 15_000_000) {
    latestFullWeightsOverride = body.fullWeightsJson;
  }
  if (typeof body.int8PackageJson === 'string' && body.int8PackageJson.length <= 15_000_000) {
    latestInt8PackageOverride = body.int8PackageJson;
  }
  scheduleHuggingFaceSync('admin_checkpoint_deploy', 1500);
  res.json({
    ok: true,
    version: serverBrain.version,
    knowledgeCount: serverBrain.knowledge.length,
    huggingFace: getHfPublicStatus(),
  });
});

app.post('/api/brain/learn-sample', async (req: Request, res: Response) => {
  const admin = await requireAdmin(req, res);
  if (!admin) return;
  await ensureServerBrain();
  const parsed = z
    .object({
      intent: z.string().min(1).max(64).default('general'),
      prompt: z.string().min(1).max(1200),
      response: z.string().min(1).max(6000),
    })
    .safeParse(req.body);
  if (!parsed.success) {
    res.status(400).json({ error: 'Invalid training sample payload.' });
    return;
  }
  if (serverBrain) {
    const cleanPrompt = parsed.data.prompt.trim().slice(0, 600);
    const cleanResp = parsed.data.response.trim().slice(0, 4000);
    const idx = serverBrain.knowledge.findIndex(
      (k) => k.prompt.toLowerCase().trim() === cleanPrompt.toLowerCase()
    );
    const entry = { intent: parsed.data.intent, prompt: cleanPrompt, response: cleanResp };
    if (idx >= 0) {
      serverBrain.knowledge[idx] = entry;
    } else {
      serverBrain.knowledge.unshift(entry);
      if (serverBrain.knowledge.length > 380) {
        serverBrain.knowledge = serverBrain.knowledge.slice(0, 380);
      }
    }
    latestFullWeightsOverride = null;
    latestInt8PackageOverride = null;
    serverBrain.updatedAt = Date.now();
    scheduleHuggingFaceSync('cloud_brain_learned_sample', 5000);
  }
  res.json({ ok: true, knowledgeCount: serverBrain?.knowledge.length || 0 });
});

app.get('/api/brain/export-weights', async (req: Request, res: Response) => {
  const admin = await requireAdmin(req, res);
  if (!admin) return;
  await ensureServerBrain();
  if (!serverBrain) {
    res.status(404).json({ error: 'No published Cloud Brain loaded yet.' });
    return;
  }
  res.json({
    ok: true,
    weights: {
      version: serverBrain.version,
      architecture: 'ria-core-cloud-snapshot',
      vocab: serverBrain.vocab,
      ngrams: serverBrain.ngrams,
      trigrams: serverBrain.trigrams,
      dictionary: serverBrain.dictionary,
      synonyms: serverBrain.synonyms || {},
      knowledge: serverBrain.knowledge,
      updatedAt: serverBrain.updatedAt,
    },
  });
});

app.post('/api/brain/hf-sync', async (req: Request, res: Response) => {
  const admin = await requireAdmin(req, res);
  if (!admin) return;
  const body = req.body as {
    repoId?: string;
    reason?: string;
    fullWeightsJson?: string;
    int8PackageJson?: string;
  };
  const result = await commitServerBrainToHuggingFace(body?.reason || 'manual_admin_commit', {
    repoId: typeof body?.repoId === 'string' ? body.repoId : undefined,
    fullWeightsJson:
      typeof body?.fullWeightsJson === 'string' && body.fullWeightsJson.length <= 15_000_000
        ? body.fullWeightsJson
        : undefined,
    int8PackageJson:
      typeof body?.int8PackageJson === 'string' && body.int8PackageJson.length <= 15_000_000
        ? body.int8PackageJson
        : undefined,
  });
  if (!result.ok) {
    res.status(hfSyncState.lastStatus === 'unconfigured' ? 400 : 502).json({
      ok: false,
      error: result.error,
      huggingFace: getHfPublicStatus(),
    });
    return;
  }
  res.json({ ok: true, commitUrl: result.commitUrl, huggingFace: getHfPublicStatus() });
});

app.post('/api/brain/pictures-sync', async (req: Request, res: Response) => {
  const admin = await requireAdmin(req, res);
  if (!admin) return;
  const body = req.body as { pictures?: Array<Partial<ServerPictureSample>> };
  if (!body || !Array.isArray(body.pictures)) {
    res.status(400).json({ error: 'Invalid pictures sync payload.' });
    return;
  }
  serverPictures = body.pictures.slice(0, 100).map((p, idx) => ({
    id: String(p.id || `pic_${idx}`).slice(0, 128),
    title: String(p.title || 'Untitled').slice(0, 120),
    tags: String(p.tags || '').slice(0, 500),
    svg: serverSanitizeSvg(String(p.svg || '')).slice(0, 250000),
    css: String(p.css || '').slice(0, 350000),
    description: String(p.description || '').slice(0, 400),
  })).filter((p) => p.svg.includes('<svg'));
  serverPicturesFetchedAt = Date.now();
  scheduleHuggingFaceSync('pictures_update', 5000);
  res.json({ ok: true, count: serverPictures.length });
});

app.post('/api/brain/dictionary-sync', async (req: Request, res: Response) => {
  const admin = await requireAdmin(req, res);
  if (!admin) return;
  await ensureServerBrain();
  const body = req.body as {
    entries?: Record<string, string>;
    synonyms?: Record<string, string[]>;
    replace?: boolean;
  };
  if (!body || !body.entries || typeof body.entries !== 'object') {
    res.status(400).json({ error: 'Invalid dictionary payload.' });
    return;
  }
  const sourceDict = body.replace
    ? body.entries
    : { ...(serverBrain?.dictionary || {}), ...body.entries };
  const merged = sanitizeDictionaryPayload(sourceDict, 320);

  let synonymCount = serverBrain?.synonyms ? Object.keys(serverBrain.synonyms).length : 0;
  if (body.synonyms && typeof body.synonyms === 'object') {
    const cleanSyn: Record<string, string[]> = {};
    for (const [k, list] of Object.entries(body.synonyms).slice(0, 120)) {
      const key = String(k).toLowerCase().replace(/[^a-z0-9_-]/g, '').slice(0, 32);
      if (!key || !Array.isArray(list)) continue;
      const alts = Array.from(
        new Set(
          list
            .map((item) => String(item).toLowerCase().replace(/[^a-z0-9_-]/g, '').slice(0, 32))
            .filter((item) => item && item !== key)
        )
      ).slice(0, 12);
      if (alts.length > 0) cleanSyn[key] = alts;
    }
    if (serverBrain) {
      serverBrain.synonyms = cleanSyn;
    }
    synonymCount = Object.keys(cleanSyn).length;
  }

  if (serverBrain) {
    serverBrain.dictionary = merged;
    serverBrain.updatedAt = Date.now();
    latestFullWeightsOverride = null;
    scheduleHuggingFaceSync('dictionary_update', 3000);
  }
  res.json({ ok: true, dictionaryCount: Object.keys(merged).length, synonymCount });
});

app.post('/api/brain/web-hits/decision', async (req: Request, res: Response) => {
  const admin = await requireAdmin(req, res);
  if (!admin) return;
  const parsed = z
    .object({ id: z.string().min(1).max(120), decision: z.enum(['approve', 'reject']) })
    .safeParse(req.body);
  if (!parsed.success) {
    res.status(400).json({ error: 'Invalid web hit decision payload.' });
    return;
  }
  const idx = pendingWebHits.findIndex((h) => h.id === parsed.data.id);
  if (idx === -1) {
    res.status(404).json({ error: 'Web hit not found or already reviewed.' });
    return;
  }
  const [hit] = pendingWebHits.splice(idx, 1);
  if (parsed.data.decision === 'approve' && serverBrain) {
    serverBrain.knowledge.unshift({
      intent: 'web_verified',
      prompt: hit.query,
      response: `${hit.snippet}\n\nSource: ${hit.title} (${hit.url})`,
    });
    if (serverBrain.knowledge.length > 350) {
      serverBrain.knowledge = serverBrain.knowledge.slice(0, 350);
    }
    serverBrain.updatedAt = Date.now();
    latestFullWeightsOverride = null;
    scheduleHuggingFaceSync('approved_web_hit', 4000);
  } else if (parsed.data.decision === 'reject') {
    dismissedWebHitUrls.add(hit.url);
    if (dismissedWebHitUrls.size > 120) {
      const oldest = dismissedWebHitUrls.values().next().value;
      if (oldest) dismissedWebHitUrls.delete(oldest);
    }
  }
  res.json({
    ok: true,
    decision: parsed.data.decision,
    hit,
    pendingWebHits,
  });
});

app.get('/api/brain/status', async (req: Request, res: Response) => {
  const [user] = await Promise.all([
    verifyFirebaseIdToken(req),
    ensureServerBrain(),
    ensureServerPictures(),
  ]);
  const admin = isAdminUser(user);
  res.json({
    deployed: Boolean(serverBrain),
    version: serverBrain?.version || null,
    knowledgeCount: serverBrain?.knowledge.length || 0,
    pictureCount: serverPictures.length,
    pendingInsightCount: consolidationState.pendingInsights.length,
    consolidation: serializeConsolidationState(admin),
    ...(admin ? { memory: computeServerMemoryStats(), pendingWebHits, huggingFace: getHfPublicStatus() } : {}),
  });
});

// Admin-only RAM footprint optimizer for smooth 512 MB Render deployments
app.post('/api/brain/optimize', async (req: Request, res: Response) => {
  const admin = await requireAdmin(req, res);
  if (!admin) return;
  await Promise.all([ensureServerBrain(), ensureServerPictures()]);
  if (!serverBrain) {
    res.status(409).json({ error: 'No published brain loaded to optimize yet.' });
    return;
  }
  const beforeBytes = Buffer.byteLength(JSON.stringify(serverBrain), 'utf8');
  serverBrain.vocab = Array.isArray(serverBrain.vocab) ? serverBrain.vocab.slice(0, 1200) : [];
  serverBrain.ngrams = pruneServerNgramTable(serverBrain.ngrams, 900, 5);
  serverBrain.trigrams = pruneServerNgramTable(serverBrain.trigrams, 750, 5);
  serverBrain.dictionary = sanitizeDictionaryPayload(serverBrain.dictionary, 140);
  serverBrain.updatedAt = Date.now();
  const afterBytes = Buffer.byteLength(JSON.stringify(serverBrain), 'utf8');
  if (typeof globalThis.gc === 'function') {
    try {
      globalThis.gc();
    } catch {
      // Optional manual GC if started with --expose-gc
    }
  }
  res.json({
    ok: true,
    beforeBytes,
    afterBytes,
    savedBytes: Math.max(0, beforeBytes - afterBytes),
    memory: computeServerMemoryStats(),
  });
  latestFullWeightsOverride = null;
  scheduleHuggingFaceSync('memory_optimization', 4000);
});

// Trigger one bounded self-reflection pass on demand (Admin only, 30s cooldown protects Render CPU)
app.post('/api/brain/consolidate', async (req: Request, res: Response) => {
  const admin = await requireAdmin(req, res);
  if (!admin) return;
  await Promise.all([ensureServerBrain(), ensureServerPictures()]);
  if (!serverBrain || serverBrain.knowledge.length < 2) {
    res.status(409).json({ error: 'No published brain loaded to consolidate yet.' });
    return;
  }
  const waitMs = CONSOLIDATION_COOLDOWN_MS - (Date.now() - consolidationState.lastRunAt);
  if (consolidationState.lastRunAt > 0 && waitMs > 0) {
    res.status(429).json({
      error: `Consolidation cooldown active. Retry in ${Math.ceil(waitMs / 1000)}s.`,
      consolidation: serializeConsolidationState(true),
    });
    return;
  }
  const result = runServerConsolidation(3);
  res.json({
    ok: true,
    result,
    consolidation: serializeConsolidationState(true),
    memory: computeServerMemoryStats(),
  });
});

const InsightDecisionSchema = z.object({
  id: z.string().min(3).max(64),
  decision: z.enum(['approve', 'reject']),
});

// Admin-only approval/rejection of pending autonomous reflection insights
app.post('/api/brain/consolidate/decision', async (req: Request, res: Response) => {
  const admin = await requireAdmin(req, res);
  if (!admin) return;
  const parsed = InsightDecisionSchema.safeParse(req.body);
  if (!parsed.success) {
    res.status(400).json({ error: 'Invalid insight decision payload.' });
    return;
  }
  const idx = consolidationState.pendingInsights.findIndex((p) => p.id === parsed.data.id);
  if (idx === -1) {
    res.status(404).json({ error: 'Pending insight not found or already reviewed.' });
    return;
  }
  const [insight] = consolidationState.pendingInsights.splice(idx, 1);

  if (parsed.data.decision === 'approve') {
    if (serverBrain) {
      const exists = serverBrain.knowledge.some(
        (k) => k.prompt.toLowerCase().trim() === insight.prompt.toLowerCase().trim()
      );
      if (!exists) {
        serverBrain.knowledge.push({
          intent: insight.modality === 'image' ? 'visual_reflection' : 'self_reflection',
          prompt: insight.prompt,
          response: insight.response,
        });
        if (serverBrain.knowledge.length > 380) {
          serverBrain.knowledge = serverBrain.knowledge.slice(-380);
        }
        serverBrain.updatedAt = Date.now();
      }
    }
    consolidationState.totalApproved += 1;
    consolidationState.recentInsights = [
      `Approved ${insight.label}`,
      ...consolidationState.recentInsights,
    ].slice(0, 10);
    latestFullWeightsOverride = null;
    scheduleHuggingFaceSync('approved_consolidation_insight', 4000);
  } else {
    consolidationState.dismissedPrompts.add(insight.prompt.toLowerCase().trim());
    if (consolidationState.dismissedPrompts.size > MAX_DISMISSED_PROMPTS) {
      const oldest = consolidationState.dismissedPrompts.values().next().value;
      if (oldest !== undefined) consolidationState.dismissedPrompts.delete(oldest);
    }
  }

  res.json({
    ok: true,
    decision: parsed.data.decision,
    insight,
    knowledgeCount: serverBrain?.knowledge.length || 0,
    consolidation: serializeConsolidationState(true),
  });
});

// Safe arithmetic helper for Cloud Brain (no eval/Function)
function serverSafeEvalArithmetic(expr: string): number | null {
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

function stripHtmlTags(raw: string): string {
  return raw
    .replace(/<[^>]+>/g, '')
    .replace(/&quot;/g, '"')
    .replace(/&#039;/g, "'")
    .replace(/&amp;/g, '&')
    .replace(/&lt;/g, '<')
    .replace(/&gt;/g, '>')
    .replace(/\s+/g, ' ')
    .trim();
}

interface PendingWebHit {
  id: string;
  query: string;
  title: string;
  snippet: string;
  url: string;
  source: 'duckduckgo' | 'wikipedia';
  createdAt: number;
}
const MAX_PENDING_WEB_HITS = 30;
const pendingWebHits: PendingWebHit[] = [];
const dismissedWebHitUrls = new Set<string>();

function queueWebHitForReview(hit: Omit<PendingWebHit, 'id' | 'createdAt'>) {
  if (!hit.snippet || hit.snippet.length < 40) return;
  if (dismissedWebHitUrls.has(hit.url)) return;
  if (pendingWebHits.some((h) => h.url === hit.url)) return;
  pendingWebHits.unshift({
    ...hit,
    id: `web_${Date.now()}_${Math.random().toString(36).slice(2, 7)}`,
    createdAt: Date.now(),
  });
  if (pendingWebHits.length > MAX_PENDING_WEB_HITS) {
    pendingWebHits.length = MAX_PENDING_WEB_HITS;
  }
}

function expandSearchQueries(raw: string): string[] {
  const clean = raw.trim().replace(/[?!.]+$/g, '').slice(0, 200);
  if (!clean) return [];
  const core = clean
    .replace(
      /^(?:what is|what are|who is|who was|tell me about|explain|define|can you explain|search for|look up|find info about|how does|how do|why is)\s+/i,
      ''
    )
    .replace(/\b(?:work|mean|exactly|please|simply|in detail)\b/gi, '')
    .replace(/\s+/g, ' ')
    .trim();
  const out = [clean];
  if (core && core.length >= 2 && core.toLowerCase() !== clean.toLowerCase()) {
    out.push(core);
  }
  return out;
}

async function runNativeWebSearch(
  query: string
): Promise<{ snippets: string[]; citations: Array<{ title: string; url: string }> }> {
  const expanded = expandSearchQueries(query);
  if (expanded.length === 0) return { snippets: [], citations: [] };
  const primaryQuery = expanded[expanded.length - 1];

  const snippets: string[] = [];
  const citations: Array<{ title: string; url: string }> = [];
  const seenUrls = new Set<string>();

  const pushResult = (title: string, snippet: string, url: string, source: 'duckduckgo' | 'wikipedia') => {
    if (!url || !/^https:\/\//i.test(url) || seenUrls.has(url) || citations.length >= 5) return;
    seenUrls.add(url);
    const cleanTitle = stripHtmlTags(title).slice(0, 120) || url;
    const cleanSnippet = stripHtmlTags(snippet).slice(0, 280);
    if (cleanSnippet) {
      snippets.push(`- **${cleanTitle}**: ${cleanSnippet}`);
      if (citations.length < 2) {
        queueWebHitForReview({
          query: primaryQuery,
          title: cleanTitle,
          snippet: cleanSnippet,
          url,
          source,
        });
      }
    }
    citations.push({ title: cleanTitle, url });
  };

  const fetchJsonWithTimeout = async (url: string, timeoutMs = 5000): Promise<Record<string, unknown> | null> => {
    const controller = new AbortController();
    const timer = setTimeout(() => controller.abort(), timeoutMs);
    try {
      const resp = await fetch(url, {
        signal: controller.signal,
        headers: {
          Accept: 'application/json',
          'User-Agent': 'ria-cloud-brain/1.0 (native-search)',
        },
      });
      if (!resp.ok) return null;
      return (await resp.json()) as Record<string, unknown>;
    } catch {
      return null;
    } finally {
      clearTimeout(timer);
    }
  };

  const fetches: Array<Promise<{ kind: 'ddg' | 'wiki'; data: Record<string, unknown> | null }>> = [];
  for (const q of expanded) {
    const ddgUrl = `https://api.duckduckgo.com/?q=${encodeURIComponent(q)}&format=json&no_html=1&skip_disambig=1`;
    const wikiUrl = `https://en.wikipedia.org/w/api.php?action=query&list=search&srsearch=${encodeURIComponent(q)}&srlimit=3&utf8=&format=json&origin=*`;
    fetches.push(fetchJsonWithTimeout(ddgUrl).then((data) => ({ kind: 'ddg' as const, data })));
    fetches.push(fetchJsonWithTimeout(wikiUrl).then((data) => ({ kind: 'wiki' as const, data })));
  }

  const results = await Promise.all(fetches);

  for (const r of results) {
    if (r.kind !== 'ddg' || !r.data) continue;
    const ddgData = r.data;
    const heading = typeof ddgData.Heading === 'string' ? ddgData.Heading : '';
    const abstractText = typeof ddgData.AbstractText === 'string' ? ddgData.AbstractText : '';
    const abstractUrl = typeof ddgData.AbstractURL === 'string' ? ddgData.AbstractURL : '';
    if (abstractText && abstractUrl) {
      pushResult(heading || primaryQuery, abstractText, abstractUrl, 'duckduckgo');
    }
    const related = Array.isArray(ddgData.RelatedTopics) ? ddgData.RelatedTopics : [];
    for (const item of related) {
      if (citations.length >= 5) break;
      if (!item || typeof item !== 'object') continue;
      const obj = item as { Text?: unknown; FirstURL?: unknown };
      if (typeof obj.Text === 'string' && typeof obj.FirstURL === 'string') {
        const titlePart = obj.Text.split(' - ')[0] || obj.Text.slice(0, 60);
        pushResult(titlePart, obj.Text, obj.FirstURL, 'duckduckgo');
      }
    }
  }

  for (const r of results) {
    if (r.kind !== 'wiki' || !r.data || citations.length >= 5) continue;
    const queryObj = r.data.query as { search?: unknown } | undefined;
    const searchItems = Array.isArray(queryObj?.search) ? queryObj!.search : [];
    for (const item of searchItems) {
      if (citations.length >= 5) break;
      if (!item || typeof item !== 'object') continue;
      const rec = item as { title?: unknown; snippet?: unknown };
      if (typeof rec.title === 'string') {
        const url = `https://en.wikipedia.org/wiki/${encodeURIComponent(rec.title.replace(/ /g, '_'))}`;
        pushResult(rec.title, typeof rec.snippet === 'string' ? rec.snippet : '', url, 'wikipedia');
      }
    }
  }

  return { snippets, citations };
}

const BrainChatSchema = z.object({
  message: z.string().min(1).max(20000),
  thinkingLevel: z.enum(['minimal', 'low', 'medium', 'high']).optional(),
  temperature: z.number().min(0.05).max(1.5).optional(),
  webSearch: z.boolean().optional(),
  history: z
    .array(
      z.object({
        role: z.enum(['user', 'assistant']),
        content: z.string().max(12000),
      })
    )
    .max(40)
    .optional(),
  memories: z
    .array(
      z.object({
        title: z.string().max(160),
        content: z.string().max(4000),
      })
    )
    .max(20)
    .optional(),
  stream: z.boolean().optional(),
  attachments: z
    .array(
      z.object({
        name: z.string().max(200),
        mimeType: z.string().max(120),
        size: z.number().max(20_000_000).optional(),
        textContent: z.string().max(40000).optional(),
        imageAnalysis: z.any().optional(),
      })
    )
    .max(5)
    .optional(),
});

async function sendBrainChatPayload(
  res: Response,
  wantStream: boolean,
  payload: {
    text: string;
    model: string;
    thinkingSummary: string;
    confidence: number;
    isUnknown: boolean;
    strategy: string;
    citations?: Array<{ title?: string; url: string }>;
    generatedFiles: Array<{ id: string; name: string; mimeType: string; content: string; createdAt: number }>;
    visualSvg?: { title: string; svg: string; description: string; css?: string };
    tokens: { input: number; output: number; thinking: number; total: number };
    latencyMs: number;
  }
) {
  if (!wantStream) {
    res.json(payload);
    return;
  }
  res.setHeader('Content-Type', 'text/event-stream; charset=utf-8');
  res.setHeader('Cache-Control', 'no-cache, no-transform');
  res.setHeader('Connection', 'keep-alive');
  res.setHeader('X-Accel-Buffering', 'no');
  res.flushHeaders?.();

  const text = payload.text || '';
  const pieces = text.match(/\S+\s*|\n+/g) || [text];
  const chunkSize = pieces.length > 160 ? 5 : pieces.length > 60 ? 3 : 2;
  let closed = false;
  res.on('close', () => {
    closed = true;
  });

  for (let i = 0; i < pieces.length; i += chunkSize) {
    if (closed) return;
    const chunk = pieces.slice(i, i + chunkSize).join('');
    res.write(`data: ${JSON.stringify({ type: 'delta', text: chunk })}\n\n`);
    if (i + chunkSize < pieces.length) {
      await new Promise((resolve) => setTimeout(resolve, 16));
    }
  }
  if (!closed) {
    res.write(`data: ${JSON.stringify({ type: 'done', ...payload })}\n\n`);
    res.end();
  }
}

// Lightweight Cloud Brain inference (no browser model download required; optional SSE streaming)
app.post('/api/brain/chat', async (req: Request, res: Response) => {
  const parsed = BrainChatSchema.safeParse(req.body);
  if (!parsed.success) {
    res.status(400).json({ error: 'Invalid cloud brain request payload.' });
    return;
  }
  const wantStream = parsed.data.stream === true;
  const startedAt = Date.now();
  await ensureServerBrain();
  if (understandPrompt(parsed.data.message).intentType === 'visual_gen') {
    await ensureServerPictures();
  }
  const { message, history = [], memories = [], attachments = [], thinkingLevel = 'medium', webSearch = false } = parsed.data;
  const temperature = parsed.data.temperature ?? thinkingToTemperature(thinkingLevel);
  const chatHistory: ChatTurn[] = history.map((h) => ({ role: h.role, content: h.content }));
  const modelName = serverBrain ? `ria-core-v${serverBrain.version}` : 'ria-core-cloud';
  const understanding = understandPrompt(message);
  const thoughts: string[] = [
    `Cloud Brain: ${modelName} · Intent: ${understanding.intentType} · Temp: ${temperature.toFixed(2)} (${thinkingLevel})${webSearch ? ' · Web Search: on' : ''}`,
  ];

  // 1. Safe arithmetic
  const strippedMath = message.replace(/^(?:what is|calculate|compute|solve|=)\s+/i, '').replace(/\?$/, '').trim();
  const mathVal = serverSafeEvalArithmetic(strippedMath);
  if (mathVal !== null) {
    const text = `**Result:** \`${mathVal}\`\n\nComputed natively by ria Cloud Brain from \`${strippedMath}\`.`;
    const input = estimateTokens(message);
    const output = estimateTokens(text);
    thoughts.push(`Evaluated arithmetic: ${strippedMath} = ${mathVal}`);
    await sendBrainChatPayload(res, wantStream, {
      text,
      model: modelName,
      thinkingSummary: thoughts.join('\n'),
      confidence: 1,
      isUnknown: false,
      strategy: 'exact_match',
      generatedFiles: [],
      tokens: { input, output, thinking: 8, total: input + output + 8 },
      latencyMs: Math.max(1, Date.now() - startedAt),
    });
    return;
  }

  // 2. Multimodal attachment understanding
  const parts: string[] = [];
  const generatedFiles: Array<{ id: string; name: string; mimeType: string; content: string; createdAt: number }> = [];
  if (attachments.length > 0) {
    thoughts.push(`Analyzed ${attachments.length} attachment(s) on Cloud Brain.`);
    const notes = attachments.map((a) => {
      const ia = a.imageAnalysis as ImageAnalysis | undefined;
      if (ia && ia.dominantColors) {
        const swatches = ia.dominantColors
          .slice(0, 4)
          .map((c) => `${c.name} (\`${c.hex}\`, ${c.share}%)`)
          .join(', ');
        return (
          `- **${a.name}** — ${ia.orientation} ${ia.isSvg ? 'vector SVG' : 'image'}, **${ia.width}×${ia.height}px** (${ia.aspectRatio})\n` +
          `  Tone: ${ia.brightnessLabel} (${Math.round(ia.brightness * 100)}% luminance), ${ia.detailDensity} detail\n` +
          `  Palette: ${swatches}`
        );
      }
      if (a.textContent) {
        const fa = analyzeFileContent(a.name, a.textContent, a.mimeType);
        return `- **${a.name}** — ${fa.summary}${fa.details.length ? `\n  ${fa.details.join('\n  ')}` : ''}`;
      }
      return `- **${a.name}** (${a.mimeType}, ${((a.size || 0) / 1024).toFixed(1)} KB)`;
    });
    parts.push(`### File & Image Understanding\n${notes.join('\n')}`);
  }

  // 3. Edit attached files OR create new tailored files
  for (const a of attachments) {
    if (a.textContent) {
      const edited = editAttachedFile(
        message,
        { name: a.name, mimeType: a.mimeType, content: a.textContent },
        serverBrain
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
        thoughts.push(`Edited attached file "${a.name}" -> "${edited.name}".`);
        break;
      }
    }
  }
  if (generatedFiles.length === 0 && understanding.intentType === 'file_gen') {
    const created = synthesizeCreativeFile(message, serverBrain);
    generatedFiles.push({
      id: `file_${Date.now()}`,
      name: created.name,
      mimeType: created.mimeType,
      content: created.content,
      createdAt: Date.now(),
    });
    parts.push(`Created **${created.name}** tailored to your prompt. Use the download or preview button below.`);
    thoughts.push(`Synthesized downloadable file "${created.name}".`);
  }

  // 4. Visual / picture lookup or creative SVG generation
  let visualSvg: { title: string; svg: string; description: string; css?: string } | undefined;
  if (understanding.intentType === 'visual_gen') {
    const matched = serverMatchPicture(message);
    if (matched) {
      visualSvg = {
        title: matched.title,
        svg: matched.svg,
        description: matched.description || `Matched trained picture (${matched.tags || matched.title}).`,
        css: matched.css || undefined,
      };
      thoughts.push(`Matched trained picture "${matched.title}" from Cloud Brain picture collection.`);
      parts.push(`Here is the trained visual **${matched.title}**. Download it as SVG, PNG, or copy its CSS below.`);
    } else {
      const created = synthesizeCreativeSvg(message, { learnedWords: serverBrain?.vocab });
      visualSvg = { title: created.title, svg: serverSanitizeSvg(created.svg), description: created.description };
      thoughts.push('Composed new SVG visual creatively from prompt.');
      parts.push(`Created visual **${created.title}**. Download it as SVG or PNG below.`);
    }
  }

  // 5. Optional native web search (DuckDuckGo Instant Answer + Wikipedia API — zero Gemini)
  const webSearchPromise =
    webSearch && generatedFiles.length === 0 && !visualSvg
      ? runNativeWebSearch(message)
      : Promise.resolve({ snippets: [] as string[], citations: [] as Array<{ title: string; url: string }> });

  // 6. Multi-turn conversation memory recall (skip shortcut if user explicitly asked for live web search)
  if (!webSearch && attachments.length === 0 && generatedFiles.length === 0 && !visualSvg) {
    const multiTurn = resolveMultiTurnResponse(message, chatHistory);
    if (multiTurn) {
      thoughts.push(multiTurn.reason);
      const input = estimateTokens(message + chatHistory.slice(-6).map((h) => h.content).join(' '));
      const output = estimateTokens(multiTurn.reply);
      const thinking = estimateTokens(thoughts.join(' '));
      await sendBrainChatPayload(res, wantStream, {
        text: multiTurn.reply,
        model: modelName,
        thinkingSummary: thoughts.join('\n'),
        confidence: multiTurn.confidence,
        isUnknown: false,
        strategy: 'exact_match',
        generatedFiles: [],
        tokens: { input, output, thinking, total: input + output + thinking },
        latencyMs: Math.max(1, Date.now() - startedAt),
      });
      return;
    }
  }

  // 7. Contextual retrieval + creative learned generation + live web results
  let confidence = 0.85;
  let isUnknown = false;
  let strategy = 'exact_match';
  let citations: Array<{ title?: string; url: string }> = [];

  if (!visualSvg && generatedFiles.length === 0) {
    const contextualQuery = buildContextualQuery(message, chatHistory);
    const bestMem = memories
      .map((m) => ({ m, score: scoreLocalTokens(contextualQuery, `${m.title} ${m.content}`) }))
      .sort((a, b) => b.score - a.score)[0];

    const rankedKnow = serverBrain
      ? serverBrain.knowledge
          .map((k) => ({ item: k, score: scoreLocalTokens(contextualQuery, `${k.prompt} ${k.intent} ${k.response.slice(0, 220)}`) }))
          .sort((a, b) => b.score - a.score)
      : [];

    if (bestMem && bestMem.score >= 0.3 && (!rankedKnow[0] || bestMem.score >= rankedKnow[0].score)) {
      thoughts.push(`Matched user memory "${bestMem.m.title}" (score ${bestMem.score.toFixed(2)}).`);
      parts.push(`${bestMem.m.content}\n\n*Retrieved from your memory (${bestMem.m.title}).*`);
      confidence = Math.min(0.95, bestMem.score + 0.15);
    } else if (attachments.length === 0) {
      const creative = synthesizeIntelligentResponse({
        prompt: message,
        understanding,
        brain: serverBrain,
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

    if (webSearch) {
      const webResults = await webSearchPromise;
      if (webResults.snippets.length > 0) {
        citations = webResults.citations;
        thoughts.push(`Native web search retrieved ${webResults.citations.length} source(s) via DuckDuckGo/Wikipedia.`);
        const findingsBlock = `### Live Web Findings\n${webResults.snippets.join('\n')}`;
        if (isUnknown) {
          parts.length = 0;
          parts.push(
            `${findingsBlock}\n\n*Searched live with ria's native web lookup (DuckDuckGo & Wikipedia). Sources are linked below.*`
          );
          confidence = 0.78;
          isUnknown = false;
          strategy = 'web_search';
        } else {
          parts.push(findingsBlock);
        }
      } else {
        thoughts.push('Native web search returned no instant matches for this query.');
        parts.push('*Live web search checked DuckDuckGo and Wikipedia but found no direct summary for this query.*');
      }
    }
  }

  const text = parts.join('\n\n');
  const input = estimateTokens(message + chatHistory.slice(-4).map((h) => h.content).join(' '));
  const output = estimateTokens(text);
  const thinking = estimateTokens(thoughts.join(' '));
  await sendBrainChatPayload(res, wantStream, {
    text,
    model: modelName,
    thinkingSummary: thoughts.join('\n'),
    confidence,
    isUnknown,
    strategy,
    citations,
    generatedFiles,
    visualSvg,
    tokens: { input, output, thinking, total: input + output + thinking },
    latencyMs: Math.max(1, Date.now() - startedAt),
  });
});

// ---------- OpenAI-Compatible External REST API (/api/v1/*) ----------
app.use('/api/v1', (req: Request, res: Response, next) => {
  res.setHeader('Access-Control-Allow-Origin', '*');
  res.setHeader('Access-Control-Allow-Headers', 'Content-Type, Authorization, X-Requested-With');
  res.setHeader('Access-Control-Allow-Methods', 'GET, POST, OPTIONS');
  if (req.method === 'OPTIONS') {
    res.status(204).end();
    return;
  }
  next();
});

function getAvailableV1Models() {
  const created = Math.floor(Date.now() / 1000);
  const models = [
    { id: 'ria-core', object: 'model', created, owned_by: 'ria' },
    { id: 'ria-1-fast', object: 'model', created, owned_by: 'ria' },
    { id: 'ria-1-lite', object: 'model', created, owned_by: 'ria' },
  ];
  if (serverBrain?.version) {
    models.push({ id: `ria-core-v${serverBrain.version}`, object: 'model', created, owned_by: 'ria' });
  }
  return models;
}

app.get('/api/v1/models', (_req: Request, res: Response) => {
  res.json({
    object: 'list',
    data: getAvailableV1Models(),
  });
});

app.get('/api/v1/models/:model', (req: Request, res: Response) => {
  const requested = String(req.params.model || '');
  const found = getAvailableV1Models().find((m) => m.id === requested);
  if (!found) {
    res.status(404).json({ error: { message: `Model "${requested}" not found.`, type: 'invalid_request_error' } });
    return;
  }
  res.json(found);
});

const V1ContentPartSchema = z.union([
  z.string(),
  z.array(
    z.object({
      type: z.string(),
      text: z.string().optional(),
    })
  ),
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

function sendOpenAiCompletion(
  res: Response,
  opts: {
    id: string;
    model: string;
    content: string;
    stream?: boolean;
    promptTokens: number;
    outputTokens: number;
    riaMeta: Record<string, unknown>;
  }
) {
  const created = Math.floor(Date.now() / 1000);
  if (opts.stream) {
    res.setHeader('Content-Type', 'text/event-stream; charset=utf-8');
    res.setHeader('Cache-Control', 'no-cache, no-transform');
    res.setHeader('Connection', 'keep-alive');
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
    res.write(`data: ${JSON.stringify(chunk1)}\n\n`);
    res.write(`data: ${JSON.stringify(chunk2)}\n\n`);
    res.write('data: [DONE]\n\n');
    res.end();
    return;
  }
  res.json({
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

app.post('/api/v1/chat/completions', async (req: Request, res: Response) => {
  const authHeader = req.headers.authorization || '';
  if (!authHeader.startsWith('Bearer ria_live_')) {
    res.status(401).json({ error: { message: 'Missing or invalid Bearer API key. Expected format: Bearer ria_live_...', type: 'auth_error' } });
    return;
  }
  const rawKey = authHeader.slice('Bearer '.length).trim();
  const keyHash = sha256Hex(rawKey);
  let reg = apiKeyRegistry.get(keyHash);

  // TTL-cached API key check avoids hitting Firestore on every single request (scales to 1,000+ req/s)
  const nowMs = Date.now();
  const negHit = negativeKeyCache.get(keyHash);
  const cacheFresh = Boolean(reg && nowMs - reg.cachedAt < KEY_CACHE_TTL_MS);

  if (!cacheFresh && !(negHit && nowMs - negHit < NEG_KEY_CACHE_TTL_MS)) {
    const firestoreLookup = await verifyApiKeyInFirestore(keyHash);
    if (firestoreLookup) {
      evictOldestIfNeeded(apiKeyRegistry, MAX_KEY_CACHE);
      reg = {
        ...firestoreLookup,
        requestTimestamps: reg?.requestTimestamps ?? [],
        tokenBuckets: reg?.tokenBuckets ?? [],
      };
      apiKeyRegistry.set(keyHash, reg);
    } else if (!reg) {
      const envMatch = getEnvKeyHashes().some((h) => matchesHashTimingSafe(keyHash, h));
      if (envMatch) {
        evictOldestIfNeeded(apiKeyRegistry, MAX_KEY_CACHE);
        reg = {
          keyHash,
          keyPrefix: rawKey.slice(0, 16),
          ownerId: 'env',
          rpmLimit: 120,
          tpmLimit: 240000,
          dailyTokenLimit: 10000000,
          status: 'active',
          requestTimestamps: [],
          tokenBuckets: [],
          cachedAt: nowMs,
        };
        apiKeyRegistry.set(keyHash, reg);
      }
    }
  }

  if (!reg) {
    res.status(401).json({ error: { message: 'Invalid or unrecognized API key. Generate a key in ria under API & Sandbox and try again.', type: 'auth_error' } });
    return;
  }
  if (reg.status !== 'active') {
    res.status(403).json({ error: { message: 'API key has been revoked.', type: 'auth_error' } });
    return;
  }

  const parsed = V1ChatSchema.safeParse(req.body);
  if (!parsed.success) {
    res.status(400).json({ error: { message: 'Invalid request body.', type: 'invalid_request_error' } });
    return;
  }

  const normalizedMessages = parsed.data.messages.map((m) => ({
    role: m.role === 'developer' ? 'system' : m.role === 'tool' ? 'user' : m.role,
    content: extractMessageText(m.content),
  }));

  const promptText = normalizedMessages.map((m) => m.content).join('\n');
  const estPrompt = estimateTokens(promptText);
  const rateCheck = checkAndConsumeRateLimit(reg, estPrompt);
  if (!rateCheck.allowed) {
    res.status(429).json({
      error: { message: rateCheck.reason, type: 'rate_limit_error' },
      ria_meta: { key_prefix: reg.keyPrefix, rpm_limit: reg.rpmLimit, tpm_limit: reg.tpmLimit },
    });
    return;
  }

  const startedAt = Date.now();
  const reqId = `chatcmpl_${crypto.randomBytes(8).toString('hex')}`;
  const modelName = parsed.data.model || 'ria-core';

  // Serve directly from ria's own synced brain with multi-turn context (zero external Gemini dependency)
  if (modelName === 'ria-core' || modelName.startsWith('ria-core')) {
    await ensureServerBrain();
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
      const ranked = serverBrain
        ? serverBrain.knowledge
            .map((k) => ({ item: k, score: scoreLocalTokens(contextual, `${k.prompt} ${k.intent} ${k.response.slice(0, 220)}`) }))
            .sort((a, b) => b.score - a.score)
        : [];
      const creative = synthesizeIntelligentResponse({
        prompt: lastUser,
        understanding,
        brain: serverBrain,
        rankedKnowledge: ranked,
        thinkingLevel: parsed.data.thinking_level || 'medium',
        temperature: parsed.data.temperature,
      });
      content = creative.text;
    }
    const outputTokens = estimateTokens(content);
    const latencyMs = Math.max(1, Date.now() - startedAt);
    const upstreamLabel = serverBrain ? `ria-core-v${serverBrain.version}` : 'ria-core-untrained';
    const costUsd = Number(((estPrompt / 1_000_000) * 0.08 + (outputTokens / 1_000_000) * 0.16).toFixed(6));
    if (reg.ownerId !== 'env') {
      void recordApiKeyUsageInFirestore({
        keyHash,
        promptTokens: estPrompt,
        outputTokens,
        model: upstreamLabel,
        latencyMs,
      });
    }
    sendOpenAiCompletion(res, {
      id: reqId,
      model: modelName,
      content,
      stream: parsed.data.stream,
      promptTokens: estPrompt,
      outputTokens,
      riaMeta: {
        key_prefix: reg.keyPrefix,
        upstream_model: upstreamLabel,
        latency_ms: latencyMs,
        cost_usd: costUsd,
        rate_limit_remaining_rpm: rateCheck.remainingRpm,
      },
    });
    return;
  }

  if (!process.env.GEMINI_API_KEY) {
    res.status(503).json({ error: { message: 'Optional external web model requires GEMINI_API_KEY. Use model "ria-core" for ria\'s own brain.', type: 'server_error' } });
    return;
  }

  const upstreamModel = modelName === 'ria-1-lite' ? 'gemini-3.5-flash-lite' : 'gemini-helium';
  const systemMsg = normalizedMessages.find((m) => m.role === 'system')?.content;
  const nonSystem = normalizedMessages.filter((m) => m.role !== 'system');
  const inputSteps = nonSystem.map((m) => ({
    type: m.role === 'user' ? 'user_input' : 'model_output',
    content: [{ type: 'text', text: m.content || ' ' }],
  }));

  try {
    const payload: Record<string, unknown> = {
      model: upstreamModel,
      input: inputSteps,
      system_instruction: systemMsg || 'You are ria, accessed via the ria Developer REST API.',
      generation_config: {
        thinking_level: parsed.data.thinking_level || 'low',
      },
      store: false,
    };
    if (parsed.data.web_search) {
      payload.tools = [{ type: 'google_search' }];
    }
    const interaction = await getAiClient().interactions.create(payload as never);
    const content = interaction.output_text || '';
    const latencyMs = Math.max(1, Date.now() - startedAt);
    const outputTokens = estimateTokens(content);
    const costUsd = calcCost(upstreamModel, estPrompt, outputTokens, 0);
    if (reg.ownerId !== 'env') {
      void recordApiKeyUsageInFirestore({
        keyHash,
        promptTokens: estPrompt,
        outputTokens,
        model: upstreamModel,
        latencyMs,
      });
    }

    sendOpenAiCompletion(res, {
      id: reqId,
      model: modelName,
      content,
      stream: parsed.data.stream,
      promptTokens: estPrompt,
      outputTokens,
      riaMeta: {
        key_prefix: reg.keyPrefix,
        upstream_model: upstreamModel,
        latency_ms: latencyMs,
        cost_usd: costUsd,
        rate_limit_remaining_rpm: rateCheck.remainingRpm,
      },
    });
  } catch (err) {
    const { status, message } = formatInteractionError(err);
    res.status(status).json({ error: { message, type: 'upstream_error' } });
  }
});

// ---------- Paystack Billing Integration ----------
const PaystackInitSchema = z.object({
  email: z.string().email().max(200),
  amountNgn: z.number().min(100).max(50_000_000),
  planId: z.enum(['starter', 'developer', 'scale', 'enterprise', 'topup']),
  tokensCredited: z.number().min(1000).max(1_000_000_000),
  reference: z.string().regex(/^[a-zA-Z0-9_-]{6,100}$/).optional(),
});

app.post('/api/paystack/initialize', async (req: Request, res: Response) => {
  const authed = await verifyFirebaseIdToken(req);
  if (!authed) {
    res.status(401).json({ error: 'Please sign in before starting Paystack checkout.' });
    return;
  }

  const parsed = PaystackInitSchema.safeParse(req.body);
  if (!parsed.success) {
    res.status(400).json({ error: 'Invalid Paystack checkout payload.' });
    return;
  }

  const reference = parsed.data.reference || `ria_${Date.now()}_${crypto.randomBytes(4).toString('hex')}`;
  const secretKey = process.env.PAYSTACK_SECRET_KEY;
  const publicKey = process.env.PAYSTACK_PUBLIC_KEY || 'pk_live_744b0fe25fa9ba815187b596d19376cba7a9d3f0';

  if (!secretKey) {
    res.json({
      configured: false,
      publicKey,
      reference,
      amountNgn: parsed.data.amountNgn,
      message: 'PAYSTACK_SECRET_KEY is not configured in server secrets. Transaction recorded as pending checkout.',
    });
    return;
  }

  const originHeader = String(req.headers.origin || '').trim();
  const safeCallback =
    /^https?:\/\//i.test(originHeader) && originHeader.length <= 200
      ? `${originHeader.replace(/\/$/, '')}/`
      : process.env.APP_URL
        ? `${process.env.APP_URL.replace(/\/$/, '')}/`
        : undefined;

  try {
    const response = await fetch('https://api.paystack.co/transaction/initialize', {
      method: 'POST',
      signal: AbortSignal.timeout(UPSTREAM_TIMEOUT_MS),
      headers: {
        Authorization: `Bearer ${secretKey}`,
        'Content-Type': 'application/json',
      },
      body: JSON.stringify({
        email: authed.email || parsed.data.email,
        amount: Math.round(parsed.data.amountNgn * 100), // Paystack expects kobo
        currency: 'NGN',
        reference,
        ...(safeCallback ? { callback_url: safeCallback } : {}),
        metadata: {
          uid: authed.uid,
          planId: parsed.data.planId,
          tokensCredited: parsed.data.tokensCredited,
        },
      }),
    });
    const data = (await response.json()) as {
      status?: boolean;
      message?: string;
      data?: { authorization_url?: string; access_code?: string; reference?: string };
    };
    if (!response.ok || !data.status) {
      res.status(502).json({ error: data.message || 'Paystack rejected initialization.' });
      return;
    }
    res.json({
      configured: true,
      publicKey,
      reference: data.data?.reference || reference,
      authorization_url: data.data?.authorization_url,
      access_code: data.data?.access_code,
    });
  } catch (err) {
    res.status(500).json({ error: err instanceof Error ? err.message : 'Paystack request failed.' });
  }
});

app.get('/api/paystack/verify/:reference', async (req: Request, res: Response) => {
  const authed = await verifyFirebaseIdToken(req);
  if (!authed) {
    res.status(401).json({ error: 'Please sign in before verifying a payment.' });
    return;
  }

  const reference = String(req.params.reference || '');
  if (!/^[a-zA-Z0-9_-]{6,100}$/.test(reference)) {
    res.status(400).json({ error: 'Invalid transaction reference.' });
    return;
  }
  const secretKey = process.env.PAYSTACK_SECRET_KEY;
  if (!secretKey) {
    res.json({
      configured: false,
      verified: false,
      status: 'pending',
      message: 'Add PAYSTACK_SECRET_KEY in Settings > Secrets to verify live Paystack payments.',
    });
    return;
  }
  try {
    const response = await fetch(`https://api.paystack.co/transaction/verify/${encodeURIComponent(reference)}`, {
      signal: AbortSignal.timeout(UPSTREAM_TIMEOUT_MS),
      headers: { Authorization: `Bearer ${secretKey}` },
    });
    const data = (await response.json()) as {
      status?: boolean;
      data?: {
        status?: string;
        channel?: string;
        amount?: number;
        currency?: string;
        reference?: string;
        metadata?: { uid?: string; planId?: string; tokensCredited?: number };
      };
    };
    const txData = data.data;
    if (txData?.metadata?.uid && txData.metadata.uid !== authed.uid) {
      res.status(403).json({ error: 'This transaction belongs to a different account.' });
      return;
    }
    const txStatus = txData?.status;
    const isVerified = txStatus === 'success' && (!txData?.currency || txData.currency === 'NGN');
    res.json({
      configured: true,
      verified: isVerified,
      status: isVerified ? 'success' : txStatus === 'failed' ? 'failed' : 'pending',
      channel: txData?.channel || 'card',
      amountNgn: (txData?.amount || 0) / 100,
      currency: txData?.currency || 'NGN',
    });
  } catch (err) {
    res.status(500).json({ error: err instanceof Error ? err.message : 'Paystack verification failed.' });
  }
});

// Return JSON 404 for unknown API routes instead of falling through to index.html
app.all('/api/*', (_req: Request, res: Response) => {
  res.status(404).json({ error: 'API route not found.' });
});

// Clean JSON error handler for malformed JSON / oversized payloads (no stack traces leaked)
app.use((err: unknown, _req: Request, res: Response, _next: NextFunction) => {
  const e = err as { status?: number; type?: string; message?: string };
  if (e?.type === 'entity.too.large') {
    res.status(413).json({ error: 'Request payload exceeds the 20 MB limit.' });
    return;
  }
  if (e instanceof SyntaxError && 'status' in e && e.status === 400) {
    res.status(400).json({ error: 'Malformed JSON request body.' });
    return;
  }
  console.error('Unhandled server error:', e?.message || err);
  res.status(500).json({ error: 'Internal server error.' });
});

// ---------- Vite / Static Serving ----------
async function startServer() {
  if (!IS_PROD) {
    const { createServer: createViteServer } = await import('vite');
    const vite = await createViteServer({
      server: { middlewareMode: true },
      appType: 'spa',
    });
    app.use(vite.middlewares);
  } else {
    const distDir = path.resolve(process.cwd(), 'dist');
    // Long-term immutable cache for hashed Vite bundles saves bandwidth on Render
    app.use(
      '/assets',
      express.static(path.join(distDir, 'assets'), {
        maxAge: '1y',
        immutable: true,
      })
    );
    app.use(express.static(distDir, { maxAge: '1h', index: false }));
    app.get('*', (_req, res) => {
      const indexFile = path.join(distDir, 'index.html');
      if (fs.existsSync(indexFile)) {
        res.setHeader('Cache-Control', 'no-cache');
        res.sendFile(indexFile);
      } else {
        res.status(404).send('Build output missing. Run npm run build.');
      }
    });
  }

  const server = app.listen(PORT, '0.0.0.0', () => {
    console.log(`ria server running on http://0.0.0.0:${PORT} (${IS_PROD ? 'production' : 'development'})`);
    void ensureServerBrain().catch(() => {});
    void ensureServerPictures().catch(() => {});
  });

  // Graceful shutdown for zero-downtime Render / Cloud Run deploys
  const shutdown = (signal: string) => {
    console.log(`Received ${signal}; closing server gracefully...`);
    server.close(() => process.exit(0));
    setTimeout(() => process.exit(1), 10_000).unref();
  };
  process.on('SIGTERM', () => shutdown('SIGTERM'));
  process.on('SIGINT', () => shutdown('SIGINT'));
}

startServer();
