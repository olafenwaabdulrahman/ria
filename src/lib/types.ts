import type { ImageAnalysis } from './riaMultimodal';

export type ThinkingLevel = 'minimal' | 'low' | 'medium' | 'high';
export type RuntimeMode = 'cloud' | 'local';
export type PlanId = 'starter' | 'developer' | 'scale' | 'enterprise';
export type AppView = 'chat' | 'brain' | 'memory' | 'integrations' | 'developers' | 'billing' | 'source';

export interface Attachment {
  id: string;
  name: string;
  mimeType: string;
  size: number;
  kind: 'image' | 'audio' | 'document' | 'text';
  dataBase64: string;
  textContent?: string;
  previewUrl?: string;
  imageAnalysis?: ImageAnalysis;
}

export interface GeneratedFile {
  id: string;
  name: string;
  mimeType: string;
  content: string;
  createdAt: number;
}

export interface CitationSource {
  title?: string;
  url: string;
}

export interface MessageItem {
  id: string;
  conversationId: string;
  role: 'user' | 'assistant';
  content: string;
  model: string;
  mode: RuntimeMode;
  thinkingSummary?: string;
  citations?: CitationSource[];
  attachments?: Array<{ name: string; mimeType: string; kind: Attachment['kind']; size: number }>;
  generatedFiles?: GeneratedFile[];
  visualSvg?: { title: string; svg: string; description: string; css?: string };
  audioDataUrl?: string;
  tokens: {
    input: number;
    output: number;
    thinking: number;
    total: number;
  };
  costUsd: number;
  latencyMs: number;
  createdAt: number;
}

export interface ConversationMeta {
  id: string;
  ownerId?: string;
  title: string;
  mode: RuntimeMode;
  thinkingLevel: ThinkingLevel;
  model: string;
  messageCount: number;
  tokenCount: number;
  createdAt: number;
  updatedAt: number;
}

export interface MemoryEntry {
  id: string;
  ownerId?: string;
  title: string;
  content: string;
  category: 'fact' | 'preference' | 'document' | 'code' | 'contact' | 'email';
  sourceType: 'manual' | 'chat' | 'file' | 'workspace';
  tokenEstimate: number;
  createdAt: number;
  updatedAt: number;
}

export interface ApiKeyItem {
  id: string;
  ownerId: string;
  name: string;
  keyPrefix: string;
  keyHash: string;
  rpmLimit: number;
  tpmLimit: number;
  dailyTokenLimit: number;
  totalRequests: number;
  totalTokens: number;
  status: 'active' | 'revoked';
  createdAt: number;
  updatedAt: number;
}

export interface UsageLogItem {
  id: string;
  ownerId: string;
  source: 'chat' | 'api' | 'sandbox' | 'audio' | 'image' | 'local';
  keyPrefix?: string;
  model: string;
  inputTokens: number;
  outputTokens: number;
  thinkingTokens: number;
  totalTokens: number;
  costUsd: number;
  latencyMs: number;
  status: 'ok' | 'rate_limited' | 'error';
  createdAt: number;
}

export interface TransactionItem {
  id: string;
  ownerId: string;
  reference: string;
  amountNgn: number;
  amountUsd: number;
  currency: 'NGN' | 'USD';
  planId: PlanId | 'topup';
  tokensCredited: number;
  status: 'pending' | 'success' | 'failed';
  channel: string;
  description: string;
  createdAt: number;
  updatedAt: number;
}

export interface UserProfileData {
  uid: string;
  email: string;
  displayName: string;
  photoURL?: string;
  planId: PlanId;
  monthlyTokenLimit: number;
  tokensUsed: number;
  creditBalanceUsd: number;
}

export interface SourceReleaseItem {
  id: string;
  ownerId: string;
  version: string;
  license: string;
  runtime: string;
  notes: string;
  fileCount: number;
  isPublic: boolean;
  createdAt: number;
}

export interface RiaBrainManifest {
  version: string;
  architecture: string;
  epochs: number;
  finalLoss: number;
  lossHistory: number[];
  vocabSize: number;
  parameterCount: number;
  ngramCount: number;
  qaCount: number;
  shardCount: number;
  trainedBy: string;
  isPublic: boolean;
  notes: string;
  weightsUrl?: string;
  storageBackend?: 'firestore-shards' | 'firebase-storage' | 'cloudflare-r2' | 'supabase' | 'github-release' | 'huggingface' | 'custom-url';
  offlineDownloadable?: boolean;
  updatedAt: number;
}

export interface RiaTrainingSample {
  id: string;
  ownerId: string;
  kind: 'qa' | 'document' | 'dialog' | 'code';
  prompt: string;
  response: string;
  intent: string;
  source: 'admin' | 'usage' | 'starter';
  createdAt: number;
  updatedAt: number;
}

export interface LearningQueueItem {
  id: string;
  submittedBy: string;
  prompt: string;
  response: string;
  feedback: 'positive' | 'correction' | 'usage' | 'unknown';
  status: 'pending' | 'approved' | 'rejected';
  createdAt: number;
  updatedAt: number;
}

export interface DownloadedModelMeta {
  version: string;
  architecture: string;
  sizeBytes: number;
  parameterCount: number;
  qaCount: number;
  vocabSize: number;
  pictureCount?: number;
  downloadedAt: number;
}

export interface RiaPictureSample {
  id: string;
  ownerId: string;
  title: string;
  tags: string;
  svg: string;
  css: string;
  description: string;
  isPublic: boolean;
  createdAt: number;
  updatedAt: number;
}

export interface PendingInsightItem {
  id: string;
  prompt: string;
  response: string;
  label: string;
  sharedTopics: string[];
  score: number;
  modality?: 'text' | 'image';
  createdAt: number;
}

export interface PendingWebHitItem {
  id: string;
  query: string;
  title: string;
  snippet: string;
  url: string;
  source: 'duckduckgo' | 'wikipedia';
  createdAt: number;
}
