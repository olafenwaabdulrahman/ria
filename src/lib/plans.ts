import type { PlanId } from './types';

export interface PlanDefinition {
  id: PlanId;
  name: string;
  audience: string;
  monthlyNgn: number;
  monthlyUsd: number;
  monthlyTokenLimit: number;
  defaultRpm: number;
  defaultTpm: number;
  maxApiKeys: number;
  highlights: string[];
}

export const PLANS: PlanDefinition[] = [
  {
    id: 'starter',
    name: 'Starter',
    audience: 'For individual builders',
    monthlyNgn: 0,
    monthlyUsd: 0,
    monthlyTokenLimit: 250_000,
    defaultRpm: 20,
    defaultTpm: 40_000,
    maxApiKeys: 3,
    highlights: [
      '250k cloud tokens per month',
      'Unlimited offline WASM inference',
      'IndexedDB memory & file storage',
      'Up to 3 developer API keys',
    ],
  },
  {
    id: 'developer',
    name: 'Developer',
    audience: 'For shipping products',
    monthlyNgn: 18_500,
    monthlyUsd: 12,
    monthlyTokenLimit: 5_000_000,
    defaultRpm: 120,
    defaultTpm: 250_000,
    maxApiKeys: 20,
    highlights: [
      '5M cloud tokens per month',
      'Web search grounding & TTS audio',
      'Custom per-key RPM/TPM quotas',
      'Real-time Paystack usage ledger',
    ],
  },
  {
    id: 'scale',
    name: 'Scale',
    audience: 'For growing teams',
    monthlyNgn: 75_000,
    monthlyUsd: 49,
    monthlyTokenLimit: 30_000_000,
    defaultRpm: 500,
    defaultTpm: 1_000_000,
    maxApiKeys: 100,
    highlights: [
      '30M cloud tokens per month',
      'Priority multi-modal throughput',
      'High-volume REST & SDK access',
      'Workspace Gmail & Drive sync',
    ],
  },
  {
    id: 'enterprise',
    name: 'Enterprise',
    audience: 'For dedicated deployments',
    monthlyNgn: 290_000,
    monthlyUsd: 189,
    monthlyTokenLimit: 150_000_000,
    defaultRpm: 2_000,
    defaultTpm: 5_000_000,
    maxApiKeys: 500,
    highlights: [
      '150M cloud tokens per month',
      'Self-hosted Firebase source bundle',
      'Custom SLA & billing invoicing',
      'Dedicated rate-limit isolation',
    ],
  },
];

export const TOPUP_PACKS = [
  { id: 'pack-1m', label: '1M Tokens', tokens: 1_000_000, amountNgn: 4_500, amountUsd: 3 },
  { id: 'pack-5m', label: '5M Tokens', tokens: 5_000_000, amountNgn: 19_500, amountUsd: 13 },
  { id: 'pack-20m', label: '20M Tokens', tokens: 20_000_000, amountNgn: 68_000, amountUsd: 45 },
];

export const MODEL_PRICING_PER_1M: Record<string, { inputUsd: number; outputUsd: number; thinkingUsd: number }> = {
  'ria-core': { inputUsd: 0.08, outputUsd: 0.16, thinkingUsd: 0.05 },
  'ria-core-untrained': { inputUsd: 0, outputUsd: 0, thinkingUsd: 0 },
  'ria-wasm-local': { inputUsd: 0, outputUsd: 0, thinkingUsd: 0 },
  'gemini-helium': { inputUsd: 0.35, outputUsd: 1.4, thinkingUsd: 1.0 },
  'gemini-3.5-flash-lite': { inputUsd: 0.1, outputUsd: 0.4, thinkingUsd: 0.25 },
  'gemini-3.5-transcribe': { inputUsd: 0.5, outputUsd: 0.8, thinkingUsd: 0 },
  'gemini-3.8-flash-lite-tts': { inputUsd: 0.4, outputUsd: 1.6, thinkingUsd: 0 },
};

export function estimateTokenCount(text: string): number {
  if (!text) return 0;
  return Math.max(1, Math.ceil(text.length / 4));
}

export function calculateCostUsd(
  model: string,
  inputTokens: number,
  outputTokens: number,
  thinkingTokens: number
): number {
  const rate = MODEL_PRICING_PER_1M[model] ?? MODEL_PRICING_PER_1M['gemini-helium'];
  const cost =
    (inputTokens / 1_000_000) * rate.inputUsd +
    (outputTokens / 1_000_000) * rate.outputUsd +
    (thinkingTokens / 1_000_000) * rate.thinkingUsd;
  return Number(cost.toFixed(6));
}

export const NGN_PER_USD = 1550;
