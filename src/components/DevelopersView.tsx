import React, { useMemo, useState } from 'react';
import {
  Area,
  AreaChart,
  Bar,
  BarChart,
  CartesianGrid,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts';
import { Ban, Check, Copy, KeyRound, Play, Plus } from 'lucide-react';
import type { ApiKeyItem, UsageLogItem } from '../lib/types';

interface DevelopersViewProps {
  apiKeys: ApiKeyItem[];
  usageLogs: UsageLogItem[];
  isSignedIn: boolean;
  onCreateKey: (opts: { name: string; rpmLimit: number; tpmLimit: number; dailyTokenLimit: number }) => Promise<string | null>;
  onUpdateKeyLimits: (key: ApiKeyItem, limits: { rpmLimit: number; tpmLimit: number; dailyTokenLimit: number }) => Promise<void>;
  onRevokeKey: (key: ApiKeyItem) => Promise<void>;
  onRecordSandboxUsage: (entry: {
    keyPrefix: string;
    model: string;
    inputTokens: number;
    outputTokens: number;
    totalTokens: number;
    costUsd: number;
    latencyMs: number;
    status: 'ok' | 'rate_limited' | 'error';
  }) => Promise<void>;
}

export function DevelopersView({
  apiKeys,
  usageLogs,
  isSignedIn,
  onCreateKey,
  onUpdateKeyLimits,
  onRevokeKey,
  onRecordSandboxUsage,
}: DevelopersViewProps) {
  const [subTab, setSubTab] = useState<'keys' | 'sandbox' | 'docs'>('keys');
  const [name, setName] = useState('');
  const [rpmLimit, setRpmLimit] = useState(60);
  const [tpmLimit, setTpmLimit] = useState(120000);
  const [dailyTokenLimit, setDailyTokenLimit] = useState(1000000);
  const [createdSecret, setCreatedSecret] = useState<string | null>(null);
  const [copiedId, setCopiedId] = useState<string | null>(null);
  const [creating, setCreating] = useState(false);
  const [keyNotice, setKeyNotice] = useState<string | null>(null);

  // Sandbox state
  const [sandboxKey, setSandboxKey] = useState('');
  const [sandboxModel, setSandboxModel] = useState('ria-core');
  const [sandboxThinking, setSandboxThinking] = useState<'minimal' | 'low' | 'medium' | 'high'>('low');
  const [sandboxPrompt, setSandboxPrompt] = useState('Summarize the key benefit of WebAssembly in one concise paragraph.');
  const [sandboxSearch, setSandboxSearch] = useState(false);
  const [sandboxRunning, setSandboxRunning] = useState(false);
  const [sandboxResponse, setSandboxResponse] = useState<{ status: number; body: string; latencyMs: number } | null>(null);

  const [editingKeyId, setEditingKeyId] = useState<string | null>(null);
  const [editRpm, setEditRpm] = useState(60);
  const [editTpm, setEditTpm] = useState(120000);
  const [editDaily, setEditDaily] = useState(1000000);

  const copyText = (text: string, id: string) => {
    navigator.clipboard?.writeText(text);
    setCopiedId(id);
    setTimeout(() => setCopiedId(null), 1600);
  };

  const handleCreate = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!name.trim()) return;
    setCreating(true);
    setKeyNotice(null);
    try {
      const secret = await onCreateKey({
        name: name.trim(),
        rpmLimit: Math.max(1, Number(rpmLimit) || 60),
        tpmLimit: Math.max(100, Number(tpmLimit) || 120000),
        dailyTokenLimit: Math.max(1000, Number(dailyTokenLimit) || 1000000),
      });
      if (secret) {
        setCreatedSecret(secret);
        setSandboxKey(secret);
      }
      setName('');
    } catch (err) {
      setKeyNotice(err instanceof Error ? err.message : 'Unable to create API key.');
    } finally {
      setCreating(false);
    }
  };

  const handleRunSandbox = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!sandboxKey.trim() || !sandboxPrompt.trim()) return;
    setSandboxRunning(true);
    const start = Date.now();
    try {
      const res = await fetch('/api/v1/chat/completions', {
        method: 'POST',
        headers: {
          'Content-Type': 'application/json',
          Authorization: `Bearer ${sandboxKey.trim()}`,
        },
        body: JSON.stringify({
          model: sandboxModel,
          thinking_level: sandboxThinking,
          web_search: sandboxSearch,
          messages: [{ role: 'user', content: sandboxPrompt.trim() }],
        }),
      });
      const json = (await res.json()) as {
        usage?: { prompt_tokens?: number; completion_tokens?: number; total_tokens?: number };
        ria_meta?: { key_prefix?: string; upstream_model?: string; cost_usd?: number; latency_ms?: number };
      };
      const latencyMs = Date.now() - start;
      setSandboxResponse({ status: res.status, body: JSON.stringify(json, null, 2), latencyMs });
      await onRecordSandboxUsage({
        keyPrefix: json.ria_meta?.key_prefix || sandboxKey.trim().slice(0, 16),
        model: json.ria_meta?.upstream_model || sandboxModel,
        inputTokens: json.usage?.prompt_tokens || 0,
        outputTokens: json.usage?.completion_tokens || 0,
        totalTokens: json.usage?.total_tokens || 0,
        costUsd: json.ria_meta?.cost_usd || 0,
        latencyMs: json.ria_meta?.latency_ms || latencyMs,
        status: res.ok ? 'ok' : res.status === 429 ? 'rate_limited' : 'error',
      });
    } catch (err) {
      setSandboxResponse({
        status: 0,
        body: JSON.stringify({ error: err instanceof Error ? err.message : 'Network error' }, null, 2),
        latencyMs: Date.now() - start,
      });
    } finally {
      setSandboxRunning(false);
    }
  };

  const chartData = useMemo(() => {
    const recent = [...usageLogs].slice(0, 14).reverse();
    return recent.map((l, idx) => ({
      label: `#${idx + 1}`,
      tokens: l.totalTokens,
      latencyMs: l.latencyMs,
      ok: l.status === 'ok' ? 1 : 0,
      errors: l.status === 'ok' ? 0 : 1,
      source: l.source,
    }));
  }, [usageLogs]);

  const perfStats = useMemo(() => {
    if (usageLogs.length === 0) {
      return { total: 0, errorRate: 0, p50: 0, p95: 0, avgLatency: 0 };
    }
    const latencies = usageLogs.map((l) => l.latencyMs).sort((a, b) => a - b);
    const errors = usageLogs.filter((l) => l.status !== 'ok').length;
    const p50 = latencies[Math.floor(latencies.length * 0.5)] || 0;
    const p95 = latencies[Math.min(latencies.length - 1, Math.floor(latencies.length * 0.95))] || 0;
    const avgLatency = Math.round(latencies.reduce((s, v) => s + v, 0) / latencies.length);
    return {
      total: usageLogs.length,
      errorRate: (errors / usageLogs.length) * 100,
      p50,
      p95,
      avgLatency,
    };
  }, [usageLogs]);

  const baseUrl = typeof window !== 'undefined' ? window.location.origin : 'https://your-ria-deployment.web.app';
  const curlSnippet = `curl -X POST ${baseUrl}/api/v1/chat/completions \\
  -H "Authorization: Bearer ${sandboxKey || 'ria_live_YOUR_API_KEY'}" \\
  -H "Content-Type: application/json" \\
  -d '{
    "model": "ria-core",
    "messages": [{ "role": "user", "content": "Who are you?" }]
  }'`;

  const tsSnippet = `const res = await fetch("${baseUrl}/api/v1/chat/completions", {
  method: "POST",
  headers: {
    "Content-Type": "application/json",
    "Authorization": "Bearer ${sandboxKey || 'ria_live_YOUR_API_KEY'}",
  },
  body: JSON.stringify({
    model: "ria-core",
    messages: [{ role: "user", content: "What can you do?" }],
  }),
});
const data = await res.json();
console.log(data.choices[0].message.content);`;

  return (
    <div className="max-w-6xl mx-auto px-6 py-8 space-y-6">
      <div className="flex flex-wrap items-end justify-between gap-4 border-b border-slate-200 dark:border-slate-800 pb-5">
        <div>
          <h1 className="font-display text-2xl font-semibold text-slate-900 dark:text-white">
            Developer API Platform
          </h1>
          <p className="text-sm text-slate-600 dark:text-slate-400 mt-1">
            Generate SHA-256 hashed API keys, configure rate limits, inspect analytics, and test endpoints live.
          </p>
        </div>

        <div className="inline-flex items-center p-1 rounded-lg bg-slate-200/70 dark:bg-slate-800 gap-1">
          {([
            ['keys', 'API Keys & Analytics'],
            ['sandbox', 'Interactive Sandbox'],
            ['docs', 'Documentation'],
          ] as const).map(([id, label]) => (
            <button
              key={id}
              type="button"
              onClick={() => setSubTab(id)}
              className={`px-3.5 py-1.5 text-xs font-medium rounded-md transition-colors whitespace-nowrap ${
                subTab === id
                  ? 'bg-white dark:bg-slate-900 text-slate-900 dark:text-white shadow-xs'
                  : 'text-slate-600 dark:text-slate-400 hover:text-slate-900 dark:hover:text-white'
              }`}
            >
              {label}
            </button>
          ))}
        </div>
      </div>

      {!isSignedIn && (
        <div className="px-4 py-3 text-xs text-amber-800 dark:text-amber-300 bg-amber-50 dark:bg-amber-950/40 border border-amber-200 dark:border-amber-800 rounded-lg">
          Sign in with your email account to persist developer API keys and usage analytics in Firestore.
        </div>
      )}

      <div className="px-4 py-2.5 text-xs text-emerald-800 dark:text-emerald-300 bg-emerald-50 dark:bg-emerald-950/40 border border-emerald-200 dark:border-emerald-800 rounded-lg">
        API key generation and <span className="font-mono">ria-core</span> API requests are currently free while billing is deferred for a later release.
      </div>

      {subTab === 'keys' && (
        <div className="space-y-6">
          {/* Key creation form */}
          <form
            onSubmit={handleCreate}
            className="bg-white dark:bg-[#111827] border border-slate-200 dark:border-slate-800 rounded-xl p-5 space-y-4"
          >
            <h2 className="font-display text-base font-semibold text-slate-900 dark:text-white">
              Create new API key
            </h2>
            <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-5 gap-3">
              <div className="lg:col-span-2">
                <label className="block text-xs text-slate-500 mb-1">Key name</label>
                <input
                  value={name}
                  onChange={(e) => setName(e.target.value)}
                  required
                  placeholder="Production Web App"
                  className="w-full h-9 px-3 text-sm bg-slate-50 dark:bg-slate-950 border border-slate-200 dark:border-slate-700 rounded-lg text-slate-900 dark:text-slate-100"
                />
              </div>
              <div>
                <label className="block text-xs text-slate-500 mb-1">RPM limit</label>
                <input
                  type="number"
                  min={1}
                  max={10000}
                  value={rpmLimit}
                  onChange={(e) => setRpmLimit(Number(e.target.value))}
                  className="w-full h-9 px-3 text-sm bg-slate-50 dark:bg-slate-950 border border-slate-200 dark:border-slate-700 rounded-lg tabular-nums text-slate-900 dark:text-slate-100"
                />
              </div>
              <div>
                <label className="block text-xs text-slate-500 mb-1">TPM limit</label>
                <input
                  type="number"
                  min={100}
                  max={10000000}
                  value={tpmLimit}
                  onChange={(e) => setTpmLimit(Number(e.target.value))}
                  className="w-full h-9 px-3 text-sm bg-slate-50 dark:bg-slate-950 border border-slate-200 dark:border-slate-700 rounded-lg tabular-nums text-slate-900 dark:text-slate-100"
                />
              </div>
              <div>
                <label className="block text-xs text-slate-500 mb-1">Daily tokens</label>
                <input
                  type="number"
                  min={1000}
                  max={500000000}
                  value={dailyTokenLimit}
                  onChange={(e) => setDailyTokenLimit(Number(e.target.value))}
                  className="w-full h-9 px-3 text-sm bg-slate-50 dark:bg-slate-950 border border-slate-200 dark:border-slate-700 rounded-lg tabular-nums text-slate-900 dark:text-slate-100"
                />
              </div>
            </div>
            <div className="flex justify-end">
              <button
                type="submit"
                disabled={creating || !isSignedIn}
                className="h-9 px-4 inline-flex items-center gap-1.5 text-xs font-medium bg-blue-600 hover:bg-blue-700 text-white rounded-lg disabled:opacity-50"
              >
                <Plus className="w-3.5 h-3.5" />
                {creating ? 'Generating...' : 'Generate API key'}
              </button>
            </div>
          </form>

          {keyNotice && (
            <div className="px-4 py-3 text-xs text-rose-800 dark:text-rose-200 bg-rose-50 dark:bg-rose-950/40 border border-rose-200 dark:border-rose-800 rounded-xl">
              {keyNotice}
            </div>
          )}

          {createdSecret && (
            <div className="bg-emerald-50 dark:bg-emerald-950/30 border border-emerald-200 dark:border-emerald-800 rounded-xl p-4 space-y-2">
              <div className="flex items-center justify-between gap-3">
                <span className="text-xs font-semibold text-emerald-800 dark:text-emerald-300">
                  Copy your new secret key now — only its SHA-256 hash is stored.
                </span>
                <button
                  type="button"
                  onClick={() => copyText(createdSecret, 'new-key')}
                  className="inline-flex items-center gap-1 text-xs font-medium text-emerald-700 dark:text-emerald-300 hover:underline"
                >
                  {copiedId === 'new-key' ? <Check className="w-3.5 h-3.5" /> : <Copy className="w-3.5 h-3.5" />}
                  {copiedId === 'new-key' ? 'Copied' : 'Copy key'}
                </button>
              </div>
              <code className="block text-xs font-mono bg-white dark:bg-slate-950 border border-emerald-200 dark:border-emerald-800 rounded-lg px-3 py-2 break-all text-slate-900 dark:text-slate-100">
                {createdSecret}
              </code>
            </div>
          )}

          {/* Keys table */}
          <div className="bg-white dark:bg-[#111827] border border-slate-200 dark:border-slate-800 rounded-xl overflow-x-auto">
            {apiKeys.length === 0 ? (
              <div className="p-10 text-center space-y-2">
                <KeyRound className="w-6 h-6 text-slate-400 mx-auto" />
                <p className="text-sm text-slate-500">No developer API keys issued yet.</p>
              </div>
            ) : (
              <table className="w-full text-sm">
                <thead>
                  <tr className="border-b border-slate-200 dark:border-slate-800 text-xs text-slate-500 text-left">
                    <th className="px-4 py-3 font-medium">Name</th>
                    <th className="px-4 py-3 font-medium">Prefix</th>
                    <th className="px-4 py-3 font-medium text-right">RPM / TPM</th>
                    <th className="px-4 py-3 font-medium text-right">Daily Limit</th>
                    <th className="px-4 py-3 font-medium text-right">Usage</th>
                    <th className="px-4 py-3 font-medium">State</th>
                    <th className="px-4 py-3 font-medium text-right">Actions</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-slate-100 dark:divide-slate-800">
                  {apiKeys.map((k) => (
                    <tr key={k.id} className="hover:bg-slate-50/70 dark:hover:bg-slate-800/30">
                      <td className="px-4 py-3 font-medium text-slate-900 dark:text-white">{k.name}</td>
                      <td className="px-4 py-3 font-mono text-xs text-slate-500">{k.keyPrefix}…</td>
                      <td className="px-4 py-3 text-right tabular-nums text-xs text-slate-600 dark:text-slate-300">
                        {editingKeyId === k.id ? (
                          <div className="inline-flex gap-1">
                            <input
                              type="number"
                              value={editRpm}
                              onChange={(e) => setEditRpm(Number(e.target.value))}
                              className="w-16 h-7 px-1.5 text-xs border border-slate-300 dark:border-slate-600 rounded bg-white dark:bg-slate-900"
                            />
                            <input
                              type="number"
                              value={editTpm}
                              onChange={(e) => setEditTpm(Number(e.target.value))}
                              className="w-20 h-7 px-1.5 text-xs border border-slate-300 dark:border-slate-600 rounded bg-white dark:bg-slate-900"
                            />
                          </div>
                        ) : (
                          `${k.rpmLimit} / ${k.tpmLimit.toLocaleString()}`
                        )}
                      </td>
                      <td className="px-4 py-3 text-right tabular-nums text-xs text-slate-600 dark:text-slate-300">
                        {editingKeyId === k.id ? (
                          <input
                            type="number"
                            value={editDaily}
                            onChange={(e) => setEditDaily(Number(e.target.value))}
                            className="w-24 h-7 px-1.5 text-xs border border-slate-300 dark:border-slate-600 rounded bg-white dark:bg-slate-900"
                          />
                        ) : (
                          k.dailyTokenLimit.toLocaleString()
                        )}
                      </td>
                      <td className="px-4 py-3 text-right tabular-nums whitespace-nowrap text-xs text-slate-600 dark:text-slate-300">
                        {k.totalRequests} req · {k.totalTokens.toLocaleString()} tok
                      </td>
                      <td className="px-4 py-3 text-xs font-medium">
                        <span className={k.status === 'active' ? 'text-emerald-600 dark:text-emerald-400' : 'text-slate-400'}>
                          {k.status === 'active' ? 'Active' : 'Revoked'}
                        </span>
                      </td>
                      <td className="px-4 py-3 text-right whitespace-nowrap space-x-2 text-xs">
                        {k.status === 'active' && editingKeyId === k.id ? (
                          <button
                            type="button"
                            onClick={async () => {
                              setKeyNotice(null);
                              try {
                                await onUpdateKeyLimits(k, {
                                  rpmLimit: editRpm,
                                  tpmLimit: editTpm,
                                  dailyTokenLimit: editDaily,
                                });
                                setEditingKeyId(null);
                              } catch (err) {
                                setKeyNotice(err instanceof Error ? err.message : 'Unable to update API key limits.');
                              }
                            }}
                            className="text-blue-600 dark:text-blue-400 font-medium hover:underline"
                          >
                            Save
                          </button>
                        ) : k.status === 'active' ? (
                          <button
                            type="button"
                            onClick={() => {
                              setEditingKeyId(k.id);
                              setEditRpm(k.rpmLimit);
                              setEditTpm(k.tpmLimit);
                              setEditDaily(k.dailyTokenLimit);
                            }}
                            className="text-slate-600 dark:text-slate-300 hover:text-blue-600"
                          >
                            Edit limits
                          </button>
                        ) : null}
                        {k.status === 'active' && (
                          <button
                            type="button"
                            onClick={async () => {
                              setKeyNotice(null);
                              try {
                                await onRevokeKey(k);
                              } catch (err) {
                                setKeyNotice(err instanceof Error ? err.message : 'Unable to revoke API key.');
                              }
                            }}
                            className="inline-flex items-center gap-1 text-rose-600 dark:text-rose-400 hover:underline"
                          >
                            <Ban className="w-3 h-3" />
                            Revoke
                          </button>
                        )}
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            )}
          </div>

          {/* Usage & Reliability Analytics */}
          <div className="grid grid-cols-2 lg:grid-cols-4 gap-4">
            <div className="bg-white dark:bg-[#111827] border border-slate-200 dark:border-slate-800 rounded-xl p-4 space-y-1">
              <div className="text-xs text-slate-500">Tracked requests</div>
              <div className="font-display text-xl font-semibold text-slate-900 dark:text-white tabular-nums">
                {perfStats.total}
              </div>
              <div className="text-[11px] text-slate-500">Recent window</div>
            </div>
            <div className="bg-white dark:bg-[#111827] border border-slate-200 dark:border-slate-800 rounded-xl p-4 space-y-1">
              <div className="text-xs text-slate-500">Median latency (p50)</div>
              <div className="font-display text-xl font-semibold text-slate-900 dark:text-white tabular-nums">
                {perfStats.p50} ms
              </div>
              <div className="text-[11px] text-slate-500 tabular-nums">avg {perfStats.avgLatency} ms</div>
            </div>
            <div className="bg-white dark:bg-[#111827] border border-slate-200 dark:border-slate-800 rounded-xl p-4 space-y-1">
              <div className="text-xs text-slate-500">Tail latency (p95)</div>
              <div className="font-display text-xl font-semibold text-slate-900 dark:text-white tabular-nums">
                {perfStats.p95} ms
              </div>
              <div className="text-[11px] text-slate-500">Slowest 5% threshold</div>
            </div>
            <div className="bg-white dark:bg-[#111827] border border-slate-200 dark:border-slate-800 rounded-xl p-4 space-y-1">
              <div className="text-xs text-slate-500">Error / limit rate</div>
              <div
                className={`font-display text-xl font-semibold tabular-nums ${
                  perfStats.errorRate > 5
                    ? 'text-rose-600 dark:text-rose-400'
                    : 'text-emerald-600 dark:text-emerald-400'
                }`}
              >
                {perfStats.errorRate.toFixed(1)}%
              </div>
              <div className="text-[11px] text-slate-500">HTTP errors &amp; 429s</div>
            </div>
          </div>

          <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
            <div className="bg-white dark:bg-[#111827] border border-slate-200 dark:border-slate-800 rounded-xl p-5 space-y-3">
              <h2 className="font-display text-base font-semibold text-slate-900 dark:text-white">
                Recent token throughput
              </h2>
              {chartData.length === 0 ? (
                <div className="h-48 flex items-center justify-center text-sm text-slate-500">
                  Token metrics will chart automatically once requests are logged.
                </div>
              ) : (
                <div className="h-56 w-full">
                  <ResponsiveContainer width="100%" height="100%">
                    <BarChart data={chartData}>
                      <CartesianGrid strokeDasharray="3 3" stroke="rgba(148,163,184,0.2)" />
                      <XAxis dataKey="label" tick={{ fontSize: 11, fill: '#64748b' }} />
                      <YAxis tick={{ fontSize: 11, fill: '#64748b' }} />
                      <Tooltip
                        contentStyle={{
                          backgroundColor: '#0f172a',
                          border: 'none',
                          borderRadius: '8px',
                          color: '#f8fafc',
                          fontSize: '12px',
                        }}
                      />
                      <Bar dataKey="tokens" fill="#2563eb" radius={[4, 4, 0, 0]} />
                    </BarChart>
                  </ResponsiveContainer>
                </div>
              )}
            </div>

            <div className="bg-white dark:bg-[#111827] border border-slate-200 dark:border-slate-800 rounded-xl p-5 space-y-3">
              <div className="flex items-center justify-between gap-2">
                <h2 className="font-display text-base font-semibold text-slate-900 dark:text-white">
                  Request latency (ms)
                </h2>
                <span className="text-[11px] text-slate-500">OK vs Error</span>
              </div>
              {chartData.length === 0 ? (
                <div className="h-48 flex items-center justify-center text-sm text-slate-500">
                  Latency &amp; reliability will chart automatically once requests are logged.
                </div>
              ) : (
                <div className="h-56 w-full">
                  <ResponsiveContainer width="100%" height="100%">
                    <AreaChart data={chartData}>
                      <CartesianGrid strokeDasharray="3 3" stroke="rgba(148,163,184,0.2)" />
                      <XAxis dataKey="label" tick={{ fontSize: 11, fill: '#64748b' }} />
                      <YAxis tick={{ fontSize: 11, fill: '#64748b' }} unit="ms" />
                      <Tooltip
                        contentStyle={{
                          backgroundColor: '#0f172a',
                          border: 'none',
                          borderRadius: '8px',
                          color: '#f8fafc',
                          fontSize: '12px',
                        }}
                      />
                      <Area type="monotone" dataKey="latencyMs" stroke="#10b981" fill="#10b981" fillOpacity={0.2} strokeWidth={2} />
                    </AreaChart>
                  </ResponsiveContainer>
                </div>
              )}
            </div>
          </div>

          {chartData.length > 0 && (
            <div className="bg-white dark:bg-[#111827] border border-slate-200 dark:border-slate-800 rounded-xl p-5 space-y-3">
              <h2 className="font-display text-base font-semibold text-slate-900 dark:text-white">
                Success vs errors per recent request
              </h2>
              <div className="h-40 w-full">
                <ResponsiveContainer width="100%" height="100%">
                  <BarChart data={chartData}>
                    <CartesianGrid strokeDasharray="3 3" stroke="rgba(148,163,184,0.2)" />
                    <XAxis dataKey="label" tick={{ fontSize: 11, fill: '#64748b' }} />
                    <YAxis allowDecimals={false} tick={{ fontSize: 11, fill: '#64748b' }} />
                    <Tooltip
                      contentStyle={{
                        backgroundColor: '#0f172a',
                        border: 'none',
                        borderRadius: '8px',
                        color: '#f8fafc',
                        fontSize: '12px',
                      }}
                    />
                    <Bar dataKey="ok" stackId="a" fill="#10b981" radius={[0, 0, 0, 0]} name="OK" />
                    <Bar dataKey="errors" stackId="a" fill="#ef4444" radius={[4, 4, 0, 0]} name="Error / 429" />
                  </BarChart>
                </ResponsiveContainer>
              </div>
            </div>
          )}
        </div>
      )}

      {subTab === 'sandbox' && (
        <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
          <form
            onSubmit={handleRunSandbox}
            className="bg-white dark:bg-[#111827] border border-slate-200 dark:border-slate-800 rounded-xl p-5 space-y-4"
          >
            <h2 className="font-display text-base font-semibold text-slate-900 dark:text-white">
              POST /api/v1/chat/completions
            </h2>
            <div>
              <label className="block text-xs text-slate-500 mb-1">Bearer API key</label>
              <input
                type="password"
                value={sandboxKey}
                onChange={(e) => setSandboxKey(e.target.value)}
                required
                placeholder="ria_live_..."
                className="w-full h-9 px-3 text-xs font-mono bg-slate-50 dark:bg-slate-950 border border-slate-200 dark:border-slate-700 rounded-lg text-slate-900 dark:text-slate-100"
              />
            </div>
            <div className="grid grid-cols-2 gap-3">
              <div>
                <label className="block text-xs text-slate-500 mb-1">Model</label>
                <select
                  value={sandboxModel}
                  onChange={(e) => setSandboxModel(e.target.value)}
                  className="w-full h-9 px-2.5 text-xs bg-slate-50 dark:bg-slate-950 border border-slate-200 dark:border-slate-700 rounded-lg text-slate-900 dark:text-slate-100"
                >
                  <option value="ria-core">ria-core (own brain)</option>
                  <option value="ria-1-fast">ria-1-fast (optional web)</option>
                  <option value="ria-1-lite">ria-1-lite (optional lite)</option>
                </select>
              </div>
              <div>
                <label className="block text-xs text-slate-500 mb-1">Thinking level</label>
                <select
                  value={sandboxThinking}
                  onChange={(e) => setSandboxThinking(e.target.value as 'minimal' | 'low' | 'medium' | 'high')}
                  className="w-full h-9 px-2.5 text-xs bg-slate-50 dark:bg-slate-950 border border-slate-200 dark:border-slate-700 rounded-lg text-slate-900 dark:text-slate-100"
                >
                  <option value="minimal">minimal</option>
                  <option value="low">low</option>
                  <option value="medium">medium</option>
                  <option value="high">high</option>
                </select>
              </div>
            </div>
            <label className="flex items-center gap-2 text-xs text-slate-600 dark:text-slate-300">
              <input
                type="checkbox"
                checked={sandboxSearch}
                onChange={(e) => setSandboxSearch(e.target.checked)}
                className="rounded border-slate-300"
              />
              Enable native Web Search (DuckDuckGo &amp; Wikipedia)
            </label>
            <div>
              <label className="block text-xs text-slate-500 mb-1">Prompt</label>
              <textarea
                rows={4}
                value={sandboxPrompt}
                onChange={(e) => setSandboxPrompt(e.target.value)}
                required
                className="w-full px-3 py-2 text-sm bg-slate-50 dark:bg-slate-950 border border-slate-200 dark:border-slate-700 rounded-lg text-slate-900 dark:text-slate-100"
              />
            </div>
            <button
              type="submit"
              disabled={sandboxRunning}
              className="h-9 px-4 inline-flex items-center gap-1.5 text-xs font-medium bg-blue-600 hover:bg-blue-700 text-white rounded-lg disabled:opacity-60"
            >
              <Play className="w-3.5 h-3.5" />
              {sandboxRunning ? 'Executing...' : 'Send test request'}
            </button>
          </form>

          <div className="bg-slate-950 border border-slate-800 rounded-xl p-5 flex flex-col gap-3">
            <div className="flex items-center justify-between text-xs text-slate-400 tabular-nums">
              <span>Response inspector</span>
              {sandboxResponse && (
                <span>
                  HTTP {sandboxResponse.status} · {sandboxResponse.latencyMs} ms
                </span>
              )}
            </div>
            <pre className="flex-1 text-xs font-mono text-slate-200 overflow-auto max-h-[380px] whitespace-pre-wrap">
              {sandboxResponse
                ? sandboxResponse.body
                : 'Generate an API key in the API Keys tab, paste it on the left, and send a live request.'}
            </pre>
          </div>
        </div>
      )}

      {subTab === 'docs' && (
        <div className="space-y-6">
          <div className="bg-white dark:bg-[#111827] border border-slate-200 dark:border-slate-800 rounded-xl p-5 space-y-3">
            <h2 className="font-display text-base font-semibold text-slate-900 dark:text-white">
              Authentication & Rate Limits
            </h2>
            <p className="text-sm text-slate-600 dark:text-slate-400 leading-relaxed">
              Authenticate every request with <code className="font-mono text-xs bg-slate-100 dark:bg-slate-800 px-1.5 py-0.5 rounded">Authorization: Bearer ria_live_...</code>. Keys are hashed client-side using SHA-256 before persistence — plaintext keys are never saved to Firestore. Sliding-window rate limits enforce per-key RPM and TPM caps and return HTTP <code className="font-mono text-xs">429</code> when exceeded.
            </p>
          </div>

          <div className="bg-white dark:bg-[#111827] border border-slate-200 dark:border-slate-800 rounded-xl p-5 space-y-3">
            <div className="flex items-center justify-between">
              <h3 className="font-display text-sm font-semibold text-slate-900 dark:text-white">cURL</h3>
              <button
                type="button"
                onClick={() => copyText(curlSnippet, 'curl')}
                className="inline-flex items-center gap-1 text-xs text-blue-600 dark:text-blue-400 hover:underline"
              >
                {copiedId === 'curl' ? <Check className="w-3.5 h-3.5" /> : <Copy className="w-3.5 h-3.5" />}
                {copiedId === 'curl' ? 'Copied' : 'Copy'}
              </button>
            </div>
            <pre className="bg-slate-950 text-slate-200 text-xs font-mono p-4 rounded-lg overflow-x-auto">{curlSnippet}</pre>
          </div>

          <div className="bg-white dark:bg-[#111827] border border-slate-200 dark:border-slate-800 rounded-xl p-5 space-y-3">
            <div className="flex items-center justify-between">
              <h3 className="font-display text-sm font-semibold text-slate-900 dark:text-white">JavaScript / TypeScript</h3>
              <button
                type="button"
                onClick={() => copyText(tsSnippet, 'ts')}
                className="inline-flex items-center gap-1 text-xs text-blue-600 dark:text-blue-400 hover:underline"
              >
                {copiedId === 'ts' ? <Check className="w-3.5 h-3.5" /> : <Copy className="w-3.5 h-3.5" />}
                {copiedId === 'ts' ? 'Copied' : 'Copy'}
              </button>
            </div>
            <pre className="bg-slate-950 text-slate-200 text-xs font-mono p-4 rounded-lg overflow-x-auto">{tsSnippet}</pre>
          </div>
        </div>
      )}
    </div>
  );
}
