import { useState } from 'react';
import { CreditCard, ExternalLink, RefreshCw } from 'lucide-react';
import { NGN_PER_USD, PLANS, TOPUP_PACKS } from '../lib/plans';
import type { PlanId, TransactionItem, UsageLogItem, UserProfileData } from '../lib/types';

interface BillingViewProps {
  profile: UserProfileData | null;
  usageLogs: UsageLogItem[];
  transactions: TransactionItem[];
  paystackConfigured: boolean;
  isSignedIn: boolean;
  onStartPaystackCheckout: (params: {
    planId: PlanId | 'topup';
    amountNgn: number;
    amountUsd: number;
    tokensCredited: number;
    description: string;
  }) => Promise<{ authorizationUrl?: string; message?: string }>;
  onVerifyTransaction: (tx: TransactionItem) => Promise<string>;
}

export function BillingView({
  profile,
  usageLogs,
  transactions,
  paystackConfigured,
  isSignedIn,
  onStartPaystackCheckout,
  onVerifyTransaction,
}: BillingViewProps) {
  const [busyId, setBusyId] = useState<string | null>(null);
  const [verifyingId, setVerifyingId] = useState<string | null>(null);
  const [notice, setNotice] = useState<{ text: string; url?: string } | null>(null);

  const tokensUsed = profile?.tokensUsed || 0;
  const monthlyLimit = profile?.monthlyTokenLimit || 250_000;
  const usagePct = Math.min(100, (tokensUsed / Math.max(1, monthlyLimit)) * 100);
  const totalSpendUsd = usageLogs.reduce((acc, l) => acc + l.costUsd, 0);

  const handleCheckout = async (
    key: string,
    params: { planId: PlanId | 'topup'; amountNgn: number; amountUsd: number; tokensCredited: number; description: string }
  ) => {
    setBusyId(key);
    setNotice(null);
    try {
      const res = await onStartPaystackCheckout(params);
      if (res.authorizationUrl) {
        setNotice({
          text: 'Paystack checkout initialized. Complete payment in the secure checkout window, then click Verify below.',
          url: res.authorizationUrl,
        });
      } else {
        setNotice({
          text: res.message || 'Transaction recorded as pending in Firestore.',
        });
      }
    } catch (err) {
      setNotice({ text: err instanceof Error ? err.message : 'Checkout failed.' });
    } finally {
      setBusyId(null);
    }
  };

  return (
    <div className="max-w-6xl mx-auto px-6 py-8 space-y-8">
      <div className="flex flex-wrap items-end justify-between gap-4 border-b border-slate-200 dark:border-slate-800 pb-5">
        <div>
          <h1 className="font-display text-2xl font-semibold text-slate-900 dark:text-white">
            Billing & Paystack Metering
          </h1>
          <p className="text-sm text-slate-600 dark:text-slate-400 mt-1">
            Monitor token limits, active subscriptions, real-time usage logs, and Paystack transactions.
          </p>
        </div>
        <span className="text-xs text-slate-500 dark:text-slate-400">
          {paystackConfigured ? 'Paystack live gateway connected' : 'API keys are free for now · billing optional later'}
        </span>
      </div>

      <div
        className={`px-4 py-2.5 text-xs rounded-lg border ${
          paystackConfigured
            ? 'text-emerald-800 dark:text-emerald-300 bg-emerald-50 dark:bg-emerald-950/40 border-emerald-200 dark:border-emerald-800'
            : 'text-amber-800 dark:text-amber-300 bg-amber-50 dark:bg-amber-950/40 border-amber-200 dark:border-amber-800'
        }`}
      >
        {paystackConfigured
          ? 'Live Paystack billing is active — choose a plan or token pack below to open secure checkout and credit your account automatically.'
          : 'Paystack public key is ready. Add PAYSTACK_SECRET_KEY in Settings → Secrets (and on Render) to complete live payment initialization and verification.'}
      </div>

      {notice && (
        <div className="px-4 py-3 text-xs bg-blue-50 dark:bg-blue-950/40 border border-blue-200 dark:border-blue-800 text-blue-800 dark:text-blue-200 rounded-lg flex flex-wrap items-center justify-between gap-3">
          <span>{notice.text}</span>
          {notice.url && (
            <a
              href={notice.url}
              target="_blank"
              rel="noopener noreferrer"
              className="inline-flex items-center gap-1 font-semibold underline whitespace-nowrap"
            >
              Open Paystack checkout
              <ExternalLink className="w-3.5 h-3.5" />
            </a>
          )}
        </div>
      )}

      {/* Summary KPI strip */}
      <div className="grid grid-cols-1 md:grid-cols-3 gap-6">
        <div className="bg-white dark:bg-[#111827] border border-slate-200 dark:border-slate-800 rounded-xl p-5 space-y-3">
          <div className="text-xs text-slate-500">Active plan</div>
          <div className="font-display text-2xl font-semibold capitalize text-slate-900 dark:text-white">
            {profile?.planId || 'starter'}
          </div>
          <div className="text-xs text-slate-500 tabular-nums">
            Limit: {monthlyLimit.toLocaleString()} tokens / month
          </div>
        </div>

        <div className="bg-white dark:bg-[#111827] border border-slate-200 dark:border-slate-800 rounded-xl p-5 space-y-3">
          <div className="flex items-center justify-between text-xs text-slate-500">
            <span>Tokens consumed</span>
            <span className="tabular-nums">{usagePct.toFixed(1)}%</span>
          </div>
          <div className="font-display text-2xl font-semibold text-slate-900 dark:text-white tabular-nums">
            {tokensUsed.toLocaleString()}
          </div>
          <div className="h-2 rounded-full bg-slate-100 dark:bg-slate-800 overflow-hidden">
            <div className="h-full bg-blue-600 rounded-full" style={{ width: `${usagePct}%` }} />
          </div>
        </div>

        <div className="bg-white dark:bg-[#111827] border border-slate-200 dark:border-slate-800 rounded-xl p-5 space-y-3">
          <div className="text-xs text-slate-500">Metered usage cost</div>
          <div className="font-display text-2xl font-semibold text-slate-900 dark:text-white tabular-nums">
            ₦{Math.round(totalSpendUsd * NGN_PER_USD).toLocaleString()}
          </div>
          <div className="text-xs text-slate-500 tabular-nums">
            ${totalSpendUsd.toFixed(5)} USD across {usageLogs.length} requests
          </div>
        </div>
      </div>

      {/* Subscription plans */}
      <div className="space-y-4">
        <h2 className="font-display text-base font-semibold text-slate-900 dark:text-white">
          Subscription plans
        </h2>
        <div className="grid grid-cols-1 md:grid-cols-2 lg:grid-cols-4 gap-5">
          {PLANS.map((plan) => {
            const isCurrent = (profile?.planId || 'starter') === plan.id;
            return (
              <div
                key={plan.id}
                className={`bg-white dark:bg-[#111827] border rounded-xl p-5 flex flex-col gap-4 ${
                  isCurrent ? 'border-blue-600' : 'border-slate-200 dark:border-slate-800'
                }`}
              >
                <div className="space-y-1">
                  <div className="text-xs text-slate-500">{plan.audience}</div>
                  <h3 className="font-display text-lg font-semibold text-slate-900 dark:text-white">{plan.name}</h3>
                  <div className="text-xl font-semibold text-slate-900 dark:text-white tabular-nums pt-1">
                    {plan.monthlyNgn === 0 ? 'Free' : `₦${plan.monthlyNgn.toLocaleString()}`}
                    {plan.monthlyNgn > 0 && <span className="text-xs font-normal text-slate-500"> / mo</span>}
                  </div>
                </div>
                <ul className="space-y-1.5 text-xs text-slate-600 dark:text-slate-300 flex-1">
                  {plan.highlights.map((h) => (
                    <li key={h}>· {h}</li>
                  ))}
                </ul>
                <button
                  type="button"
                  disabled={!isSignedIn || isCurrent || plan.monthlyNgn === 0 || busyId === plan.id}
                  onClick={() =>
                    handleCheckout(plan.id, {
                      planId: plan.id,
                      amountNgn: plan.monthlyNgn,
                      amountUsd: plan.monthlyUsd,
                      tokensCredited: plan.monthlyTokenLimit,
                      description: `${plan.name} Monthly Subscription`,
                    })
                  }
                  className={`h-9 px-3 text-xs font-medium rounded-lg transition-colors ${
                    isCurrent
                      ? 'bg-slate-100 dark:bg-slate-800 text-slate-500 cursor-default'
                      : 'bg-slate-900 dark:bg-white text-white dark:text-slate-900 hover:opacity-90 disabled:opacity-50'
                  }`}
                >
                  {isCurrent ? 'Current plan' : busyId === plan.id ? 'Starting...' : plan.monthlyNgn === 0 ? 'Included' : 'Pay with Paystack'}
                </button>
              </div>
            );
          })}
        </div>
      </div>

      {/* Token Top-up Packs */}
      <div className="space-y-3">
        <h2 className="font-display text-base font-semibold text-slate-900 dark:text-white">
          Pay-as-you-go token packs
        </h2>
        <div className="grid grid-cols-1 sm:grid-cols-3 gap-4">
          {TOPUP_PACKS.map((pack) => (
            <div
              key={pack.id}
              className="bg-white dark:bg-[#111827] border border-slate-200 dark:border-slate-800 rounded-xl p-4 flex items-center justify-between gap-3"
            >
              <div>
                <div className="text-sm font-semibold text-slate-900 dark:text-white">{pack.label}</div>
                <div className="text-xs text-slate-500 tabular-nums">
                  ₦{pack.amountNgn.toLocaleString()} · ${pack.amountUsd} USD
                </div>
              </div>
              <button
                type="button"
                disabled={!isSignedIn || busyId === pack.id}
                onClick={() =>
                  handleCheckout(pack.id, {
                    planId: 'topup',
                    amountNgn: pack.amountNgn,
                    amountUsd: pack.amountUsd,
                    tokensCredited: pack.tokens,
                    description: `Top-up: ${pack.label}`,
                  })
                }
                className="h-8 px-3 inline-flex items-center gap-1.5 text-xs font-medium bg-blue-600 hover:bg-blue-700 text-white rounded-lg disabled:opacity-50 whitespace-nowrap"
              >
                <CreditCard className="w-3.5 h-3.5" />
                {busyId === pack.id ? '...' : 'Buy'}
              </button>
            </div>
          ))}
        </div>
      </div>

      {/* Paystack Transaction History */}
      <div className="space-y-3">
        <h2 className="font-display text-base font-semibold text-slate-900 dark:text-white">
          Billing & Paystack transactions
        </h2>
        <div className="bg-white dark:bg-[#111827] border border-slate-200 dark:border-slate-800 rounded-xl overflow-x-auto">
          {transactions.length === 0 ? (
            <div className="p-8 text-center text-sm text-slate-500">
              No billing transactions logged yet.
            </div>
          ) : (
            <table className="w-full text-sm">
              <thead>
                <tr className="border-b border-slate-200 dark:border-slate-800 text-xs text-slate-500 text-left">
                  <th className="px-4 py-3 font-medium">Reference</th>
                  <th className="px-4 py-3 font-medium">Description</th>
                  <th className="px-4 py-3 font-medium text-right">Amount</th>
                  <th className="px-4 py-3 font-medium text-right">Tokens</th>
                  <th className="px-4 py-3 font-medium">Status</th>
                  <th className="px-4 py-3 font-medium text-right">Action</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-100 dark:divide-slate-800">
                {transactions.map((tx) => (
                  <tr key={tx.id}>
                    <td className="px-4 py-3 font-mono text-xs text-slate-600 dark:text-slate-300">{tx.reference}</td>
                    <td className="px-4 py-3 text-slate-900 dark:text-white">{tx.description}</td>
                    <td className="px-4 py-3 text-right tabular-nums text-slate-900 dark:text-white">
                      ₦{tx.amountNgn.toLocaleString()}
                    </td>
                    <td className="px-4 py-3 text-right tabular-nums text-xs text-slate-500">
                      {tx.tokensCredited.toLocaleString()}
                    </td>
                    <td className="px-4 py-3 text-xs font-medium capitalize">
                      <span
                        className={
                          tx.status === 'success'
                            ? 'text-emerald-600 dark:text-emerald-400'
                            : tx.status === 'failed'
                              ? 'text-rose-600 dark:text-rose-400'
                              : 'text-amber-600 dark:text-amber-400'
                        }
                      >
                        {tx.status}
                      </span>
                    </td>
                    <td className="px-4 py-3 text-right">
                      {tx.status === 'pending' && (
                        <button
                          type="button"
                          disabled={verifyingId === tx.id}
                          onClick={async () => {
                            setVerifyingId(tx.id);
                            try {
                              const msg = await onVerifyTransaction(tx);
                              setNotice({ text: msg });
                            } catch (err) {
                              setNotice({ text: err instanceof Error ? err.message : 'Transaction verification failed.' });
                            } finally {
                              setVerifyingId(null);
                            }
                          }}
                          className="inline-flex items-center gap-1 text-xs font-medium text-blue-600 dark:text-blue-400 hover:underline disabled:opacity-50"
                        >
                          <RefreshCw className={`w-3 h-3 ${verifyingId === tx.id ? 'animate-spin' : ''}`} />
                          {verifyingId === tx.id ? 'Verifying...' : 'Verify'}
                        </button>
                      )}
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          )}
        </div>
      </div>

      {/* Real-time Token Ledger */}
      <div className="space-y-3">
        <h2 className="font-display text-base font-semibold text-slate-900 dark:text-white">
          Real-time token usage ledger
        </h2>
        <div className="bg-white dark:bg-[#111827] border border-slate-200 dark:border-slate-800 rounded-xl overflow-x-auto">
          {usageLogs.length === 0 ? (
            <div className="p-8 text-center text-sm text-slate-500">
              Usage logs record automatically after every chat, audio, visual, or API request.
            </div>
          ) : (
            <table className="w-full text-sm">
              <thead>
                <tr className="border-b border-slate-200 dark:border-slate-800 text-xs text-slate-500 text-left whitespace-nowrap">
                  <th className="px-4 py-3 font-medium">Source</th>
                  <th className="px-4 py-3 font-medium">Model</th>
                  <th className="px-4 py-3 font-medium text-right">Input</th>
                  <th className="px-4 py-3 font-medium text-right">Output</th>
                  <th className="px-4 py-3 font-medium text-right">Total</th>
                  <th className="px-4 py-3 font-medium text-right">Latency</th>
                  <th className="px-4 py-3 font-medium text-right">Cost (USD)</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-100 dark:divide-slate-800">
                {usageLogs.slice(0, 25).map((log) => (
                  <tr key={log.id} className="text-xs whitespace-nowrap">
                    <td className="px-4 py-2.5 capitalize text-slate-700 dark:text-slate-200">{log.source}</td>
                    <td className="px-4 py-2.5 font-mono text-slate-500">{log.model}</td>
                    <td className="px-4 py-2.5 text-right tabular-nums text-slate-600 dark:text-slate-300">
                      {log.inputTokens.toLocaleString()}
                    </td>
                    <td className="px-4 py-2.5 text-right tabular-nums text-slate-600 dark:text-slate-300">
                      {log.outputTokens.toLocaleString()}
                    </td>
                    <td className="px-4 py-2.5 text-right tabular-nums font-medium text-slate-900 dark:text-white">
                      {log.totalTokens.toLocaleString()}
                    </td>
                    <td className="px-4 py-2.5 text-right tabular-nums text-slate-500">{log.latencyMs} ms</td>
                    <td className="px-4 py-2.5 text-right tabular-nums text-slate-900 dark:text-white">
                      ${log.costUsd.toFixed(6)}
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          )}
        </div>
      </div>
    </div>
  );
}
