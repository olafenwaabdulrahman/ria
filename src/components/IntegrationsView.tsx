import { useState } from 'react';
import { FolderOpen, Loader2, Mail, RefreshCw, Users, BookmarkPlus, ExternalLink } from 'lucide-react';
import { getWorkspaceAccessToken, signInWithGoogle } from '../lib/firebase';
import {
  WORKSPACE_SCOPES,
  fetchDriveFiles,
  fetchGmailMessages,
  fetchGoogleContacts,
  type ContactSummary,
  type DriveFileSummary,
  type GmailSummary,
} from '../lib/workspace';
import type { MemoryEntry } from '../lib/types';

interface IntegrationsViewProps {
  onImportMemory: (item: { title: string; content: string; category: MemoryEntry['category']; sourceType: MemoryEntry['sourceType'] }) => Promise<void>;
}

export function IntegrationsView({ onImportMemory }: IntegrationsViewProps) {
  const [tokenReady, setTokenReady] = useState(Boolean(getWorkspaceAccessToken()));
  const [isConnecting, setIsConnecting] = useState(false);
  const [isLoading, setIsLoading] = useState(false);
  const [errorMsg, setErrorMsg] = useState<string | null>(null);
  const [emails, setEmails] = useState<GmailSummary[]>([]);
  const [files, setFiles] = useState<DriveFileSummary[]>([]);
  const [contacts, setContacts] = useState<ContactSummary[]>([]);
  const [activeTab, setActiveTab] = useState<'gmail' | 'drive' | 'contacts'>('gmail');
  const [pendingConfirm, setPendingConfirm] = useState<{ title: string; content: string; category: MemoryEntry['category'] } | null>(null);
  const [savedToast, setSavedToast] = useState<string | null>(null);

  const loadWorkspaceData = async (accessToken: string) => {
    setIsLoading(true);
    setErrorMsg(null);
    const errors: string[] = [];
    try {
      const [gRes, dRes, cRes] = await Promise.allSettled([
        fetchGmailMessages(accessToken, 8),
        fetchDriveFiles(accessToken, 12),
        fetchGoogleContacts(accessToken, 15),
      ]);
      if (gRes.status === 'fulfilled') setEmails(gRes.value);
      else errors.push(`Gmail: ${gRes.reason instanceof Error ? gRes.reason.message : 'unavailable'}`);
      if (dRes.status === 'fulfilled') setFiles(dRes.value);
      else errors.push(`Drive: ${dRes.reason instanceof Error ? dRes.reason.message : 'unavailable'}`);
      if (cRes.status === 'fulfilled') setContacts(cRes.value);
      else errors.push(`Contacts: ${cRes.reason instanceof Error ? cRes.reason.message : 'unavailable'}`);

      if (errors.length > 0) {
        setErrorMsg(
          `Some Google APIs require read-only scopes enabled on this OAuth project (${errors.join(' · ')}).`
        );
      }
    } finally {
      setIsLoading(false);
    }
  };

  const handleConnect = async () => {
    setIsConnecting(true);
    setErrorMsg(null);
    try {
      const res = await signInWithGoogle([
        WORKSPACE_SCOPES.gmailRead,
        WORKSPACE_SCOPES.driveRead,
        WORKSPACE_SCOPES.contactsRead,
      ]);
      if (res.accessToken) {
        setTokenReady(true);
        await loadWorkspaceData(res.accessToken);
      } else {
        setErrorMsg('No Google access token was returned. Please grant permissions and try again.');
      }
    } catch (err) {
      setErrorMsg(err instanceof Error ? err.message : 'Google authorization was cancelled or blocked.');
    } finally {
      setIsConnecting(false);
    }
  };

  const handleRefresh = async () => {
    const t = getWorkspaceAccessToken();
    if (!t) {
      await handleConnect();
      return;
    }
    await loadWorkspaceData(t);
  };

  const confirmImport = async () => {
    if (!pendingConfirm) return;
    await onImportMemory({
      title: pendingConfirm.title,
      content: pendingConfirm.content,
      category: pendingConfirm.category,
      sourceType: 'workspace',
    });
    setSavedToast(`Saved "${pendingConfirm.title}" to ria memory.`);
    setPendingConfirm(null);
    setTimeout(() => setSavedToast(null), 2600);
  };

  return (
    <div className="max-w-6xl mx-auto px-6 py-8 space-y-6">
      <div className="flex flex-wrap items-end justify-between gap-4 border-b border-slate-200 dark:border-slate-800 pb-5">
        <div>
          <h1 className="font-display text-2xl font-semibold text-slate-900 dark:text-white">
            Google Workspace Integrations
          </h1>
          <p className="text-sm text-slate-600 dark:text-slate-400 mt-1">
            Connect Gmail, Google Drive, and Google Contacts with read-only permissions. Tokens stay strictly in browser memory.
          </p>
        </div>
        <div className="flex items-center gap-2">
          {tokenReady && (
            <button
              type="button"
              onClick={handleRefresh}
              disabled={isLoading}
              className="h-9 px-3 inline-flex items-center gap-1.5 text-xs font-medium border border-slate-200 dark:border-slate-700 rounded-lg bg-white dark:bg-[#111827] text-slate-700 dark:text-slate-200 hover:bg-slate-50 dark:hover:bg-slate-800 whitespace-nowrap"
            >
              <RefreshCw className={`w-3.5 h-3.5 ${isLoading ? 'animate-spin' : ''}`} />
              Refresh
            </button>
          )}
          <button
            type="button"
            onClick={handleConnect}
            disabled={isConnecting}
            className="h-9 px-4 text-xs font-medium bg-blue-600 hover:bg-blue-700 text-white rounded-lg disabled:opacity-60 whitespace-nowrap"
          >
            {isConnecting ? 'Authorizing...' : tokenReady ? 'Reconnect Google' : 'Connect Google Workspace'}
          </button>
        </div>
      </div>

      {savedToast && (
        <div className="px-4 py-2.5 text-xs text-emerald-700 dark:text-emerald-300 bg-emerald-50 dark:bg-emerald-950/40 border border-emerald-200 dark:border-emerald-800 rounded-lg">
          {savedToast}
        </div>
      )}

      {errorMsg && (
        <div className="px-4 py-3 text-xs text-amber-800 dark:text-amber-300 bg-amber-50 dark:bg-amber-950/40 border border-amber-200 dark:border-amber-800 rounded-lg">
          {errorMsg}
        </div>
      )}

      {!tokenReady ? (
        <div className="grid grid-cols-1 md:grid-cols-3 gap-6">
          {[
            {
              icon: Mail,
              title: 'Gmail',
              desc: 'Read recent message subjects and snippets so ria can summarize threads or store key notes in memory.',
              scope: 'gmail.readonly',
            },
            {
              icon: FolderOpen,
              title: 'Google Drive',
              desc: 'Browse recently modified documents, spreadsheets, and PDFs directly from your workspace.',
              scope: 'drive.readonly',
            },
            {
              icon: Users,
              title: 'Google Contacts',
              desc: 'Access names, emails, and phone numbers so ria can assist with contact context during chats.',
              scope: 'contacts.readonly',
            },
          ].map((item) => (
            <div
              key={item.title}
              className="bg-white dark:bg-[#111827] border border-slate-200 dark:border-slate-800 rounded-xl p-5 flex flex-col gap-3"
            >
              <item.icon className="w-5 h-5 text-blue-600 dark:text-blue-400" />
              <h2 className="font-display text-base font-semibold text-slate-900 dark:text-white">{item.title}</h2>
              <p className="text-sm text-slate-600 dark:text-slate-400 leading-relaxed flex-1">{item.desc}</p>
              <div className="text-xs font-mono text-slate-500 dark:text-slate-400 pt-2 border-t border-slate-100 dark:border-slate-800">
                Scope: {item.scope}
              </div>
            </div>
          ))}
        </div>
      ) : (
        <div className="space-y-4">
          <div className="inline-flex items-center p-1 rounded-lg bg-slate-200/70 dark:bg-slate-800 gap-1">
            {(['gmail', 'drive', 'contacts'] as const).map((tab) => (
              <button
                key={tab}
                type="button"
                onClick={() => setActiveTab(tab)}
                className={`px-3.5 py-1.5 text-xs font-medium rounded-md transition-colors whitespace-nowrap ${
                  activeTab === tab
                    ? 'bg-white dark:bg-slate-900 text-slate-900 dark:text-white shadow-xs'
                    : 'text-slate-600 dark:text-slate-400 hover:text-slate-900 dark:hover:text-white'
                }`}
              >
                {tab === 'gmail' ? `Gmail (${emails.length})` : tab === 'drive' ? `Drive (${files.length})` : `Contacts (${contacts.length})`}
              </button>
            ))}
          </div>

          {isLoading ? (
            <div className="p-10 flex items-center justify-center gap-2 text-sm text-slate-500 bg-white dark:bg-[#111827] border border-slate-200 dark:border-slate-800 rounded-xl">
              <Loader2 className="w-4 h-4 animate-spin text-blue-600" />
              Fetching live Google Workspace records...
            </div>
          ) : (
            <div className="bg-white dark:bg-[#111827] border border-slate-200 dark:border-slate-800 rounded-xl divide-y divide-slate-100 dark:divide-slate-800 overflow-hidden">
              {activeTab === 'gmail' &&
                (emails.length === 0 ? (
                  <div className="p-8 text-sm text-slate-500 text-center">No Gmail messages returned.</div>
                ) : (
                  emails.map((m) => (
                    <div key={m.id} className="p-4 flex items-start justify-between gap-4">
                      <div className="min-w-0 space-y-1">
                        <div className="text-sm font-medium text-slate-900 dark:text-white truncate">{m.subject}</div>
                        <div className="text-xs text-slate-500">{m.from} · {m.date}</div>
                        <p className="text-xs text-slate-600 dark:text-slate-300 line-clamp-2">{m.snippet}</p>
                      </div>
                      <button
                        type="button"
                        onClick={() =>
                          setPendingConfirm({
                            title: m.subject.slice(0, 140),
                            content: `From: ${m.from}\nDate: ${m.date}\n\n${m.snippet}`,
                            category: 'email',
                          })
                        }
                        className="shrink-0 inline-flex items-center gap-1 text-xs font-medium text-blue-600 dark:text-blue-400 hover:underline whitespace-nowrap"
                      >
                        <BookmarkPlus className="w-3.5 h-3.5" />
                        Save to memory
                      </button>
                    </div>
                  ))
                ))}

              {activeTab === 'drive' &&
                (files.length === 0 ? (
                  <div className="p-8 text-sm text-slate-500 text-center">No Google Drive files returned.</div>
                ) : (
                  files.map((f) => (
                    <div key={f.id} className="p-4 flex items-center justify-between gap-4">
                      <div className="min-w-0">
                        <div className="text-sm font-medium text-slate-900 dark:text-white truncate">{f.name}</div>
                        <div className="text-xs text-slate-500 font-mono">{f.mimeType}</div>
                      </div>
                      <div className="flex items-center gap-3 shrink-0">
                        {f.webViewLink && (
                          <a
                            href={f.webViewLink}
                            target="_blank"
                            rel="noopener noreferrer"
                            className="inline-flex items-center gap-1 text-xs text-slate-600 dark:text-slate-300 hover:text-blue-600"
                          >
                            <ExternalLink className="w-3.5 h-3.5" />
                            Open
                          </a>
                        )}
                        <button
                          type="button"
                          onClick={() =>
                            setPendingConfirm({
                              title: f.name,
                              content: `Google Drive file (${f.mimeType}), modified ${f.modifiedTime}${f.webViewLink ? `\nLink: ${f.webViewLink}` : ''}`,
                              category: 'document',
                            })
                          }
                          className="inline-flex items-center gap-1 text-xs font-medium text-blue-600 dark:text-blue-400 hover:underline"
                        >
                          <BookmarkPlus className="w-3.5 h-3.5" />
                          Index
                        </button>
                      </div>
                    </div>
                  ))
                ))}

              {activeTab === 'contacts' &&
                (contacts.length === 0 ? (
                  <div className="p-8 text-sm text-slate-500 text-center">No Google Contacts returned.</div>
                ) : (
                  contacts.map((c) => (
                    <div key={c.resourceName} className="p-4 flex items-center justify-between gap-4">
                      <div className="min-w-0">
                        <div className="text-sm font-medium text-slate-900 dark:text-white truncate">{c.name}</div>
                        <div className="text-xs text-slate-500">
                          {[c.email, c.phone].filter(Boolean).join(' · ') || 'No contact details'}
                        </div>
                      </div>
                      <button
                        type="button"
                        onClick={() =>
                          setPendingConfirm({
                            title: `Contact: ${c.name}`,
                            content: `Email: ${c.email || 'N/A'}\nPhone: ${c.phone || 'N/A'}`,
                            category: 'contact',
                          })
                        }
                        className="inline-flex items-center gap-1 text-xs font-medium text-blue-600 dark:text-blue-400 hover:underline shrink-0"
                      >
                        <BookmarkPlus className="w-3.5 h-3.5" />
                        Save
                      </button>
                    </div>
                  ))
                ))}
            </div>
          )}
        </div>
      )}

      {pendingConfirm && (
        <div className="fixed inset-0 z-50 bg-slate-950/50 flex items-center justify-center p-4">
          <div className="max-w-md w-full bg-white dark:bg-[#111827] border border-slate-200 dark:border-slate-700 rounded-xl p-5 space-y-4">
            <h3 className="font-display text-base font-semibold text-slate-900 dark:text-white">
              Import item to ria memory?
            </h3>
            <p className="text-sm text-slate-600 dark:text-slate-400">
              This will save <strong>{pendingConfirm.title}</strong> to your local IndexedDB and synced Firestore memory store.
            </p>
            <div className="flex justify-end gap-2">
              <button
                type="button"
                onClick={() => setPendingConfirm(null)}
                className="h-9 px-4 text-xs font-medium border border-slate-200 dark:border-slate-700 rounded-lg text-slate-700 dark:text-slate-200"
              >
                Cancel
              </button>
              <button
                type="button"
                onClick={confirmImport}
                className="h-9 px-4 text-xs font-medium bg-blue-600 hover:bg-blue-700 text-white rounded-lg"
              >
                Confirm import
              </button>
            </div>
          </div>
        </div>
      )}
    </div>
  );
}
