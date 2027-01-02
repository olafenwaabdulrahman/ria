import { Suspense, lazy, useEffect, useRef, useState } from 'react';
import { onAuthStateChanged, type User } from 'firebase/auth';
import {
  collection,
  deleteDoc,
  doc,
  getDoc,
  getDocs,
  limit,
  onSnapshot,
  query,
  serverTimestamp,
  setDoc,
  updateDoc,
  where,
} from 'firebase/firestore';
import riaBrandIcon from './assets/images/ria_brand_icon_1798669366030.jpg';
import {
  BookOpen,
  Brain,
  Code2,
  CreditCard,
  LogOut,
  Menu,
  MessageSquare,
  Moon,
  Package,
  Plug,
  Sun,
  X,
} from 'lucide-react';
import { ErrorBoundary } from './components/ErrorBoundary';
import { SignedOutScreen } from './components/SignedOutScreen';
import { AuthForm } from './components/AuthForm';

const ChatView = lazy(() => import('./components/ChatView').then((m) => ({ default: m.ChatView })));
const BrainStudioView = lazy(() => import('./components/BrainStudioView').then((m) => ({ default: m.BrainStudioView })));
const MemoryView = lazy(() => import('./components/MemoryView').then((m) => ({ default: m.MemoryView })));
const IntegrationsView = lazy(() => import('./components/IntegrationsView').then((m) => ({ default: m.IntegrationsView })));
const DevelopersView = lazy(() => import('./components/DevelopersView').then((m) => ({ default: m.DevelopersView })));
const BillingView = lazy(() => import('./components/BillingView').then((m) => ({ default: m.BillingView })));
const SourceOfflineView = lazy(() => import('./components/SourceOfflineView').then((m) => ({ default: m.SourceOfflineView })));

import {
  OperationType,
  auth,
  db,
  generateRiaApiKey,
  generateSafeId,
  handleFirestoreError,
  refreshCurrentUser,
  resendVerificationEmail,
  sha256HexClient,
  signOutUser,
  testConnection,
} from './lib/firebase';
import { idbStore } from './lib/indexedDb';
import { estimateTokenCount } from './lib/plans';
import {
  STARTER_TRAINING_CORPUS,
  absorbUsageIntoLocalBrain,
  buildHuggingFaceInt8Package,
  compactRiaBrain,
  isAdminEmail,
  reassembleBrainFromShards,
  serializeBrainToShards,
  trainRiaBrain,
  type RiaBrainWeights,
} from './lib/riaBrain';
import type {
  ApiKeyItem,
  AppView,
  ConversationMeta,
  DownloadedModelMeta,
  GeneratedFile,
  LearningQueueItem,
  MemoryEntry,
  MessageItem,
  PendingInsightItem,
  PendingWebHitItem,
  PlanId,
  RiaBrainManifest,
  RiaPictureSample,
  RiaTrainingSample,
  RuntimeMode,
  SourceReleaseItem,
  ThinkingLevel,
  TransactionItem,
  UsageLogItem,
  UserProfileData,
} from './lib/types';

function toMillis(ts: unknown): number {
  if (typeof ts === 'number') return ts;
  if (ts && typeof ts === 'object' && 'toMillis' in ts && typeof (ts as { toMillis: () => number }).toMillis === 'function') {
    return (ts as { toMillis: () => number }).toMillis();
  }
  return Date.now();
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

function WorkspaceApp() {
  const [darkMode, setDarkMode] = useState(false);
  const [authReady, setAuthReady] = useState(false);
  const [user, setUser] = useState<User | null>(null);
  const [consolidationStatus, setConsolidationStatus] = useState<{
    cycles: number;
    lastRunAt: number | null;
    lastDurationMs: number;
    totalApproved: number;
    pendingInsightCount: number;
    recentInsights: string[];
    pendingInsights: PendingInsightItem[];
  } | null>(null);
  const [serverMemory, setServerMemory] = useState<{
    rssMb: number;
    heapUsedMb: number;
    renderLimitMb: number;
    brainJsonBytes: number;
    pictureBytes: number;
    vocabSize: number;
    ngramKeys: number;
    trigramKeys: number;
    dictionaryCount: number;
  } | null>(null);
  const [pendingWebHits, setPendingWebHits] = useState<PendingWebHitItem[]>([]);
  const [customDictionary, setCustomDictionary] = useState<Record<string, string>>(() => {
    try {
      const raw = localStorage.getItem('ria_admin_custom_dict');
      if (raw) {
        const parsed = JSON.parse(raw) as unknown;
        if (parsed && typeof parsed === 'object' && !Array.isArray(parsed)) {
          return parsed as Record<string, string>;
        }
      }
    } catch {
      // Ignore storage errors
    }
    return {};
  });
  const [synonyms, setSynonyms] = useState<Record<string, string[]>>(() => {
    try {
      const raw = localStorage.getItem('ria_admin_synonyms');
      if (raw) {
        const parsed = JSON.parse(raw) as unknown;
        if (parsed && typeof parsed === 'object' && !Array.isArray(parsed)) {
          return parsed as Record<string, string[]>;
        }
      }
    } catch {
      // Ignore storage errors
    }
    return {};
  });
  const [huggingFaceStatus, setHuggingFaceStatus] = useState<{
    configured: boolean;
    autoSyncEnabled: boolean;
    repoId: string;
    repoUrl: string;
    lastSyncedAt: number | null;
    lastCommitUrl: string | null;
    lastStatus: 'idle' | 'syncing' | 'synced' | 'error' | 'unconfigured';
    lastError: string | null;
    lastSummary: string | null;
  } | null>(null);

  const authFetch = async (url: string, init: RequestInit = {}): Promise<Response> => {
    const headers = new Headers(init.headers);
    const activeUser = auth.currentUser;
    if (activeUser) {
      try {
        const token = await activeUser.getIdToken();
        if (token) headers.set('Authorization', `Bearer ${token}`);
      } catch {
        // Proceed without token if refresh fails
      }
    }
    return fetch(url, { ...init, headers });
  };

  const isCurrentUserAdmin = (): boolean => {
    const activeUser = auth.currentUser;
    return Boolean(activeUser && activeUser.emailVerified && isAdminEmail(activeUser.email));
  };
  const [offlineGuest, setOfflineGuest] = useState(false);
  const [showAuthModal, setShowAuthModal] = useState(false);
  const [authModalMode, setAuthModalMode] = useState<'signin' | 'signup'>('signin');
  const [verifyNotice, setVerifyNotice] = useState<string | null>(null);
  const [checkingVerify, setCheckingVerify] = useState(false);
  const [authTick, setAuthTick] = useState(0);

  const [activeView, setActiveView] = useState<AppView>('chat');
  const [mobileMenuOpen, setMobileMenuOpen] = useState(false);
  const [mode, setMode] = useState<RuntimeMode>('cloud');
  const [isOnline, setIsOnline] = useState(typeof navigator !== 'undefined' ? navigator.onLine : true);
  const [paystackConfigured, setPaystackConfigured] = useState(false);
  const [paystackPublicKey, setPaystackPublicKey] = useState('pk_live_744b0fe25fa9ba815187b596d19376cba7a9d3f0');
  const [serverWake, setServerWake] = useState<{
    status: 'idle' | 'waking' | 'ready' | 'error';
    pct: number;
    elapsedSec: number;
    message: string;
  }>({ status: 'idle', pct: 0, elapsedSec: 0, message: '' });
  const [wakeAttemptTick, setWakeAttemptTick] = useState(0);
  const autoVerifiedRef = useRef<string | null>(null);

  const [profile, setProfile] = useState<UserProfileData | null>(null);
  const [conversations, setConversations] = useState<ConversationMeta[]>([]);
  const [activeConversationId, setActiveConversationId] = useState<string | null>(null);
  const [messages, setMessages] = useState<MessageItem[]>([]);
  const [memories, setMemories] = useState<MemoryEntry[]>([]);
  const [files, setFiles] = useState<GeneratedFile[]>([]);
  const [apiKeys, setApiKeys] = useState<ApiKeyItem[]>([]);
  const [usageLogs, setUsageLogs] = useState<UsageLogItem[]>([]);
  const [transactions, setTransactions] = useState<TransactionItem[]>([]);
  const [releases, setReleases] = useState<SourceReleaseItem[]>([]);
  const [brain, setBrain] = useState<RiaBrainWeights | null>(null);
  const [brainManifest, setBrainManifest] = useState<RiaBrainManifest | null>(null);
  const [availableModels, setAvailableModels] = useState<RiaBrainManifest[]>([]);
  const [downloadedModels, setDownloadedModels] = useState<DownloadedModelMeta[]>([]);
  const [selectedModelKey, setSelectedModelKey] = useState<string>('cloud:ria-core');
  const [trainingSamples, setTrainingSamples] = useState<RiaTrainingSample[]>([]);
  const [pictureSamples, setPictureSamples] = useState<RiaPictureSample[]>([]);
  const [learningQueue, setLearningQueue] = useState<LearningQueueItem[]>([]);

  const loadedBrainsRef = useRef<Map<string, RiaBrainWeights>>(new Map());
  const loadedPicturesRef = useRef<Map<string, RiaPictureSample[]>>(new Map());
  const guestMessagesRef = useRef<Map<string, MessageItem[]>>(new Map());
  const isAdmin = Boolean(user?.emailVerified && isAdminEmail(user.email));

  // Theme class sync
  useEffect(() => {
    document.documentElement.classList.toggle('dark', darkMode);
  }, [darkMode]);

  // Register lightweight service worker + online/offline listener
  useEffect(() => {
    const onOnline = () => setIsOnline(true);
    const onOffline = () => {
      setIsOnline(false);
      setMode('local');
    };
    window.addEventListener('online', onOnline);
    window.addEventListener('offline', onOffline);

    if ('serviceWorker' in navigator && import.meta.env.PROD) {
      navigator.serviceWorker.register('/sw.js').catch(() => {});
    }

    testConnection();

    return () => {
      window.removeEventListener('online', onOnline);
      window.removeEventListener('offline', onOffline);
    };
  }, []);

  // Smart cold-start monitor for /api/health (~50s Render free-tier wake-up with live percentage bar)
  useEffect(() => {
    if (typeof navigator !== 'undefined' && !navigator.onLine) return;
    let cancelled = false;
    let settled = false;
    const startedAt = Date.now();
    const expectedColdStartMs = 52_000;
    const maxWaitMs = 80_000;

    const showTimer = window.setTimeout(() => {
      if (!cancelled && !settled) {
        setServerWake({
          status: 'waking',
          pct: 6,
          elapsedSec: 1,
          message: 'Waking up Cloud Brain server (~50s cold start)...',
        });
      }
    }, 1200);

    const progressTimer = window.setInterval(() => {
      if (cancelled || settled) return;
      const elapsedMs = Date.now() - startedAt;
      if (elapsedMs < 1200) return;
      const pct = Math.min(95, Math.round(5 + (elapsedMs / expectedColdStartMs) * 90));
      setServerWake((prev) =>
        prev.status === 'ready' || prev.status === 'error'
          ? prev
          : {
              status: 'waking',
              pct,
              elapsedSec: Math.round(elapsedMs / 1000),
              message:
                elapsedMs > 55_000
                  ? 'Still finishing backend boot — almost ready...'
                  : 'Waking up Cloud Brain server (~50s cold start)...',
            }
      );
    }, 350);

    const probeLoop = async () => {
      while (!cancelled && !settled) {
        const elapsedMs = Date.now() - startedAt;
        if (elapsedMs > maxWaitMs) {
          setServerWake({
            status: 'error',
            pct: 95,
            elapsedSec: Math.round(elapsedMs / 1000),
            message: 'Cloud Brain took longer than expected to wake up.',
          });
          return;
        }
        try {
          const ctrl = new AbortController();
          const tOut = window.setTimeout(() => ctrl.abort(), 8000);
          const res = await fetch('/api/health', { signal: ctrl.signal, cache: 'no-store' });
          window.clearTimeout(tOut);
          if (res.ok) {
            const d = (await res.json()) as {
              ok?: boolean;
              paystackConfigured?: boolean;
              paystackPublicKey?: string;
            };
            if (!cancelled) {
              settled = true;
              setPaystackConfigured(Boolean(d.paystackConfigured));
              if (d.paystackPublicKey) setPaystackPublicKey(d.paystackPublicKey);
              setServerWake((prev) => {
                if (prev.status === 'waking' || prev.status === 'error') {
                  window.setTimeout(() => {
                    if (!cancelled) {
                      setServerWake({ status: 'idle', pct: 0, elapsedSec: 0, message: '' });
                    }
                  }, 1800);
                  return {
                    status: 'ready',
                    pct: 100,
                    elapsedSec: Math.round((Date.now() - startedAt) / 1000),
                    message: 'Cloud Brain connected.',
                  };
                }
                return { status: 'idle', pct: 0, elapsedSec: 0, message: '' };
              });
            }
            return;
          }
        } catch {
          // Server still starting or returning 502/503/504 during cold start
        }
        if (cancelled || settled) return;
        await new Promise((resolve) => window.setTimeout(resolve, 4000));
      }
    };

    void probeLoop();

    return () => {
      cancelled = true;
      window.clearTimeout(showTimer);
      window.clearInterval(progressTimer);
    };
  }, [wakeAttemptTick]);

  // Lightweight boot: hydrate only tiny offline model metadata (NO brain weights or guest chat history loaded)
  useEffect(() => {
    idbStore
      .listModelVersionsMeta()
      .then(setDownloadedModels)
      .catch(() => {});
  }, []);

  // Load messages when active conversation changes (RAM-only map for guests, IndexedDB for signed-in users)
  useEffect(() => {
    if (!activeConversationId) {
      setMessages([]);
      return;
    }
    if (!user) {
      setMessages(guestMessagesRef.current.get(activeConversationId) || []);
      return;
    }
    idbStore.getMessagesByConversation(activeConversationId).then(setMessages).catch(() => {});
  }, [activeConversationId, user]);

  // Real-time external API key request & token counter sync
  const activeKeyHashesSig = user
    ? apiKeys
        .map((k) => k.keyHash)
        .filter((h) => /^[a-f0-9]{64}$/.test(h))
        .sort()
        .join(',')
    : '';
  useEffect(() => {
    if (!user || !activeKeyHashesSig) return;
    const hashes = activeKeyHashesSig.split(',');
    const unsubs = hashes.map((keyHash) =>
      onSnapshot(
        doc(db, 'apiKeyLookup', keyHash),
        (snap) => {
          if (!snap.exists()) return;
          const ld = snap.data();
          const reqs = Number(ld.totalRequests || 0);
          const toks = Number(ld.totalTokens || 0);
          setApiKeys((prev) =>
            prev.map((item) => {
              if (item.keyHash !== keyHash) return item;
              const nextReqs = Math.max(item.totalRequests, reqs);
              const nextToks = Math.max(item.totalTokens, toks);
              if (nextReqs === item.totalRequests && nextToks === item.totalTokens) return item;
              return { ...item, totalRequests: nextReqs, totalTokens: nextToks };
            })
          );
        },
        () => {}
      )
    );
    return () => {
      unsubs.forEach((u) => u());
    };
  }, [user, activeKeyHashesSig]);

  // Public Cloud Brain manifest + picture hydration (works for both guests and signed-in users)
  const hydratePublicCloudBrain = async () => {
    try {
      const manifestsSnap = await getDocs(
        query(collection(db, 'riaBrain'), where('isPublic', '==', true), limit(25))
      );
      const byVersion = new Map<string, RiaBrainManifest>();
      let globalManifest: RiaBrainManifest | null = null;
      for (const d of manifestsSnap.docs) {
        const md = d.data();
        let parsedLoss: number[] = [];
        try {
          const raw = JSON.parse(String(md.lossHistory || '[]'));
          if (Array.isArray(raw)) parsedLoss = raw.map(Number).filter(Number.isFinite);
        } catch {
          parsedLoss = [];
        }
        const rawBackend = typeof md.storageBackend === 'string' ? md.storageBackend : undefined;
        const rawWeightsUrl = typeof md.weightsUrl === 'string' && md.weightsUrl.trim() ? md.weightsUrl.trim() : undefined;
        const parsed: RiaBrainManifest = {
          version: String(md.version || '1.0.0'),
          architecture: String(md.architecture || 'ria-core'),
          epochs: Number(md.epochs || 0),
          finalLoss: Number(md.finalLoss || 0),
          lossHistory: parsedLoss,
          vocabSize: Number(md.vocabSize || 0),
          parameterCount: Number(md.parameterCount || 0),
          ngramCount: Number(md.ngramCount || 0),
          qaCount: Number(md.qaCount || 0),
          shardCount: Number(md.shardCount || 1),
          trainedBy: String(md.trainedBy || ''),
          isPublic: Boolean(md.isPublic),
          notes: String(md.notes || ''),
          storageBackend: rawBackend as RiaBrainManifest['storageBackend'],
          weightsUrl: rawWeightsUrl,
          offlineDownloadable: md.offlineDownloadable === true,
          updatedAt: toMillis(md.updatedAt),
        };
        if (d.id === 'global') {
          globalManifest = parsed;
        }
        const prev = byVersion.get(parsed.version);
        if (!prev || parsed.updatedAt >= prev.updatedAt) {
          byVersion.set(parsed.version, parsed);
        }
      }
      const sortedList = Array.from(byVersion.values()).sort((a, b) => {
        const verCmp = compareModelVersions(b.version, a.version);
        if (verCmp !== 0) return verCmp;
        return b.updatedAt - a.updatedAt;
      });
      setAvailableModels(sortedList);
      // Cloud Brain ALWAYS tracks the strictly latest deployed version
      if (sortedList.length > 0 && globalManifest) {
        const latestCmp = compareModelVersions(sortedList[0].version, globalManifest.version);
        setBrainManifest(
          latestCmp > 0 || (latestCmp === 0 && sortedList[0].updatedAt >= globalManifest.updatedAt)
            ? sortedList[0]
            : globalManifest
        );
      } else if (sortedList.length > 0) {
        setBrainManifest(sortedList[0]);
      } else if (globalManifest) {
        setBrainManifest(globalManifest);
      }
    } catch (err) {
      console.warn('Cloud brain manifest hydration notice:', err);
    }

    try {
      const picSnap = await getDocs(
        query(collection(db, 'riaPictureTraining'), where('isPublic', '==', true), limit(50))
      );
      const pics: RiaPictureSample[] = picSnap.docs
        .map((d) => {
          const pd = d.data();
          return {
            id: d.id,
            ownerId: String(pd.ownerId || ''),
            title: String(pd.title || ''),
            tags: String(pd.tags || ''),
            svg: String(pd.svg || ''),
            css: String(pd.css || ''),
            description: String(pd.description || ''),
            isPublic: Boolean(pd.isPublic),
            createdAt: toMillis(pd.createdAt),
            updatedAt: toMillis(pd.updatedAt),
          };
        })
        .sort((a, b) => b.updatedAt - a.updatedAt);
      setPictureSamples(pics);
      if (isCurrentUserAdmin()) {
        authFetch('/api/brain/pictures-sync', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ pictures: pics }),
        }).catch(() => {});
      }
    } catch (err) {
      console.warn('Picture training hydration notice:', err);
    }

    try {
      const dictSnap = await getDoc(doc(db, 'riaDictionary', 'global'));
      if (dictSnap.exists()) {
        const dd = dictSnap.data();
        const cloudEntries: Record<string, string> = {};
        if (dd.entries && typeof dd.entries === 'object' && !Array.isArray(dd.entries)) {
          for (const [k, v] of Object.entries(dd.entries as Record<string, unknown>)) {
            if (typeof v === 'string' && v.trim()) {
              cloudEntries[k.toLowerCase().trim()] = v.trim();
            }
          }
        }
        const cloudSyn: Record<string, string[]> = {};
        if (dd.synonyms && typeof dd.synonyms === 'object' && !Array.isArray(dd.synonyms)) {
          for (const [k, v] of Object.entries(dd.synonyms as Record<string, unknown>)) {
            if (Array.isArray(v)) {
              const cleaned = v.map((s) => String(s).toLowerCase().trim()).filter(Boolean);
              if (cleaned.length > 0) cloudSyn[k.toLowerCase().trim()] = cleaned;
            }
          }
        }
        if (Object.keys(cloudEntries).length > 0) {
          setCustomDictionary((prev) => {
            const merged = { ...prev, ...cloudEntries };
            try {
              localStorage.setItem('ria_admin_custom_dict', JSON.stringify(merged));
            } catch {
              // Ignore storage errors
            }
            return merged;
          });
        }
        if (Object.keys(cloudSyn).length > 0) {
          setSynonyms((prev) => {
            const merged = { ...prev, ...cloudSyn };
            try {
              localStorage.setItem('ria_admin_synonyms', JSON.stringify(merged));
            } catch {
              // Ignore storage errors
            }
            return merged;
          });
        }
      }
    } catch (err) {
      console.warn('Dictionary hydration notice:', err);
    }
  };

  // Firebase auth observer & Firestore hydration
  useEffect(() => {
    let authSettled = false;
    const authFallbackTimer = window.setTimeout(() => {
      if (!authSettled) {
        setAuthReady(true);
        hydratePublicCloudBrain().catch(() => {});
      }
    }, 2500);

    const unsub = onAuthStateChanged(auth, async (signedUser) => {
      authSettled = true;
      window.clearTimeout(authFallbackTimer);
      setUser(signedUser);
      setAuthReady(true);
      if (!signedUser) {
        guestMessagesRef.current.clear();
        setProfile(null);
        setConversations([]);
        setActiveConversationId(null);
        setMessages([]);
        setMemories([]);
        setFiles([]);
        setApiKeys([]);
        setUsageLogs([]);
        setTransactions([]);
        setTrainingSamples([]);
        setLearningQueue([]);
        // Still load public Cloud Brain manifest & pictures so guests can chat without signing in
        hydratePublicCloudBrain().catch(() => {});
        return;
      }

      setOfflineGuest(false);
      setShowAuthModal(false);

      // Hydrate saved local IndexedDB data only for signed-in users
      Promise.all([
        idbStore.listConversations(),
        idbStore.listMemories(),
        idbStore.listFiles(),
      ])
        .then(([c, m, f]) => {
          setConversations(c);
          setMemories(m);
          setFiles(f);
          if (c.length > 0) {
            setActiveConversationId((prev) => prev || c[0].id);
          }
        })
        .catch(() => {});

      // Email/password accounts must verify their email before Firestore owner writes (prevents permission-denied errors)
      if (!signedUser.emailVerified) {
        await hydratePublicCloudBrain();
        return;
      }

      // Load or create user profile
      try {
        const userRef = doc(db, 'users', signedUser.uid);
        const snap = await getDoc(userRef);
        if (snap.exists()) {
          const d = snap.data();
          setProfile({
            uid: signedUser.uid,
            email: String(d.email || signedUser.email || ''),
            displayName: String(d.displayName || signedUser.displayName || 'Builder'),
            photoURL: d.photoURL ? String(d.photoURL) : undefined,
            planId: (d.planId as PlanId) || 'starter',
            monthlyTokenLimit: Number(d.monthlyTokenLimit || 250_000),
            tokensUsed: Number(d.tokensUsed || 0),
            creditBalanceUsd: Number(d.creditBalanceUsd || 0),
          });
        } else {
          const fresh: UserProfileData = {
            uid: signedUser.uid,
            email: signedUser.email || 'user@example.com',
            displayName: (signedUser.displayName || 'Builder').slice(0, 120),
            photoURL: (signedUser.photoURL || '').slice(0, 500),
            planId: 'starter',
            monthlyTokenLimit: 250_000,
            tokensUsed: 0,
            creditBalanceUsd: 0,
          };
          await setDoc(userRef, {
            ...fresh,
            createdAt: serverTimestamp(),
            updatedAt: serverTimestamp(),
          });
          setProfile(fresh);
        }
      } catch (err) {
        console.warn('User profile hydration notice:', err);
      }

      // Hydrate owner-scoped collections with bounded queries independently (no composite index required)
      try {
        const [memRes, keyRes, usageRes, txRes, relRes] = await Promise.allSettled([
          getDocs(query(collection(db, 'memories'), where('ownerId', '==', signedUser.uid), limit(50))),
          getDocs(query(collection(db, 'apiKeys'), where('ownerId', '==', signedUser.uid), limit(30))),
          getDocs(query(collection(db, 'usageLogs'), where('ownerId', '==', signedUser.uid), limit(50))),
          getDocs(query(collection(db, 'transactions'), where('ownerId', '==', signedUser.uid), limit(30))),
          getDocs(query(collection(db, 'sourceReleases'), where('isPublic', '==', true), limit(15))),
        ]);

        if (memRes.status === 'fulfilled') {
          const cloudMemories: MemoryEntry[] = memRes.value.docs.map((d) => {
            const data = d.data();
            return {
              id: d.id,
              ownerId: String(data.ownerId),
              title: String(data.title),
              content: String(data.content),
              category: data.category as MemoryEntry['category'],
              sourceType: data.sourceType as MemoryEntry['sourceType'],
              tokenEstimate: Number(data.tokenEstimate || 0),
              createdAt: toMillis(data.createdAt),
              updatedAt: toMillis(data.updatedAt),
            };
          });
          if (cloudMemories.length > 0) {
            for (const m of cloudMemories) await idbStore.saveMemory(m);
            setMemories((prev) => {
              const byId = new Map(prev.map((x) => [x.id, x]));
              cloudMemories.forEach((x) => byId.set(x.id, x));
              return Array.from(byId.values()).sort((a, b) => b.updatedAt - a.updatedAt);
            });
          }
        }

        if (keyRes.status === 'fulfilled') {
          const loadedKeys: ApiKeyItem[] = keyRes.value.docs.map((d) => {
            const data = d.data();
            return {
              id: d.id,
              ownerId: String(data.ownerId),
              name: String(data.name),
              keyPrefix: String(data.keyPrefix),
              keyHash: String(data.keyHash),
              rpmLimit: Number(data.rpmLimit),
              tpmLimit: Number(data.tpmLimit),
              dailyTokenLimit: Number(data.dailyTokenLimit),
              totalRequests: Number(data.totalRequests || 0),
              totalTokens: Number(data.totalTokens || 0),
              status: data.status as 'active' | 'revoked',
              createdAt: toMillis(data.createdAt),
              updatedAt: toMillis(data.updatedAt),
            };
          });
          setApiKeys(loadedKeys);

          // Register active hashed keys with server registry & ensure Firestore /apiKeyLookup stays synced cleanly
          loadedKeys.forEach((k) => {
            if (k.status === 'active') {
              authFetch('/api/keys/register', {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify({
                  keyHash: k.keyHash,
                  keyPrefix: k.keyPrefix,
                  ownerId: k.ownerId,
                  rpmLimit: k.rpmLimit,
                  tpmLimit: k.tpmLimit,
                  dailyTokenLimit: k.dailyTokenLimit,
                  status: k.status,
                }),
              }).catch(() => {});
            }
            if (/^[a-f0-9]{64}$/.test(k.keyHash) && signedUser.emailVerified) {
              const lookupRef = doc(db, 'apiKeyLookup', k.keyHash);
              getDoc(lookupRef)
                .then((snap) => {
                  if (!snap.exists()) {
                    if (k.status !== 'active') return;
                    return setDoc(lookupRef, {
                      ownerId: k.ownerId,
                      keyPrefix: k.keyPrefix,
                      rpmLimit: k.rpmLimit,
                      tpmLimit: k.tpmLimit,
                      dailyTokenLimit: k.dailyTokenLimit,
                      totalRequests: 0,
                      totalTokens: 0,
                      status: 'active',
                      createdAt: serverTimestamp(),
                      updatedAt: serverTimestamp(),
                    });
                  }
                  const ld = snap.data();
                  const reqs = Number(ld.totalRequests || 0);
                  const toks = Number(ld.totalTokens || 0);
                  if (reqs > k.totalRequests || toks > k.totalTokens) {
                    setApiKeys((prev) =>
                      prev.map((item) =>
                        item.keyHash === k.keyHash
                          ? {
                              ...item,
                              totalRequests: Math.max(item.totalRequests, reqs),
                              totalTokens: Math.max(item.totalTokens, toks),
                            }
                          : item
                      )
                    );
                  }
                })
                .catch(() => {});
            }
          });
        }

        if (usageRes.status === 'fulfilled') {
          setUsageLogs(
            usageRes.value.docs
              .map((d) => {
                const data = d.data();
                return {
                  id: d.id,
                  ownerId: String(data.ownerId),
                  source: data.source as UsageLogItem['source'],
                  keyPrefix: data.keyPrefix ? String(data.keyPrefix) : undefined,
                  model: String(data.model),
                  inputTokens: Number(data.inputTokens || 0),
                  outputTokens: Number(data.outputTokens || 0),
                  thinkingTokens: Number(data.thinkingTokens || 0),
                  totalTokens: Number(data.totalTokens || 0),
                  costUsd: Number(data.costUsd || 0),
                  latencyMs: Number(data.latencyMs || 0),
                  status: data.status as UsageLogItem['status'],
                  createdAt: toMillis(data.createdAt),
                };
              })
              .sort((a, b) => b.createdAt - a.createdAt)
          );
        }

        if (txRes.status === 'fulfilled') {
          setTransactions(
            txRes.value.docs
              .map((d) => {
                const data = d.data();
                return {
                  id: d.id,
                  ownerId: String(data.ownerId),
                  reference: String(data.reference),
                  amountNgn: Number(data.amountNgn || 0),
                  amountUsd: Number(data.amountUsd || 0),
                  currency: (data.currency as 'NGN' | 'USD') || 'NGN',
                  planId: data.planId as PlanId | 'topup',
                  tokensCredited: Number(data.tokensCredited || 0),
                  status: data.status as TransactionItem['status'],
                  channel: String(data.channel || 'paystack'),
                  description: String(data.description || ''),
                  createdAt: toMillis(data.createdAt),
                  updatedAt: toMillis(data.updatedAt),
                };
              })
              .sort((a, b) => b.createdAt - a.createdAt)
          );
        }

        if (relRes.status === 'fulfilled') {
          setReleases(
            relRes.value.docs
              .map((d) => {
                const data = d.data();
                return {
                  id: d.id,
                  ownerId: String(data.ownerId),
                  version: String(data.version),
                  license: String(data.license),
                  runtime: String(data.runtime),
                  notes: String(data.notes),
                  fileCount: Number(data.fileCount || 0),
                  isPublic: Boolean(data.isPublic),
                  createdAt: toMillis(data.createdAt),
                };
              })
              .sort((a, b) => b.createdAt - a.createdAt)
          );
        }
      } catch (err) {
        console.warn('Firestore hydration notice:', err);
      }

      await hydratePublicCloudBrain();

      // Hydrate Admin-only corpus & usage learning queue
      const signedIsAdmin = Boolean(signedUser.emailVerified && isAdminEmail(signedUser.email));
      if (signedIsAdmin) {
        try {
          const [sampleSnap, queueSnap] = await Promise.all([
            getDocs(query(collection(db, 'riaTrainingData'), limit(200))),
            getDocs(query(collection(db, 'learningQueue'), limit(100))),
          ]);
          setTrainingSamples(
            sampleSnap.docs
              .map((d) => {
                const data = d.data();
                return {
                  id: d.id,
                  ownerId: String(data.ownerId),
                  kind: data.kind as RiaTrainingSample['kind'],
                  prompt: String(data.prompt),
                  response: String(data.response),
                  intent: String(data.intent),
                  source: data.source as RiaTrainingSample['source'],
                  createdAt: toMillis(data.createdAt),
                  updatedAt: toMillis(data.updatedAt),
                };
              })
              .sort((a, b) => b.updatedAt - a.updatedAt)
          );
          setLearningQueue(
            queueSnap.docs
              .map((d) => {
                const data = d.data();
                return {
                  id: d.id,
                  submittedBy: String(data.submittedBy),
                  prompt: String(data.prompt),
                  response: String(data.response),
                  feedback: data.feedback as LearningQueueItem['feedback'],
                  status: data.status as LearningQueueItem['status'],
                  createdAt: toMillis(data.createdAt),
                  updatedAt: toMillis(data.updatedAt),
                };
              })
              .sort((a, b) => b.createdAt - a.createdAt)
          );
        } catch (err) {
          console.warn('Admin corpus hydration notice:', err);
        }
      } else {
        try {
          const ownQueueSnap = await getDocs(
            query(collection(db, 'learningQueue'), where('submittedBy', '==', signedUser.uid), limit(30))
          );
          setLearningQueue(
            ownQueueSnap.docs
              .map((d) => {
                const data = d.data();
                return {
                  id: d.id,
                  submittedBy: String(data.submittedBy),
                  prompt: String(data.prompt),
                  response: String(data.response),
                  feedback: data.feedback as LearningQueueItem['feedback'],
                  status: data.status as LearningQueueItem['status'],
                  createdAt: toMillis(data.createdAt),
                  updatedAt: toMillis(data.updatedAt),
                };
              })
              .sort((a, b) => b.createdAt - a.createdAt)
          );
        } catch (err) {
          console.warn('User learning queue hydration notice:', err);
        }
      }
    });
    return () => {
      window.clearTimeout(authFallbackTimer);
      unsub();
    };
  }, [authTick]);

  const handleOpenSignIn = (modeChoice: 'signin' | 'signup' = 'signin') => {
    setAuthModalMode(modeChoice);
    setShowAuthModal(true);
  };

  const handleResendVerification = async () => {
    setVerifyNotice(null);
    try {
      await resendVerificationEmail();
      setVerifyNotice('Verification email sent! Check your inbox or spam folder.');
    } catch (err) {
      setVerifyNotice(err instanceof Error ? err.message : 'Could not send verification email.');
    }
  };

  const handleRefreshVerification = async () => {
    setCheckingVerify(true);
    setVerifyNotice(null);
    try {
      const updated = await refreshCurrentUser();
      if (updated?.emailVerified) {
        setUser(updated);
        setAuthTick((t) => t + 1);
      } else {
        setVerifyNotice('Not verified yet — click the link in your email first, then tap again.');
      }
    } catch {
      setVerifyNotice('Could not refresh verification status. Please try again.');
    } finally {
      setCheckingVerify(false);
    }
  };

  const handleAppendMessages = async (
    convId: string,
    newMsgs: MessageItem[],
    titleHint: string,
    modelName: string,
    thinkingLevel: ThinkingLevel
  ) => {
    const addedTokens = newMsgs.reduce((acc, m) => acc + m.tokens.total, 0);
    const existing = conversations.find((c) => c.id === convId);
    const updatedMeta: ConversationMeta = {
      id: convId,
      ownerId: user?.uid,
      title: existing?.title || titleHint || 'New conversation',
      mode,
      thinkingLevel,
      model: modelName,
      messageCount: (existing?.messageCount || 0) + newMsgs.length,
      tokenCount: (existing?.tokenCount || 0) + addedTokens,
      createdAt: existing?.createdAt || Date.now(),
      updatedAt: Date.now(),
    };

    // Guest sessions stay strictly in memory (never saved to IndexedDB or Firestore)
    if (user) {
      await idbStore.saveConversation(updatedMeta);
      for (const m of newMsgs) {
        await idbStore.saveMessage(m);
      }
      setMessages((prev) => [...prev.filter((m) => m.conversationId === convId), ...newMsgs]);
    } else {
      const nextThread = [...(guestMessagesRef.current.get(convId) || []), ...newMsgs];
      guestMessagesRef.current.set(convId, nextThread);
      setMessages(nextThread);
    }
    setConversations((prev) => [updatedMeta, ...prev.filter((c) => c.id !== convId)]);
    setActiveConversationId(convId);

    // Sync compact conversation metadata to Firestore only if signed in & verified
    if (user?.emailVerified) {
      try {
        const ref = doc(db, 'conversations', convId);
        if (existing) {
          await updateDoc(ref, {
            title: updatedMeta.title.slice(0, 160),
            mode: updatedMeta.mode,
            thinkingLevel: updatedMeta.thinkingLevel,
            model: updatedMeta.model.slice(0, 64),
            messageCount: updatedMeta.messageCount,
            tokenCount: updatedMeta.tokenCount,
            updatedAt: serverTimestamp(),
          });
        } else {
          await setDoc(ref, {
            ownerId: user.uid,
            title: updatedMeta.title.slice(0, 160),
            mode: updatedMeta.mode,
            thinkingLevel: updatedMeta.thinkingLevel,
            model: updatedMeta.model.slice(0, 64),
            messageCount: updatedMeta.messageCount,
            tokenCount: updatedMeta.tokenCount,
            createdAt: serverTimestamp(),
            updatedAt: serverTimestamp(),
          });
        }
      } catch (err) {
        console.warn('Conversation cloud sync skipped:', err);
      }
    }
  };

  const handleDeleteConversation = async (id: string) => {
    if (user) {
      await idbStore.deleteConversation(id);
    } else {
      guestMessagesRef.current.delete(id);
    }
    setConversations((prev) => prev.filter((c) => c.id !== id));
    if (activeConversationId === id) {
      setActiveConversationId(null);
      setMessages([]);
    }
    if (user?.emailVerified) {
      deleteDoc(doc(db, 'conversations', id)).catch(() => {});
    }
  };

  const handleAddMemory = async (item: {
    title: string;
    content: string;
    category: MemoryEntry['category'];
    sourceType: MemoryEntry['sourceType'];
  }) => {
    const id = generateSafeId('mem');
    const entry: MemoryEntry = {
      id,
      ownerId: user?.uid,
      title: item.title.slice(0, 160),
      content: item.content.slice(0, 20000),
      category: item.category,
      sourceType: item.sourceType,
      tokenEstimate: estimateTokenCount(item.content),
      createdAt: Date.now(),
      updatedAt: Date.now(),
    };
    if (user) {
      await idbStore.saveMemory(entry);
    }
    setMemories((prev) => [entry, ...prev]);

    if (user?.emailVerified) {
      try {
        await setDoc(doc(db, 'memories', id), {
          ownerId: user.uid,
          title: entry.title,
          content: entry.content,
          category: entry.category,
          sourceType: entry.sourceType,
          tokenEstimate: entry.tokenEstimate,
          createdAt: serverTimestamp(),
          updatedAt: serverTimestamp(),
        });
      } catch (err) {
        console.warn('Memory cloud sync skipped:', err);
      }
    }
  };

  const handleDeleteMemory = async (id: string) => {
    if (user) {
      await idbStore.deleteMemory(id);
    }
    setMemories((prev) => prev.filter((m) => m.id !== id));
    if (user?.emailVerified) {
      try {
        await deleteDoc(doc(db, 'memories', id));
      } catch (err) {
        console.warn('Memory cloud delete skipped:', err);
      }
    }
  };

  const handleBulkDeleteMemories = async (ids: string[]) => {
    if (ids.length === 0) return;
    const idSet = new Set(ids);
    if (user) {
      await Promise.all(ids.map((id) => idbStore.deleteMemory(id).catch(() => {})));
    }
    setMemories((prev) => prev.filter((m) => !idSet.has(m.id)));
    if (user?.emailVerified) {
      await Promise.all(
        ids.map((id) => deleteDoc(doc(db, 'memories', id)).catch(() => {}))
      );
    }
  };

  const handleSaveGeneratedFile = async (file: GeneratedFile) => {
    if (user) {
      await idbStore.saveFile(file);
    }
    setFiles((prev) => [file, ...prev]);
  };

  const handleDeleteFile = async (id: string) => {
    if (user) {
      await idbStore.deleteFile(id);
    }
    setFiles((prev) => prev.filter((f) => f.id !== id));
  };

  const handleRecordUsage = async (entry: {
    source: UsageLogItem['source'];
    keyPrefix?: string;
    model: string;
    inputTokens: number;
    outputTokens: number;
    thinkingTokens: number;
    totalTokens: number;
    costUsd: number;
    latencyMs: number;
    status: UsageLogItem['status'];
  }) => {
    const id = generateSafeId('log');
    const localLog: UsageLogItem = {
      id,
      ownerId: user?.uid || 'local',
      ...entry,
      createdAt: Date.now(),
    };
    setUsageLogs((prev) => [localLog, ...prev]);
    if (!user?.emailVerified) return;

    try {
      await setDoc(doc(db, 'usageLogs', id), {
        ownerId: user.uid,
        source: entry.source,
        ...(entry.keyPrefix ? { keyPrefix: entry.keyPrefix.slice(0, 24) } : {}),
        model: entry.model.slice(0, 64),
        inputTokens: entry.inputTokens,
        outputTokens: entry.outputTokens,
        thinkingTokens: entry.thinkingTokens,
        totalTokens: entry.totalTokens,
        costUsd: entry.costUsd,
        latencyMs: entry.latencyMs,
        status: entry.status,
        createdAt: serverTimestamp(),
      });

      if (profile && entry.totalTokens > 0 && entry.source !== 'local') {
        const nextUsed = profile.tokensUsed + entry.totalTokens;
        setProfile({ ...profile, tokensUsed: nextUsed });
        await updateDoc(doc(db, 'users', user.uid), {
          tokensUsed: nextUsed,
          updatedAt: serverTimestamp(),
        });
      }
    } catch (err) {
      console.warn('Usage metering write failed:', err);
    }
  };

  const handleCreateApiKey = async (opts: {
    name: string;
    rpmLimit: number;
    tpmLimit: number;
    dailyTokenLimit: number;
  }): Promise<string | null> => {
    if (!user) throw new Error('Sign in to generate API keys.');
    if (!user.emailVerified) {
      throw new Error('Verify your email via the banner above before generating API keys.');
    }
    const { rawKey, prefix } = generateRiaApiKey();
    const keyHash = await sha256HexClient(rawKey);
    const id = generateSafeId('key');

    const record: ApiKeyItem = {
      id,
      ownerId: user.uid,
      name: opts.name.slice(0, 100),
      keyPrefix: prefix,
      keyHash,
      rpmLimit: opts.rpmLimit,
      tpmLimit: opts.tpmLimit,
      dailyTokenLimit: opts.dailyTokenLimit,
      totalRequests: 0,
      totalTokens: 0,
      status: 'active',
      createdAt: Date.now(),
      updatedAt: Date.now(),
    };

    try {
      await Promise.all([
        setDoc(doc(db, 'apiKeys', id), {
          ownerId: record.ownerId,
          name: record.name,
          keyPrefix: record.keyPrefix,
          keyHash: record.keyHash,
          rpmLimit: record.rpmLimit,
          tpmLimit: record.tpmLimit,
          dailyTokenLimit: record.dailyTokenLimit,
          totalRequests: 0,
          totalTokens: 0,
          status: 'active',
          createdAt: serverTimestamp(),
          updatedAt: serverTimestamp(),
        }),
        setDoc(doc(db, 'apiKeyLookup', record.keyHash), {
          ownerId: record.ownerId,
          keyPrefix: record.keyPrefix,
          rpmLimit: record.rpmLimit,
          tpmLimit: record.tpmLimit,
          dailyTokenLimit: record.dailyTokenLimit,
          totalRequests: 0,
          totalTokens: 0,
          status: 'active',
          createdAt: serverTimestamp(),
          updatedAt: serverTimestamp(),
        }),
      ]);
      await authFetch('/api/keys/register', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          keyHash: record.keyHash,
          keyPrefix: record.keyPrefix,
          ownerId: record.ownerId,
          rpmLimit: record.rpmLimit,
          tpmLimit: record.tpmLimit,
          dailyTokenLimit: record.dailyTokenLimit,
          status: 'active',
        }),
      }).catch(() => {});
      setApiKeys((prev) => [record, ...prev]);
      return rawKey;
    } catch (err) {
      throw new Error(err instanceof Error ? err.message : 'Failed to create API key.');
    }
  };

  const handleUpdateKeyLimits = async (
    key: ApiKeyItem,
    limits: { rpmLimit: number; tpmLimit: number; dailyTokenLimit: number }
  ) => {
    if (!user) throw new Error('Sign in first.');
    if (!user.emailVerified) {
      throw new Error('Verify your email via the banner above before updating API key limits.');
    }
    try {
      const lookupRef = doc(db, 'apiKeyLookup', key.keyHash);
      const lookupSnap = await getDoc(lookupRef);
      const lookupWrite = lookupSnap.exists()
        ? updateDoc(lookupRef, {
            rpmLimit: limits.rpmLimit,
            tpmLimit: limits.tpmLimit,
            dailyTokenLimit: limits.dailyTokenLimit,
            updatedAt: serverTimestamp(),
          })
        : key.status === 'active'
          ? setDoc(lookupRef, {
              ownerId: key.ownerId,
              keyPrefix: key.keyPrefix,
              rpmLimit: limits.rpmLimit,
              tpmLimit: limits.tpmLimit,
              dailyTokenLimit: limits.dailyTokenLimit,
              totalRequests: 0,
              totalTokens: 0,
              status: 'active',
              createdAt: serverTimestamp(),
              updatedAt: serverTimestamp(),
            })
          : Promise.resolve();

      await Promise.all([
        updateDoc(doc(db, 'apiKeys', key.id), {
          rpmLimit: limits.rpmLimit,
          tpmLimit: limits.tpmLimit,
          dailyTokenLimit: limits.dailyTokenLimit,
          updatedAt: serverTimestamp(),
        }),
        lookupWrite,
      ]);
      await authFetch('/api/keys/register', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          keyHash: key.keyHash,
          keyPrefix: key.keyPrefix,
          ownerId: key.ownerId,
          rpmLimit: limits.rpmLimit,
          tpmLimit: limits.tpmLimit,
          dailyTokenLimit: limits.dailyTokenLimit,
          status: key.status,
        }),
      }).catch(() => {});
      setApiKeys((prev) =>
        prev.map((k) => (k.id === key.id ? { ...k, ...limits, updatedAt: Date.now() } : k))
      );
    } catch (err) {
      throw new Error(err instanceof Error ? err.message : 'Failed to update API key limits.');
    }
  };

  const handleRevokeKey = async (key: ApiKeyItem) => {
    if (!user) throw new Error('Sign in first.');
    if (!user.emailVerified) {
      throw new Error('Verify your email via the banner above before revoking API keys.');
    }
    try {
      const lookupRef = doc(db, 'apiKeyLookup', key.keyHash);
      const lookupSnap = await getDoc(lookupRef);
      await Promise.all([
        updateDoc(doc(db, 'apiKeys', key.id), {
          status: 'revoked',
          updatedAt: serverTimestamp(),
        }),
        lookupSnap.exists()
          ? updateDoc(lookupRef, {
              status: 'revoked',
              updatedAt: serverTimestamp(),
            })
          : Promise.resolve(),
      ]);
      await authFetch(`/api/keys/${key.keyHash}`, { method: 'DELETE' }).catch(() => {});
      setApiKeys((prev) => prev.map((k) => (k.id === key.id ? { ...k, status: 'revoked' } : k)));
    } catch (err) {
      throw new Error(err instanceof Error ? err.message : 'Failed to revoke API key.');
    }
  };

  const handleStartPaystackCheckout = async (params: {
    planId: PlanId | 'topup';
    amountNgn: number;
    amountUsd: number;
    tokensCredited: number;
    description: string;
  }) => {
    if (!user) throw new Error('Please sign in first.');
    if (!user.emailVerified) {
      throw new Error('Verify your email via the banner above before starting Paystack checkout.');
    }
    const res = await authFetch('/api/paystack/initialize', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        email: user.email || 'user@example.com',
        amountNgn: params.amountNgn,
        planId: params.planId,
        tokensCredited: params.tokensCredited,
      }),
    });
    const data = (await res.json()) as {
      configured?: boolean;
      publicKey?: string;
      reference?: string;
      authorization_url?: string;
      access_code?: string;
      message?: string;
      error?: string;
    };
    if (!res.ok) throw new Error(data.error || 'Paystack initialization failed.');

    const ref = data.reference || `ria_${Date.now()}`;
    const txId = generateSafeId('tx');
    const tx: TransactionItem = {
      id: txId,
      ownerId: user.uid,
      reference: ref,
      amountNgn: params.amountNgn,
      amountUsd: params.amountUsd,
      currency: 'NGN',
      planId: params.planId,
      tokensCredited: params.tokensCredited,
      status: 'pending',
      channel: 'paystack',
      description: params.description.slice(0, 200),
      createdAt: Date.now(),
      updatedAt: Date.now(),
    };
    await setDoc(doc(db, 'transactions', txId), {
      ownerId: tx.ownerId,
      reference: tx.reference,
      amountNgn: tx.amountNgn,
      amountUsd: tx.amountUsd,
      currency: tx.currency,
      planId: tx.planId,
      tokensCredited: tx.tokensCredited,
      status: 'pending',
      channel: tx.channel,
      description: tx.description,
      createdAt: serverTimestamp(),
      updatedAt: serverTimestamp(),
    });
    setTransactions((prev) => [tx, ...prev]);

    const activePubKey = data.publicKey || paystackPublicKey;
    const w = window as unknown as {
      PaystackPop?: {
        setup: (opts: {
          key: string;
          email: string;
          amount: number;
          currency: string;
          ref: string;
          access_code?: string;
          callback: (resp: { reference?: string }) => void;
          onClose: () => void;
        }) => { openIframe: () => void };
      };
    };

    if (data.configured && data.access_code && activePubKey && !w.PaystackPop?.setup) {
      await new Promise<void>((resolve) => {
        const existing = document.querySelector('script[src="https://js.paystack.co/v1/inline.js"]') as HTMLScriptElement | null;
        if (existing) {
          existing.addEventListener('load', () => resolve(), { once: true });
          existing.addEventListener('error', () => resolve(), { once: true });
          window.setTimeout(resolve, 4500);
          return;
        }
        const script = document.createElement('script');
        script.src = 'https://js.paystack.co/v1/inline.js';
        script.async = true;
        script.onload = () => resolve();
        script.onerror = () => resolve();
        window.setTimeout(resolve, 4500);
        document.head.appendChild(script);
      });
    }

    if (data.configured && data.access_code && activePubKey && w.PaystackPop?.setup) {
      return await new Promise<{ authorizationUrl?: string; message?: string }>((resolve) => {
        try {
          const handler = w.PaystackPop!.setup({
            key: activePubKey,
            email: user.email || 'user@example.com',
            amount: Math.round(params.amountNgn * 100),
            currency: 'NGN',
            ref,
            access_code: data.access_code,
            callback: () => {
              void handleVerifyTransaction(tx)
                .then((msg) => resolve({ message: msg }))
                .catch((err) =>
                  resolve({
                    authorizationUrl: data.authorization_url,
                    message: err instanceof Error ? err.message : 'Payment completed — click Verify below.',
                  })
                );
            },
            onClose: () => {
              resolve({
                authorizationUrl: data.authorization_url,
                message: 'Checkout window closed. Click Open Paystack checkout or Verify if you already paid.',
              });
            },
          });
          handler.openIframe();
        } catch {
          resolve({ authorizationUrl: data.authorization_url, message: data.message });
        }
      });
    }

    return { authorizationUrl: data.authorization_url, message: data.message };
  };

  const handleVerifyTransaction = async (tx: TransactionItem): Promise<string> => {
    const res = await authFetch(`/api/paystack/verify/${encodeURIComponent(tx.reference)}`);
    const data = (await res.json()) as {
      configured?: boolean;
      verified?: boolean;
      status?: 'pending' | 'success' | 'failed';
      channel?: string;
      message?: string;
      error?: string;
    };
    if (!res.ok) {
      return data.error || 'Could not verify transaction with Paystack.';
    }
    if (!data.configured) {
      return data.message || 'PAYSTACK_SECRET_KEY is not configured on the server.';
    }
    if (data.status && data.status !== 'pending' && user) {
      await updateDoc(doc(db, 'transactions', tx.id), {
        status: data.status,
        channel: (data.channel || 'paystack').slice(0, 40),
        tokensCredited: data.verified ? tx.tokensCredited : 0,
        updatedAt: serverTimestamp(),
      });
      setTransactions((prev) =>
        prev.map((t) => (t.id === tx.id ? { ...t, status: data.status!, channel: data.channel || 'paystack' } : t))
      );
      if (data.verified && profile) {
        const nextLimit =
          tx.planId === 'topup' ? profile.monthlyTokenLimit + tx.tokensCredited : tx.tokensCredited;
        const nextPlan = tx.planId === 'topup' ? profile.planId : tx.planId;
        await updateDoc(doc(db, 'users', user.uid), {
          planId: nextPlan,
          monthlyTokenLimit: nextLimit,
          updatedAt: serverTimestamp(),
        });
        setProfile({ ...profile, planId: nextPlan, monthlyTokenLimit: nextLimit });
      }
      return data.verified ? 'Payment verified and token allowance updated.' : `Transaction status: ${data.status}.`;
    }
    return 'Transaction is still pending on Paystack.';
  };

  // Auto-verify when Paystack redirects back with ?reference=... or ?trxref=...
  useEffect(() => {
    if (!user || transactions.length === 0) return;
    const params = new URLSearchParams(window.location.search);
    const ref = params.get('reference') || params.get('trxref');
    if (!ref || autoVerifiedRef.current === ref) return;
    const match = transactions.find((t) => t.reference === ref && t.status === 'pending');
    if (!match) return;
    autoVerifiedRef.current = ref;
    setActiveView('billing');
    void handleVerifyTransaction(match).finally(() => {
      params.delete('reference');
      params.delete('trxref');
      const next = `${window.location.pathname}${params.toString() ? `?${params.toString()}` : ''}${window.location.hash}`;
      window.history.replaceState({}, '', next);
    });
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [user, transactions]);

  const handlePublishRelease = async (notes: string, version: string) => {
    if (!user || !isAdmin) throw new Error('Only the verified Admin can publish release manifests.');
    const id = generateSafeId('rel');
    const { getOpenSourceManifest } = await import('./lib/sourceExporter');
    const filesCount = getOpenSourceManifest().length;
    await setDoc(doc(db, 'sourceReleases', id), {
      ownerId: user.uid,
      version: version.slice(0, 32),
      license: 'MIT',
      runtime: 'Browser WASM + IndexedDB + Express',
      notes: notes.slice(0, 2000),
      fileCount: filesCount,
      isPublic: true,
      createdAt: serverTimestamp(),
    });
    setReleases((prev) => [
      {
        id,
        ownerId: user.uid,
        version,
        license: 'MIT',
        runtime: 'Browser WASM + IndexedDB + Express',
        notes,
        fileCount: filesCount,
        isPublic: true,
        createdAt: Date.now(),
      },
      ...prev,
    ]);
  };

  const handleAddTrainingSample = async (sample: {
    kind: RiaTrainingSample['kind'];
    intent: string;
    prompt: string;
    response: string;
    source?: RiaTrainingSample['source'];
  }) => {
    if (!user || !isAdmin) throw new Error('Only the verified Admin can edit the training corpus.');
    const id = generateSafeId('smp');
    const cleanPrompt = sample.prompt.trim().slice(0, 8000);
    const cleanResponse = sample.response.trim().slice(0, 20000);
    const cleanIntent = sample.intent.trim().toLowerCase().slice(0, 64) || 'general';
    const src = sample.source || 'admin';
    await setDoc(doc(db, 'riaTrainingData', id), {
      ownerId: user.uid,
      kind: sample.kind,
      prompt: cleanPrompt,
      response: cleanResponse,
      intent: cleanIntent,
      source: src,
      createdAt: serverTimestamp(),
      updatedAt: serverTimestamp(),
    });
    const created: RiaTrainingSample = {
      id,
      ownerId: user.uid,
      kind: sample.kind,
      prompt: cleanPrompt,
      response: cleanResponse,
      intent: cleanIntent,
      source: src,
      createdAt: Date.now(),
      updatedAt: Date.now(),
    };
    setTrainingSamples((prev) => [created, ...prev]);
    if (isCurrentUserAdmin()) {
      authFetch('/api/brain/learn-sample', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ intent: cleanIntent, prompt: cleanPrompt, response: cleanResponse }),
      }).catch(() => {});
    }
  };

  const handleUpdateTrainingSample = async (
    id: string,
    patch: {
      kind: RiaTrainingSample['kind'];
      intent: string;
      prompt: string;
      response: string;
    }
  ) => {
    if (!user || !isAdmin) throw new Error('Only the verified Admin can edit the training corpus.');
    const cleanPrompt = patch.prompt.trim().slice(0, 8000);
    const cleanResponse = patch.response.trim().slice(0, 20000);
    const cleanIntent = patch.intent.trim().toLowerCase().slice(0, 64) || 'general';
    await updateDoc(doc(db, 'riaTrainingData', id), {
      kind: patch.kind,
      intent: cleanIntent,
      prompt: cleanPrompt,
      response: cleanResponse,
      updatedAt: serverTimestamp(),
    });
    setTrainingSamples((prev) =>
      prev.map((s) =>
        s.id === id
          ? { ...s, kind: patch.kind, intent: cleanIntent, prompt: cleanPrompt, response: cleanResponse, updatedAt: Date.now() }
          : s
      )
    );
    if (isCurrentUserAdmin()) {
      authFetch('/api/brain/learn-sample', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ intent: cleanIntent, prompt: cleanPrompt, response: cleanResponse }),
      }).catch(() => {});
    }
  };

  const handleDeleteTrainingSample = async (id: string) => {
    if (!user || !isAdmin) return;
    await deleteDoc(doc(db, 'riaTrainingData', id));
    setTrainingSamples((prev) => prev.filter((s) => s.id !== id));
  };

  const syncPicturesToServer = (pics: RiaPictureSample[]) => {
    if (!isCurrentUserAdmin()) return;
    authFetch('/api/brain/pictures-sync', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ pictures: pics }),
    }).catch(() => {});
  };

  const handleAddPictureSample = async (pic: {
    title: string;
    tags: string;
    svg: string;
    css: string;
    description: string;
  }) => {
    if (!user || !isAdmin) throw new Error('Only the verified Admin can add picture training samples.');
    const id = generateSafeId('pic');
    await setDoc(doc(db, 'riaPictureTraining', id), {
      ownerId: user.uid,
      title: pic.title.slice(0, 120),
      tags: pic.tags.slice(0, 500),
      svg: pic.svg.slice(0, 250000),
      css: pic.css.slice(0, 350000),
      description: pic.description.slice(0, 400),
      isPublic: true,
      createdAt: serverTimestamp(),
      updatedAt: serverTimestamp(),
    });
    const created: RiaPictureSample = {
      id,
      ownerId: user.uid,
      ...pic,
      isPublic: true,
      createdAt: Date.now(),
      updatedAt: Date.now(),
    };
    const next = [created, ...pictureSamples];
    setPictureSamples(next);
    syncPicturesToServer(next);
  };

  const handleUpdatePictureSample = async (
    id: string,
    patch: {
      title: string;
      tags: string;
      svg: string;
      css: string;
      description: string;
    }
  ) => {
    if (!user || !isAdmin) throw new Error('Only the verified Admin can update picture training samples.');
    await updateDoc(doc(db, 'riaPictureTraining', id), {
      title: patch.title.slice(0, 120),
      tags: patch.tags.slice(0, 500),
      svg: patch.svg.slice(0, 250000),
      css: patch.css.slice(0, 350000),
      description: patch.description.slice(0, 400),
      isPublic: true,
      updatedAt: serverTimestamp(),
    });
    const next = pictureSamples.map((p) =>
      p.id === id ? { ...p, ...patch, updatedAt: Date.now() } : p
    );
    setPictureSamples(next);
    syncPicturesToServer(next);
  };

  const handleDeletePictureSample = async (id: string) => {
    if (!user || !isAdmin) return;
    await deleteDoc(doc(db, 'riaPictureTraining', id));
    const next = pictureSamples.filter((p) => p.id !== id);
    setPictureSamples(next);
    syncPicturesToServer(next);
  };

  const handleLoadStarterCorpus = async () => {
    if (!user || !isAdmin) throw new Error('Only the verified Admin can load the starter corpus.');
    const existingPrompts = new Set(trainingSamples.map((s) => s.prompt.toLowerCase()));
    const toAdd = STARTER_TRAINING_CORPUS.filter((s) => !existingPrompts.has(s.prompt.toLowerCase()));
    for (const s of toAdd) {
      await handleAddTrainingSample({
        kind: s.kind,
        intent: s.intent,
        prompt: s.prompt,
        response: s.response,
        source: 'starter',
      });
    }
  };

  const handleTrainAndDeploy = async (opts: {
    version: string;
    epochs: number;
    learningRate: number;
    notes: string;
    storageBackend?: RiaBrainManifest['storageBackend'];
    weightsUrl?: string;
    offlineDownloadable?: boolean;
    onProgress: (epoch: number, loss: number) => void;
  }): Promise<RiaBrainWeights> => {
    if (!user || !isAdmin) throw new Error('Only the verified Admin can train and deploy ria-core.');

    const deployed = trainRiaBrain(trainingSamples, {
      version: opts.version,
      epochs: opts.epochs,
      learningRate: opts.learningRate,
      customDictionary,
      synonyms,
      onProgress: opts.onProgress,
    });

    const safeVer = deployed.version.trim().replace(/[^a-zA-Z0-9_-]/g, '_');
    const shards = serializeBrainToShards(deployed, 350_000);

    for (let i = 0; i < shards.length; i++) {
      await setDoc(doc(db, 'riaBrainShards', `v_${safeVer}_shard_${i}`), {
        version: deployed.version.slice(0, 32),
        shardIndex: i,
        payload: shards[i],
        isPublic: true,
        updatedAt: serverTimestamp(),
      });
    }

    let lossStr = JSON.stringify(deployed.trainingStats.lossHistory);
    if (lossStr.length > 3950) {
      const step = Math.ceil(deployed.trainingStats.lossHistory.length / 80);
      lossStr = JSON.stringify(deployed.trainingStats.lossHistory.filter((_, idx) => idx % step === 0));
    }

    const safeNotes = opts.notes.slice(0, 1000);
    const cleanWeightsUrl = opts.weightsUrl?.trim().slice(0, 500);
    const backend = opts.storageBackend || 'firestore-shards';
    const allowOffline = Boolean(opts.offlineDownloadable);
    const manifestDoc: Record<string, unknown> = {
      version: deployed.version.slice(0, 32),
      architecture: deployed.architecture.slice(0, 80),
      epochs: deployed.trainingStats.epochs,
      finalLoss: deployed.trainingStats.finalLoss,
      lossHistory: lossStr,
      vocabSize: deployed.trainingStats.vocabSize,
      parameterCount: deployed.trainingStats.parameterCount,
      ngramCount: deployed.trainingStats.ngramCount,
      qaCount: deployed.trainingStats.qaCount,
      shardCount: shards.length,
      trainedBy: user.uid,
      isPublic: true,
      notes: safeNotes,
      storageBackend: backend,
      offlineDownloadable: allowOffline,
      updatedAt: serverTimestamp(),
    };
    if (cleanWeightsUrl) {
      manifestDoc.weightsUrl = cleanWeightsUrl;
    }

    await Promise.all([
      setDoc(doc(db, 'riaBrain', 'global'), manifestDoc),
      setDoc(doc(db, 'riaBrain', `v_${safeVer}`), manifestDoc),
    ]);

    const localManifest: RiaBrainManifest = {
      version: deployed.version,
      architecture: deployed.architecture,
      epochs: deployed.trainingStats.epochs,
      finalLoss: deployed.trainingStats.finalLoss,
      lossHistory: deployed.trainingStats.lossHistory,
      vocabSize: deployed.trainingStats.vocabSize,
      parameterCount: deployed.trainingStats.parameterCount,
      ngramCount: deployed.trainingStats.ngramCount,
      qaCount: deployed.trainingStats.qaCount,
      shardCount: shards.length,
      trainedBy: user.uid,
      isPublic: true,
      notes: safeNotes,
      storageBackend: backend,
      weightsUrl: cleanWeightsUrl || undefined,
      offlineDownloadable: allowOffline,
      updatedAt: Date.now(),
    };

    const meta = await idbStore.saveModelVersion(deployed, pictureSamples);
    loadedBrainsRef.current.set(deployed.version, deployed);
    loadedPicturesRef.current.set(deployed.version, pictureSamples);
    setBrain(deployed);
    setBrainManifest(localManifest);
    setAvailableModels((prev) =>
      [localManifest, ...prev.filter((m) => m.version !== localManifest.version)].sort((a, b) => {
        const verCmp = compareModelVersions(b.version, a.version);
        return verCmp !== 0 ? verCmp : b.updatedAt - a.updatedAt;
      })
    );
    setDownloadedModels((prev) => [meta, ...prev.filter((m) => m.version !== meta.version)]);

    if (isCurrentUserAdmin()) {
      const int8Pkg = buildHuggingFaceInt8Package(deployed);
      authFetch('/api/brain/sync', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          version: deployed.version,
          force: true,
          vocab: deployed.vocab,
          ngrams: deployed.ngrams,
          trigrams: deployed.trigrams,
          dictionary: deployed.dictionary,
          synonyms: deployed.synonyms,
          knowledge: deployed.knowledge,
          weightsUrl: cleanWeightsUrl,
          fullWeightsJson: JSON.stringify(deployed),
          int8PackageJson: int8Pkg.json,
        }),
      })
        .then((res) => (res.ok ? res.json() : null))
        .then((data: { huggingFace?: typeof huggingFaceStatus } | null) => {
          if (data?.huggingFace) setHuggingFaceStatus(data.huggingFace);
        })
        .catch(() => {});
      syncPicturesToServer(pictureSamples);
    }

    return deployed;
  };

  const handleToggleOfflineModel = async (target: RiaBrainManifest, allowOffline: boolean) => {
    if (!user || !isAdmin) {
      throw new Error('Only the verified Admin can control offline downloadable models.');
    }
    const safeVer = target.version.trim().replace(/[^a-zA-Z0-9_-]/g, '_');
    const verRef = doc(db, 'riaBrain', `v_${safeVer}`);
    let lossStr = JSON.stringify(target.lossHistory || []);
    if (lossStr.length > 3950) lossStr = '[]';
    const fullDoc: Record<string, unknown> = {
      version: target.version.slice(0, 32),
      architecture: (target.architecture || 'ria-core').slice(0, 80),
      epochs: Math.max(1, target.epochs || 1),
      finalLoss: target.finalLoss || 0,
      lossHistory: lossStr.length >= 2 ? lossStr : '[]',
      vocabSize: target.vocabSize || 0,
      parameterCount: target.parameterCount || 0,
      ngramCount: target.ngramCount || 0,
      qaCount: target.qaCount || 0,
      shardCount: Math.max(1, target.shardCount || 1),
      trainedBy: user.uid,
      isPublic: true,
      notes: (target.notes || '').slice(0, 1000),
      offlineDownloadable: allowOffline,
      updatedAt: serverTimestamp(),
    };
    if (target.storageBackend) fullDoc.storageBackend = target.storageBackend;
    if (target.weightsUrl) fullDoc.weightsUrl = target.weightsUrl.slice(0, 500);

    try {
      await setDoc(verRef, fullDoc);
      if (brainManifest && brainManifest.version === target.version) {
        await updateDoc(doc(db, 'riaBrain', 'global'), {
          offlineDownloadable: allowOffline,
          updatedAt: serverTimestamp(),
        }).catch(() => {});
        setBrainManifest((prev) => (prev ? { ...prev, offlineDownloadable: allowOffline } : prev));
      }
      setAvailableModels((prev) =>
        prev.map((m) => (m.version === target.version ? { ...m, offlineDownloadable: allowOffline } : m))
      );
    } catch (err) {
      handleFirestoreError(err, OperationType.WRITE, `riaBrain/v_${safeVer}`);
      throw err;
    }
  };

  const handleSaveStorageSettings = async (
    storageBackend: NonNullable<RiaBrainManifest['storageBackend']>,
    weightsUrl?: string
  ) => {
    const cleanUrl = weightsUrl?.trim().slice(0, 500) || '';
    try {
      localStorage.setItem('ria_admin_storage_backend', storageBackend);
      localStorage.setItem('ria_admin_weights_url', cleanUrl);
    } catch {
      // Ignore storage errors
    }
    if (!user || !isAdmin) {
      throw new Error('Only the verified Admin can save global weight storage settings.');
    }
    const patch: Record<string, unknown> = {
      storageBackend,
      updatedAt: serverTimestamp(),
    };
    if (cleanUrl) {
      patch.weightsUrl = cleanUrl;
    }
    try {
      await updateDoc(doc(db, 'riaBrain', 'global'), patch);
      setBrainManifest((prev) =>
        prev
          ? {
              ...prev,
              storageBackend,
              weightsUrl: cleanUrl || undefined,
              updatedAt: Date.now(),
            }
          : prev
      );
      setAvailableModels((prev) =>
        prev.map((m) =>
          brainManifest && m.version === brainManifest.version
            ? { ...m, storageBackend, weightsUrl: cleanUrl || undefined }
            : m
        )
      );
    } catch (err) {
      handleFirestoreError(err, OperationType.WRITE, 'riaBrain/global');
      throw err;
    }
  };

  const handleDownloadModel = async (target: RiaBrainManifest) => {
    if (!user) throw new Error('Sign in to download cloud model weights.');
    if (!target.offlineDownloadable && !isAdmin) {
      throw new Error(`ria-core v${target.version} is Cloud Brain only. Admin has not enabled offline download for this version.`);
    }
    const safeVer = target.version.trim().replace(/[^a-zA-Z0-9_-]/g, '_');
    const fetchedShards: Array<{ shardIndex: number; payload: string }> = [];

    for (let i = 0; i < Math.max(1, target.shardCount); i++) {
      let snap = await getDoc(doc(db, 'riaBrainShards', `v_${safeVer}_shard_${i}`));
      if (!snap.exists()) {
        // Fallback for earlier single-slot shard naming
        snap = await getDoc(doc(db, 'riaBrainShards', `shard_${i}`));
      }
      if (!snap.exists()) continue;
      const d = snap.data();
      if (String(d.version) === target.version || i === 0) {
        fetchedShards.push({ shardIndex: Number(d.shardIndex ?? i), payload: String(d.payload || '') });
      }
    }

    const assembled = reassembleBrainFromShards(fetchedShards);
    if (!assembled) {
      throw new Error(`Could not assemble ria-core v${target.version} from Firestore shards.`);
    }

    // Fetch trained pictures from separate riaPictureTraining collection to bundle into offline download
    let picsToBundle: RiaPictureSample[] = pictureSamples;
    try {
      const picSnap = await getDocs(
        query(collection(db, 'riaPictureTraining'), where('isPublic', '==', true), limit(50))
      );
      picsToBundle = picSnap.docs.map((d) => {
        const pd = d.data();
        return {
          id: d.id,
          ownerId: String(pd.ownerId || ''),
          title: String(pd.title || ''),
          tags: String(pd.tags || ''),
          svg: String(pd.svg || ''),
          css: String(pd.css || ''),
          description: String(pd.description || ''),
          isPublic: Boolean(pd.isPublic),
          createdAt: toMillis(pd.createdAt),
          updatedAt: toMillis(pd.updatedAt),
        };
      });
      setPictureSamples(picsToBundle);
    } catch {
      // Keep current pictureSamples snapshot if query fails
    }

    const meta = await idbStore.saveModelVersion(assembled, picsToBundle);
    loadedBrainsRef.current.set(assembled.version, assembled);
    loadedPicturesRef.current.set(assembled.version, picsToBundle);
    setDownloadedModels((prev) => [meta, ...prev.filter((m) => m.version !== meta.version)]);
    setBrain(assembled);

    // Only sync to server if this IS the latest model version so downloading an older offline model never downgrades Cloud Brain
    if (isCurrentUserAdmin() && (!brainManifest || compareModelVersions(assembled.version, brainManifest.version) >= 0)) {
      authFetch('/api/brain/sync', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          version: assembled.version,
          vocab: assembled.vocab,
          ngrams: assembled.ngrams,
          trigrams: assembled.trigrams,
          dictionary: assembled.dictionary,
          knowledge: assembled.knowledge,
        }),
      }).catch(() => {});
      syncPicturesToServer(picsToBundle);
    }
  };

  const applyConsolidationPayload = (c: {
    cycles?: number;
    lastRunAt?: number | null;
    lastDurationMs?: number;
    totalApproved?: number;
    pendingInsightCount?: number;
    recentInsights?: string[];
    pendingInsights?: PendingInsightItem[];
  } | undefined) => {
    if (!c) return;
    setConsolidationStatus({
      cycles: Number(c.cycles || 0),
      lastRunAt: typeof c.lastRunAt === 'number' ? c.lastRunAt : null,
      lastDurationMs: Number(c.lastDurationMs || 0),
      totalApproved: Number(c.totalApproved || 0),
      pendingInsightCount: Number(c.pendingInsightCount ?? c.pendingInsights?.length ?? 0),
      recentInsights: Array.isArray(c.recentInsights) ? c.recentInsights : [],
      pendingInsights: Array.isArray(c.pendingInsights) ? c.pendingInsights : [],
    });
  };

  const handleRefreshBrainStatus = async () => {
    const res = await authFetch('/api/brain/status');
    if (!res.ok) return;
    const data = (await res.json()) as {
      consolidation?: Parameters<typeof applyConsolidationPayload>[0];
      memory?: typeof serverMemory;
      pendingWebHits?: PendingWebHitItem[];
      huggingFace?: typeof huggingFaceStatus;
    };
    applyConsolidationPayload(data.consolidation);
    if (data.memory) setServerMemory(data.memory);
    if (Array.isArray(data.pendingWebHits)) setPendingWebHits(data.pendingWebHits);
    if (data.huggingFace) setHuggingFaceStatus(data.huggingFace);
  };

  const handleRunConsolidation = async (): Promise<{ message: string; ok: boolean }> => {
    const res = await authFetch('/api/brain/consolidate', { method: 'POST' });
    const data = (await res.json().catch(() => ({}))) as {
      error?: string;
      result?: { newBridgesAdded?: number; visualInsightsAdded?: number; elapsedMs?: number };
      consolidation?: Parameters<typeof applyConsolidationPayload>[0];
      memory?: typeof serverMemory;
    };
    if (data.consolidation) applyConsolidationPayload(data.consolidation);
    if (data.memory) setServerMemory(data.memory);
    if (!res.ok) {
      return { ok: false, message: data.error || 'Could not run consolidation.' };
    }
    const added = data.result?.newBridgesAdded ?? 0;
    const visual = data.result?.visualInsightsAdded ?? 0;
    const visualNote = visual > 0 ? ` (${visual} image insight${visual === 1 ? '' : 's'})` : '';
    return {
      ok: true,
      message: added > 0
        ? `Proposed ${added} new insight${added === 1 ? '' : 's'}${visualNote} in ${data.result?.elapsedMs ?? 0}ms.`
        : `Completed in ${data.result?.elapsedMs ?? 0}ms — no new unreviewed bridges found.`,
    };
  };

  const handleOptimizeBrainMemory = async (): Promise<{ message: string; ok: boolean }> => {
    let localSavedBytes = 0;
    if (brain) {
      const compacted = compactRiaBrain(brain);
      localSavedBytes = compacted.savedBytes;
      if (compacted.savedBytes > 0) {
        const meta = await idbStore.saveModelVersion(compacted.brain, pictureSamples);
        loadedBrainsRef.current.set(compacted.brain.version, compacted.brain);
        setBrain(compacted.brain);
        setDownloadedModels((prev) => [meta, ...prev.filter((m) => m.version !== meta.version)]);
      }
    }
    const res = await authFetch('/api/brain/optimize', { method: 'POST' });
    const data = (await res.json().catch(() => ({}))) as {
      error?: string;
      savedBytes?: number;
      memory?: typeof serverMemory;
    };
    if (data.memory) setServerMemory(data.memory);
    if (!res.ok) {
      return { ok: false, message: data.error || 'Could not optimize server memory.' };
    }
    const totalSavedKb = ((Number(data.savedBytes || 0) + localSavedBytes) / 1024).toFixed(1);
    return {
      ok: true,
      message: `Compacted weights and pruned low-frequency transitions (saved ${totalSavedKb} KB).`,
    };
  };

  const handleDecideInsight = async (insight: PendingInsightItem, decision: 'approve' | 'reject') => {
    const res = await authFetch('/api/brain/consolidate/decision', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ id: insight.id, decision }),
    });
    const data = (await res.json().catch(() => ({}))) as {
      error?: string;
      consolidation?: Parameters<typeof applyConsolidationPayload>[0];
    };
    if (!res.ok) throw new Error(data.error || 'Failed to record decision.');
    if (data.consolidation) applyConsolidationPayload(data.consolidation);

    // Persist approved insights into Firestore training corpus so they survive redeploys
    if (decision === 'approve' && user && isAdmin) {
      await handleAddTrainingSample({
        kind: 'qa',
        intent: insight.modality === 'image' ? 'visual_reflection' : 'self_reflection',
        prompt: insight.prompt,
        response: insight.response,
        source: 'admin',
      });
    }
  };

  const handleSaveCustomDictionary = async (
    nextEntries: Record<string, string>,
    nextSynonyms: Record<string, string[]>
  ): Promise<{ ok: boolean; message: string }> => {
    const cleanEntries: Record<string, string> = {};
    for (const [k, v] of Object.entries(nextEntries)) {
      if (Object.keys(cleanEntries).length >= 500) break;
      const key = String(k || '').toLowerCase().trim().slice(0, 64);
      const val = String(v || '').trim().slice(0, 420);
      if (key.length >= 2 && val.length >= 3) cleanEntries[key] = val;
    }
    const cleanSynonyms: Record<string, string[]> = {};
    for (const [k, list] of Object.entries(nextSynonyms)) {
      if (Object.keys(cleanSynonyms).length >= 200) break;
      const key = String(k || '').toLowerCase().trim().slice(0, 32);
      if (!key || !Array.isArray(list)) continue;
      const alts = Array.from(
        new Set(list.map((s) => String(s || '').toLowerCase().trim().slice(0, 32)).filter((s) => s && s !== key))
      ).slice(0, 12);
      if (alts.length > 0) cleanSynonyms[key] = alts;
    }

    setCustomDictionary(cleanEntries);
    setSynonyms(cleanSynonyms);
    try {
      localStorage.setItem('ria_admin_custom_dict', JSON.stringify(cleanEntries));
      localStorage.setItem('ria_admin_synonyms', JSON.stringify(cleanSynonyms));
    } catch {
      // Ignore storage errors
    }
    if (!isAdmin || !user) {
      return { ok: true, message: 'Saved locally in browser.' };
    }
    let firestoreSaved = false;
    try {
      await setDoc(doc(db, 'riaDictionary', 'global'), {
        ownerId: user.uid,
        entries: cleanEntries,
        synonyms: cleanSynonyms,
        isPublic: true,
        updatedAt: serverTimestamp(),
      });
      firestoreSaved = true;
    } catch (err) {
      console.warn('Firestore dictionary write notice:', err);
    }
    const res = await authFetch('/api/brain/dictionary-sync', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ entries: cleanEntries, synonyms: cleanSynonyms, replace: true }),
    });
    const data = (await res.json().catch(() => ({}))) as {
      error?: string;
      dictionaryCount?: number;
      synonymCount?: number;
    };
    if (!res.ok) {
      return {
        ok: firestoreSaved,
        message: firestoreSaved
          ? `Saved to Firestore (/riaDictionary/global), but Cloud Brain sync failed: ${data.error || 'server offline'}.`
          : data.error || 'Saved locally, but Cloud Brain sync failed.',
      };
    }
    return {
      ok: true,
      message: `Saved ${Object.keys(cleanEntries).length} word(s) & ${Object.keys(cleanSynonyms).length} synonym group(s) to Firebase & Cloud Brain (${data.dictionaryCount ?? 0} total dict on server).`,
    };
  };

  const handleDecideWebHit = async (hit: PendingWebHitItem, decision: 'approve' | 'reject') => {
    const res = await authFetch('/api/brain/web-hits/decision', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ id: hit.id, decision }),
    });
    const data = (await res.json().catch(() => ({}))) as {
      error?: string;
      pendingWebHits?: PendingWebHitItem[];
    };
    if (!res.ok) throw new Error(data.error || 'Failed to record web hit decision.');
    if (Array.isArray(data.pendingWebHits)) {
      setPendingWebHits(data.pendingWebHits);
    } else {
      setPendingWebHits((prev) => prev.filter((item) => item.id !== hit.id));
    }
    if (decision === 'approve' && user && isAdmin) {
      await handleAddTrainingSample({
        kind: 'qa',
        intent: 'web_verified',
        prompt: hit.query,
        response: `${hit.snippet}\n\nSource: ${hit.title} (${hit.url})`,
        source: 'admin',
      });
    }
  };

  const handleDeleteDownloadedModel = async (version: string) => {
    await idbStore.deleteModelVersion(version);
    loadedBrainsRef.current.delete(version);
    loadedPicturesRef.current.delete(version);
    setDownloadedModels((prev) => prev.filter((m) => m.version !== version));
    if (selectedModelKey === `local:${version}`) {
      setSelectedModelKey('cloud:ria-core');
      setMode('cloud');
    }
  };

  const handleLoadLocalModel = async (version: string): Promise<RiaBrainWeights | null> => {
    const cached = loadedBrainsRef.current.get(version);
    if (cached) return cached;
    const bundle = await idbStore.loadModelBundle(version);
    if (bundle?.brain) {
      loadedBrainsRef.current.set(version, bundle.brain);
      loadedPicturesRef.current.set(version, bundle.pictures);
      setBrain(bundle.brain);
      return bundle.brain;
    }
    return null;
  };

  const handleLoadLocalPictures = async (version: string): Promise<RiaPictureSample[]> => {
    const cached = loadedPicturesRef.current.get(version);
    if (cached) return cached;
    const bundle = await idbStore.loadModelBundle(version);
    if (bundle) {
      loadedBrainsRef.current.set(version, bundle.brain);
      loadedPicturesRef.current.set(version, bundle.pictures);
      return bundle.pictures;
    }
    return [];
  };

  const handleSelectModelForChat = async (version: string) => {
    await handleLoadLocalModel(version);
    setSelectedModelKey(`local:${version}`);
    setMode('local');
    setActiveView('chat');
  };

  const handleSuggestTraining = async (
    promptText: string,
    responseText: string,
    feedback: LearningQueueItem['feedback']
  ) => {
    if (!user) throw new Error('Sign in to submit examples to the Admin Learning Queue.');
    if (!user.emailVerified) {
      throw new Error('Verify your email via the banner above to submit feedback to the training queue.');
    }
    const cleanPrompt = promptText.trim().slice(0, 4000);
    const cleanResponse = responseText.trim().slice(0, 12000);
    if (!cleanPrompt || !cleanResponse) return;

    const id = generateSafeId('lrn');
    await setDoc(doc(db, 'learningQueue', id), {
      submittedBy: user.uid,
      prompt: cleanPrompt,
      response: cleanResponse,
      feedback,
      status: 'pending',
      createdAt: serverTimestamp(),
      updatedAt: serverTimestamp(),
    });
    const entry: LearningQueueItem = {
      id,
      submittedBy: user.uid,
      prompt: cleanPrompt,
      response: cleanResponse,
      feedback,
      status: 'pending',
      createdAt: Date.now(),
      updatedAt: Date.now(),
    };
    setLearningQueue((prev) => [entry, ...prev]);
  };

  const handleReviewQueueItem = async (
    item: LearningQueueItem,
    decision: 'approved' | 'rejected',
    correctedResponse?: string,
    intentOverride?: string
  ) => {
    if (!user || !isAdmin) return;
    await updateDoc(doc(db, 'learningQueue', item.id), {
      status: decision,
      updatedAt: serverTimestamp(),
    });
    setLearningQueue((prev) =>
      prev.map((q) => (q.id === item.id ? { ...q, status: decision, updatedAt: Date.now() } : q))
    );
    if (decision === 'approved') {
      const nextIntent =
        intentOverride?.trim().toLowerCase().replace(/[^a-z0-9_]/g, '_') ||
        (item.feedback === 'unknown'
          ? 'learned_gap'
          : item.feedback === 'correction'
            ? 'correction'
            : 'usage');
      await handleAddTrainingSample({
        kind: 'qa',
        intent: nextIntent,
        prompt: item.prompt,
        response: (correctedResponse || item.response).trim(),
        source: 'usage',
      });
    }
  };

  const handleLearnLocally = async (promptText: string, responseText: string) => {
    // Keep guest sessions strictly ephemeral (zero writes to IndexedDB or Firestore)
    if (!user || !promptText.trim() || !responseText.trim()) return;
    const targetVer = selectedModelKey.startsWith('local:')
      ? selectedModelKey.slice(6)
      : downloadedModels[0]?.version;
    const base = targetVer ? await handleLoadLocalModel(targetVer) : brain;
    const existingPics = targetVer ? await handleLoadLocalPictures(targetVer) : pictureSamples;
    const updated = absorbUsageIntoLocalBrain(base, promptText, responseText);
    if (updated === base) return;
    const meta = await idbStore.saveModelVersion(updated, existingPics);
    loadedBrainsRef.current.set(updated.version, updated);
    setBrain(updated);
    setDownloadedModels((prev) => [meta, ...prev.filter((m) => m.version !== meta.version)]);
  };

  const handleEnsureExportableBrain = async (targetVersion?: string): Promise<RiaBrainWeights | null> => {
    const targetManifest = targetVersion
      ? availableModels.find((m) => m.version === targetVersion) ||
        (brainManifest?.version === targetVersion ? brainManifest : undefined)
      : brainManifest || availableModels[0];

    const resolvedManifest = isAdmin
      ? targetManifest
      : targetManifest?.offlineDownloadable
        ? targetManifest
        : availableModels.find((m) => m.offlineDownloadable);

    const desiredVer = resolvedManifest?.version || (isAdmin ? targetVersion || brainManifest?.version : undefined);
    if (!desiredVer && !isAdmin) return null;

    if (brain && (!desiredVer || brain.version === desiredVer) && (isAdmin || resolvedManifest?.offlineDownloadable)) {
      return brain;
    }

    if (desiredVer) {
      const memCached = loadedBrainsRef.current.get(desiredVer);
      if (memCached) return memCached;

      const idbBundle = await idbStore.loadModelBundle(desiredVer).catch(() => null);
      if (idbBundle?.brain) {
        loadedBrainsRef.current.set(desiredVer, idbBundle.brain);
        loadedPicturesRef.current.set(desiredVer, idbBundle.pictures);
        if (isAdmin && !brain) setBrain(idbBundle.brain);
        return idbBundle.brain;
      }

      const safeVer = desiredVer.trim().replace(/[^a-zA-Z0-9_-]/g, '_');
      const shardCount = Math.max(1, resolvedManifest?.shardCount || 1);
      const fetchedShards: Array<{ shardIndex: number; payload: string }> = [];
      for (let i = 0; i < shardCount; i++) {
        try {
          let snap = await getDoc(doc(db, 'riaBrainShards', `v_${safeVer}_shard_${i}`));
          if (!snap.exists() && i === 0) {
            snap = await getDoc(doc(db, 'riaBrainShards', 'shard_0'));
          }
          if (!snap.exists()) continue;
          const d = snap.data();
          if (String(d.version) === desiredVer || i === 0) {
            fetchedShards.push({ shardIndex: Number(d.shardIndex ?? i), payload: String(d.payload || '') });
          }
        } catch {
          // Continue checking remaining shards
        }
      }
      const assembled = reassembleBrainFromShards(fetchedShards);
      if (assembled) {
        loadedBrainsRef.current.set(assembled.version, assembled);
        if (isAdmin && !brain) setBrain(assembled);
        return assembled;
      }
    }

    if (isAdmin) {
      try {
        const res = await authFetch('/api/brain/export-weights');
        if (res.ok) {
          const data = (await res.json()) as {
            weights?: {
              version?: string;
              vocab?: string[];
              ngrams?: Record<string, Array<[string, number]>>;
              trigrams?: Record<string, Array<[string, number]>>;
              dictionary?: Record<string, string>;
              synonyms?: Record<string, string[]>;
              knowledge?: Array<{ intent: string; prompt: string; response: string }>;
            };
          };
          const w = data.weights;
          if (w && Array.isArray(w.knowledge) && w.knowledge.length > 0) {
            const synthesized = trainRiaBrain(
              w.knowledge.map((k, idx) => ({
                id: `srv_${idx}`,
                kind: 'qa',
                intent: k.intent || 'general',
                prompt: k.prompt,
                response: k.response,
                source: 'admin',
              })),
              {
                version: w.version || desiredVer || '1.0.0',
                epochs: 12,
                customDictionary: w.dictionary || customDictionary,
                synonyms: w.synonyms || synonyms,
              }
            );
            if (Array.isArray(w.vocab) && w.vocab.length > 0) synthesized.vocab = w.vocab;
            if (w.ngrams) synthesized.ngrams = w.ngrams;
            if (w.trigrams) synthesized.trigrams = w.trigrams;
            loadedBrainsRef.current.set(synthesized.version, synthesized);
            return synthesized;
          }
        }
      } catch {
        // Fallback below
      }
    }

    return null;
  };

  const handleSyncHuggingFace = async (
    repoOrUrl?: string
  ): Promise<{ ok: boolean; message: string; commitUrl?: string }> => {
    if (!isAdmin) {
      return { ok: false, message: 'Admin privileges required to push to Hugging Face.' };
    }
    const exportable = await handleEnsureExportableBrain(brainManifest?.version);
    const fullWeightsJson = exportable ? JSON.stringify(exportable) : undefined;
    const int8PackageJson = exportable && exportable.W1.length > 0 ? buildHuggingFaceInt8Package(exportable).json : undefined;

    const res = await authFetch('/api/brain/hf-sync', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        repoId: repoOrUrl?.trim() || undefined,
        reason: 'manual_admin_commit',
        fullWeightsJson,
        int8PackageJson,
      }),
    });
    const data = (await res.json().catch(() => ({}))) as {
      ok?: boolean;
      error?: string;
      commitUrl?: string;
      huggingFace?: typeof huggingFaceStatus;
    };
    if (data.huggingFace) setHuggingFaceStatus(data.huggingFace);
    if (!res.ok || !data.ok) {
      return {
        ok: false,
        message: data.error || 'Could not commit weights to Hugging Face.',
      };
    }
    return {
      ok: true,
      message: `Committed Cloud Brain weights to ${data.huggingFace?.repoId || 'Hugging Face Hub'}.`,
      commitUrl: data.commitUrl,
    };
  };

  if (!authReady) {
    return (
      <div className="min-h-screen flex items-center justify-center bg-[#F7F8FA] dark:bg-[#0B0F17] text-sm text-slate-500">
        Loading ria workspace...
      </div>
    );
  }

  const authModal = showAuthModal ? (
    <div
      className="fixed inset-0 z-50 flex items-center justify-center p-4 bg-slate-950/60"
      onClick={() => setShowAuthModal(false)}
    >
      <div
        className="w-full max-w-sm bg-white dark:bg-[#111827] border border-slate-200 dark:border-slate-800 rounded-xl p-5 shadow-xl space-y-3"
        onClick={(e) => e.stopPropagation()}
      >
        <div className="flex items-center justify-between gap-2">
          <h2 className="font-display text-base font-semibold text-slate-900 dark:text-white">
            {authModalMode === 'signup' ? 'Create ria account' : 'Log in to ria'}
          </h2>
          <button
            type="button"
            onClick={() => setShowAuthModal(false)}
            aria-label="Close sign-in dialog"
            className="p-1 rounded hover:bg-slate-100 dark:hover:bg-slate-800 text-slate-500"
          >
            <X className="w-4 h-4" />
          </button>
        </div>
        <AuthForm
          key={authModalMode}
          compact
          defaultMode={authModalMode}
          onSuccess={() => setShowAuthModal(false)}
        />
      </div>
    </div>
  ) : null;

  const coldStartBanner =
    serverWake.status !== 'idle' ? (
      <div className="px-4 md:px-6 py-2.5 border-b border-blue-200 dark:border-blue-900/60 bg-blue-50 dark:bg-blue-950/40 text-xs text-blue-900 dark:text-blue-200">
        <div className="flex flex-wrap items-center justify-between gap-2 mb-1.5">
          <span className="font-medium">
            {serverWake.message}
            {serverWake.elapsedSec > 0 ? ` · ${serverWake.elapsedSec}s` : ''}
          </span>
          <div className="flex items-center gap-2 shrink-0">
            <span className="font-mono font-semibold tabular-nums">{serverWake.pct}%</span>
            {serverWake.status === 'error' && (
              <>
                <button
                  type="button"
                  onClick={() => setWakeAttemptTick((t) => t + 1)}
                  className="px-2 py-0.5 rounded bg-blue-600 hover:bg-blue-700 text-white font-medium"
                >
                  Retry
                </button>
                <button
                  type="button"
                  onClick={() => {
                    setMode('local');
                    setServerWake({ status: 'idle', pct: 0, elapsedSec: 0, message: '' });
                  }}
                  className="px-2 py-0.5 rounded border border-blue-300 dark:border-blue-700 hover:bg-blue-100 dark:hover:bg-blue-900/40 font-medium"
                >
                  Use Offline
                </button>
              </>
            )}
            <button
              type="button"
              aria-label="Hide wake-up progress"
              onClick={() => setServerWake({ status: 'idle', pct: 0, elapsedSec: 0, message: '' })}
              className="p-0.5 rounded hover:bg-blue-100 dark:hover:bg-blue-900/50"
            >
              <X className="w-3.5 h-3.5" />
            </button>
          </div>
        </div>
        <svg viewBox="0 0 100 3" preserveAspectRatio="none" aria-label={`Server cold start ${serverWake.pct}%`} className="w-full h-1.5 rounded-full bg-blue-200/70 dark:bg-blue-900/60 overflow-hidden">
          <rect
            x="0"
            y="0"
            width={serverWake.pct}
            height="3"
            rx="1.5"
            className={serverWake.status === 'ready' ? 'fill-emerald-500 transition-all duration-300' : 'fill-blue-600 dark:fill-blue-400 transition-all duration-300'}
          />
        </svg>
      </div>
    ) : null;

  if (!user && !offlineGuest) {
    return (
      <>
        {coldStartBanner}
        <SignedOutScreen
          onOpenAuth={(choice) => handleOpenSignIn(choice)}
          onContinueOffline={() => {
            setOfflineGuest(true);
            setMode('cloud');
            setSelectedModelKey('cloud:ria-core');
            setConversations([]);
            setActiveConversationId(null);
            setMessages([]);
          }}
        />
        {authModal}
      </>
    );
  }

  const navItems: Array<{ id: AppView; label: string; icon: typeof MessageSquare }> = [
    { id: 'chat', label: 'Chat', icon: MessageSquare },
    { id: 'brain', label: isAdmin ? 'Training Platform' : 'Model', icon: Brain },
    { id: 'memory', label: 'Memory & Files', icon: BookOpen },
    { id: 'integrations', label: 'Integrations', icon: Plug },
    { id: 'developers', label: 'API & Sandbox', icon: Code2 },
    { id: 'billing', label: 'Billing', icon: CreditCard },
    { id: 'source', label: 'Source & Offline', icon: Package },
  ];

  const activeLabel = navItems.find((n) => n.id === activeView)?.label || 'Chat';

  return (
    <div className="h-screen overflow-hidden flex bg-[#F7F8FA] dark:bg-[#0B0F17] text-slate-900 dark:text-slate-100">
      {/* Desktop Sidebar */}
      <aside className="hidden md:flex w-60 shrink-0 flex-col border-r border-slate-200 dark:border-slate-800 bg-white dark:bg-[#0F1623]">
        <div className="h-16 px-5 border-b border-slate-200 dark:border-slate-800 flex items-center gap-2.5">
          <img
            src={riaBrandIcon}
            alt="ria"
            referrerPolicy="no-referrer"
            className="w-7 h-7 rounded-md object-cover border border-slate-200 dark:border-slate-700"
          />
          <span className="font-display text-lg font-bold tracking-tight">ria</span>
        </div>

        <nav className="flex-1 p-3 space-y-1">
          {navItems.map((item) => {
            const Icon = item.icon;
            const active = activeView === item.id;
            return (
              <button
                key={item.id}
                type="button"
                onClick={() => setActiveView(item.id)}
                className={`w-full h-9 px-3 flex items-center gap-2.5 text-sm rounded-lg transition-colors whitespace-nowrap ${
                  active
                    ? 'bg-slate-100 dark:bg-slate-800 text-slate-900 dark:text-white font-medium'
                    : 'text-slate-600 dark:text-slate-400 hover:bg-slate-50 dark:hover:bg-slate-800/50 hover:text-slate-900 dark:hover:text-white'
                }`}
              >
                <Icon className="w-4 h-4 shrink-0" />
                {item.label}
              </button>
            );
          })}
        </nav>

        <div className="p-3 border-t border-slate-200 dark:border-slate-800 space-y-2">
          <div className="px-2 py-1 text-xs text-slate-500 dark:text-slate-400 truncate">
            {user ? user.email : 'Guest (not saved)'}
          </div>
          {user ? (
            <button
              type="button"
              onClick={signOutUser}
              className="w-full h-8 px-2.5 flex items-center gap-2 text-xs text-slate-600 dark:text-slate-400 hover:text-rose-600 dark:hover:text-rose-400 rounded-md hover:bg-slate-100 dark:hover:bg-slate-800 transition-colors"
            >
              <LogOut className="w-3.5 h-3.5" />
              Sign out
            </button>
          ) : (
            <button
              type="button"
              onClick={() => handleOpenSignIn('signin')}
              className="w-full h-8 px-2.5 text-xs font-medium bg-blue-600 hover:bg-blue-700 text-white rounded-md"
            >
              Sign in / Create account
            </button>
          )}
        </div>
      </aside>

      {/* Mobile Drawer */}
      {mobileMenuOpen && (
        <div className="fixed inset-0 z-50 md:hidden flex">
          <div className="w-64 bg-white dark:bg-[#0F1623] border-r border-slate-200 dark:border-slate-800 p-4 flex flex-col">
            <div className="flex items-center justify-between pb-4 border-b border-slate-200 dark:border-slate-800">
              <span className="font-display text-lg font-bold">ria</span>
              <button onClick={() => setMobileMenuOpen(false)}>
                <X className="w-5 h-5" />
              </button>
            </div>
            <nav className="py-4 space-y-1 flex-1">
              {navItems.map((item) => {
                const Icon = item.icon;
                return (
                  <button
                    key={item.id}
                    onClick={() => {
                      setActiveView(item.id);
                      setMobileMenuOpen(false);
                    }}
                    className={`w-full h-10 px-3 flex items-center gap-2.5 text-sm rounded-lg ${
                      activeView === item.id
                        ? 'bg-slate-100 dark:bg-slate-800 font-medium'
                        : 'text-slate-600 dark:text-slate-400'
                    }`}
                  >
                    <Icon className="w-4 h-4" />
                    {item.label}
                  </button>
                );
              })}
            </nav>
          </div>
          <div className="flex-1 bg-slate-950/40" onClick={() => setMobileMenuOpen(false)} />
        </div>
      )}

      {/* Main Column */}
      <div className="flex-1 flex flex-col min-w-0 min-h-0">
        <header className="h-16 px-4 md:px-6 border-b border-slate-200 dark:border-slate-800 bg-white dark:bg-[#0F1623] flex items-center justify-between gap-4 shrink-0">
          <div className="flex items-center gap-3 min-w-0">
            <button
              type="button"
              onClick={() => setMobileMenuOpen(true)}
              className="md:hidden p-1.5 rounded-md hover:bg-slate-100 dark:hover:bg-slate-800"
            >
              <Menu className="w-5 h-5" />
            </button>
            <div className="text-sm font-medium text-slate-900 dark:text-white truncate">
              ria <span className="text-slate-400 mx-1">/</span> {activeLabel}
            </div>
          </div>

          <div className="flex items-center gap-3 shrink-0">
            {!isOnline && (
              <span className="text-xs font-medium text-amber-600 dark:text-amber-400 whitespace-nowrap">
                Offline
              </span>
            )}
            <button
              type="button"
              onClick={() => setDarkMode((d) => !d)}
              aria-label="Toggle theme"
              className="w-9 h-9 flex items-center justify-center rounded-lg border border-slate-200 dark:border-slate-700 text-slate-600 dark:text-slate-300 hover:bg-slate-50 dark:hover:bg-slate-800 transition-colors"
            >
              {darkMode ? <Sun className="w-4 h-4" /> : <Moon className="w-4 h-4" />}
            </button>
          </div>
        </header>

        <main className={`flex-1 flex flex-col min-h-0 ${activeView === 'chat' ? 'overflow-hidden' : 'overflow-y-auto'}`}>
          <div className="shrink-0">
            {coldStartBanner}
            {user && !user.emailVerified && (
              <div className="px-4 md:px-6 py-2.5 border-b border-amber-200 dark:border-amber-900/60 bg-amber-50 dark:bg-amber-950/40 flex flex-wrap items-center justify-between gap-2 text-xs text-amber-800 dark:text-amber-300">
                <span>
                  Verify <strong>{user.email}</strong> via the link we emailed you to unlock cloud sync and API keys
                  {isAdminEmail(user.email) ? ' (and Admin access)' : ''}.
                  {verifyNotice ? ` · ${verifyNotice}` : ''}
                </span>
                <div className="flex items-center gap-2 shrink-0">
                  <button
                    type="button"
                    onClick={handleResendVerification}
                    className="px-2.5 py-1 rounded border border-amber-300 dark:border-amber-700 hover:bg-amber-100 dark:hover:bg-amber-900/50 font-medium"
                  >
                    Resend email
                  </button>
                  <button
                    type="button"
                    onClick={handleRefreshVerification}
                    disabled={checkingVerify}
                    className="px-2.5 py-1 rounded bg-amber-600 hover:bg-amber-700 text-white font-medium disabled:opacity-60"
                  >
                    {checkingVerify ? 'Checking...' : "I've verified"}
                  </button>
                </div>
              </div>
            )}
          </div>

          <Suspense fallback={<div className="p-8 text-center text-sm text-slate-500 dark:text-slate-400">Loading view...</div>}>
            {activeView === 'chat' && (
              <ChatView
                conversations={conversations}
                activeConversationId={activeConversationId}
                messages={messages}
                memories={memories}
                mode={mode}
                brainManifest={brainManifest}
                pictureSamples={pictureSamples}
                downloadedModels={downloadedModels}
                selectedModelKey={selectedModelKey}
                onSelectModelKey={setSelectedModelKey}
                onLoadLocalModel={handleLoadLocalModel}
                onLoadLocalPictures={handleLoadLocalPictures}
                onGoToDownloads={() => setActiveView('source')}
                isGuest={!user}
                onSignIn={() => handleOpenSignIn('signin')}
                onLogout={user ? signOutUser : () => setOfflineGuest(false)}
                onModeChange={setMode}
                onSelectConversation={setActiveConversationId}
                onNewConversation={() => {
                  setActiveConversationId(null);
                  setMessages([]);
                }}
                onDeleteConversation={handleDeleteConversation}
                onAppendMessages={handleAppendMessages}
                onSaveMemoryFromChat={async (title, content) => {
                  await handleAddMemory({ title, content, category: 'fact', sourceType: 'chat' });
                }}
                onSaveGeneratedFile={handleSaveGeneratedFile}
                onSuggestTraining={handleSuggestTraining}
                onLearnLocally={handleLearnLocally}
                onRecordUsage={handleRecordUsage}
              />
            )}

            {activeView === 'brain' && (
              <BrainStudioView
                isAdmin={isAdmin}
                isSignedIn={Boolean(user)}
                brain={brain}
                manifest={brainManifest}
                availableModels={availableModels}
                onToggleOfflineModel={handleToggleOfflineModel}
                trainingSamples={trainingSamples}
                pictureSamples={pictureSamples}
                learningQueue={learningQueue}
                onAddTrainingSample={handleAddTrainingSample}
                onUpdateTrainingSample={handleUpdateTrainingSample}
                onDeleteTrainingSample={handleDeleteTrainingSample}
                onAddPictureSample={handleAddPictureSample}
                onUpdatePictureSample={handleUpdatePictureSample}
                onDeletePictureSample={handleDeletePictureSample}
                onLoadStarterCorpus={handleLoadStarterCorpus}
                onTrainAndDeploy={handleTrainAndDeploy}
                onSaveStorageSettings={handleSaveStorageSettings}
                onReviewQueueItem={handleReviewQueueItem}
                consolidationStatus={consolidationStatus}
                serverMemory={serverMemory}
                onRefreshBrainStatus={handleRefreshBrainStatus}
                onRunConsolidation={handleRunConsolidation}
                onOptimizeMemory={handleOptimizeBrainMemory}
                onDecideInsight={handleDecideInsight}
                pendingWebHits={pendingWebHits}
                onDecideWebHit={handleDecideWebHit}
                customDictionary={customDictionary}
                synonyms={synonyms}
                onSaveCustomDictionary={handleSaveCustomDictionary}
                huggingFaceStatus={huggingFaceStatus}
                onEnsureExportableBrain={handleEnsureExportableBrain}
                onSyncHuggingFace={handleSyncHuggingFace}
              />
            )}

            {activeView === 'memory' && (
              <MemoryView
                memories={memories}
                files={files}
                onAddMemory={handleAddMemory}
                onDeleteMemory={handleDeleteMemory}
                onBulkDeleteMemories={handleBulkDeleteMemories}
                onDeleteFile={handleDeleteFile}
              />
            )}

            {activeView === 'integrations' && (
              <IntegrationsView onImportMemory={handleAddMemory} />
            )}

            {activeView === 'developers' && (
              <DevelopersView
                apiKeys={apiKeys}
                usageLogs={usageLogs}
                isSignedIn={Boolean(user)}
                onCreateKey={handleCreateApiKey}
                onUpdateKeyLimits={handleUpdateKeyLimits}
                onRevokeKey={handleRevokeKey}
                onRecordSandboxUsage={async (entry) => {
                  await handleRecordUsage({
                    source: 'sandbox',
                    keyPrefix: entry.keyPrefix,
                    model: entry.model,
                    inputTokens: entry.inputTokens,
                    outputTokens: entry.outputTokens,
                    thinkingTokens: 0,
                    totalTokens: entry.totalTokens,
                    costUsd: entry.costUsd,
                    latencyMs: entry.latencyMs,
                    status: entry.status,
                  });
                }}
              />
            )}

            {activeView === 'billing' && (
              <BillingView
                profile={profile}
                usageLogs={usageLogs}
                transactions={transactions}
                paystackConfigured={paystackConfigured}
                isSignedIn={Boolean(user)}
                onStartPaystackCheckout={handleStartPaystackCheckout}
                onVerifyTransaction={handleVerifyTransaction}
              />
            )}

            {activeView === 'source' && (
              <SourceOfflineView
                releases={releases}
                isSignedIn={Boolean(user)}
                isAdmin={isAdmin}
                latestCloudVersion={brainManifest?.version ?? null}
                availableModels={availableModels}
                downloadedModels={downloadedModels}
                cloudPictureCount={pictureSamples.length}
                activeLocalVersion={selectedModelKey.startsWith('local:') ? selectedModelKey.slice(6) : null}
                activeBrain={brain}
                onLoadLocalModel={handleLoadLocalModel}
                onEnsureExportableBrain={handleEnsureExportableBrain}
                onEnsureLatestOfflineWeights={() => {
                  const allowed = availableModels.find((m) => m.offlineDownloadable);
                  return allowed ? handleEnsureExportableBrain(allowed.version) : Promise.resolve(null);
                }}
                onDownloadModel={handleDownloadModel}
                onDeleteDownloadedModel={handleDeleteDownloadedModel}
                onSelectModelForChat={handleSelectModelForChat}
                onPublishRelease={handlePublishRelease}
              />
            )}
          </Suspense>
        </main>
      </div>

      {authModal}
    </div>
  );
}

export default function App() {
  return (
    <ErrorBoundary>
      <WorkspaceApp />
    </ErrorBoundary>
  );
}
