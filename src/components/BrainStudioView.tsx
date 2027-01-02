import React, { useEffect, useMemo, useState } from 'react';
import {
  CartesianGrid,
  Line,
  LineChart,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts';
import {
  BookOpen,
  Check,
  Code2,
  Copy,
  Cpu,
  Database,
  Download,
  ExternalLink,
  Eye,
  FlaskConical,
  Gauge,
  Globe,
  Image as ImageIcon,
  Loader2,
  Lock,
  Pencil,
  Plus,
  RefreshCw,
  Trash2,
  Upload,
  X,
} from 'lucide-react';
import {
  STARTER_TRAINING_CORPUS,
  buildHuggingFaceInt8Package,
  estimateBrainStorageStats,
  evaluateRiaBrain,
  inferWithRiaBrain,
  sanitizeSvg,
  svgToCssSnippet,
  type RiaBrainEvalMetrics,
  type RiaBrainWeights,
} from '../lib/riaBrain';
import { triggerDownload } from '../lib/sourceExporter';
import type {
  LearningQueueItem,
  PendingInsightItem,
  PendingWebHitItem,
  RiaBrainManifest,
  RiaPictureSample,
  RiaTrainingSample,
} from '../lib/types';

interface BrainStudioViewProps {
  isAdmin: boolean;
  isSignedIn: boolean;
  brain: RiaBrainWeights | null;
  manifest: RiaBrainManifest | null;
  availableModels?: RiaBrainManifest[];
  onToggleOfflineModel?: (manifest: RiaBrainManifest, allowOffline: boolean) => Promise<void>;
  trainingSamples: RiaTrainingSample[];
  pictureSamples: RiaPictureSample[];
  learningQueue: LearningQueueItem[];
  onAddTrainingSample: (sample: {
    kind: RiaTrainingSample['kind'];
    intent: string;
    prompt: string;
    response: string;
    source?: RiaTrainingSample['source'];
  }) => Promise<void>;
  onUpdateTrainingSample: (
    id: string,
    patch: {
      kind: RiaTrainingSample['kind'];
      intent: string;
      prompt: string;
      response: string;
    }
  ) => Promise<void>;
  onDeleteTrainingSample: (id: string) => Promise<void>;
  onAddPictureSample: (pic: {
    title: string;
    tags: string;
    svg: string;
    css: string;
    description: string;
  }) => Promise<void>;
  onUpdatePictureSample: (
    id: string,
    patch: {
      title: string;
      tags: string;
      svg: string;
      css: string;
      description: string;
    }
  ) => Promise<void>;
  onDeletePictureSample: (id: string) => Promise<void>;
  onLoadStarterCorpus: () => Promise<void>;
  onTrainAndDeploy: (opts: {
    version: string;
    epochs: number;
    learningRate: number;
    notes: string;
    storageBackend?: RiaBrainManifest['storageBackend'];
    weightsUrl?: string;
    offlineDownloadable?: boolean;
    onProgress: (epoch: number, loss: number) => void;
  }) => Promise<RiaBrainWeights>;
  onSaveStorageSettings?: (
    storageBackend: NonNullable<RiaBrainManifest['storageBackend']>,
    weightsUrl?: string
  ) => Promise<void>;
  onReviewQueueItem: (
    item: LearningQueueItem,
    decision: 'approved' | 'rejected',
    correctedResponse?: string,
    intentOverride?: string
  ) => Promise<void>;
  consolidationStatus?: {
    cycles: number;
    lastRunAt: number | null;
    lastDurationMs: number;
    totalApproved: number;
    pendingInsightCount: number;
    recentInsights: string[];
    pendingInsights: PendingInsightItem[];
  } | null;
  serverMemory?: {
    rssMb: number;
    heapUsedMb: number;
    renderLimitMb: number;
    brainJsonBytes: number;
    pictureBytes: number;
    vocabSize: number;
    ngramKeys: number;
    trigramKeys: number;
    dictionaryCount: number;
  } | null;
  onRefreshBrainStatus?: () => Promise<void>;
  onRunConsolidation?: () => Promise<{ message: string; ok: boolean }>;
  onOptimizeMemory?: () => Promise<{ message: string; ok: boolean }>;
  onDecideInsight?: (insight: PendingInsightItem, decision: 'approve' | 'reject') => Promise<void>;
  pendingWebHits?: PendingWebHitItem[];
  onDecideWebHit?: (hit: PendingWebHitItem, decision: 'approve' | 'reject') => Promise<void>;
  customDictionary?: Record<string, string>;
  synonyms?: Record<string, string[]>;
  onSaveCustomDictionary?: (
    entries: Record<string, string>,
    synonyms: Record<string, string[]>
  ) => Promise<{ ok: boolean; message: string }>;
  huggingFaceStatus?: {
    configured: boolean;
    autoSyncEnabled: boolean;
    repoId: string;
    repoUrl: string;
    lastSyncedAt: number | null;
    lastCommitUrl: string | null;
    lastStatus: 'idle' | 'syncing' | 'synced' | 'error' | 'unconfigured';
    lastError: string | null;
    lastSummary: string | null;
  } | null;
  onEnsureExportableBrain?: (targetVersion?: string) => Promise<RiaBrainWeights | null>;
  onSyncHuggingFace?: (repoOrUrl?: string) => Promise<{ ok: boolean; message: string; commitUrl?: string }>;
}

function SafeSvgThumbnail({ svg, title }: { svg: string; title: string }) {
  const [url, setUrl] = useState('');
  useEffect(() => {
    const clean = sanitizeSvg(svg);
    if (!clean.includes('<svg')) return;
    const blob = new Blob([clean], { type: 'image/svg+xml;charset=utf-8' });
    const objectUrl = URL.createObjectURL(blob);
    setUrl(objectUrl);
    return () => URL.revokeObjectURL(objectUrl);
  }, [svg]);

  if (!url) {
    return (
      <div className="w-full aspect-[16/10] rounded-lg bg-slate-100 dark:bg-slate-900 flex items-center justify-center text-xs text-slate-400">
        No SVG preview
      </div>
    );
  }
  return (
    <img
      src={url}
      alt={title}
      className="w-full aspect-[16/10] object-contain rounded-lg bg-slate-50 dark:bg-slate-950 border border-slate-200 dark:border-slate-800"
    />
  );
}

function downloadSvgAsPng(title: string, svg: string) {
  const clean = sanitizeSvg(svg);
  const blob = new Blob([clean], { type: 'image/svg+xml;charset=utf-8' });
  const url = URL.createObjectURL(blob);
  const img = new Image();
  img.onload = () => {
    const canvas = document.createElement('canvas');
    canvas.width = 1600;
    canvas.height = 1000;
    const ctx = canvas.getContext('2d');
    if (ctx) {
      ctx.fillStyle = '#ffffff';
      ctx.fillRect(0, 0, canvas.width, canvas.height);
      ctx.drawImage(img, 0, 0, canvas.width, canvas.height);
      canvas.toBlob((pngBlob) => {
        if (pngBlob) {
          const slug = (title || 'ria_picture').toLowerCase().replace(/[^a-z0-9]+/g, '_');
          triggerDownload(pngBlob, `${slug}.png`);
        }
        URL.revokeObjectURL(url);
      }, 'image/png');
    } else {
      URL.revokeObjectURL(url);
    }
  };
  img.onerror = () => URL.revokeObjectURL(url);
  img.src = url;
}

function formatBytes(bytes: number): string {
  if (bytes < 1024) return `${bytes} B`;
  if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`;
  return `${(bytes / (1024 * 1024)).toFixed(2)} MB`;
}

export function BrainStudioView({
  isAdmin,
  isSignedIn,
  brain,
  manifest,
  availableModels = [],
  onToggleOfflineModel,
  trainingSamples,
  pictureSamples,
  learningQueue,
  onAddTrainingSample,
  onUpdateTrainingSample,
  onDeleteTrainingSample,
  onAddPictureSample,
  onUpdatePictureSample,
  onDeletePictureSample,
  onLoadStarterCorpus,
  onTrainAndDeploy,
  onSaveStorageSettings,
  onReviewQueueItem,
  consolidationStatus,
  serverMemory,
  onRefreshBrainStatus,
  onRunConsolidation,
  onOptimizeMemory,
  onDecideInsight,
  pendingWebHits = [],
  onDecideWebHit,
  customDictionary = {},
  synonyms = {},
  onSaveCustomDictionary,
  huggingFaceStatus = null,
  onEnsureExportableBrain,
  onSyncHuggingFace,
}: BrainStudioViewProps) {
  const [subTab, setSubTab] = useState<'platform' | 'overview' | 'corpus' | 'code' | 'dictionary' | 'pictures' | 'queue'>(
    isAdmin ? 'platform' : 'overview'
  );
  const [exportingWeights, setExportingWeights] = useState<'json' | 'int8' | null>(null);
  const [syncingHf, setSyncingHf] = useState(false);
  const [hfNotice, setHfNotice] = useState<{ ok: boolean; message: string; commitUrl?: string } | null>(null);
  // Code snippet training state
  const [codeLang, setCodeLang] = useState('html');
  const [codePrompt, setCodePrompt] = useState('');
  const [codeSnippet, setCodeSnippet] = useState('');
  const [codeExplanation, setCodeExplanation] = useState('');
  const [codePreviewOpen, setCodePreviewOpen] = useState(false);
  const [savingCode, setSavingCode] = useState(false);
  const [codeNotice, setCodeNotice] = useState<string | null>(null);
  const codeSamples = useMemo(
    () => trainingSamples.filter((s) => s.kind === 'code'),
    [trainingSamples]
  );
  const [consolidating, setConsolidating] = useState(false);
  const [consolidationNotice, setConsolidationNotice] = useState<string | null>(null);
  const [decidingInsightId, setDecidingInsightId] = useState<string | null>(null);
  const [decidingWebHitId, setDecidingWebHitId] = useState<string | null>(null);
  const [webHitNotice, setWebHitNotice] = useState<string | null>(null);
  const [optimizing, setOptimizing] = useState(false);
  const [optimizeNotice, setOptimizeNotice] = useState<string | null>(null);

  // Pre-deploy accuracy scorecard state
  const [prevEval, setPrevEval] = useState<{ version: string; metrics: RiaBrainEvalMetrics } | null>(null);
  const [candidateEval, setCandidateEval] = useState<{ version: string; metrics: RiaBrainEvalMetrics } | null>(null);

  // Custom dictionary & synonyms editor state
  const [dictDraft, setDictDraft] = useState<Record<string, string>>(customDictionary);
  const [synDraft, setSynDraft] = useState<Record<string, string[]>>(synonyms);
  const [newDictWord, setNewDictWord] = useState('');
  const [newDictDef, setNewDictDef] = useState('');
  const [newSynCanonical, setNewSynCanonical] = useState('');
  const [newSynAlts, setNewSynAlts] = useState('');
  const [savingDict, setSavingDict] = useState(false);
  const [dictNotice, setDictNotice] = useState<string | null>(null);

  useEffect(() => {
    setDictDraft(customDictionary);
  }, [customDictionary]);

  useEffect(() => {
    setSynDraft(synonyms);
  }, [synonyms]);

  const currentEval = useMemo(() => {
    if (!brain) return null;
    return evaluateRiaBrain(brain, trainingSamples.length > 0 ? trainingSamples : STARTER_TRAINING_CORPUS);
  }, [brain, trainingSamples]);

  useEffect(() => {
    if (isAdmin && onRefreshBrainStatus) {
      onRefreshBrainStatus().catch(() => {});
    }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [isAdmin]);

  // Direct Teaching Platform state
  const [teachPrompt, setTeachPrompt] = useState('');
  const [teachResponse, setTeachResponse] = useState('');
  const [teachIntent, setTeachIntent] = useState('general');
  const [teachKind, setTeachKind] = useState<RiaTrainingSample['kind']>('qa');
  const [teaching, setTeaching] = useState(false);

  // Test & Think-Variance Bench state
  const [benchPrompt, setBenchPrompt] = useState('');
  const [benchTemp, setBenchTemp] = useState<number>(() => {
    try {
      const saved = Number(localStorage.getItem('ria_admin_bench_temp'));
      if (Number.isFinite(saved) && saved >= 0.15 && saved <= 1.2) return saved;
    } catch {
      // Ignore storage errors
    }
    return 0.75;
  });
  const [benchRunning, setBenchRunning] = useState(false);
  const [benchRuns, setBenchRuns] = useState<
    Array<{
      id: number;
      text: string;
      confidence: number;
      isUnknown: boolean;
      strategy: string;
      latencyMs: number;
    }>
  >([]);

  // Queue filter & drafts
  const [queueFilter, setQueueFilter] = useState<'pending' | 'unknown' | 'correction' | 'all'>('pending');
  const [queueDrafts, setQueueDrafts] = useState<Record<string, string>>({});
  const [queueIntents, setQueueIntents] = useState<Record<string, string>>({});
  const [reviewingId, setReviewingId] = useState<string | null>(null);

  // Corpus add form
  const [kind, setKind] = useState<RiaTrainingSample['kind']>('qa');
  const [intent, setIntent] = useState('general');
  const [prompt, setPrompt] = useState('');
  const [response, setResponse] = useState('');
  const [addingSample, setAddingSample] = useState(false);

  // Corpus inline edit
  const [editingSampleId, setEditingSampleId] = useState<string | null>(null);
  const [editKind, setEditKind] = useState<RiaTrainingSample['kind']>('qa');
  const [editIntent, setEditIntent] = useState('');
  const [editPrompt, setEditPrompt] = useState('');
  const [editResponse, setEditResponse] = useState('');
  const [savingEdit, setSavingEdit] = useState(false);

  // Picture training state
  const [editingPicId, setEditingPicId] = useState<string | null>(null);
  const [picTitle, setPicTitle] = useState('');
  const [picTags, setPicTags] = useState('');
  const [picDescription, setPicDescription] = useState('');
  const [picSvg, setPicSvg] = useState('');
  const [savingPic, setSavingPic] = useState(false);
  const [copiedId, setCopiedId] = useState<string | null>(null);

  // Training & External Storage controls
  const [version, setVersion] = useState(() => {
    if (!manifest?.version) return '1.0.0';
    const parts = manifest.version.split('.').map(Number);
    if (parts.length === 3 && parts.every((n) => !Number.isNaN(n))) {
      return `${parts[0]}.${parts[1]}.${parts[2] + 1}`;
    }
    return `${manifest.version}-next`;
  });
  const [epochs, setEpochs] = useState<number>(() => {
    try {
      const saved = Number(localStorage.getItem('ria_admin_epochs'));
      if (Number.isFinite(saved) && saved >= 5 && saved <= 200) return saved;
    } catch {
      // Ignore storage errors
    }
    return 45;
  });
  const [learningRate, setLearningRate] = useState<number>(() => {
    try {
      const saved = Number(localStorage.getItem('ria_admin_lr'));
      if (Number.isFinite(saved) && saved >= 0.01 && saved <= 1) return saved;
    } catch {
      // Ignore storage errors
    }
    return 0.22;
  });
  const [notes, setNotes] = useState<string>(() => {
    try {
      const saved = localStorage.getItem('ria_admin_notes');
      if (saved !== null && saved.trim()) return saved;
    } catch {
      // Ignore storage errors
    }
    return 'Trained on curated corpus, taught gaps, and approved examples.';
  });
  const [storageBackend, setStorageBackend] = useState<NonNullable<RiaBrainManifest['storageBackend']>>(() => {
    try {
      const saved = localStorage.getItem('ria_admin_storage_backend');
      if (saved) return saved as NonNullable<RiaBrainManifest['storageBackend']>;
    } catch {
      // Ignore storage errors
    }
    return manifest?.storageBackend || 'firestore-shards';
  });
  const [weightsUrl, setWeightsUrl] = useState<string>(() => {
    try {
      const saved = localStorage.getItem('ria_admin_weights_url');
      if (saved !== null) return saved;
    } catch {
      // Ignore storage errors
    }
    return manifest?.weightsUrl || '';
  });
  const [savingStorage, setSavingStorage] = useState(false);
  const [storageNotice, setStorageNotice] = useState<string | null>(null);
  const [offlineOnDeploy, setOfflineOnDeploy] = useState(false);
  const [togglingOfflineVer, setTogglingOfflineVer] = useState<string | null>(null);
  const [offlinePolicyNotice, setOfflinePolicyNotice] = useState<string | null>(null);
  const [copiedFormat, setCopiedFormat] = useState<'jsonl' | 'json' | null>(null);
  const [isTraining, setIsTraining] = useState(false);

  // Hydrate from Firestore manifest only when user has no local draft saved yet
  useEffect(() => {
    try {
      const hasBackendDraft = localStorage.getItem('ria_admin_storage_backend') !== null;
      const hasUrlDraft = localStorage.getItem('ria_admin_weights_url') !== null;
      if (!hasBackendDraft && manifest?.storageBackend) {
        setStorageBackend(manifest.storageBackend);
      }
      if (!hasUrlDraft && manifest?.weightsUrl) {
        setWeightsUrl(manifest.weightsUrl);
      }
    } catch {
      if (manifest?.storageBackend) setStorageBackend(manifest.storageBackend);
      if (manifest?.weightsUrl) setWeightsUrl(manifest.weightsUrl);
    }
  }, [manifest?.storageBackend, manifest?.weightsUrl]);

  useEffect(() => {
    try {
      localStorage.setItem('ria_admin_epochs', String(epochs));
    } catch {
      // Ignore storage errors
    }
  }, [epochs]);

  useEffect(() => {
    try {
      localStorage.setItem('ria_admin_lr', String(learningRate));
    } catch {
      // Ignore storage errors
    }
  }, [learningRate]);

  useEffect(() => {
    try {
      localStorage.setItem('ria_admin_notes', notes);
    } catch {
      // Ignore storage errors
    }
  }, [notes]);

  useEffect(() => {
    try {
      localStorage.setItem('ria_admin_bench_temp', String(benchTemp));
    } catch {
      // Ignore storage errors
    }
  }, [benchTemp]);

  useEffect(() => {
    try {
      localStorage.setItem('ria_admin_storage_backend', storageBackend);
    } catch {
      // Ignore storage errors
    }
  }, [storageBackend]);

  useEffect(() => {
    try {
      localStorage.setItem('ria_admin_weights_url', weightsUrl);
    } catch {
      // Ignore storage errors
    }
  }, [weightsUrl]);

  const [liveLoss, setLiveLoss] = useState<Array<{ epoch: number; loss: number }>>([]);
  const [statusMsg, setStatusMsg] = useState<string | null>(null);
  const [errorMsg, setErrorMsg] = useState<string | null>(null);

  const storageStats = useMemo(() => estimateBrainStorageStats(brain), [brain]);

  const lossChartData = useMemo(() => {
    if (liveLoss.length > 0) return liveLoss;
    const hist = manifest?.lossHistory || brain?.trainingStats.lossHistory || [];
    return hist.map((loss, i) => ({ epoch: i + 1, loss }));
  }, [liveLoss, manifest, brain]);

  const pendingQueue = useMemo(
    () => learningQueue.filter((q) => q.status === 'pending'),
    [learningQueue]
  );
  const pendingUnknownCount = useMemo(
    () => pendingQueue.filter((q) => q.feedback === 'unknown').length,
    [pendingQueue]
  );
  const pendingCorrectionCount = useMemo(
    () => pendingQueue.filter((q) => q.feedback === 'correction').length,
    [pendingQueue]
  );

  const filteredQueue = useMemo(() => {
    if (queueFilter === 'pending') return pendingQueue;
    if (queueFilter === 'unknown') return learningQueue.filter((q) => q.feedback === 'unknown');
    if (queueFilter === 'correction') return learningQueue.filter((q) => q.feedback === 'correction');
    return learningQueue;
  }, [learningQueue, pendingQueue, queueFilter]);

  const copyCss = async (id: string, css: string) => {
    try {
      await navigator.clipboard.writeText(css);
      setCopiedId(id);
      setTimeout(() => setCopiedId(null), 1600);
    } catch {
      setErrorMsg('Clipboard access was denied by the browser.');
    }
  };

  const handleTeachSubmit = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!teachPrompt.trim() || !teachResponse.trim()) return;
    setTeaching(true);
    setErrorMsg(null);
    try {
      await onAddTrainingSample({
        kind: teachKind,
        intent: teachIntent.trim().toLowerCase().replace(/[^a-z0-9_]/g, '_') || 'general',
        prompt: teachPrompt.trim(),
        response: teachResponse.trim(),
        source: 'admin',
      });
      setTeachPrompt('');
      setTeachResponse('');
      setStatusMsg('Lesson saved to training memory. Run Train & Deploy when ready to update ria’s weights.');
    } catch (err) {
      setErrorMsg(err instanceof Error ? err.message : 'Failed to save lesson.');
    } finally {
      setTeaching(false);
    }
  };

  const runVarianceBench = async (count: number) => {
    if (!benchPrompt.trim()) return;
    setBenchRunning(true);
    setErrorMsg(null);
    try {
      const results: typeof benchRuns = [];
      for (let i = 0; i < count; i++) {
        const res = await inferWithRiaBrain(
          brain,
          benchPrompt.trim(),
          [],
          [],
          [],
          pictureSamples,
          {
            thinkingLevel: benchTemp >= 0.85 ? 'high' : benchTemp >= 0.55 ? 'medium' : 'low',
            temperature: benchTemp,
            seed: Date.now() + i * 7919 + Math.floor(Math.random() * 1000),
          }
        );
        results.push({
          id: i + 1,
          text: res.text,
          confidence: res.confidence,
          isUnknown: res.isUnknown,
          strategy: res.strategy || 'exact_match',
          latencyMs: res.latencyMs,
        });
      }
      setBenchRuns(results);
    } catch (err) {
      setErrorMsg(err instanceof Error ? err.message : 'Test run failed.');
    } finally {
      setBenchRunning(false);
    }
  };

  const handleAddSample = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!prompt.trim() || !response.trim()) return;
    setAddingSample(true);
    setErrorMsg(null);
    try {
      await onAddTrainingSample({
        kind,
        intent: intent.trim().toLowerCase().replace(/[^a-z0-9_]/g, '_') || 'general',
        prompt: prompt.trim(),
        response: response.trim(),
        source: 'admin',
      });
      setPrompt('');
      setResponse('');
      setStatusMsg('Training example saved. It will be included on your next training run.');
    } catch (err) {
      setErrorMsg(err instanceof Error ? err.message : 'Failed to save training sample.');
    } finally {
      setAddingSample(false);
    }
  };

  const startEditSample = (s: RiaTrainingSample) => {
    setEditingSampleId(s.id);
    setEditKind(s.kind);
    setEditIntent(s.intent);
    setEditPrompt(s.prompt);
    setEditResponse(s.response);
  };

  const saveEditSample = async (id: string) => {
    if (!editPrompt.trim() || !editResponse.trim()) return;
    setSavingEdit(true);
    setErrorMsg(null);
    try {
      await onUpdateTrainingSample(id, {
        kind: editKind,
        intent: editIntent.trim().toLowerCase().replace(/[^a-z0-9_]/g, '_') || 'general',
        prompt: editPrompt.trim(),
        response: editResponse.trim(),
      });
      setEditingSampleId(null);
      setStatusMsg('Corpus entry updated. Re-train and deploy to bake changes into the model.');
    } catch (err) {
      setErrorMsg(err instanceof Error ? err.message : 'Failed to update corpus entry.');
    } finally {
      setSavingEdit(false);
    }
  };

  const handleImportJsonl = async (e: React.ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0];
    if (!file) return;
    setErrorMsg(null);
    try {
      const text = (await file.text()).trim();
      const validKinds = new Set<RiaTrainingSample['kind']>(['qa', 'dialog', 'document', 'code']);
      let records: Array<{ prompt?: string; response?: string; intent?: string; kind?: string }> = [];

      if (text.startsWith('[') || text.startsWith('{\n') || (/^\s*\{/.test(text) && !text.includes('\n{'))) {
        try {
          const parsed = JSON.parse(text) as unknown;
          if (Array.isArray(parsed)) {
            records = parsed as typeof records;
          } else if (parsed && typeof parsed === 'object') {
            records = [parsed as (typeof records)[number]];
          }
        } catch {
          // Fall back to line-delimited JSONL parsing below
        }
      }

      if (records.length === 0) {
        records = text
          .split('\n')
          .map((l) => l.trim())
          .filter(Boolean)
          .map((line) => JSON.parse(line) as (typeof records)[number]);
      }

      let imported = 0;
      for (const obj of records.slice(0, 100)) {
        if (obj?.prompt && obj?.response) {
          const kindVal = obj.kind && validKinds.has(obj.kind as RiaTrainingSample['kind'])
            ? (obj.kind as RiaTrainingSample['kind'])
            : 'qa';
          await onAddTrainingSample({
            kind: kindVal,
            intent: (obj.intent || 'custom').slice(0, 64),
            prompt: String(obj.prompt).slice(0, 8000),
            response: String(obj.response).slice(0, 20000),
            source: 'admin',
          });
          imported++;
        }
      }
      setStatusMsg(`Imported ${imported} training example(s) from ${file.name}.`);
    } catch {
      setErrorMsg('Expected JSONL (one {"prompt","response","intent","kind"} object per line) or a JSON array of those objects.');
    } finally {
      e.target.value = '';
    }
  };

  const handleUploadPictureFile = async (e: React.ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0];
    if (!file) return;
    setErrorMsg(null);
    try {
      if (file.type === 'image/svg+xml' || /\.svg$/i.test(file.name)) {
        const raw = await file.text();
        const cleaned = sanitizeSvg(raw);
        if (!cleaned.includes('<svg')) {
          setErrorMsg('Uploaded file does not contain valid SVG markup.');
          return;
        }
        if (cleaned.length > 240_000) {
          setErrorMsg('SVG exceeds the 240 KB per-picture training limit.');
          return;
        }
        setPicSvg(cleaned);
        if (!picTitle) setPicTitle(file.name.replace(/\.svg$/i, '').replace(/[_-]+/g, ' '));
        setStatusMsg(`Loaded SVG "${file.name}". Add title/tags and save to train.`);
      } else if (file.type.startsWith('image/')) {
        const dataUrl = await new Promise<string>((resolve, reject) => {
          const reader = new FileReader();
          reader.onload = () => resolve(String(reader.result || ''));
          reader.onerror = () => reject(reader.error);
          reader.readAsDataURL(file);
        });
        const img = await new Promise<HTMLImageElement>((resolve, reject) => {
          const el = new Image();
          el.onload = () => resolve(el);
          el.onerror = () => reject(new Error('Invalid image file'));
          el.src = dataUrl;
        });
        const maxSide = 640;
        const scale = Math.min(1, maxSide / Math.max(img.width, img.height));
        const w = Math.max(1, Math.round(img.width * scale));
        const h = Math.max(1, Math.round(img.height * scale));
        const canvas = document.createElement('canvas');
        canvas.width = w;
        canvas.height = h;
        const ctx = canvas.getContext('2d');
        if (!ctx) throw new Error('Canvas unavailable');
        ctx.fillStyle = '#ffffff';
        ctx.fillRect(0, 0, w, h);
        ctx.drawImage(img, 0, 0, w, h);
        let compressed = canvas.toDataURL('image/jpeg', 0.72);
        if (compressed.length > 220_000) {
          compressed = canvas.toDataURL('image/jpeg', 0.45);
        }
        const wrappedSvg = `<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 ${w} ${h}" width="${w}" height="${h}"><image href="${compressed}" width="${w}" height="${h}" preserveAspectRatio="xMidYMid meet"/></svg>`;
        if (wrappedSvg.length > 245_000) {
          setErrorMsg('Compressed image exceeds the 240 KB per-picture limit. Use a smaller image or SVG.');
          return;
        }
        setPicSvg(wrappedSvg);
        if (!picTitle) setPicTitle(file.name.replace(/\.[^.]+$/, '').replace(/[_-]+/g, ' '));
        setStatusMsg(`Converted "${file.name}" (${w}×${h}) to a compact SVG/CSS package.`);
      } else {
        setErrorMsg('Please upload an SVG, PNG, JPG, or WebP image file.');
      }
    } catch (err) {
      setErrorMsg(err instanceof Error ? err.message : 'Failed to load picture file.');
    } finally {
      e.target.value = '';
    }
  };

  const resetPicForm = () => {
    setEditingPicId(null);
    setPicTitle('');
    setPicTags('');
    setPicDescription('');
    setPicSvg('');
  };

  const handleSavePicture = async (e: React.FormEvent) => {
    e.preventDefault();
    const cleaned = sanitizeSvg(picSvg);
    if (!picTitle.trim() || !cleaned.includes('<svg')) {
      setErrorMsg('Enter a title and valid SVG markup (or upload an SVG/PNG/JPG file).');
      return;
    }
    if (cleaned.length > 245_000) {
      setErrorMsg('SVG markup exceeds the 245 KB limit.');
      return;
    }
    setSavingPic(true);
    setErrorMsg(null);
    const css = svgToCssSnippet(picTitle.trim(), cleaned).slice(0, 345_000);
    const payload = {
      title: picTitle.trim().slice(0, 120),
      tags: picTags.trim().slice(0, 500),
      description: picDescription.trim().slice(0, 400),
      svg: cleaned,
      css,
    };
    try {
      if (editingPicId) {
        await onUpdatePictureSample(editingPicId, payload);
        setStatusMsg(`Updated trained picture "${payload.title}".`);
      } else {
        await onAddPictureSample(payload);
        setStatusMsg(`Saved trained picture "${payload.title}" to riaPictureTraining.`);
      }
      resetPicForm();
    } catch (err) {
      setErrorMsg(err instanceof Error ? err.message : 'Failed to save picture sample.');
    } finally {
      setSavingPic(false);
    }
  };

  const handleTrainClick = async () => {
    setIsTraining(true);
    setErrorMsg(null);
    setStatusMsg(null);
    setLiveLoss([]);
    const evalDataset = trainingSamples.length > 0 ? trainingSamples : STARTER_TRAINING_CORPUS;
    if (brain) {
      setPrevEval({
        version: brain.version,
        metrics: evaluateRiaBrain(brain, evalDataset),
      });
    }
    try {
      const deployed = await onTrainAndDeploy({
        version: version.trim() || '1.0.0',
        epochs,
        learningRate,
        notes: notes.trim() || 'Admin cloud training checkpoint.',
        storageBackend,
        weightsUrl: weightsUrl.trim() || undefined,
        offlineDownloadable: offlineOnDeploy,
        onProgress: (epoch, loss) => {
          setLiveLoss((prev) => [...prev, { epoch, loss }]);
        },
      });
      const nextMetrics = evaluateRiaBrain(deployed, evalDataset);
      setCandidateEval({ version: deployed.version, metrics: nextMetrics });
      setStatusMsg(
        `Deployed ria-core v${deployed.version} (${deployed.trainingStats.parameterCount.toLocaleString()} params, loss ${deployed.trainingStats.finalLoss}, accuracy ${(nextMetrics.accuracy * 100).toFixed(1)}%).`
      );
      const parts = deployed.version.split('.').map(Number);
      if (parts.length === 3 && parts.every((n) => !Number.isNaN(n))) {
        setVersion(`${parts[0]}.${parts[1]}.${parts[2] + 1}`);
      }
    } catch (err) {
      setErrorMsg(err instanceof Error ? err.message : 'Training or cloud deployment failed.');
    } finally {
      setIsTraining(false);
    }
  };

  const resolveBrainForExport = async (): Promise<RiaBrainWeights | null> => {
    if (brain) return brain;
    if (onEnsureExportableBrain) {
      return onEnsureExportableBrain(manifest?.version);
    }
    return null;
  };

  const downloadWeights = async () => {
    setExportingWeights('json');
    setErrorMsg(null);
    try {
      const targetBrain = await resolveBrainForExport();
      if (!targetBrain) {
        setErrorMsg('No trained checkpoint weights found to export yet. Train & deploy a model first.');
        return;
      }
      const blob = new Blob([JSON.stringify(targetBrain, null, 2)], { type: 'application/json' });
      triggerDownload(blob, `ria-core-v${targetBrain.version}-weights.json`);
      setStatusMsg(`Exported ria-core-v${targetBrain.version}-weights.json (${formatBytes(blob.size)}).`);
    } catch (err) {
      setErrorMsg(err instanceof Error ? err.message : 'Failed to export weights.');
    } finally {
      setExportingWeights(null);
    }
  };

  const downloadInt8HfPackage = async () => {
    setExportingWeights('int8');
    setErrorMsg(null);
    try {
      const targetBrain = await resolveBrainForExport();
      if (!targetBrain) {
        setErrorMsg('No trained checkpoint weights found to quantize yet. Train & deploy a model first.');
        return;
      }
      const pkg = buildHuggingFaceInt8Package(targetBrain);
      const blob = new Blob([pkg.json], { type: 'application/json' });
      triggerDownload(blob, pkg.filename);
      const savedPct = pkg.originalBytes > 0
        ? Math.max(0, Math.round(((pkg.originalBytes - pkg.quantizedBytes) / pkg.originalBytes) * 100))
        : 0;
      setStatusMsg(
        `Exported ${pkg.filename} (${formatBytes(pkg.quantizedBytes)}, ${savedPct}% smaller than ${formatBytes(pkg.originalBytes)} FP JSON).`
      );
    } catch (err) {
      setErrorMsg(err instanceof Error ? err.message : 'Failed to export Int8 Hugging Face package.');
    } finally {
      setExportingWeights(null);
    }
  };

  // Non-admin read-only view (Training Platform & teaching controls are strictly Admin-only)
  if (!isAdmin) {
    return (
      <div className="max-w-4xl mx-auto px-4 sm:px-6 py-10 space-y-6">
        <div className="border-b border-slate-200 dark:border-slate-800 pb-5">
          <h1 className="font-display text-2xl font-semibold text-slate-900 dark:text-white">
            ria Model Overview
          </h1>
          <p className="text-sm text-slate-600 dark:text-slate-400 mt-1">
            Live neural checkpoint details and multimodal capabilities.
          </p>
        </div>

        <div className="px-4 py-3 text-xs text-slate-700 dark:text-slate-300 bg-white dark:bg-[#111827] border border-slate-200 dark:border-slate-800 rounded-lg flex items-center gap-2">
          <Lock className="w-4 h-4 text-slate-500 shrink-0" />
          <span>
            {isSignedIn
              ? 'The Training Platform, unknown-prompt teaching queue, and model deployment tools are restricted to the verified Admin account.'
              : 'Sign in with the verified Admin account to access the Training Platform and teaching controls.'}
          </span>
        </div>

        <div className="grid grid-cols-2 lg:grid-cols-4 gap-4">
          <div className="bg-white dark:bg-[#111827] border border-slate-200 dark:border-slate-800 rounded-xl p-4 space-y-1">
            <div className="text-xs text-slate-500">Active version</div>
            <div className="font-display text-xl font-semibold text-slate-900 dark:text-white tabular-nums">
              {manifest ? `v${manifest.version}` : brain ? `v${brain.version}` : 'Untrained'}
            </div>
          </div>
          <div className="bg-white dark:bg-[#111827] border border-slate-200 dark:border-slate-800 rounded-xl p-4 space-y-1">
            <div className="text-xs text-slate-500">Parameters</div>
            <div className="font-display text-xl font-semibold text-slate-900 dark:text-white tabular-nums">
              {(manifest?.parameterCount ?? brain?.trainingStats.parameterCount ?? 0).toLocaleString()}
            </div>
          </div>
          <div className="bg-white dark:bg-[#111827] border border-slate-200 dark:border-slate-800 rounded-xl p-4 space-y-1">
            <div className="text-xs text-slate-500">Vocabulary</div>
            <div className="font-display text-xl font-semibold text-slate-900 dark:text-white tabular-nums">
              {(manifest?.vocabSize ?? brain?.trainingStats.vocabSize ?? 0).toLocaleString()}
            </div>
          </div>
          <div className="bg-white dark:bg-[#111827] border border-slate-200 dark:border-slate-800 rounded-xl p-4 space-y-1">
            <div className="text-xs text-slate-500">Visual assets</div>
            <div className="font-display text-xl font-semibold text-slate-900 dark:text-white tabular-nums">
              {pictureSamples.length}
            </div>
          </div>
        </div>
      </div>
    );
  }

  return (
    <div className="max-w-6xl mx-auto px-4 sm:px-6 py-8 space-y-6">
      <div className="flex flex-wrap items-end justify-between gap-4 border-b border-slate-200 dark:border-slate-800 pb-5">
        <div>
          <h1 className="font-display text-2xl font-semibold text-slate-900 dark:text-white">
            ria Training Platform
          </h1>
          <p className="text-sm text-slate-600 dark:text-slate-400 mt-1">
            Teach ria how to handle unanswered prompts, test thinking variation, manage corpus resources, and scale weight storage.
          </p>
        </div>

        <div className="flex flex-wrap items-center gap-2">
          {(brain || manifest) && (
            <>
              <button
                type="button"
                disabled={exportingWeights !== null}
                onClick={downloadWeights}
                className="h-9 px-3 inline-flex items-center gap-1.5 text-xs font-medium bg-white dark:bg-[#111827] border border-slate-200 dark:border-slate-700 rounded-lg text-slate-700 dark:text-slate-200 hover:border-blue-500 whitespace-nowrap disabled:opacity-60"
              >
                {exportingWeights === 'json' ? <Loader2 className="w-3.5 h-3.5 animate-spin" /> : <Download className="w-3.5 h-3.5" />}
                {exportingWeights === 'json' ? 'Exporting...' : 'Export weights'}
              </button>
              <button
                type="button"
                disabled={exportingWeights !== null}
                onClick={downloadInt8HfPackage}
                className="h-9 px-3 inline-flex items-center gap-1.5 text-xs font-medium bg-white dark:bg-[#111827] border border-blue-200 dark:border-blue-800 rounded-lg text-blue-700 dark:text-blue-300 hover:border-blue-500 whitespace-nowrap disabled:opacity-60"
              >
                {exportingWeights === 'int8' ? <Loader2 className="w-3.5 h-3.5 animate-spin" /> : <Download className="w-3.5 h-3.5" />}
                {exportingWeights === 'int8' ? 'Quantizing...' : 'Export Int8 HF'}
              </button>
            </>
          )}
          <div className="inline-flex flex-wrap items-center p-1 rounded-lg bg-slate-200/70 dark:bg-slate-800 gap-1">
            {([
              ['platform', `Teach (${pendingUnknownCount + pendingCorrectionCount})`],
              ['overview', 'Deploy & Storage'],
              ['corpus', `Corpus (${trainingSamples.length})`],
              ['code', `Code (${codeSamples.length})`],
              ['dictionary', `Dict (${Object.keys(dictDraft).length + Object.keys(synDraft).length})`],
              ['pictures', `Pictures (${pictureSamples.length})`],
              ['queue', `Queue (${pendingQueue.length})`],
            ] as const).map(([id, label]) => (
              <button
                key={id}
                type="button"
                onClick={() => setSubTab(id)}
                className={`px-3 py-1.5 text-xs font-medium rounded-md transition-colors whitespace-nowrap ${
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
      </div>

      {statusMsg && (
        <div className="px-4 py-3 text-xs text-emerald-800 dark:text-emerald-300 bg-emerald-50 dark:bg-emerald-950/40 border border-emerald-200 dark:border-emerald-800 rounded-lg">
          {statusMsg}
        </div>
      )}
      {errorMsg && (
        <div className="px-4 py-3 text-xs text-rose-700 dark:text-rose-300 bg-rose-50 dark:bg-rose-950/40 border border-rose-200 dark:border-rose-800 rounded-lg">
          {errorMsg}
        </div>
      )}

      {/* KPI Strip */}
      <div className="grid grid-cols-2 lg:grid-cols-4 gap-4">
        <div className="bg-white dark:bg-[#111827] border border-slate-200 dark:border-slate-800 rounded-xl p-4 space-y-1">
          <div className="text-xs text-slate-500">Deployed version</div>
          <div className="font-display text-xl font-semibold text-slate-900 dark:text-white tabular-nums">
            {manifest ? `v${manifest.version}` : brain ? `v${brain.version}` : 'Untrained'}
          </div>
          <div className="text-[11px] text-slate-500 tabular-nums">
            {formatBytes(storageStats.jsonBytes)} JSON · ~{formatBytes(storageStats.quantizedEstimateBytes)} Int8
          </div>
        </div>
        <div className="bg-white dark:bg-[#111827] border border-slate-200 dark:border-slate-800 rounded-xl p-4 space-y-1">
          <div className="text-xs text-slate-500">Learned vocabulary</div>
          <div className="font-display text-xl font-semibold text-slate-900 dark:text-white tabular-nums">
            {(manifest?.vocabSize ?? brain?.trainingStats.vocabSize ?? 0).toLocaleString()}
          </div>
          <div className="text-[11px] text-slate-500 tabular-nums">
            {(manifest?.parameterCount ?? brain?.trainingStats.parameterCount ?? 0).toLocaleString()} params
            {brain?.dictionary ? ` · ${Object.keys(brain.dictionary).length} dict` : ''}
          </div>
        </div>
        <div className="bg-white dark:bg-[#111827] border border-slate-200 dark:border-slate-800 rounded-xl p-4 space-y-1">
          <div className="text-xs text-slate-500">Unanswered prompts</div>
          <div className="font-display text-xl font-semibold text-slate-900 dark:text-white tabular-nums">
            {pendingUnknownCount}
          </div>
          <div className="text-[11px] text-slate-500 tabular-nums">
            {pendingCorrectionCount} correction(s) pending
          </div>
        </div>
        <div className="bg-white dark:bg-[#111827] border border-slate-200 dark:border-slate-800 rounded-xl p-4 space-y-1">
          <div className="text-xs text-slate-500">Training loss</div>
          <div className="font-display text-xl font-semibold text-slate-900 dark:text-white tabular-nums">
            {manifest ? manifest.finalLoss.toFixed(4) : brain ? brain.trainingStats.finalLoss.toFixed(4) : '—'}
          </div>
          <div className="text-[11px] text-slate-500 tabular-nums">
            {trainingSamples.length} sample(s) · {pictureSamples.length} visual(s)
          </div>
        </div>
      </div>

      {/* TAB 1: Interactive Admin Training Platform */}
      {subTab === 'platform' && (
        <div className="space-y-6">
          <div className="grid grid-cols-1 lg:grid-cols-12 gap-6">
            {/* Teach a new skill / reasoning pattern */}
            <form
              onSubmit={handleTeachSubmit}
              className="lg:col-span-6 bg-white dark:bg-[#111827] border border-slate-200 dark:border-slate-800 rounded-xl p-5 space-y-4"
            >
              <div className="flex items-center gap-2">
                <BookOpen className="w-4 h-4 text-blue-600 dark:text-blue-400" />
                <h2 className="font-display text-base font-semibold text-slate-900 dark:text-white">
                  Teach ria directly
                </h2>
              </div>
              <p className="text-xs text-slate-500">
                Give ria clear concepts, reasoning examples, and tone guidance. It learns the vocabulary, intent weights, and trigram patterns on your next training deploy.
              </p>
              <div className="grid grid-cols-2 gap-2.5">
                <select
                  value={teachKind}
                  onChange={(e) => setTeachKind(e.target.value as RiaTrainingSample['kind'])}
                  className="h-9 px-3 text-xs bg-slate-50 dark:bg-slate-950 border border-slate-200 dark:border-slate-700 rounded-lg text-slate-900 dark:text-slate-100"
                >
                  <option value="qa">Concept / Q&amp;A</option>
                  <option value="dialog">Conversation style</option>
                  <option value="document">Knowledge lesson</option>
                  <option value="code">Code pattern</option>
                </select>
                <input
                  value={teachIntent}
                  onChange={(e) => setTeachIntent(e.target.value)}
                  placeholder="Topic / intent (e.g. science)"
                  className="h-9 px-3 text-xs bg-slate-50 dark:bg-slate-950 border border-slate-200 dark:border-slate-700 rounded-lg text-slate-900 dark:text-slate-100"
                />
              </div>
              <input
                value={teachPrompt}
                onChange={(e) => setTeachPrompt(e.target.value)}
                required
                placeholder="Question, prompt, or situation ria should understand..."
                className="w-full h-10 px-3 text-sm bg-slate-50 dark:bg-slate-950 border border-slate-200 dark:border-slate-700 rounded-lg text-slate-900 dark:text-slate-100"
              />
              <textarea
                value={teachResponse}
                onChange={(e) => setTeachResponse(e.target.value)}
                required
                rows={4}
                placeholder="Teach ria how to think about and answer this prompt..."
                className="w-full px-3 py-2 text-sm bg-slate-50 dark:bg-slate-950 border border-slate-200 dark:border-slate-700 rounded-lg text-slate-900 dark:text-slate-100"
              />
              <div className="flex items-center justify-between gap-2">
                <span className="text-[11px] text-slate-500">
                  Saved privately until you re-train &amp; deploy.
                </span>
                <button
                  type="submit"
                  disabled={teaching}
                  className="h-9 px-4 inline-flex items-center gap-1.5 text-xs font-medium bg-blue-600 hover:bg-blue-700 text-white rounded-lg disabled:opacity-50 whitespace-nowrap"
                >
                  <Plus className="w-3.5 h-3.5" />
                  {teaching ? 'Saving...' : 'Teach ria'}
                </button>
              </div>
            </form>

            {/* Think-Variance & Live Test Bench */}
            <div className="lg:col-span-6 bg-white dark:bg-[#111827] border border-slate-200 dark:border-slate-800 rounded-xl p-5 space-y-4">
              <div className="flex items-center justify-between gap-2">
                <div className="flex items-center gap-2">
                  <FlaskConical className="w-4 h-4 text-blue-600 dark:text-blue-400" />
                  <h2 className="font-display text-base font-semibold text-slate-900 dark:text-white">
                    Thinking &amp; variance test bench
                  </h2>
                </div>
                <span className="text-xs font-mono text-slate-500 tabular-nums">
                  temp {benchTemp.toFixed(2)}
                </span>
              </div>
              <p className="text-xs text-slate-500">
                Test how ria understands a prompt and generates varied responses from its learned vocabulary before publishing.
              </p>
              <input
                value={benchPrompt}
                onChange={(e) => setBenchPrompt(e.target.value)}
                placeholder="Try: brainstorm app ideas for students, or ask something new..."
                className="w-full h-10 px-3 text-sm bg-slate-50 dark:bg-slate-950 border border-slate-200 dark:border-slate-700 rounded-lg text-slate-900 dark:text-slate-100"
              />
              <div className="flex flex-wrap items-center gap-3">
                <div className="flex-1 min-w-[160px] flex items-center gap-2">
                  <span className="text-[11px] text-slate-500 whitespace-nowrap">Focused</span>
                  <input
                    type="range"
                    min={0.15}
                    max={1.2}
                    step={0.05}
                    value={benchTemp}
                    onChange={(e) => setBenchTemp(Number(e.target.value))}
                    className="flex-1 accent-blue-600"
                  />
                  <span className="text-[11px] text-slate-500 whitespace-nowrap">Creative</span>
                </div>
                <button
                  type="button"
                  disabled={benchRunning || !benchPrompt.trim()}
                  onClick={() => runVarianceBench(3)}
                  className="h-9 px-3.5 text-xs font-medium bg-slate-900 dark:bg-white text-white dark:text-slate-900 rounded-lg disabled:opacity-50 whitespace-nowrap"
                >
                  {benchRunning ? 'Thinking...' : 'Run 3 varied tries'}
                </button>
              </div>
              <div className="space-y-2.5 max-h-60 overflow-y-auto pr-1">
                {benchRuns.length === 0 ? (
                  <div className="text-xs text-slate-500 py-6 text-center border border-dashed border-slate-200 dark:border-slate-800 rounded-lg">
                    Run a prompt above to compare multiple reasoning paths.
                  </div>
                ) : (
                  benchRuns.map((run) => (
                    <div
                      key={run.id}
                      className="p-3 rounded-lg bg-slate-50 dark:bg-slate-950 border border-slate-200 dark:border-slate-800 space-y-1.5"
                    >
                      <div className="flex flex-wrap items-center gap-2 text-[11px] text-slate-500 tabular-nums">
                        <span className="font-medium text-slate-700 dark:text-slate-200">Thought {run.id}</span>
                        <span>·</span>
                        <span>{(run.confidence * 100).toFixed(0)}% conf</span>
                        <span>·</span>
                        <span>{run.strategy.replace(/_/g, ' ')}</span>
                        <span>·</span>
                        <span>{run.latencyMs}ms</span>
                        {run.isUnknown && (
                          <>
                            <span>·</span>
                            <span className="text-amber-600 dark:text-amber-400 font-medium">flagged unknown</span>
                          </>
                        )}
                      </div>
                      <div className="text-xs text-slate-700 dark:text-slate-200 whitespace-pre-wrap leading-relaxed">
                        {run.text}
                      </div>
                    </div>
                  ))
                )}
              </div>
            </div>
          </div>

          {/* Unanswered & Negative Feedback Teaching Inbox */}
          <div className="bg-white dark:bg-[#111827] border border-slate-200 dark:border-slate-800 rounded-xl overflow-hidden">
            <div className="px-5 py-4 border-b border-slate-200 dark:border-slate-800 flex flex-wrap items-center justify-between gap-2">
              <div>
                <h2 className="font-display text-base font-semibold text-slate-900 dark:text-white">
                  Unanswered &amp; correction inbox
                </h2>
                <p className="text-xs text-slate-500 mt-0.5">
                  Prompts ria could not answer confidently (and negative feedback) appear here automatically for Admin teaching.
                </p>
              </div>
              <span className="text-xs text-slate-500 tabular-nums">
                {pendingUnknownCount + pendingCorrectionCount} waiting
              </span>
            </div>

            {pendingQueue.filter((q) => q.feedback === 'unknown' || q.feedback === 'correction').length === 0 ? (
              <div className="p-8 text-center text-sm text-slate-500">
                All clear — no unanswered prompts or corrections waiting right now.
              </div>
            ) : (
              <div className="divide-y divide-slate-100 dark:divide-slate-800">
                {pendingQueue
                  .filter((q) => q.feedback === 'unknown' || q.feedback === 'correction')
                  .map((item) => {
                    const draft = queueDrafts[item.id] ?? (item.feedback === 'unknown' ? '' : item.response);
                    const itemIntent = queueIntents[item.id] ?? (item.feedback === 'unknown' ? 'learned_gap' : 'correction');
                    return (
                      <div key={item.id} className="p-5 space-y-3">
                        <div className="flex flex-wrap items-center gap-2 text-xs">
                          <span
                            className={`font-medium ${
                              item.feedback === 'unknown'
                                ? 'text-amber-600 dark:text-amber-400'
                                : 'text-rose-600 dark:text-rose-400'
                            }`}
                          >
                            {item.feedback === 'unknown' ? 'Unanswered prompt' : 'Needs correction'}
                          </span>
                          <span className="text-slate-400">·</span>
                          <span className="text-slate-500">Submitted privately to Admin</span>
                        </div>
                        <div className="text-sm font-medium text-slate-900 dark:text-white">{item.prompt}</div>
                        <div className="grid grid-cols-1 sm:grid-cols-4 gap-2.5">
                          <input
                            value={itemIntent}
                            onChange={(e) =>
                              setQueueIntents((prev) => ({ ...prev, [item.id]: e.target.value }))
                            }
                            placeholder="Intent label"
                            className="h-9 px-3 text-xs font-mono bg-slate-50 dark:bg-slate-950 border border-slate-200 dark:border-slate-700 rounded-lg text-slate-900 dark:text-slate-100"
                          />
                          <textarea
                            rows={2}
                            value={draft}
                            onChange={(e) =>
                              setQueueDrafts((prev) => ({ ...prev, [item.id]: e.target.value }))
                            }
                            placeholder="Write the answer ria should learn for future prompts like this..."
                            className="sm:col-span-3 px-3 py-2 text-xs bg-slate-50 dark:bg-slate-950 border border-slate-200 dark:border-slate-700 rounded-lg text-slate-900 dark:text-slate-100"
                          />
                        </div>
                        <div className="flex items-center justify-end gap-2">
                          <button
                            type="button"
                            disabled={reviewingId === item.id}
                            onClick={async () => {
                              setReviewingId(item.id);
                              setErrorMsg(null);
                              try {
                                await onReviewQueueItem(item, 'rejected');
                              } catch (err) {
                                setErrorMsg(err instanceof Error ? err.message : 'Failed to dismiss queue item.');
                              } finally {
                                setReviewingId(null);
                              }
                            }}
                            className="h-8 px-3 text-xs border border-slate-200 dark:border-slate-700 rounded-md text-slate-600 dark:text-slate-300 hover:text-rose-500"
                          >
                            Dismiss
                          </button>
                          <button
                            type="button"
                            disabled={reviewingId === item.id || !draft.trim()}
                            onClick={async () => {
                              setReviewingId(item.id);
                              setErrorMsg(null);
                              try {
                                await onReviewQueueItem(item, 'approved', draft.trim(), itemIntent.trim() || 'general');
                                setStatusMsg('Taught ria and added lesson to corpus. Re-train & deploy when ready.');
                              } catch (err) {
                                setErrorMsg(err instanceof Error ? err.message : 'Failed to approve queue item.');
                              } finally {
                                setReviewingId(null);
                              }
                            }}
                            className="h-8 px-3.5 inline-flex items-center gap-1.5 text-xs font-medium bg-emerald-600 hover:bg-emerald-700 text-white rounded-md disabled:opacity-50"
                          >
                            <Check className="w-3.5 h-3.5" />
                            Teach &amp; add to corpus
                          </button>
                        </div>
                      </div>
                    );
                  })}
              </div>
            )}
          </div>

          {/* Autonomous Reflection & Approval Queue */}
          <div className="bg-white dark:bg-[#111827] border border-slate-200 dark:border-slate-800 rounded-xl overflow-hidden">
            <div className="px-5 py-4 border-b border-slate-200 dark:border-slate-800 flex flex-wrap items-center justify-between gap-3">
              <div>
                <h2 className="font-display text-base font-semibold text-slate-900 dark:text-white">
                  Autonomous reflection &amp; pending insights
                </h2>
                <p className="text-xs text-slate-500 mt-0.5">
                  Cross-concept insights proposed during idle self-consolidation wait here for your approval before entering ria&apos;s published corpus.
                </p>
              </div>
              <div className="flex items-center gap-2">
                {onRefreshBrainStatus && (
                  <button
                    type="button"
                    onClick={() => onRefreshBrainStatus().catch(() => {})}
                    className="h-8 px-2.5 inline-flex items-center gap-1 text-xs border border-slate-200 dark:border-slate-700 rounded-md text-slate-600 dark:text-slate-300 hover:border-blue-500"
                    title="Refresh status"
                  >
                    <RefreshCw className="w-3.5 h-3.5" />
                  </button>
                )}
                {onRunConsolidation && (
                  <button
                    type="button"
                    disabled={consolidating}
                    onClick={async () => {
                      setConsolidating(true);
                      setConsolidationNotice(null);
                      try {
                        const result = await onRunConsolidation();
                        setConsolidationNotice(result.message);
                      } catch (err) {
                        setConsolidationNotice(err instanceof Error ? err.message : 'Consolidation failed.');
                      } finally {
                        setConsolidating(false);
                      }
                    }}
                    className="h-8 px-3 inline-flex items-center gap-1.5 text-xs font-medium bg-slate-900 dark:bg-white text-white dark:text-slate-900 rounded-md disabled:opacity-50 whitespace-nowrap"
                  >
                    {consolidating ? <Loader2 className="w-3.5 h-3.5 animate-spin" /> : <Cpu className="w-3.5 h-3.5" />}
                    {consolidating ? 'Running...' : 'Run consolidation now'}
                  </button>
                )}
              </div>
            </div>

            <div className="px-5 py-3 bg-slate-50/70 dark:bg-slate-900/50 border-b border-slate-100 dark:border-slate-800 flex flex-wrap items-center gap-5 text-xs text-slate-600 dark:text-slate-400 tabular-nums">
              <span>Cycles: <strong className="text-slate-900 dark:text-white">{consolidationStatus?.cycles ?? 0}</strong></span>
              <span>Last pass: <strong className="text-slate-900 dark:text-white">{consolidationStatus?.lastDurationMs ?? 0} ms</strong></span>
              <span>Pending review: <strong className="text-slate-900 dark:text-white">{consolidationStatus?.pendingInsights.length ?? consolidationStatus?.pendingInsightCount ?? 0}</strong></span>
              <span>Approved: <strong className="text-slate-900 dark:text-white">{consolidationStatus?.totalApproved ?? 0}</strong></span>
              {consolidationNotice && (
                <span className="text-blue-600 dark:text-blue-400 font-medium">{consolidationNotice}</span>
              )}
            </div>

            {!consolidationStatus || consolidationStatus.pendingInsights.length === 0 ? (
              <div className="p-8 text-center text-sm text-slate-500">
                No pending cross-concept insights yet. Click &ldquo;Run consolidation now&rdquo; or let idle server passes propose new connections.
              </div>
            ) : (
              <div className="divide-y divide-slate-100 dark:divide-slate-800">
                {consolidationStatus.pendingInsights.map((insight) => (
                  <div key={insight.id} className="p-5 space-y-2.5">
                    <div className="flex flex-wrap items-center justify-between gap-2 text-xs">
                      <div className="flex items-center gap-2">
                        <span
                          className={`font-medium px-1.5 py-0.5 rounded text-[11px] ${
                            insight.modality === 'image'
                              ? 'bg-violet-100 text-violet-700 dark:bg-violet-950/70 dark:text-violet-300'
                              : 'bg-blue-100 text-blue-700 dark:bg-blue-950/70 dark:text-blue-300'
                          }`}
                        >
                          {insight.modality === 'image' ? 'Image' : 'Text'}
                        </span>
                        <span className="font-medium text-blue-600 dark:text-blue-400">{insight.label}</span>
                      </div>
                      <span className="text-slate-500 font-mono">
                        shared: {insight.sharedTopics.join(', ')}
                      </span>
                    </div>
                    <div className="text-sm font-medium text-slate-900 dark:text-white">{insight.prompt}</div>
                    <p className="text-xs text-slate-600 dark:text-slate-300 leading-relaxed">{insight.response}</p>
                    <div className="flex justify-end gap-2 pt-1">
                      <button
                        type="button"
                        disabled={decidingInsightId === insight.id}
                        onClick={async () => {
                          if (!onDecideInsight) return;
                          setDecidingInsightId(insight.id);
                          try {
                            await onDecideInsight(insight, 'reject');
                          } catch (err) {
                            setConsolidationNotice(err instanceof Error ? err.message : 'Could not dismiss insight.');
                          } finally {
                            setDecidingInsightId(null);
                          }
                        }}
                        className="h-8 px-3 text-xs border border-slate-200 dark:border-slate-700 rounded-md text-slate-600 dark:text-slate-300 hover:text-rose-500 disabled:opacity-50"
                      >
                        Dismiss
                      </button>
                      <button
                        type="button"
                        disabled={decidingInsightId === insight.id}
                        onClick={async () => {
                          if (!onDecideInsight) return;
                          setDecidingInsightId(insight.id);
                          try {
                            await onDecideInsight(insight, 'approve');
                            setConsolidationNotice(`Approved "${insight.label}" and added it to corpus.`);
                          } catch (err) {
                            setConsolidationNotice(err instanceof Error ? err.message : 'Could not approve insight.');
                          } finally {
                            setDecidingInsightId(null);
                          }
                        }}
                        className="h-8 px-3.5 inline-flex items-center gap-1.5 text-xs font-medium bg-emerald-600 hover:bg-emerald-700 text-white rounded-md disabled:opacity-50"
                      >
                        <Check className="w-3.5 h-3.5" />
                        Approve &amp; publish
                      </button>
                    </div>
                  </div>
                ))}
              </div>
            )}
          </div>

          {/* Pending Web Search Hits Review Queue */}
          <div className="bg-white dark:bg-[#111827] border border-slate-200 dark:border-slate-800 rounded-xl p-5 space-y-4">
            <div className="flex flex-wrap items-center justify-between gap-3">
              <div>
                <h2 className="font-display text-base font-semibold text-slate-900 dark:text-white inline-flex items-center gap-2">
                  <Globe className="w-4 h-4 text-blue-600 dark:text-blue-400" />
                  Web search hits awaiting review
                </h2>
                <p className="text-xs text-slate-500 mt-0.5">
                  Strong snippets captured from native DuckDuckGo and Wikipedia lookups wait here before entering ria&apos;s permanent corpus.
                </p>
              </div>
              <span className="text-xs text-slate-500 tabular-nums">
                {pendingWebHits.length} waiting
              </span>
            </div>

            {webHitNotice && (
              <div className="px-3 py-2 text-xs rounded-lg bg-emerald-50 dark:bg-emerald-950/40 border border-emerald-200 dark:border-emerald-800 text-emerald-800 dark:text-emerald-300">
                {webHitNotice}
              </div>
            )}

            {pendingWebHits.length === 0 ? (
              <div className="py-5 text-center text-xs text-slate-500 border border-dashed border-slate-200 dark:border-slate-800 rounded-lg">
                No captured web hits waiting. Ask ria questions with Web Search enabled to queue strong references for review.
              </div>
            ) : (
              <div className="space-y-3">
                {pendingWebHits.map((hit) => (
                  <div
                    key={hit.id}
                    className="p-4 rounded-lg border border-slate-200 dark:border-slate-800 bg-slate-50/70 dark:bg-slate-950/60 space-y-2"
                  >
                    <div className="flex flex-wrap items-center justify-between gap-2 text-[11px] text-slate-500">
                      <span className="uppercase tracking-wider font-medium text-blue-600 dark:text-blue-400">
                        {hit.source}
                      </span>
                      <a
                        href={hit.url}
                        target="_blank"
                        rel="noopener noreferrer"
                        className="inline-flex items-center gap-1 text-blue-600 dark:text-blue-400 hover:underline truncate max-w-[260px]"
                      >
                        <ExternalLink className="w-3 h-3 shrink-0" />
                        {hit.title}
                      </a>
                    </div>
                    <div className="text-xs font-medium text-slate-900 dark:text-white">
                      Query: {hit.query}
                    </div>
                    <p className="text-xs text-slate-600 dark:text-slate-300 leading-relaxed">
                      {hit.snippet}
                    </p>
                    <div className="flex justify-end gap-2 pt-1">
                      <button
                        type="button"
                        disabled={decidingWebHitId === hit.id}
                        onClick={async () => {
                          if (!onDecideWebHit) return;
                          setDecidingWebHitId(hit.id);
                          setWebHitNotice(null);
                          try {
                            await onDecideWebHit(hit, 'reject');
                          } catch (err) {
                            setWebHitNotice(err instanceof Error ? err.message : 'Could not dismiss hit.');
                          } finally {
                            setDecidingWebHitId(null);
                          }
                        }}
                        className="h-8 px-3 text-xs border border-slate-200 dark:border-slate-700 rounded-md text-slate-600 dark:text-slate-300 hover:text-rose-500 disabled:opacity-50"
                      >
                        Dismiss
                      </button>
                      <button
                        type="button"
                        disabled={decidingWebHitId === hit.id}
                        onClick={async () => {
                          if (!onDecideWebHit) return;
                          setDecidingWebHitId(hit.id);
                          setWebHitNotice(null);
                          try {
                            await onDecideWebHit(hit, 'approve');
                            setWebHitNotice(`Added "${hit.title}" to corpus as web_verified.`);
                          } catch (err) {
                            setWebHitNotice(err instanceof Error ? err.message : 'Could not approve hit.');
                          } finally {
                            setDecidingWebHitId(null);
                          }
                        }}
                        className="h-8 px-3.5 inline-flex items-center gap-1.5 text-xs font-medium bg-emerald-600 hover:bg-emerald-700 text-white rounded-md disabled:opacity-50"
                      >
                        <Check className="w-3.5 h-3.5" />
                        Approve &amp; add to corpus
                      </button>
                    </div>
                  </div>
                ))}
              </div>
            )}
          </div>
        </div>
      )}

      {/* TAB 2: Deploy & Weight Storage Scaling (>1 MB Firestore guide) */}
      {subTab === 'overview' && (
        <div className="space-y-6">
          <div className="grid grid-cols-1 lg:grid-cols-12 gap-6">
            <div className="lg:col-span-7 bg-white dark:bg-[#111827] border border-slate-200 dark:border-slate-800 rounded-xl p-5 space-y-3">
              <div className="flex items-center justify-between">
                <h2 className="font-display text-base font-semibold text-slate-900 dark:text-white">
                  Training loss curve
                </h2>
                <span className="text-xs text-slate-500 font-mono">
                  MLP + Trigram/Bigram
                </span>
              </div>
              {lossChartData.length === 0 ? (
                <div className="h-60 flex items-center justify-center text-sm text-slate-500 text-center px-4">
                  No training run recorded yet. Load the starter corpus or teach lessons first, then click Train &amp; Deploy.
                </div>
              ) : (
                <div className="h-60 w-full">
                  <ResponsiveContainer width="100%" height="100%">
                    <LineChart data={lossChartData}>
                      <CartesianGrid strokeDasharray="3 3" stroke="rgba(148,163,184,0.2)" />
                      <XAxis dataKey="epoch" tick={{ fontSize: 11, fill: '#64748b' }} />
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
                      <Line type="monotone" dataKey="loss" stroke="#2563eb" strokeWidth={2} dot={false} />
                    </LineChart>
                  </ResponsiveContainer>
                </div>
              )}
            </div>

            <div className="lg:col-span-5 bg-white dark:bg-[#111827] border border-slate-200 dark:border-slate-800 rounded-xl p-5 space-y-4">
              <div className="flex items-center gap-2">
                <Cpu className="w-4 h-4 text-blue-600 dark:text-blue-400" />
                <h2 className="font-display text-base font-semibold text-slate-900 dark:text-white">
                  Train &amp; deploy checkpoint
                </h2>
              </div>
              <div className="space-y-3">
                <div className="grid grid-cols-3 gap-2">
                  <div>
                    <label className="block text-xs text-slate-500 mb-1">Version</label>
                    <input
                      value={version}
                      onChange={(e) => setVersion(e.target.value)}
                      className="w-full h-9 px-2.5 text-xs font-mono bg-slate-50 dark:bg-slate-950 border border-slate-200 dark:border-slate-700 rounded-lg text-slate-900 dark:text-slate-100"
                    />
                  </div>
                  <div>
                    <label className="block text-xs text-slate-500 mb-1">Epochs</label>
                    <input
                      type="number"
                      min={5}
                      max={200}
                      value={epochs}
                      onChange={(e) => setEpochs(Number(e.target.value))}
                      className="w-full h-9 px-2.5 text-xs tabular-nums bg-slate-50 dark:bg-slate-950 border border-slate-200 dark:border-slate-700 rounded-lg text-slate-900 dark:text-slate-100"
                    />
                  </div>
                  <div>
                    <label className="block text-xs text-slate-500 mb-1">Learn rate</label>
                    <input
                      type="number"
                      step="0.02"
                      min={0.01}
                      max={1}
                      value={learningRate}
                      onChange={(e) => setLearningRate(Number(e.target.value))}
                      className="w-full h-9 px-2.5 text-xs tabular-nums bg-slate-50 dark:bg-slate-950 border border-slate-200 dark:border-slate-700 rounded-lg text-slate-900 dark:text-slate-100"
                    />
                  </div>
                </div>
                <div>
                  <label className="block text-xs text-slate-500 mb-1">Release notes</label>
                  <textarea
                    rows={2}
                    value={notes}
                    onChange={(e) => setNotes(e.target.value)}
                    className="w-full px-3 py-2 text-xs bg-slate-50 dark:bg-slate-950 border border-slate-200 dark:border-slate-700 rounded-lg text-slate-900 dark:text-slate-100"
                  />
                </div>
                <label className="flex items-center gap-2 text-xs text-slate-600 dark:text-slate-300 cursor-pointer select-none">
                  <input
                    type="checkbox"
                    checked={offlineOnDeploy}
                    onChange={(e) => setOfflineOnDeploy(e.target.checked)}
                    className="rounded border-slate-300 dark:border-slate-600 accent-blue-600"
                  />
                  <span>Allow users to download this version offline</span>
                </label>
                {trainingSamples.length === 0 && (
                  <button
                    type="button"
                    onClick={onLoadStarterCorpus}
                    className="w-full h-9 px-3 flex items-center justify-center gap-1.5 text-xs font-medium border border-slate-300 dark:border-slate-700 rounded-lg text-slate-700 dark:text-slate-200 hover:bg-slate-50 dark:hover:bg-slate-800"
                  >
                    Load starter corpus ({STARTER_TRAINING_CORPUS.length} samples)
                  </button>
                )}
                <button
                  type="button"
                  disabled={isTraining}
                  onClick={handleTrainClick}
                  className="w-full h-10 px-4 flex items-center justify-center gap-2 text-xs font-medium bg-blue-600 hover:bg-blue-700 text-white rounded-lg disabled:opacity-60"
                >
                  {isTraining && <Loader2 className="w-3.5 h-3.5 animate-spin" />}
                  {isTraining ? 'Training & deploying...' : `Train & deploy (${trainingSamples.length || STARTER_TRAINING_CORPUS.length} samples)`}
                </button>
              </div>
            </div>
          </div>

          {/* Admin Offline Download Permissions Manager */}
          <div className="bg-white dark:bg-[#111827] border border-slate-200 dark:border-slate-800 rounded-xl p-5 space-y-4">
            <div className="flex flex-wrap items-center justify-between gap-2">
              <div>
                <h2 className="font-display text-base font-semibold text-slate-900 dark:text-white">
                  Cloud Brain &amp; offline download permissions
                </h2>
                <p className="text-xs text-slate-500 mt-0.5">
                  Cloud Brain automatically serves the latest published model{manifest ? ` (v${manifest.version})` : ''}. Enable only the specific versions users are permitted to download for offline use.
                </p>
              </div>
              <span className="text-xs text-slate-500 tabular-nums whitespace-nowrap">
                {availableModels.filter((m) => m.offlineDownloadable).length} / {availableModels.length} offline enabled
              </span>
            </div>

            {offlinePolicyNotice && (
              <div className="px-3 py-2 text-xs rounded-lg bg-blue-50 dark:bg-blue-950/40 border border-blue-200 dark:border-blue-800 text-blue-800 dark:text-blue-200">
                {offlinePolicyNotice}
              </div>
            )}

            {availableModels.length === 0 ? (
              <div className="py-5 text-center text-xs text-slate-500 border border-dashed border-slate-200 dark:border-slate-800 rounded-lg">
                Deploy a checkpoint above to manage offline download availability per version.
              </div>
            ) : (
              <div className="divide-y divide-slate-100 dark:divide-slate-800 border border-slate-200 dark:border-slate-800 rounded-lg overflow-hidden">
                {availableModels.map((m, idx) => {
                  const isLatest = manifest ? manifest.version === m.version : idx === 0;
                  const allowed = Boolean(m.offlineDownloadable);
                  const busy = togglingOfflineVer === m.version;
                  return (
                    <div
                      key={m.version}
                      className="px-4 py-3 flex flex-wrap items-center justify-between gap-3 bg-white dark:bg-[#111827]"
                    >
                      <div className="min-w-0 space-y-0.5">
                        <div className="flex flex-wrap items-center gap-2">
                          <span className="font-mono text-xs font-semibold text-slate-900 dark:text-white">
                            ria-core v{m.version}
                          </span>
                          {isLatest && (
                            <span className="text-[11px] font-medium text-blue-600 dark:text-blue-400">
                              Latest on Cloud Brain
                            </span>
                          )}
                          <span
                            className={`text-[11px] font-medium ${
                              allowed
                                ? 'text-emerald-600 dark:text-emerald-400'
                                : 'text-slate-500 dark:text-slate-400'
                            }`}
                          >
                            {allowed ? 'Offline downloadable' : 'Cloud only'}
                          </span>
                        </div>
                        <div className="text-[11px] text-slate-500 tabular-nums">
                          {m.parameterCount.toLocaleString()} params · {m.qaCount.toLocaleString()} items
                          {m.notes ? ` · ${m.notes}` : ''}
                        </div>
                      </div>
                      {onToggleOfflineModel && (
                        <button
                          type="button"
                          disabled={busy}
                          onClick={async () => {
                            setTogglingOfflineVer(m.version);
                            setOfflinePolicyNotice(null);
                            try {
                              await onToggleOfflineModel(m, !allowed);
                              setOfflinePolicyNotice(
                                !allowed
                                  ? `Enabled offline downloads for ria-core v${m.version}.`
                                  : `Set ria-core v${m.version} to Cloud Brain only.`
                              );
                            } catch (err) {
                              setOfflinePolicyNotice(err instanceof Error ? err.message : 'Failed to update permission.');
                            } finally {
                              setTogglingOfflineVer(null);
                            }
                          }}
                          className={`h-8 px-3 text-xs font-medium rounded-md transition-colors whitespace-nowrap disabled:opacity-50 ${
                            allowed
                              ? 'border border-slate-300 dark:border-slate-700 text-slate-700 dark:text-slate-200 hover:bg-slate-50 dark:hover:bg-slate-800'
                              : 'bg-blue-600 hover:bg-blue-700 text-white'
                          }`}
                        >
                          {busy ? 'Saving...' : allowed ? 'Disable offline' : 'Allow offline'}
                        </button>
                      )}
                    </div>
                  );
                })}
              </div>
            )}
          </div>

          {/* Pre-deploy Accuracy Scorecard */}
          {currentEval && (() => {
            const activeMetrics = candidateEval?.metrics ?? currentEval;
            const baselineMetrics = prevEval?.metrics ?? null;
            const fmtDelta = (curr: number, prev: number | null, suffix = '%', scale = 100) => {
              if (prev === null) return null;
              const diff = (curr - prev) * scale;
              if (Math.abs(diff) < 0.05) return null;
              const sign = diff > 0 ? '+' : '';
              return (
                <span className={`text-[11px] font-medium tabular-nums ${diff > 0 ? 'text-emerald-600 dark:text-emerald-400' : 'text-rose-600 dark:text-rose-400'}`}>
                  {sign}{diff.toFixed(1)}{suffix}
                </span>
              );
            };
            const weakestIntents = [...activeMetrics.perIntent]
              .sort((a, b) => a.accuracy - b.accuracy || b.count - a.count)
              .slice(0, 6);

            return (
              <div className="bg-white dark:bg-[#111827] border border-slate-200 dark:border-slate-800 rounded-xl p-5 space-y-4">
                <div className="flex flex-wrap items-center justify-between gap-2">
                  <div className="flex items-center gap-2">
                    <Gauge className="w-4 h-4 text-blue-600 dark:text-blue-400" />
                    <h2 className="font-display text-base font-semibold text-slate-900 dark:text-white">
                      Pre-deploy accuracy scorecard
                    </h2>
                  </div>
                  <div className="text-xs text-slate-500 font-mono">
                    {baselineMetrics && candidateEval
                      ? `v${prevEval?.version} → v${candidateEval.version}`
                      : `Active v${brain?.version ?? '—'} · ${activeMetrics.totalSamples} eval samples`}
                  </div>
                </div>

                <div className="grid grid-cols-2 sm:grid-cols-3 lg:grid-cols-5 gap-3">
                  <div className="p-3 rounded-lg bg-slate-50 dark:bg-slate-950 border border-slate-100 dark:border-slate-800">
                    <div className="text-[11px] text-slate-500">Top-1 accuracy</div>
                    <div className="flex items-baseline gap-2 mt-0.5">
                      <span className="font-display text-lg font-semibold text-slate-900 dark:text-white tabular-nums">
                        {(activeMetrics.accuracy * 100).toFixed(1)}%
                      </span>
                      {fmtDelta(activeMetrics.accuracy, baselineMetrics?.accuracy ?? null)}
                    </div>
                  </div>
                  <div className="p-3 rounded-lg bg-slate-50 dark:bg-slate-950 border border-slate-100 dark:border-slate-800">
                    <div className="text-[11px] text-slate-500">Top-3 accuracy</div>
                    <div className="flex items-baseline gap-2 mt-0.5">
                      <span className="font-display text-lg font-semibold text-slate-900 dark:text-white tabular-nums">
                        {(activeMetrics.top3Accuracy * 100).toFixed(1)}%
                      </span>
                      {fmtDelta(activeMetrics.top3Accuracy, baselineMetrics?.top3Accuracy ?? null)}
                    </div>
                  </div>
                  <div className="p-3 rounded-lg bg-slate-50 dark:bg-slate-950 border border-slate-100 dark:border-slate-800">
                    <div className="text-[11px] text-slate-500">Macro-F1</div>
                    <div className="flex items-baseline gap-2 mt-0.5">
                      <span className="font-display text-lg font-semibold text-slate-900 dark:text-white tabular-nums">
                        {(activeMetrics.macroF1 * 100).toFixed(1)}%
                      </span>
                      {fmtDelta(activeMetrics.macroF1, baselineMetrics?.macroF1 ?? null)}
                    </div>
                  </div>
                  <div className="p-3 rounded-lg bg-slate-50 dark:bg-slate-950 border border-slate-100 dark:border-slate-800">
                    <div className="text-[11px] text-slate-500">Avg confidence</div>
                    <div className="flex items-baseline gap-2 mt-0.5">
                      <span className="font-display text-lg font-semibold text-slate-900 dark:text-white tabular-nums">
                        {(activeMetrics.avgConfidence * 100).toFixed(1)}%
                      </span>
                      {fmtDelta(activeMetrics.avgConfidence, baselineMetrics?.avgConfidence ?? null)}
                    </div>
                  </div>
                  <div className="p-3 rounded-lg bg-slate-50 dark:bg-slate-950 border border-slate-100 dark:border-slate-800">
                    <div className="text-[11px] text-slate-500">Unknown rate</div>
                    <div className="flex items-baseline gap-2 mt-0.5">
                      <span className="font-display text-lg font-semibold text-slate-900 dark:text-white tabular-nums">
                        {(activeMetrics.unknownRate * 100).toFixed(1)}%
                      </span>
                      {baselineMetrics !== null && activeMetrics.unknownRate !== baselineMetrics.unknownRate && (
                        <span className={`text-[11px] font-medium tabular-nums ${activeMetrics.unknownRate < baselineMetrics.unknownRate ? 'text-emerald-600 dark:text-emerald-400' : 'text-rose-600 dark:text-rose-400'}`}>
                          {activeMetrics.unknownRate > baselineMetrics.unknownRate ? '+' : ''}
                          {((activeMetrics.unknownRate - baselineMetrics.unknownRate) * 100).toFixed(1)}%
                        </span>
                      )}
                    </div>
                  </div>
                </div>

                {weakestIntents.length > 0 && (
                  <div className="overflow-x-auto">
                    <table className="w-full text-left text-xs border-t border-slate-100 dark:border-slate-800">
                      <thead>
                        <tr className="text-slate-500">
                          <th className="py-2 pr-3 font-medium">Intent (lowest first)</th>
                          <th className="py-2 px-3 font-medium tabular-nums">Samples</th>
                          <th className="py-2 px-3 font-medium tabular-nums">Correct</th>
                          <th className="py-2 pl-3 font-medium text-right tabular-nums">Accuracy</th>
                        </tr>
                      </thead>
                      <tbody className="divide-y divide-slate-100 dark:divide-slate-800">
                        {weakestIntents.map((row) => (
                          <tr key={row.intent}>
                            <td className="py-2 pr-3 font-mono text-slate-700 dark:text-slate-300">{row.intent}</td>
                            <td className="py-2 px-3 text-slate-500 tabular-nums">{row.count}</td>
                            <td className="py-2 px-3 text-slate-500 tabular-nums">{row.correct}</td>
                            <td className="py-2 pl-3 text-right tabular-nums font-medium text-slate-900 dark:text-white">
                              {(row.accuracy * 100).toFixed(0)}%
                            </td>
                          </tr>
                        ))}
                      </tbody>
                    </table>
                  </div>
                )}
              </div>
            );
          })()}

          {/* Storage Scaling Beyond Firestore 1 MB Limit */}
          <div className="bg-white dark:bg-[#111827] border border-slate-200 dark:border-slate-800 rounded-xl p-5 space-y-4">
            <div className="flex flex-wrap items-center justify-between gap-3">
              <div className="flex items-center gap-2">
                <Database className="w-4 h-4 text-blue-600 dark:text-blue-400" />
                <h2 className="font-display text-base font-semibold text-slate-900 dark:text-white">
                  Weight storage &amp; scaling past Firestore&apos;s 1 MB limit
                </h2>
              </div>
              <span className="text-xs text-slate-500 tabular-nums">
                Current: {formatBytes(storageStats.jsonBytes)} ({storageStats.pctOfSingleDoc}% of 1 MB doc)
              </span>
            </div>

            <div className="h-2 w-full rounded-full bg-slate-100 dark:bg-slate-800 overflow-hidden">
              <div
                className={`h-full transition-all ${
                  storageStats.pctOfSingleDoc >= 80
                    ? 'bg-rose-500'
                    : storageStats.pctOfSingleDoc >= 55
                      ? 'bg-amber-500'
                      : 'bg-blue-600'
                }`}
                style={{ width: `${Math.min(100, Math.max(2, storageStats.pctOfSingleDoc))}%` }}
              />
            </div>

            <div className="grid grid-cols-1 sm:grid-cols-2 gap-3">
              <div>
                <label className="block text-xs text-slate-500 mb-1">Active weight backend</label>
                <select
                  value={storageBackend}
                  onChange={(e) => setStorageBackend(e.target.value as NonNullable<RiaBrainManifest['storageBackend']>)}
                  className="w-full h-9 px-3 text-xs bg-slate-50 dark:bg-slate-950 border border-slate-200 dark:border-slate-700 rounded-lg text-slate-900 dark:text-slate-100"
                >
                  <option value="firestore-shards">Firestore sharded docs (current default, up to ~7 MB)</option>
                  <option value="huggingface">Hugging Face Hub (allowlisted HTTPS loader, 180 MB RAM cap)</option>
                  <option value="cloudflare-r2">Cloudflare R2 (object storage, zero egress fees)</option>
                  <option value="firebase-storage">Firebase Cloud Storage / GCS (multi-GB blobs)</option>
                  <option value="supabase">Supabase Storage (Postgres + object buckets)</option>
                  <option value="github-release">GitHub Releases (free CDN)</option>
                  <option value="custom-url">Custom HTTPS weights URL</option>
                </select>
              </div>
              <div>
                <div className="flex items-center justify-between gap-2 mb-1">
                  <label className="block text-xs text-slate-500">External weights URL (Hugging Face JSON / blob)</label>
                  <button
                    type="button"
                    onClick={() => {
                      setStorageBackend('huggingface');
                      setWeightsUrl('https://huggingface.co/Olafenwa/ria-core-1/resolve/main/ria-core-v1.0.19-weights.json');
                    }}
                    className="text-[11px] font-medium text-blue-600 dark:text-blue-400 hover:underline whitespace-nowrap"
                  >
                    Use Olafenwa/ria-core-1
                  </button>
                </div>
                <input
                  value={weightsUrl}
                  onChange={(e) => setWeightsUrl(e.target.value)}
                  placeholder="https://huggingface.co/Olafenwa/ria-core-1/resolve/main/ria-core-v1.0.19-weights.json"
                  className="w-full h-9 px-3 text-xs font-mono bg-slate-50 dark:bg-slate-950 border border-slate-200 dark:border-slate-700 rounded-lg text-slate-900 dark:text-slate-100"
                />
              </div>
            </div>

            <div className="flex flex-wrap items-center justify-between gap-2">
              <div className="text-xs text-slate-500">
                {storageNotice ? (
                  <span className="text-emerald-600 dark:text-emerald-400 font-medium">{storageNotice}</span>
                ) : (
                  'Saved automatically in this browser; click Save to sync to Firestore globally.'
                )}
              </div>
              {onSaveStorageSettings && (
                <button
                  type="button"
                  disabled={savingStorage}
                  onClick={async () => {
                    setSavingStorage(true);
                    setStorageNotice(null);
                    setErrorMsg(null);
                    try {
                      await onSaveStorageSettings(storageBackend, weightsUrl.trim() || undefined);
                      setStorageNotice('Storage settings saved to Firestore.');
                    } catch (err) {
                      setErrorMsg(err instanceof Error ? err.message : 'Failed to save storage settings.');
                    } finally {
                      setSavingStorage(false);
                    }
                  }}
                  className="h-8 px-3.5 inline-flex items-center gap-1.5 text-xs font-medium bg-blue-600 hover:bg-blue-700 text-white rounded-lg disabled:opacity-50 whitespace-nowrap"
                >
                  {savingStorage ? <Loader2 className="w-3.5 h-3.5 animate-spin" /> : <Check className="w-3.5 h-3.5" />}
                  {savingStorage ? 'Saving...' : 'Save storage settings'}
                </button>
              )}
            </div>

            {/* Admin Weights Export & Hugging Face Auto-Commit */}
            <div className="pt-4 border-t border-slate-100 dark:border-slate-800 space-y-3">
              <div className="flex flex-wrap items-center justify-between gap-2">
                <div>
                  <h3 className="text-sm font-semibold text-slate-900 dark:text-white">
                    Admin weights export &amp; Hugging Face auto-commit
                  </h3>
                  <p className="text-xs text-slate-500 mt-0.5">
                    Download full or Int8-quantized checkpoint weights for manual upload, or commit Cloud Brain updates directly to Hugging Face Hub.
                  </p>
                </div>
                <span
                  className={`text-[11px] font-medium px-2.5 py-1 rounded-md border ${
                    huggingFaceStatus?.configured
                      ? 'bg-emerald-50 dark:bg-emerald-950/40 border-emerald-200 dark:border-emerald-800 text-emerald-700 dark:text-emerald-300'
                      : 'bg-slate-50 dark:bg-slate-900 border-slate-200 dark:border-slate-700 text-slate-600 dark:text-slate-400'
                  }`}
                >
                  {huggingFaceStatus?.configured
                    ? `Auto-commit active · ${huggingFaceStatus.repoId}`
                    : 'Server secret HF_TOKEN needed for auto-commit'}
                </span>
              </div>

              <div className="flex flex-wrap items-center gap-2">
                <button
                  type="button"
                  disabled={exportingWeights !== null || (!brain && !manifest)}
                  onClick={downloadWeights}
                  className="h-9 px-3.5 inline-flex items-center gap-1.5 text-xs font-medium bg-white dark:bg-slate-900 border border-slate-200 dark:border-slate-700 hover:border-blue-500 rounded-lg text-slate-800 dark:text-slate-100 whitespace-nowrap disabled:opacity-50"
                >
                  {exportingWeights === 'json' ? <Loader2 className="w-3.5 h-3.5 animate-spin" /> : <Download className="w-3.5 h-3.5" />}
                  {exportingWeights === 'json' ? 'Exporting JSON...' : `Download Weights JSON${manifest ? ` (v${manifest.version})` : ''}`}
                </button>
                <button
                  type="button"
                  disabled={exportingWeights !== null || (!brain && !manifest)}
                  onClick={downloadInt8HfPackage}
                  className="h-9 px-3.5 inline-flex items-center gap-1.5 text-xs font-medium bg-white dark:bg-slate-900 border border-blue-200 dark:border-blue-800 hover:border-blue-500 rounded-lg text-blue-700 dark:text-blue-300 whitespace-nowrap disabled:opacity-50"
                >
                  {exportingWeights === 'int8' ? <Loader2 className="w-3.5 h-3.5 animate-spin" /> : <Download className="w-3.5 h-3.5" />}
                  {exportingWeights === 'int8' ? 'Quantizing Int8...' : 'Download Int8 HF Package'}
                </button>
                {onSyncHuggingFace && (
                  <button
                    type="button"
                    disabled={syncingHf}
                    onClick={async () => {
                      setSyncingHf(true);
                      setHfNotice(null);
                      try {
                        const res = await onSyncHuggingFace(weightsUrl);
                        setHfNotice(res);
                      } catch (err) {
                        setHfNotice({
                          ok: false,
                          message: err instanceof Error ? err.message : 'Hugging Face sync failed.',
                        });
                      } finally {
                        setSyncingHf(false);
                      }
                    }}
                    className="h-9 px-3.5 inline-flex items-center gap-1.5 text-xs font-medium bg-slate-900 dark:bg-white text-white dark:text-slate-900 hover:opacity-90 rounded-lg whitespace-nowrap disabled:opacity-50"
                  >
                    {syncingHf ? <Loader2 className="w-3.5 h-3.5 animate-spin" /> : <Upload className="w-3.5 h-3.5" />}
                    {syncingHf ? 'Committing to HF...' : 'Commit Cloud Brain to Hugging Face'}
                  </button>
                )}
              </div>

              {(hfNotice || huggingFaceStatus?.lastSyncedAt || huggingFaceStatus?.lastError) && (
                <div
                  className={`px-3.5 py-2.5 rounded-lg border text-xs flex flex-wrap items-center justify-between gap-2 ${
                    hfNotice && !hfNotice.ok
                      ? 'bg-rose-50 dark:bg-rose-950/40 border-rose-200 dark:border-rose-800 text-rose-700 dark:text-rose-300'
                      : huggingFaceStatus?.lastStatus === 'error'
                        ? 'bg-amber-50 dark:bg-amber-950/40 border-amber-200 dark:border-amber-800 text-amber-800 dark:text-amber-300'
                        : 'bg-slate-50 dark:bg-slate-900/70 border-slate-200 dark:border-slate-800 text-slate-700 dark:text-slate-300'
                  }`}
                >
                  <span>
                    {hfNotice?.message ||
                      huggingFaceStatus?.lastError ||
                      `${huggingFaceStatus?.lastSummary || 'Last synced'} · ${huggingFaceStatus?.lastSyncedAt ? new Date(huggingFaceStatus.lastSyncedAt).toLocaleString() : ''}`}
                  </span>
                  {(hfNotice?.commitUrl || huggingFaceStatus?.lastCommitUrl) && (
                    <a
                      href={hfNotice?.commitUrl || huggingFaceStatus?.lastCommitUrl || '#'}
                      target="_blank"
                      rel="noopener noreferrer"
                      className="inline-flex items-center gap-1 text-blue-600 dark:text-blue-400 hover:underline font-medium"
                    >
                      <ExternalLink className="w-3 h-3" />
                      View commit
                    </a>
                  )}
                </div>
              )}
            </div>

            {/* Firebase Training Storage Locations */}
            <div className="pt-4 border-t border-slate-100 dark:border-slate-800 space-y-2.5">
              <div className="text-xs font-semibold text-slate-900 dark:text-white">
                Where ria training data &amp; weights live in Firebase Firestore
              </div>
              <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-5 gap-2.5 text-[11px] text-slate-600 dark:text-slate-400">
                <div className="p-2.5 rounded-lg bg-slate-50 dark:bg-slate-950 border border-slate-100 dark:border-slate-800">
                  <div className="font-mono font-semibold text-slate-900 dark:text-white">riaTrainingData</div>
                  <div className="mt-0.5">Corpus Q&amp;A, documents, dialog &amp; code snippets</div>
                </div>
                <div className="p-2.5 rounded-lg bg-slate-50 dark:bg-slate-950 border border-slate-100 dark:border-slate-800">
                  <div className="font-mono font-semibold text-slate-900 dark:text-white">riaPictureTraining</div>
                  <div className="mt-0.5">Trained SVG &amp; CSS visual assets</div>
                </div>
                <div className="p-2.5 rounded-lg bg-slate-50 dark:bg-slate-950 border border-slate-100 dark:border-slate-800">
                  <div className="font-mono font-semibold text-slate-900 dark:text-white">riaDictionary/global</div>
                  <div className="mt-0.5">Custom word definitions &amp; synonym weights</div>
                </div>
                <div className="p-2.5 rounded-lg bg-slate-50 dark:bg-slate-950 border border-slate-100 dark:border-slate-800">
                  <div className="font-mono font-semibold text-slate-900 dark:text-white">learningQueue</div>
                  <div className="mt-0.5">Unanswered prompts &amp; corrections from chats</div>
                </div>
                <div className="p-2.5 rounded-lg bg-slate-50 dark:bg-slate-950 border border-slate-100 dark:border-slate-800">
                  <div className="font-mono font-semibold text-slate-900 dark:text-white">riaBrain &amp; Shards</div>
                  <div className="mt-0.5">Deployed manifests + sharded MLP/n-gram weights</div>
                </div>
              </div>
            </div>

            <div className="grid grid-cols-1 md:grid-cols-3 gap-4 pt-2 border-t border-slate-100 dark:border-slate-800 text-xs text-slate-600 dark:text-slate-400">
              <div className="space-y-1">
                <div className="font-medium text-slate-900 dark:text-white">Hugging Face Hub + 512 MB RAM</div>
                <p>The server loads allowlisted `huggingface.co` / `*.hf.co` HTTPS JSON weights up to 180 MB safely. Past ~200 MB, quantize to Int8/Int4, stream shards, or move to higher-RAM compute.</p>
              </div>
              <div className="space-y-1">
                <div className="font-medium text-slate-900 dark:text-white">Cloudflare R2 / Firebase Storage</div>
                <p>Store binary weights (`.bin` / Int8 `.json.gz`) as single blobs up to gigabytes while keeping only tiny metadata in Firestore.</p>
              </div>
              <div className="space-y-1">
                <div className="font-medium text-slate-900 dark:text-white">Browser IndexedDB / OPFS</div>
                <p>Store downloaded models on the user&apos;s device (hundreds of MB to GBs allowed) so local inference stays instant and offline.</p>
              </div>
            </div>
          </div>

          {/* Memory & 512 MB RAM Optimizer (Render Free tier guardrail) */}
          {(() => {
            const limitMb = serverMemory?.renderLimitMb ?? 512;
            const rssMb = serverMemory?.rssMb ?? 0;
            const ramPct = serverMemory ? Math.min(100, Math.round((rssMb / limitMb) * 100)) : 0;
            const barClass =
              ramPct >= 80 ? 'bg-rose-500' : ramPct >= 60 ? 'bg-amber-500' : 'bg-emerald-500';
            const dictCount = serverMemory?.dictionaryCount ?? (brain?.dictionary ? Object.keys(brain.dictionary).length : 0);
            return (
              <div className="bg-white dark:bg-[#111827] border border-slate-200 dark:border-slate-800 rounded-xl p-5 space-y-4">
                <div className="flex flex-wrap items-center justify-between gap-3">
                  <div>
                    <h2 className="font-display text-base font-semibold text-slate-900 dark:text-white">
                      Memory &amp; 512 MB RAM optimizer
                    </h2>
                    <p className="text-xs text-slate-500 mt-0.5">
                      Monitor live server memory and compact low-frequency n-gram transitions so ria stays safely under Render Free&apos;s 512 MB RAM limit.
                    </p>
                  </div>
                  <div className="flex items-center gap-2">
                    {onRefreshBrainStatus && (
                      <button
                        type="button"
                        onClick={() => onRefreshBrainStatus().catch(() => {})}
                        className="h-8 px-3 inline-flex items-center gap-1.5 text-xs font-medium border border-slate-200 dark:border-slate-700 rounded-lg text-slate-700 dark:text-slate-200 hover:border-blue-500 whitespace-nowrap"
                      >
                        <RefreshCw className="w-3.5 h-3.5" />
                        Refresh RAM
                      </button>
                    )}
                    {onOptimizeMemory && (
                      <button
                        type="button"
                        disabled={optimizing}
                        onClick={async () => {
                          setOptimizing(true);
                          setOptimizeNotice(null);
                          try {
                            const out = await onOptimizeMemory();
                            setOptimizeNotice(out.message);
                          } catch (err) {
                            setOptimizeNotice(err instanceof Error ? err.message : 'Memory optimization failed.');
                          } finally {
                            setOptimizing(false);
                          }
                        }}
                        className="h-8 px-3.5 inline-flex items-center gap-1.5 text-xs font-medium bg-emerald-600 hover:bg-emerald-700 text-white rounded-lg disabled:opacity-50 whitespace-nowrap"
                      >
                        {optimizing && <Loader2 className="w-3.5 h-3.5 animate-spin" />}
                        Prune &amp; compact weights
                      </button>
                    )}
                  </div>
                </div>

                <div className="space-y-1.5">
                  <div className="flex items-center justify-between text-xs tabular-nums">
                    <span className="text-slate-600 dark:text-slate-400">
                      Server RSS memory vs Render Free limit
                    </span>
                    <span className="font-medium text-slate-900 dark:text-white">
                      {serverMemory ? `${rssMb.toFixed(1)} MB / ${limitMb} MB (${ramPct}%)` : 'Click Refresh RAM to read'}
                    </span>
                  </div>
                  <div className="h-2.5 w-full rounded-full bg-slate-100 dark:bg-slate-800 overflow-hidden">
                    <div
                      className={`h-full transition-all ${barClass}`}
                      style={{ width: `${Math.max(serverMemory ? 2 : 0, ramPct)}%` }}
                    />
                  </div>
                </div>

                <div className="grid grid-cols-2 sm:grid-cols-3 lg:grid-cols-6 gap-3 text-xs tabular-nums">
                  <div className="p-3 rounded-lg bg-slate-50 dark:bg-slate-950 border border-slate-100 dark:border-slate-800">
                    <div className="text-slate-500">Heap used</div>
                    <div className="font-semibold text-slate-900 dark:text-white mt-0.5">
                      {serverMemory ? `${serverMemory.heapUsedMb.toFixed(1)} MB` : '—'}
                    </div>
                  </div>
                  <div className="p-3 rounded-lg bg-slate-50 dark:bg-slate-950 border border-slate-100 dark:border-slate-800">
                    <div className="text-slate-500">Brain JSON</div>
                    <div className="font-semibold text-slate-900 dark:text-white mt-0.5">
                      {formatBytes(serverMemory?.brainJsonBytes || storageStats.jsonBytes)}
                    </div>
                  </div>
                  <div className="p-3 rounded-lg bg-slate-50 dark:bg-slate-950 border border-slate-100 dark:border-slate-800">
                    <div className="text-slate-500">Pictures</div>
                    <div className="font-semibold text-slate-900 dark:text-white mt-0.5">
                      {formatBytes(serverMemory?.pictureBytes || 0)}
                    </div>
                  </div>
                  <div className="p-3 rounded-lg bg-slate-50 dark:bg-slate-950 border border-slate-100 dark:border-slate-800">
                    <div className="text-slate-500">Dictionary</div>
                    <div className="font-semibold text-slate-900 dark:text-white mt-0.5">
                      {dictCount.toLocaleString()} words
                    </div>
                  </div>
                  <div className="p-3 rounded-lg bg-slate-50 dark:bg-slate-950 border border-slate-100 dark:border-slate-800">
                    <div className="text-slate-500">Vocabulary</div>
                    <div className="font-semibold text-slate-900 dark:text-white mt-0.5">
                      {(serverMemory?.vocabSize ?? brain?.vocab.length ?? 0).toLocaleString()}
                    </div>
                  </div>
                  <div className="p-3 rounded-lg bg-slate-50 dark:bg-slate-950 border border-slate-100 dark:border-slate-800">
                    <div className="text-slate-500">Transitions</div>
                    <div className="font-semibold text-slate-900 dark:text-white mt-0.5">
                      {serverMemory
                        ? `${serverMemory.ngramKeys} / ${serverMemory.trigramKeys}`
                        : `${brain ? Object.keys(brain.ngrams).length : 0} / ${brain?.trigrams ? Object.keys(brain.trigrams).length : 0}`}
                    </div>
                  </div>
                </div>

                {optimizeNotice && (
                  <div className="px-3 py-2 text-xs rounded-lg bg-emerald-50 dark:bg-emerald-950/40 border border-emerald-200 dark:border-emerald-800 text-emerald-800 dark:text-emerald-300">
                    {optimizeNotice}
                  </div>
                )}
              </div>
            );
          })()}
        </div>
      )}

      {/* TAB: Custom Dictionary & Synonyms Editor */}
      {subTab === 'dictionary' && (
        <div className="space-y-6">
          <div className="bg-white dark:bg-[#111827] border border-slate-200 dark:border-slate-800 rounded-xl p-5 space-y-4">
            <div className="flex flex-wrap items-center justify-between gap-3">
              <div>
                <h2 className="font-display text-base font-semibold text-slate-900 dark:text-white">
                  Admin dictionary &amp; synonyms
                </h2>
                <p className="text-xs text-slate-500 mt-0.5">
                  Add domain definitions and synonym groups so ria&apos;s feature hashing and dictionary lookup match varied phrasings. Changes sync immediately to Cloud Brain and bake into the next training run.
                </p>
              </div>
              <button
                type="button"
                disabled={savingDict}
                onClick={async () => {
                  if (!onSaveCustomDictionary) return;
                  setSavingDict(true);
                  setDictNotice(null);
                  try {
                    const out = await onSaveCustomDictionary(dictDraft, synDraft);
                    setDictNotice(out.message);
                  } catch (err) {
                    setDictNotice(err instanceof Error ? err.message : 'Could not save dictionary.');
                  } finally {
                    setSavingDict(false);
                  }
                }}
                className="h-9 px-4 inline-flex items-center gap-1.5 text-xs font-medium bg-blue-600 hover:bg-blue-700 text-white rounded-lg disabled:opacity-50 whitespace-nowrap"
              >
                {savingDict ? <Loader2 className="w-3.5 h-3.5 animate-spin" /> : <Check className="w-3.5 h-3.5" />}
                {savingDict ? 'Saving...' : 'Save & sync to Cloud Brain'}
              </button>
            </div>

            {dictNotice && (
              <div className="px-3 py-2 text-xs rounded-lg bg-emerald-50 dark:bg-emerald-950/40 border border-emerald-200 dark:border-emerald-800 text-emerald-800 dark:text-emerald-300">
                {dictNotice}
              </div>
            )}

            <div className="grid grid-cols-1 lg:grid-cols-2 gap-6 pt-2">
              {/* Custom Word Definitions */}
              <div className="space-y-3">
                <h3 className="text-xs font-semibold text-slate-900 dark:text-white uppercase tracking-wider">
                  Custom definitions ({Object.keys(dictDraft).length})
                </h3>
                <div className="flex flex-col sm:flex-row gap-2">
                  <input
                    value={newDictWord}
                    onChange={(e) => setNewDictWord(e.target.value)}
                    placeholder="Word (e.g. embedding)"
                    className="sm:w-40 h-9 px-3 text-xs font-mono bg-slate-50 dark:bg-slate-950 border border-slate-200 dark:border-slate-700 rounded-lg text-slate-900 dark:text-slate-100"
                  />
                  <input
                    value={newDictDef}
                    onChange={(e) => setNewDictDef(e.target.value)}
                    placeholder="Concise definition..."
                    className="flex-1 h-9 px-3 text-xs bg-slate-50 dark:bg-slate-950 border border-slate-200 dark:border-slate-700 rounded-lg text-slate-900 dark:text-slate-100"
                  />
                  <button
                    type="button"
                    onClick={() => {
                      const word = newDictWord.trim().toLowerCase().replace(/[^a-z0-9_-]/g, '');
                      const def = newDictDef.trim();
                      if (!word || !def) return;
                      setDictDraft((prev) => ({ ...prev, [word]: def.slice(0, 260) }));
                      setNewDictWord('');
                      setNewDictDef('');
                    }}
                    className="h-9 px-3 inline-flex items-center justify-center gap-1 text-xs font-medium border border-slate-200 dark:border-slate-700 rounded-lg text-slate-700 dark:text-slate-200 hover:border-blue-500 whitespace-nowrap"
                  >
                    <Plus className="w-3.5 h-3.5" />
                    Add
                  </button>
                </div>

                {Object.keys(dictDraft).length === 0 ? (
                  <div className="py-5 text-center text-xs text-slate-500 border border-dashed border-slate-200 dark:border-slate-800 rounded-lg">
                    No custom words added yet. Built-in trained dictionary weights still remain active.
                  </div>
                ) : (
                  <div className="divide-y divide-slate-100 dark:divide-slate-800 border border-slate-200 dark:border-slate-800 rounded-lg max-h-80 overflow-y-auto">
                    {Object.entries(dictDraft).map(([word, def]) => (
                      <div key={word} className="p-3 flex items-start justify-between gap-3 text-xs">
                        <div className="space-y-0.5 min-w-0">
                          <div className="font-mono font-semibold text-slate-900 dark:text-white">{word}</div>
                          <div className="text-slate-600 dark:text-slate-400 leading-relaxed">{def}</div>
                        </div>
                        <button
                          type="button"
                          onClick={() =>
                            setDictDraft((prev) => {
                              const next = { ...prev };
                              delete next[word];
                              return next;
                            })
                          }
                          aria-label={`Remove ${word}`}
                          className="p-1 text-slate-400 hover:text-rose-500 shrink-0"
                        >
                          <Trash2 className="w-3.5 h-3.5" />
                        </button>
                      </div>
                    ))}
                  </div>
                )}
              </div>

              {/* Synonym Groups */}
              <div className="space-y-3">
                <h3 className="text-xs font-semibold text-slate-900 dark:text-white uppercase tracking-wider">
                  Synonym groups ({Object.keys(synDraft).length})
                </h3>
                <div className="flex flex-col sm:flex-row gap-2">
                  <input
                    value={newSynCanonical}
                    onChange={(e) => setNewSynCanonical(e.target.value)}
                    placeholder="Base word (e.g. build)"
                    className="sm:w-40 h-9 px-3 text-xs font-mono bg-slate-50 dark:bg-slate-950 border border-slate-200 dark:border-slate-700 rounded-lg text-slate-900 dark:text-slate-100"
                  />
                  <input
                    value={newSynAlts}
                    onChange={(e) => setNewSynAlts(e.target.value)}
                    placeholder="Comma-separated (create, make, code)"
                    className="flex-1 h-9 px-3 text-xs bg-slate-50 dark:bg-slate-950 border border-slate-200 dark:border-slate-700 rounded-lg text-slate-900 dark:text-slate-100"
                  />
                  <button
                    type="button"
                    onClick={() => {
                      const base = newSynCanonical.trim().toLowerCase().replace(/[^a-z0-9_-]/g, '');
                      const alts = Array.from(
                        new Set(
                          newSynAlts
                            .split(',')
                            .map((s) => s.trim().toLowerCase().replace(/[^a-z0-9_-]/g, ''))
                            .filter((s) => s && s !== base)
                        )
                      ).slice(0, 12);
                      if (!base || alts.length === 0) return;
                      setSynDraft((prev) => ({ ...prev, [base]: alts }));
                      setNewSynCanonical('');
                      setNewSynAlts('');
                    }}
                    className="h-9 px-3 inline-flex items-center justify-center gap-1 text-xs font-medium border border-slate-200 dark:border-slate-700 rounded-lg text-slate-700 dark:text-slate-200 hover:border-blue-500 whitespace-nowrap"
                  >
                    <Plus className="w-3.5 h-3.5" />
                    Add
                  </button>
                </div>

                {Object.keys(synDraft).length === 0 ? (
                  <div className="py-5 text-center text-xs text-slate-500 border border-dashed border-slate-200 dark:border-slate-800 rounded-lg">
                    No synonym groups added yet. Grouping similar words boosts intent accuracy.
                  </div>
                ) : (
                  <div className="divide-y divide-slate-100 dark:divide-slate-800 border border-slate-200 dark:border-slate-800 rounded-lg max-h-80 overflow-y-auto">
                    {Object.entries(synDraft).map(([base, alts]) => (
                      <div key={base} className="p-3 flex items-start justify-between gap-3 text-xs">
                        <div className="space-y-0.5 min-w-0">
                          <div className="font-mono font-semibold text-slate-900 dark:text-white">{base}</div>
                          <div className="text-slate-600 dark:text-slate-400 font-mono">
                            {alts.join(', ')}
                          </div>
                        </div>
                        <button
                          type="button"
                          onClick={() =>
                            setSynDraft((prev) => {
                              const next = { ...prev };
                              delete next[base];
                              return next;
                            })
                          }
                          aria-label={`Remove ${base} synonyms`}
                          className="p-1 text-slate-400 hover:text-rose-500 shrink-0"
                        >
                          <Trash2 className="w-3.5 h-3.5" />
                        </button>
                      </div>
                    ))}
                  </div>
                )}
              </div>
            </div>
          </div>
        </div>
      )}

      {/* TAB 3: Corpus Resources */}
      {subTab === 'corpus' && (
        <div className="space-y-6">
          <form
            onSubmit={handleAddSample}
            className="bg-white dark:bg-[#111827] border border-slate-200 dark:border-slate-800 rounded-xl p-5 space-y-4"
          >
            <div className="flex flex-wrap items-center justify-between gap-3">
              <h2 className="font-display text-base font-semibold text-slate-900 dark:text-white">
                Add corpus resource
              </h2>
              <div className="flex items-center gap-2">
                <button
                  type="button"
                  onClick={async () => {
                    setErrorMsg(null);
                    try {
                      await onLoadStarterCorpus();
                    } catch (err) {
                      setErrorMsg(err instanceof Error ? err.message : 'Failed to load starter corpus.');
                    }
                  }}
                  className="h-8 px-3 text-xs font-medium border border-slate-200 dark:border-slate-700 rounded-lg text-slate-700 dark:text-slate-200 hover:bg-slate-50 dark:hover:bg-slate-800 whitespace-nowrap"
                >
                  Load starter corpus
                </button>
                <label className="h-8 px-3 inline-flex items-center gap-1.5 text-xs font-medium border border-slate-200 dark:border-slate-700 rounded-lg cursor-pointer text-slate-700 dark:text-slate-200 hover:bg-slate-50 dark:hover:bg-slate-800 whitespace-nowrap">
                  <Upload className="w-3.5 h-3.5" />
                  Import JSON / JSONL
                  <input type="file" accept=".jsonl,.json,.txt" onChange={handleImportJsonl} className="hidden" />
                </label>
              </div>
            </div>

            {(() => {
              const jsonlSample = [
                '{"kind":"qa","intent":"science","prompt":"What is photosynthesis?","response":"Photosynthesis is how plants convert sunlight, water, and carbon dioxide into glucose and oxygen."}',
                '{"kind":"dialog","intent":"greeting","prompt":"Good evening ria","response":"Good evening! What are we building or exploring today?"}',
                '{"kind":"code","intent":"coding_js","prompt":"Debounce a function in JS","response":"function debounce(fn, ms = 250) { let t; return (...a) => { clearTimeout(t); t = setTimeout(() => fn(...a), ms); }; }"}',
              ].join('\n');
              const jsonArraySample = JSON.stringify(
                [
                  {
                    kind: 'qa',
                    intent: 'science',
                    prompt: 'What is photosynthesis?',
                    response: 'Photosynthesis is how plants convert sunlight, water, and carbon dioxide into glucose and oxygen.',
                  },
                  {
                    kind: 'document',
                    intent: 'definition',
                    prompt: 'Explain recursion simply',
                    response: 'Recursion is when a function solves a problem by calling itself on a smaller version of the same input until it hits a base case.',
                  },
                ],
                null,
                2
              );
              const copySample = async (which: 'jsonl' | 'json', value: string) => {
                try {
                  await navigator.clipboard.writeText(value);
                  setCopiedFormat(which);
                  setTimeout(() => setCopiedFormat(null), 1600);
                } catch {
                  setErrorMsg('Clipboard access was denied by the browser.');
                }
              };
              return (
                <div className="rounded-lg border border-slate-200 dark:border-slate-800 bg-slate-50 dark:bg-slate-950 p-3.5 space-y-2.5">
                  <div className="flex flex-wrap items-center justify-between gap-2">
                    <div className="text-xs font-medium text-slate-800 dark:text-slate-200">
                      Training format for AI platforms (<span className="font-mono">.jsonl</span> or <span className="font-mono">.json</span> array)
                    </div>
                    <div className="flex items-center gap-1.5">
                      <button
                        type="button"
                        onClick={() => void copySample('jsonl', jsonlSample)}
                        className="h-7 px-2.5 inline-flex items-center gap-1 text-[11px] font-medium bg-white dark:bg-slate-900 border border-slate-200 dark:border-slate-700 rounded-md text-slate-700 dark:text-slate-200 hover:border-blue-500 whitespace-nowrap"
                      >
                        {copiedFormat === 'jsonl' ? <Check className="w-3 h-3 text-emerald-500" /> : <Copy className="w-3 h-3" />}
                        {copiedFormat === 'jsonl' ? 'Copied JSONL' : 'Copy JSONL'}
                      </button>
                      <button
                        type="button"
                        onClick={() => void copySample('json', jsonArraySample)}
                        className="h-7 px-2.5 inline-flex items-center gap-1 text-[11px] font-medium bg-white dark:bg-slate-900 border border-slate-200 dark:border-slate-700 rounded-md text-slate-700 dark:text-slate-200 hover:border-blue-500 whitespace-nowrap"
                      >
                        {copiedFormat === 'json' ? <Check className="w-3 h-3 text-emerald-500" /> : <Copy className="w-3 h-3" />}
                        {copiedFormat === 'json' ? 'Copied JSON' : 'Copy JSON'}
                      </button>
                    </div>
                  </div>
                  <pre className="text-[11px] font-mono text-slate-700 dark:text-slate-300 overflow-x-auto leading-relaxed">
{jsonlSample}
                  </pre>
                  <p className="text-[11px] text-slate-500">
                    Required: <span className="font-mono">prompt</span>, <span className="font-mono">response</span>. Optional: <span className="font-mono">intent</span> (topic label) and <span className="font-mono">kind</span> (<span className="font-mono">&quot;qa&quot; | &quot;dialog&quot; | &quot;document&quot; | &quot;code&quot;</span>). Up to 100 entries per import.
                  </p>
                </div>
              );
            })()}
            <div className="grid grid-cols-1 sm:grid-cols-2 gap-3">
              <select
                value={kind}
                onChange={(e) => setKind(e.target.value as RiaTrainingSample['kind'])}
                className="h-9 px-3 text-xs bg-slate-50 dark:bg-slate-950 border border-slate-200 dark:border-slate-700 rounded-lg text-slate-900 dark:text-slate-100"
              >
                <option value="qa">Q&amp;A Pair</option>
                <option value="dialog">Dialog / Greeting</option>
                <option value="document">Knowledge Document</option>
                <option value="code">Code Example</option>
              </select>
              <input
                value={intent}
                onChange={(e) => setIntent(e.target.value)}
                placeholder="Intent label (e.g. coding_js, support, greeting)"
                className="h-9 px-3 text-xs bg-slate-50 dark:bg-slate-950 border border-slate-200 dark:border-slate-700 rounded-lg text-slate-900 dark:text-slate-100"
              />
            </div>
            <input
              value={prompt}
              onChange={(e) => setPrompt(e.target.value)}
              required
              placeholder="Input prompt or trigger keywords..."
              className="w-full h-10 px-3 text-sm bg-slate-50 dark:bg-slate-950 border border-slate-200 dark:border-slate-700 rounded-lg text-slate-900 dark:text-slate-100"
            />
            <textarea
              value={response}
              onChange={(e) => setResponse(e.target.value)}
              required
              rows={3}
              placeholder="Target answer ria should learn and synthesize from..."
              className="w-full px-3 py-2 text-sm bg-slate-50 dark:bg-slate-950 border border-slate-200 dark:border-slate-700 rounded-lg text-slate-900 dark:text-slate-100"
            />
            <div className="flex justify-end">
              <button
                type="submit"
                disabled={addingSample}
                className="h-9 px-4 inline-flex items-center gap-1.5 text-xs font-medium bg-blue-600 hover:bg-blue-700 text-white rounded-lg"
              >
                <Plus className="w-3.5 h-3.5" />
                {addingSample ? 'Saving...' : 'Add to corpus'}
              </button>
            </div>
          </form>

          <div className="bg-white dark:bg-[#111827] border border-slate-200 dark:border-slate-800 rounded-xl divide-y divide-slate-100 dark:divide-slate-800 overflow-hidden">
            {trainingSamples.length === 0 ? (
              <div className="p-8 text-center text-sm text-slate-500">
                Your training corpus is empty. Add examples above or click Load starter corpus.
              </div>
            ) : (
              trainingSamples.map((s) => {
                const isEditing = editingSampleId === s.id;
                return (
                  <div key={s.id} className="p-4 space-y-3">
                    {isEditing ? (
                      <div className="space-y-2.5">
                        <div className="grid grid-cols-1 sm:grid-cols-2 gap-2">
                          <select
                            value={editKind}
                            onChange={(e) => setEditKind(e.target.value as RiaTrainingSample['kind'])}
                            className="h-8 px-2.5 text-xs bg-slate-50 dark:bg-slate-950 border border-slate-200 dark:border-slate-700 rounded-md"
                          >
                            <option value="qa">Q&amp;A Pair</option>
                            <option value="dialog">Dialog / Greeting</option>
                            <option value="document">Knowledge Document</option>
                            <option value="code">Code Example</option>
                          </select>
                          <input
                            value={editIntent}
                            onChange={(e) => setEditIntent(e.target.value)}
                            className="h-8 px-2.5 text-xs bg-slate-50 dark:bg-slate-950 border border-slate-200 dark:border-slate-700 rounded-md"
                          />
                        </div>
                        <input
                          value={editPrompt}
                          onChange={(e) => setEditPrompt(e.target.value)}
                          className="w-full h-9 px-3 text-sm bg-slate-50 dark:bg-slate-950 border border-slate-200 dark:border-slate-700 rounded-md"
                        />
                        <textarea
                          rows={3}
                          value={editResponse}
                          onChange={(e) => setEditResponse(e.target.value)}
                          className="w-full px-3 py-2 text-xs bg-slate-50 dark:bg-slate-950 border border-slate-200 dark:border-slate-700 rounded-md"
                        />
                        <div className="flex items-center justify-end gap-2">
                          <button
                            type="button"
                            onClick={() => setEditingSampleId(null)}
                            className="h-8 px-3 text-xs border border-slate-200 dark:border-slate-700 rounded-md text-slate-600 dark:text-slate-300"
                          >
                            Cancel
                          </button>
                          <button
                            type="button"
                            disabled={savingEdit}
                            onClick={() => saveEditSample(s.id)}
                            className="h-8 px-3 inline-flex items-center gap-1 text-xs font-medium bg-blue-600 hover:bg-blue-700 text-white rounded-md disabled:opacity-50"
                          >
                            <Check className="w-3.5 h-3.5" />
                            {savingEdit ? 'Saving...' : 'Save changes'}
                          </button>
                        </div>
                      </div>
                    ) : (
                      <div className="flex items-start justify-between gap-4">
                        <div className="min-w-0 space-y-1">
                          <div className="text-xs text-slate-500 font-mono">
                            {s.intent} · {s.kind} · {s.source}
                          </div>
                          <div className="text-sm font-medium text-slate-900 dark:text-white">{s.prompt}</div>
                          <div className="text-xs text-slate-600 dark:text-slate-300 whitespace-pre-wrap line-clamp-3">{s.response}</div>
                        </div>
                        <div className="flex items-center gap-1 shrink-0">
                          <button
                            type="button"
                            onClick={() => startEditSample(s)}
                            className="p-1.5 text-slate-400 hover:text-blue-600 rounded-md hover:bg-slate-100 dark:hover:bg-slate-800"
                            title="Edit corpus entry (applied on next training)"
                          >
                            <Pencil className="w-4 h-4" />
                          </button>
                          <button
                            type="button"
                            onClick={async () => {
                              setErrorMsg(null);
                              try {
                                await onDeleteTrainingSample(s.id);
                              } catch (err) {
                                setErrorMsg(err instanceof Error ? err.message : 'Failed to delete corpus sample.');
                              }
                            }}
                            className="p-1.5 text-slate-400 hover:text-rose-500 rounded-md hover:bg-slate-100 dark:hover:bg-slate-800"
                            title="Remove training example"
                          >
                            <Trash2 className="w-4 h-4" />
                          </button>
                        </div>
                      </div>
                    )}
                  </div>
                );
              })
            )}
          </div>
        </div>
      )}

      {/* TAB: Code Snippets & Explanations Training */}
      {subTab === 'code' && (
        <div className="space-y-6">
          <form
            onSubmit={async (e) => {
              e.preventDefault();
              if (!codePrompt.trim() || !codeSnippet.trim()) return;
              setSavingCode(true);
              setCodeNotice(null);
              setErrorMsg(null);
              try {
                const fence = `\`\`\`${codeLang}\n${codeSnippet.trim()}\n\`\`\``;
                const fullResponse = codeExplanation.trim()
                  ? `${fence}\n\n${codeExplanation.trim()}`
                  : fence;
                await onAddTrainingSample({
                  kind: 'code',
                  intent: `coding_${codeLang}`.slice(0, 64),
                  prompt: codePrompt.trim().slice(0, 8000),
                  response: fullResponse.slice(0, 20000),
                  source: 'admin',
                });
                setCodePrompt('');
                setCodeSnippet('');
                setCodeExplanation('');
                setCodePreviewOpen(false);
                setCodeNotice('Code snippet & explanation saved to training corpus. Re-train & deploy to bake into ria-core.');
              } catch (err) {
                setErrorMsg(err instanceof Error ? err.message : 'Could not save code snippet.');
              } finally {
                setSavingCode(false);
              }
            }}
            className="bg-white dark:bg-[#111827] border border-slate-200 dark:border-slate-800 rounded-xl p-5 space-y-4"
          >
            <div className="flex flex-wrap items-center justify-between gap-3">
              <div>
                <h2 className="font-display text-base font-semibold text-slate-900 dark:text-white inline-flex items-center gap-2">
                  <Code2 className="w-4 h-4 text-blue-600 dark:text-blue-400" />
                  Train coding snippets &amp; explanations
                </h2>
                <p className="text-xs text-slate-500 mt-0.5">
                  Teach ria reusable code patterns in HTML, CSS, JS, TS, Python, SQL, or SVG paired with plain-language explanations.
                </p>
              </div>
              {['html', 'css', 'svg'].includes(codeLang) && codeSnippet.trim() && (
                <button
                  type="button"
                  onClick={() => setCodePreviewOpen((v) => !v)}
                  className={`h-8 px-3 inline-flex items-center gap-1.5 text-xs font-medium rounded-lg border transition-colors ${
                    codePreviewOpen
                      ? 'bg-blue-600 border-blue-600 text-white'
                      : 'border-slate-200 dark:border-slate-700 text-slate-700 dark:text-slate-200 hover:border-blue-500'
                  }`}
                >
                  <Eye className="w-3.5 h-3.5" />
                  {codePreviewOpen ? 'Hide preview' : `Preview ${codeLang.toUpperCase()}`}
                </button>
              )}
            </div>

            {codeNotice && (
              <div className="px-3 py-2 text-xs rounded-lg bg-emerald-50 dark:bg-emerald-950/40 border border-emerald-200 dark:border-emerald-800 text-emerald-800 dark:text-emerald-300">
                {codeNotice}
              </div>
            )}

            <div className="grid grid-cols-1 sm:grid-cols-4 gap-3">
              <div>
                <label className="block text-xs text-slate-500 mb-1">Language</label>
                <select
                  value={codeLang}
                  onChange={(e) => {
                    setCodeLang(e.target.value);
                    setCodePreviewOpen(false);
                  }}
                  className="w-full h-9 px-3 text-xs font-mono bg-slate-50 dark:bg-slate-950 border border-slate-200 dark:border-slate-700 rounded-lg text-slate-900 dark:text-slate-100"
                >
                  {['html', 'css', 'javascript', 'typescript', 'python', 'sql', 'svg', 'json', 'bash'].map((lang) => (
                    <option key={lang} value={lang}>
                      {lang}
                    </option>
                  ))}
                </select>
              </div>
              <div className="sm:col-span-3">
                <label className="block text-xs text-slate-500 mb-1">Prompt / question ria should recognize</label>
                <input
                  value={codePrompt}
                  onChange={(e) => setCodePrompt(e.target.value)}
                  placeholder="e.g. Create a responsive card layout in HTML and CSS"
                  className="w-full h-9 px-3 text-xs bg-slate-50 dark:bg-slate-950 border border-slate-200 dark:border-slate-700 rounded-lg text-slate-900 dark:text-slate-100"
                />
              </div>
            </div>

            <div>
              <label className="block text-xs text-slate-500 mb-1">Code snippet</label>
              <textarea
                rows={7}
                value={codeSnippet}
                onChange={(e) => setCodeSnippet(e.target.value)}
                placeholder="Paste clean, working code here..."
                className="w-full p-3 text-xs font-mono bg-slate-950 text-slate-100 border border-slate-700 rounded-lg focus:outline-none focus:border-blue-500"
              />
            </div>

            {codePreviewOpen && ['html', 'css', 'svg'].includes(codeLang) && codeSnippet.trim() && (
              <div className="rounded-xl overflow-hidden border border-slate-200 dark:border-slate-700 bg-white">
                <div className="px-3 py-1.5 bg-slate-50 dark:bg-slate-900 border-b border-slate-200 dark:border-slate-700 text-[11px] text-slate-500 font-mono">
                  Sandboxed {codeLang.toUpperCase()} preview
                </div>
                <iframe
                  title={`Admin ${codeLang} preview`}
                  sandbox=""
                  srcDoc={
                    codeLang === 'html'
                      ? codeSnippet
                      : codeLang === 'svg'
                        ? `<!doctype html><html><body style="margin:0;display:flex;align-items:center;justify-content:center;min-height:100vh;background:#f8fafc">${codeSnippet}</body></html>`
                        : `<!doctype html><html><head><style>body{font-family:system-ui,sans-serif;padding:20px;background:#f8fafc}</style><style>${codeSnippet}</style></head><body><div class="card"><h3>CSS Preview</h3><p>Sample text styled by your snippet.</p><button class="btn" type="button">Action</button></div></body></html>`
                  }
                  className="w-full h-64 border-0 bg-white"
                />
              </div>
            )}

            <div>
              <label className="block text-xs text-slate-500 mb-1">Explanation (how &amp; why it works)</label>
              <textarea
                rows={3}
                value={codeExplanation}
                onChange={(e) => setCodeExplanation(e.target.value)}
                placeholder="Explain key steps, trade-offs, or usage instructions..."
                className="w-full p-3 text-xs bg-slate-50 dark:bg-slate-950 border border-slate-200 dark:border-slate-700 rounded-lg text-slate-900 dark:text-slate-100"
              />
            </div>

            <div className="flex justify-end">
              <button
                type="submit"
                disabled={savingCode || !codePrompt.trim() || !codeSnippet.trim()}
                className="h-9 px-4 inline-flex items-center gap-1.5 text-xs font-medium bg-blue-600 hover:bg-blue-700 text-white rounded-lg disabled:opacity-50"
              >
                {savingCode ? <Loader2 className="w-3.5 h-3.5 animate-spin" /> : <Plus className="w-3.5 h-3.5" />}
                {savingCode ? 'Saving...' : 'Save code lesson'}
              </button>
            </div>
          </form>

          <div className="bg-white dark:bg-[#111827] border border-slate-200 dark:border-slate-800 rounded-xl p-5 space-y-3">
            <h3 className="font-display text-sm font-semibold text-slate-900 dark:text-white">
              Trained code lessons ({codeSamples.length})
            </h3>
            {codeSamples.length === 0 ? (
              <div className="py-6 text-center text-xs text-slate-500 border border-dashed border-slate-200 dark:border-slate-800 rounded-lg">
                No coding lessons added yet. Use the form above to teach ria snippets and explanations.
              </div>
            ) : (
              <div className="space-y-3">
                {codeSamples.map((s) => (
                  <div
                    key={s.id}
                    className="p-4 rounded-lg border border-slate-200 dark:border-slate-800 bg-slate-50/60 dark:bg-slate-950/60 space-y-2"
                  >
                    <div className="flex items-start justify-between gap-3">
                      <div className="space-y-0.5 min-w-0">
                        <div className="text-[11px] font-mono text-blue-600 dark:text-blue-400">{s.intent}</div>
                        <div className="text-xs font-medium text-slate-900 dark:text-white">{s.prompt}</div>
                      </div>
                      <button
                        type="button"
                        onClick={async () => {
                          setErrorMsg(null);
                          try {
                            await onDeleteTrainingSample(s.id);
                          } catch (err) {
                            setErrorMsg(err instanceof Error ? err.message : 'Failed to delete code lesson.');
                          }
                        }}
                        aria-label="Delete code lesson"
                        className="p-1 text-slate-400 hover:text-rose-500 shrink-0"
                      >
                        <Trash2 className="w-3.5 h-3.5" />
                      </button>
                    </div>
                    <pre className="p-3 rounded-md bg-slate-950 text-slate-100 text-[11px] font-mono overflow-x-auto max-h-56">
                      {s.response}
                    </pre>
                  </div>
                ))}
              </div>
            )}
          </div>
        </div>
      )}

      {/* TAB 4: Pictures & SVG Training */}
      {subTab === 'pictures' && (
        <div className="space-y-6">
          <form
            onSubmit={handleSavePicture}
            className="bg-white dark:bg-[#111827] border border-slate-200 dark:border-slate-800 rounded-xl p-5 space-y-4"
          >
            <div className="flex flex-wrap items-center justify-between gap-3">
              <div>
                <h2 className="font-display text-base font-semibold text-slate-900 dark:text-white flex items-center gap-2">
                  <ImageIcon className="w-4 h-4 text-blue-600 dark:text-blue-400" />
                  {editingPicId ? 'Edit trained picture' : 'Add picture or SVG training sample'}
                </h2>
                <p className="text-xs text-slate-500 mt-0.5">
                  Stored in <span className="font-mono">riaPictureTraining</span> separately from model weights, auto-converted to CSS, and bundled into offline downloads.
                </p>
              </div>
              <label className="h-8 px-3 inline-flex items-center gap-1.5 text-xs font-medium border border-slate-200 dark:border-slate-700 rounded-lg cursor-pointer text-slate-700 dark:text-slate-200 hover:bg-slate-50 dark:hover:bg-slate-800 whitespace-nowrap">
                <Upload className="w-3.5 h-3.5" />
                Upload SVG / PNG / JPG
                <input
                  type="file"
                  accept=".svg,image/svg+xml,image/png,image/jpeg,image/webp"
                  onChange={handleUploadPictureFile}
                  className="hidden"
                />
              </label>
            </div>

            <div className="grid grid-cols-1 sm:grid-cols-2 gap-3">
              <input
                value={picTitle}
                onChange={(e) => setPicTitle(e.target.value)}
                required
                placeholder="Title (e.g. Kitchen recipes banner)"
                className="h-9 px-3 text-xs bg-slate-50 dark:bg-slate-950 border border-slate-200 dark:border-slate-700 rounded-lg text-slate-900 dark:text-slate-100"
              />
              <input
                value={picTags}
                onChange={(e) => setPicTags(e.target.value)}
                placeholder="Match keywords/tags (e.g. kitchen, recipes, food, cooking)"
                className="h-9 px-3 text-xs bg-slate-50 dark:bg-slate-950 border border-slate-200 dark:border-slate-700 rounded-lg text-slate-900 dark:text-slate-100"
              />
            </div>

            <input
              value={picDescription}
              onChange={(e) => setPicDescription(e.target.value)}
              placeholder="Short description shown under the generated visual..."
              className="w-full h-9 px-3 text-xs bg-slate-50 dark:bg-slate-950 border border-slate-200 dark:border-slate-700 rounded-lg text-slate-900 dark:text-slate-100"
            />

            <div className="grid grid-cols-1 lg:grid-cols-2 gap-4">
              <div className="space-y-1.5">
                <label className="text-xs text-slate-500">SVG markup (auto-sanitized, max 245 KB)</label>
                <textarea
                  rows={6}
                  value={picSvg}
                  onChange={(e) => setPicSvg(e.target.value)}
                  placeholder={'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 800 500">...</svg>'}
                  className="w-full px-3 py-2 text-xs font-mono bg-slate-50 dark:bg-slate-950 border border-slate-200 dark:border-slate-700 rounded-lg text-slate-900 dark:text-slate-100"
                />
              </div>
              <div className="space-y-1.5">
                <label className="text-xs text-slate-500">Live preview</label>
                <SafeSvgThumbnail svg={picSvg} title={picTitle || 'Preview'} />
              </div>
            </div>

            <div className="flex flex-wrap items-center justify-end gap-2">
              {editingPicId && (
                <button
                  type="button"
                  onClick={resetPicForm}
                  className="h-9 px-3 text-xs border border-slate-200 dark:border-slate-700 rounded-lg text-slate-600 dark:text-slate-300"
                >
                  Cancel edit
                </button>
              )}
              <button
                type="submit"
                disabled={savingPic}
                className="h-9 px-4 inline-flex items-center gap-1.5 text-xs font-medium bg-blue-600 hover:bg-blue-700 text-white rounded-lg disabled:opacity-50"
              >
                <Plus className="w-3.5 h-3.5" />
                {savingPic ? 'Saving...' : editingPicId ? 'Update picture' : 'Save to picture collection'}
              </button>
            </div>
          </form>

          {pictureSamples.length === 0 ? (
            <div className="p-10 text-center bg-white dark:bg-[#111827] border border-slate-200 dark:border-slate-800 rounded-xl text-sm text-slate-500">
              No trained pictures yet. Upload an SVG, PNG, or JPG above to teach ria custom visuals.
            </div>
          ) : (
            <div className="grid grid-cols-1 md:grid-cols-2 lg:grid-cols-3 gap-4">
              {pictureSamples.map((pic) => {
                const cssSnippet = pic.css || svgToCssSnippet(pic.title, pic.svg);
                return (
                  <div
                    key={pic.id}
                    className="bg-white dark:bg-[#111827] border border-slate-200 dark:border-slate-800 rounded-xl p-3.5 flex flex-col gap-3"
                  >
                    <SafeSvgThumbnail svg={pic.svg} title={pic.title} />
                    <div className="min-w-0 flex-1 space-y-1">
                      <div className="text-sm font-semibold text-slate-900 dark:text-white truncate">{pic.title}</div>
                      {pic.tags && (
                        <div className="text-[11px] font-mono text-slate-500 truncate">{pic.tags}</div>
                      )}
                      {pic.description && (
                        <div className="text-xs text-slate-600 dark:text-slate-400 line-clamp-2">{pic.description}</div>
                      )}
                    </div>
                    <div className="flex flex-wrap items-center justify-between gap-2 pt-2 border-t border-slate-100 dark:border-slate-800">
                      <div className="flex items-center gap-1.5">
                        <button
                          type="button"
                          onClick={() => {
                            const blob = new Blob([sanitizeSvg(pic.svg)], { type: 'image/svg+xml;charset=utf-8' });
                            triggerDownload(blob, `${pic.title.toLowerCase().replace(/[^a-z0-9]+/g, '_') || 'ria_picture'}.svg`);
                          }}
                          className="h-7 px-2 text-[11px] font-medium border border-slate-200 dark:border-slate-700 rounded hover:bg-slate-50 dark:hover:bg-slate-800"
                        >
                          SVG
                        </button>
                        <button
                          type="button"
                          onClick={() => downloadSvgAsPng(pic.title, pic.svg)}
                          className="h-7 px-2 text-[11px] font-medium bg-slate-900 dark:bg-white text-white dark:text-slate-900 rounded hover:opacity-90"
                        >
                          PNG
                        </button>
                        <button
                          type="button"
                          onClick={() => copyCss(pic.id, cssSnippet)}
                          className="h-7 px-2 inline-flex items-center gap-1 text-[11px] font-medium border border-slate-200 dark:border-slate-700 rounded hover:bg-slate-50 dark:hover:bg-slate-800"
                        >
                          {copiedId === pic.id ? <Check className="w-3 h-3 text-emerald-500" /> : <Copy className="w-3 h-3" />}
                          {copiedId === pic.id ? 'Copied' : 'CSS'}
                        </button>
                      </div>
                      <div className="flex items-center gap-1">
                        <button
                          type="button"
                          onClick={() => {
                            setEditingPicId(pic.id);
                            setPicTitle(pic.title);
                            setPicTags(pic.tags);
                            setPicDescription(pic.description);
                            setPicSvg(pic.svg);
                            window.scrollTo({ top: 0, behavior: 'smooth' });
                          }}
                          className="p-1 text-slate-400 hover:text-blue-600"
                          title="Edit picture"
                        >
                          <Pencil className="w-3.5 h-3.5" />
                        </button>
                        <button
                          type="button"
                          onClick={async () => {
                            setErrorMsg(null);
                            try {
                              await onDeletePictureSample(pic.id);
                            } catch (err) {
                              setErrorMsg(err instanceof Error ? err.message : 'Failed to delete picture.');
                            }
                          }}
                          className="p-1 text-slate-400 hover:text-rose-500"
                          title="Delete picture"
                        >
                          <Trash2 className="w-3.5 h-3.5" />
                        </button>
                      </div>
                    </div>
                  </div>
                );
              })}
            </div>
          )}
        </div>
      )}

      {/* TAB 5: Full Learning Queue */}
      {subTab === 'queue' && (
        <div className="space-y-4">
          <div className="flex flex-wrap items-center gap-1.5">
            {([
              ['pending', `Pending (${pendingQueue.length})`],
              ['unknown', `Unanswered (${learningQueue.filter((q) => q.feedback === 'unknown').length})`],
              ['correction', `Corrections (${learningQueue.filter((q) => q.feedback === 'correction').length})`],
              ['all', `All (${learningQueue.length})`],
            ] as const).map(([id, label]) => (
              <button
                key={id}
                type="button"
                onClick={() => setQueueFilter(id)}
                className={`px-3 py-1.5 text-xs font-medium rounded-lg border transition-colors whitespace-nowrap ${
                  queueFilter === id
                    ? 'border-blue-600 bg-blue-50 dark:bg-blue-950/50 text-blue-700 dark:text-blue-300'
                    : 'border-slate-200 dark:border-slate-800 text-slate-600 dark:text-slate-400 hover:text-slate-900 dark:hover:text-white'
                }`}
              >
                {label}
              </button>
            ))}
          </div>

          <div className="bg-white dark:bg-[#111827] border border-slate-200 dark:border-slate-800 rounded-xl divide-y divide-slate-100 dark:divide-slate-800 overflow-hidden">
            {filteredQueue.length === 0 ? (
              <div className="p-10 text-center text-sm text-slate-500">
                No items match this filter yet.
              </div>
            ) : (
              filteredQueue.map((item) => {
                const draft = queueDrafts[item.id] ?? item.response;
                const isCorrection = item.feedback === 'correction';
                const isUnknown = item.feedback === 'unknown';
                return (
                  <div key={item.id} className="p-4 space-y-3">
                    <div className="flex flex-wrap items-center gap-2 text-xs">
                      <span
                        className={`font-medium ${
                          isUnknown
                            ? 'text-amber-600 dark:text-amber-400'
                            : isCorrection
                              ? 'text-rose-600 dark:text-rose-400'
                              : 'text-emerald-600 dark:text-emerald-400'
                        }`}
                      >
                        {isUnknown
                          ? 'Unanswered prompt'
                          : isCorrection
                            ? 'Negative feedback / correction'
                            : item.feedback}
                      </span>
                      <span className="text-slate-400">·</span>
                      <span className="capitalize text-slate-500 font-medium">{item.status}</span>
                    </div>
                    <div className="text-sm font-medium text-slate-900 dark:text-white">{item.prompt}</div>

                    {item.status === 'pending' ? (
                      <textarea
                        rows={3}
                        value={draft}
                        onChange={(e) =>
                          setQueueDrafts((prev) => ({ ...prev, [item.id]: e.target.value }))
                        }
                        className="w-full px-3 py-2 text-xs bg-slate-50 dark:bg-slate-950 border border-slate-200 dark:border-slate-700 rounded-lg text-slate-900 dark:text-slate-100"
                      />
                    ) : (
                      <div className="text-xs text-slate-600 dark:text-slate-300 whitespace-pre-wrap bg-slate-50 dark:bg-slate-950 border border-slate-100 dark:border-slate-800 rounded-lg p-3">
                        {item.response}
                      </div>
                    )}

                    {item.status === 'pending' && (
                      <div className="flex flex-wrap items-center justify-end gap-2">
                        <button
                          type="button"
                          disabled={reviewingId === item.id}
                          onClick={async () => {
                            setReviewingId(item.id);
                            setErrorMsg(null);
                            try {
                              await onReviewQueueItem(item, 'approved', draft.trim() || item.response);
                              setStatusMsg('Approved and added to Corpus for the next training run.');
                            } catch (err) {
                              setErrorMsg(err instanceof Error ? err.message : 'Failed to approve queue item.');
                            } finally {
                              setReviewingId(null);
                            }
                          }}
                          className="h-8 px-3 inline-flex items-center gap-1 text-xs font-medium bg-emerald-600 hover:bg-emerald-700 text-white rounded-md disabled:opacity-50 whitespace-nowrap"
                        >
                          <Check className="w-3.5 h-3.5" />
                          Approve &amp; add to corpus
                        </button>
                        <button
                          type="button"
                          disabled={reviewingId === item.id}
                          onClick={async () => {
                            setReviewingId(item.id);
                            setErrorMsg(null);
                            try {
                              await onReviewQueueItem(item, 'rejected');
                            } catch (err) {
                              setErrorMsg(err instanceof Error ? err.message : 'Failed to reject queue item.');
                            } finally {
                              setReviewingId(null);
                            }
                          }}
                          className="h-8 px-3 inline-flex items-center gap-1 text-xs font-medium border border-slate-200 dark:border-slate-700 text-slate-600 dark:text-slate-300 hover:text-rose-500 rounded-md disabled:opacity-50 whitespace-nowrap"
                        >
                          <X className="w-3.5 h-3.5" />
                          Reject
                        </button>
                      </div>
                    )}
                  </div>
                );
              })
            )}
          </div>
        </div>
      )}
    </div>
  );
}
