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
  Copy,
  Cpu,
  Database,
  Download,
  FlaskConical,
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
  estimateBrainStorageStats,
  inferWithRiaBrain,
  sanitizeSvg,
  svgToCssSnippet,
  type RiaBrainWeights,
} from '../lib/riaBrain';
import { triggerDownload } from '../lib/sourceExporter';
import type {
  LearningQueueItem,
  PendingInsightItem,
  RiaBrainManifest,
  RiaPictureSample,
  RiaTrainingSample,
} from '../lib/types';

interface BrainStudioViewProps {
  isAdmin: boolean;
  isSignedIn: boolean;
  brain: RiaBrainWeights | null;
  manifest: RiaBrainManifest | null;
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
    onProgress: (epoch: number, loss: number) => void;
  }) => Promise<RiaBrainWeights>;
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
  onReviewQueueItem,
  consolidationStatus,
  serverMemory,
  onRefreshBrainStatus,
  onRunConsolidation,
  onOptimizeMemory,
  onDecideInsight,
}: BrainStudioViewProps) {
  const [subTab, setSubTab] = useState<'platform' | 'overview' | 'corpus' | 'pictures' | 'queue'>(
    isAdmin ? 'platform' : 'overview'
  );
  const [consolidating, setConsolidating] = useState(false);
  const [consolidationNotice, setConsolidationNotice] = useState<string | null>(null);
  const [decidingInsightId, setDecidingInsightId] = useState<string | null>(null);
  const [optimizing, setOptimizing] = useState(false);
  const [optimizeNotice, setOptimizeNotice] = useState<string | null>(null);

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
  const [benchTemp, setBenchTemp] = useState(0.75);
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
  const [epochs, setEpochs] = useState(45);
  const [learningRate, setLearningRate] = useState(0.22);
  const [notes, setNotes] = useState('Trained on curated corpus, taught gaps, and approved examples.');
  const [storageBackend, setStorageBackend] = useState<NonNullable<RiaBrainManifest['storageBackend']>>(
    manifest?.storageBackend || 'firestore-shards'
  );
  const [weightsUrl, setWeightsUrl] = useState(manifest?.weightsUrl || '');
  const [isTraining, setIsTraining] = useState(false);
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
      const text = await file.text();
      const lines = text.split('\n').map((l) => l.trim()).filter(Boolean).slice(0, 30);
      let imported = 0;
      for (const line of lines) {
        const obj = JSON.parse(line) as { prompt?: string; response?: string; intent?: string; kind?: RiaTrainingSample['kind'] };
        if (obj.prompt && obj.response) {
          await onAddTrainingSample({
            kind: obj.kind || 'qa',
            intent: obj.intent || 'custom',
            prompt: obj.prompt.slice(0, 4000),
            response: obj.response.slice(0, 12000),
            source: 'admin',
          });
          imported++;
        }
      }
      setStatusMsg(`Imported ${imported} training examples from ${file.name}.`);
    } catch {
      setErrorMsg('Expected JSONL file with {"prompt","response","intent"} per line.');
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
    try {
      const deployed = await onTrainAndDeploy({
        version: version.trim() || '1.0.0',
        epochs,
        learningRate,
        notes: notes.trim() || 'Admin cloud training checkpoint.',
        storageBackend,
        weightsUrl: weightsUrl.trim() || undefined,
        onProgress: (epoch, loss) => {
          setLiveLoss((prev) => [...prev, { epoch, loss }]);
        },
      });
      setStatusMsg(
        `Deployed ria-core v${deployed.version} (${deployed.trainingStats.parameterCount.toLocaleString()} params, final loss ${deployed.trainingStats.finalLoss}).`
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

  const downloadWeights = () => {
    if (!brain) return;
    const blob = new Blob([JSON.stringify(brain)], { type: 'application/json' });
    triggerDownload(blob, `ria-core-v${brain.version}-weights.json`);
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
          {brain && (
            <button
              type="button"
              onClick={downloadWeights}
              className="h-9 px-3 inline-flex items-center gap-1.5 text-xs font-medium bg-white dark:bg-[#111827] border border-slate-200 dark:border-slate-700 rounded-lg text-slate-700 dark:text-slate-200 hover:border-blue-500 whitespace-nowrap"
            >
              <Download className="w-3.5 h-3.5" />
              Export weights
            </button>
          )}
          <div className="inline-flex flex-wrap items-center p-1 rounded-lg bg-slate-200/70 dark:bg-slate-800 gap-1">
            {([
              ['platform', `Teach (${pendingUnknownCount + pendingCorrectionCount})`],
              ['overview', 'Deploy & Storage'],
              ['corpus', `Corpus (${trainingSamples.length})`],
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
                              try {
                                await onReviewQueueItem(item, 'rejected');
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
                              try {
                                await onReviewQueueItem(item, 'approved', draft.trim(), itemIntent.trim() || 'general');
                                setStatusMsg('Taught ria and added lesson to corpus. Re-train & deploy when ready.');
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
                <label className="block text-xs text-slate-500 mb-1">External weights URL (Hugging Face JSON / blob)</label>
                <input
                  value={weightsUrl}
                  onChange={(e) => setWeightsUrl(e.target.value)}
                  placeholder="https://huggingface.co/you/ria-core/resolve/main/weights.json"
                  className="w-full h-9 px-3 text-xs font-mono bg-slate-50 dark:bg-slate-950 border border-slate-200 dark:border-slate-700 rounded-lg text-slate-900 dark:text-slate-100"
                />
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
                  onClick={onLoadStarterCorpus}
                  className="h-8 px-3 text-xs font-medium border border-slate-200 dark:border-slate-700 rounded-lg text-slate-700 dark:text-slate-200 hover:bg-slate-50 dark:hover:bg-slate-800 whitespace-nowrap"
                >
                  Load starter corpus
                </button>
                <label className="h-8 px-3 inline-flex items-center gap-1.5 text-xs font-medium border border-slate-200 dark:border-slate-700 rounded-lg cursor-pointer text-slate-700 dark:text-slate-200 hover:bg-slate-50 dark:hover:bg-slate-800 whitespace-nowrap">
                  <Upload className="w-3.5 h-3.5" />
                  Import JSONL
                  <input type="file" accept=".jsonl,.txt" onChange={handleImportJsonl} className="hidden" />
                </label>
              </div>
            </div>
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
                            onClick={() => onDeleteTrainingSample(s.id)}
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
                          onClick={() => onDeletePictureSample(pic.id)}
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
                            try {
                              await onReviewQueueItem(item, 'approved', draft.trim() || item.response);
                              setStatusMsg('Approved and added to Corpus for the next training run.');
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
                            try {
                              await onReviewQueueItem(item, 'rejected');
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
