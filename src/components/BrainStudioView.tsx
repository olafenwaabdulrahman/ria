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
  Check,
  Copy,
  Cpu,
  Download,
  Image as ImageIcon,
  Loader2,
  Lock,
  Pencil,
  Plus,
  Sparkles,
  Trash2,
  Upload,
  X,
} from 'lucide-react';
import {
  STARTER_TRAINING_CORPUS,
  sanitizeSvg,
  svgToCssSnippet,
  type RiaBrainWeights,
} from '../lib/riaBrain';
import { triggerDownload } from '../lib/sourceExporter';
import type {
  LearningQueueItem,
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
    onProgress: (epoch: number, loss: number) => void;
  }) => Promise<RiaBrainWeights>;
  onReviewQueueItem: (
    item: LearningQueueItem,
    decision: 'approved' | 'rejected',
    correctedResponse?: string
  ) => Promise<void>;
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
}: BrainStudioViewProps) {
  const [subTab, setSubTab] = useState<'overview' | 'corpus' | 'pictures' | 'queue'>('overview');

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

  // Learning queue inline correction drafts
  const [queueDrafts, setQueueDrafts] = useState<Record<string, string>>({});
  const [reviewingId, setReviewingId] = useState<string | null>(null);

  // Training controls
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
  const [notes, setNotes] = useState('Trained on curated corpus and approved usage examples.');
  const [isTraining, setIsTraining] = useState(false);
  const [liveLoss, setLiveLoss] = useState<Array<{ epoch: number; loss: number }>>([]);
  const [statusMsg, setStatusMsg] = useState<string | null>(null);
  const [errorMsg, setErrorMsg] = useState<string | null>(null);

  const lossChartData = useMemo(() => {
    if (liveLoss.length > 0) return liveLoss;
    const hist = manifest?.lossHistory || brain?.trainingStats.lossHistory || [];
    return hist.map((loss, i) => ({ epoch: i + 1, loss }));
  }, [liveLoss, manifest, brain]);

  const pendingQueueCount = learningQueue.filter((q) => q.status === 'pending').length;

  const copyCss = async (id: string, css: string) => {
    try {
      await navigator.clipboard.writeText(css);
      setCopiedId(id);
      setTimeout(() => setCopiedId(null), 1600);
    } catch {
      setErrorMsg('Clipboard access was denied by the browser.');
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
        // Safely downscale raster images so SVG wrapper stays well under Firestore's 1 MB doc limit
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
          setErrorMsg('Compressed image still exceeds the 240 KB per-picture Firestore limit. Use a smaller image or SVG.');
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
        setStatusMsg(`Updated trained picture "${payload.title}" in Firestore.`);
      } else {
        await onAddPictureSample(payload);
        setStatusMsg(`Saved trained picture "${payload.title}" to the separate picture collection.`);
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
        onProgress: (epoch, loss) => {
          setLiveLoss((prev) => [...prev, { epoch, loss }]);
        },
      });
      setStatusMsg(
        `Deployed ria-core v${deployed.version} to Firestore (${deployed.trainingStats.parameterCount.toLocaleString()} params, final loss ${deployed.trainingStats.finalLoss}).`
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
    const blob = new Blob([JSON.stringify(brain, null, 2)], { type: 'application/json' });
    triggerDownload(blob, `ria-core-v${brain.version}-weights.json`);
  };

  return (
    <div className="max-w-6xl mx-auto px-4 sm:px-6 py-8 space-y-6">
      <div className="flex flex-wrap items-end justify-between gap-4 border-b border-slate-200 dark:border-slate-800 pb-5">
        <div>
          <h1 className="font-display text-2xl font-semibold text-slate-900 dark:text-white">
            ria Brain &amp; Cloud Training
          </h1>
          <p className="text-sm text-slate-600 dark:text-slate-400 mt-1">
            Train ria&apos;s own JavaScript neural network, manage separate picture/SVG training data, and review user feedback.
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
              ['overview', 'Model & Train'],
              ['corpus', `Corpus (${trainingSamples.length})`],
              ['pictures', `Pictures (${pictureSamples.length})`],
              ['queue', `Learning Queue (${pendingQueueCount})`],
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

      {!isSignedIn && (
        <div className="px-4 py-3 text-xs text-amber-800 dark:text-amber-300 bg-amber-50 dark:bg-amber-950/40 border border-amber-200 dark:border-amber-800 rounded-lg">
          Sign in with Google to load the cloud-hosted ria-core weights and trained pictures from Firestore.
        </div>
      )}

      {isSignedIn && !isAdmin && (
        <div className="px-4 py-3 text-xs text-slate-700 dark:text-slate-300 bg-white dark:bg-[#111827] border border-slate-200 dark:border-slate-800 rounded-lg flex items-center gap-2">
          <Lock className="w-4 h-4 text-slate-500 shrink-0" />
          <span>
            Read-only access: only the verified Admin can edit the corpus, add picture training samples, approve learning queue corrections, or deploy new models.
          </span>
        </div>
      )}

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
          <div className="text-[11px] text-slate-500">
            {manifest ? `${manifest.shardCount} Firestore shard(s)` : 'Awaiting first deploy'}
          </div>
        </div>
        <div className="bg-white dark:bg-[#111827] border border-slate-200 dark:border-slate-800 rounded-xl p-4 space-y-1">
          <div className="text-xs text-slate-500">Parameters</div>
          <div className="font-display text-xl font-semibold text-slate-900 dark:text-white tabular-nums">
            {(manifest?.parameterCount ?? brain?.trainingStats.parameterCount ?? 0).toLocaleString()}
          </div>
          <div className="text-[11px] text-slate-500 tabular-nums">
            Vocab: {(manifest?.vocabSize ?? brain?.trainingStats.vocabSize ?? 0).toLocaleString()} words
          </div>
        </div>
        <div className="bg-white dark:bg-[#111827] border border-slate-200 dark:border-slate-800 rounded-xl p-4 space-y-1">
          <div className="text-xs text-slate-500">Final training loss</div>
          <div className="font-display text-xl font-semibold text-slate-900 dark:text-white tabular-nums">
            {manifest ? manifest.finalLoss.toFixed(4) : brain ? brain.trainingStats.finalLoss.toFixed(4) : '—'}
          </div>
          <div className="text-[11px] text-slate-500 tabular-nums">
            {manifest ? `${manifest.epochs} epochs` : 'Cross-entropy'}
          </div>
        </div>
        <div className="bg-white dark:bg-[#111827] border border-slate-200 dark:border-slate-800 rounded-xl p-4 space-y-1">
          <div className="text-xs text-slate-500">Trained knowledge</div>
          <div className="font-display text-xl font-semibold text-slate-900 dark:text-white tabular-nums">
            {(manifest?.qaCount ?? brain?.trainingStats.qaCount ?? 0).toLocaleString()}
          </div>
          <div className="text-[11px] text-slate-500 tabular-nums">
            {pictureSamples.length} picture(s) · {(manifest?.ngramCount ?? brain?.trainingStats.ngramCount ?? 0).toLocaleString()} n-grams
          </div>
        </div>
      </div>

      {subTab === 'overview' && (
        <div className="grid grid-cols-1 lg:grid-cols-12 gap-6">
          <div className="lg:col-span-7 bg-white dark:bg-[#111827] border border-slate-200 dark:border-slate-800 rounded-xl p-5 space-y-3">
            <div className="flex items-center justify-between">
              <h2 className="font-display text-base font-semibold text-slate-900 dark:text-white">
                Training loss curve
              </h2>
              <span className="text-xs text-slate-500 font-mono">
                64 → 24 ReLU → Softmax
              </span>
            </div>
            {lossChartData.length === 0 ? (
              <div className="h-60 flex items-center justify-center text-sm text-slate-500 text-center px-4">
                No training run recorded yet. Load the starter corpus or add your own examples, then click Train &amp; Deploy.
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

            {isAdmin ? (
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
                    <Sparkles className="w-3.5 h-3.5" />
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
                  {isTraining ? 'Training & deploying...' : `Train & deploy to Firestore (${trainingSamples.length || STARTER_TRAINING_CORPUS.length} samples)`}
                </button>
                <p className="text-[11px] text-slate-500 leading-relaxed">
                  Compiles weights + vocabulary + n-grams into Firestore shards. Picture training data lives in its own separate collection and is bundled automatically when users download a model offline.
                </p>
              </div>
            ) : (
              <div className="space-y-3 text-sm text-slate-600 dark:text-slate-400">
                <p>
                  This workspace runs directly on the Admin-deployed <strong className="text-slate-900 dark:text-white">ria-core</strong> model stored in Firestore.
                </p>
                {manifest?.notes && (
                  <p className="text-xs bg-slate-50 dark:bg-slate-950 border border-slate-200 dark:border-slate-800 rounded-lg p-3">
                    {manifest.notes}
                  </p>
                )}
                <p className="text-xs">
                  Training, corpus edits, picture uploads, and feedback approvals are locked strictly to the Admin account via Firestore security rules.
                </p>
              </div>
            )}
          </div>
        </div>
      )}

      {subTab === 'corpus' && (
        <div className="space-y-6">
          {isAdmin ? (
            <>
              <form
                onSubmit={handleAddSample}
                className="bg-white dark:bg-[#111827] border border-slate-200 dark:border-slate-800 rounded-xl p-5 space-y-4"
              >
                <div className="flex flex-wrap items-center justify-between gap-3">
                  <h2 className="font-display text-base font-semibold text-slate-900 dark:text-white">
                    Add training example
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
                  placeholder="Target answer ria should learn and generate..."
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
            </>
          ) : (
            <div className="p-10 text-center bg-white dark:bg-[#111827] border border-slate-200 dark:border-slate-800 rounded-xl text-sm text-slate-500">
              The private training corpus is accessible only to the Admin account.
            </div>
          )}
        </div>
      )}

      {subTab === 'pictures' && (
        <div className="space-y-6">
          {isAdmin && (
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
                    Stored in a dedicated Firestore collection (<span className="font-mono">riaPictureTraining</span>) separate from model weights, auto-converted to CSS, and bundled into offline downloads.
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
          )}

          {pictureSamples.length === 0 ? (
            <div className="p-10 text-center bg-white dark:bg-[#111827] border border-slate-200 dark:border-slate-800 rounded-xl text-sm text-slate-500">
              No trained pictures yet. {isAdmin ? 'Upload an SVG, PNG, or JPG above to teach ria custom visuals.' : 'The Admin has not published trained pictures yet.'}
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
                      {isAdmin && (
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
                      )}
                    </div>
                  </div>
                );
              })}
            </div>
          )}
        </div>
      )}

      {subTab === 'queue' && (
        <div className="bg-white dark:bg-[#111827] border border-slate-200 dark:border-slate-800 rounded-xl divide-y divide-slate-100 dark:divide-slate-800 overflow-hidden">
          {learningQueue.length === 0 ? (
            <div className="p-10 text-center text-sm text-slate-500">
              No feedback submitted yet. Use Thumbs Up or Thumbs Down in Chat to queue examples or corrections for Admin review.
            </div>
          ) : (
            learningQueue.map((item) => {
              const draft = queueDrafts[item.id] ?? item.response;
              const isCorrection = item.feedback === 'correction';
              return (
                <div key={item.id} className="p-4 space-y-3">
                  <div className="flex flex-wrap items-start justify-between gap-2">
                    <div className="min-w-0 flex-1 space-y-1">
                      <div className="flex items-center gap-2 text-xs">
                        <span
                          className={`font-medium ${
                            isCorrection
                              ? 'text-rose-600 dark:text-rose-400'
                              : 'text-emerald-600 dark:text-emerald-400'
                          }`}
                        >
                          {isCorrection ? 'Negative feedback / correction' : item.feedback}
                        </span>
                        <span className="text-slate-400">·</span>
                        <span className="capitalize text-slate-500 font-medium">{item.status}</span>
                      </div>
                      <div className="text-xs text-slate-500">User prompt</div>
                      <div className="text-sm font-medium text-slate-900 dark:text-white">{item.prompt}</div>
                    </div>
                  </div>

                  <div className="space-y-1">
                    <div className="text-xs text-slate-500">
                      {isAdmin && item.status === 'pending'
                        ? 'Model response / corrected training target (edit before approving)'
                        : 'Submitted response'}
                    </div>
                    {isAdmin && item.status === 'pending' ? (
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
                  </div>

                  {isAdmin && item.status === 'pending' && (
                    <div className="flex flex-wrap items-center justify-end gap-2">
                      <button
                        type="button"
                        disabled={reviewingId === item.id}
                        onClick={async () => {
                          setReviewingId(item.id);
                          try {
                            await onReviewQueueItem(item, 'approved', draft.trim() || item.response);
                            setStatusMsg('Approved and added corrected response to Corpus for the next training run.');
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
      )}
    </div>
  );
}
