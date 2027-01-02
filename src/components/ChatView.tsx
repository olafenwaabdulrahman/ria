import React, { useEffect, useRef, useState } from 'react';
import ReactMarkdown from 'react-markdown';
import remarkGfm from 'remark-gfm';
import {
  BookmarkPlus,
  Check,
  ChevronDown,
  ChevronRight,
  Copy,
  Download,
  Eye,
  FileText,
  Globe,
  Image as ImageIcon,
  Loader2,
  LogOut,
  MessageSquare,
  Mic,
  MicOff,
  MoreVertical,
  Paperclip,
  Pencil,
  Plus,
  RotateCcw,
  Search,
  Send,
  Settings2,
  Square,
  ThumbsDown,
  ThumbsUp,
  Trash2,
  Volume2,
  X,
} from 'lucide-react';
import type {
  Attachment,
  ConversationMeta,
  DownloadedModelMeta,
  GeneratedFile,
  MemoryEntry,
  MessageItem,
  RiaBrainManifest,
  RiaPictureSample,
  RuntimeMode,
  ThinkingLevel,
} from '../lib/types';
import {
  inferWithRiaBrain,
  matchTrainedPicture,
  svgToCssSnippet,
  synthesizeProceduralSvg,
  type RiaBrainWeights,
} from '../lib/riaBrain';
import { estimateTokenCount } from '../lib/plans';
import { triggerDownload } from '../lib/sourceExporter';
import { generatedFileToBlob, isEditableTextFile } from '../lib/fileExports';
import { generateSafeId } from '../lib/firebase';
import { analyzeImageInBrowser } from '../lib/riaMultimodal';
import riaBrandIcon from '../assets/images/ria_brand_icon_1798669366030.jpg';

interface SpeechRecognitionAlternativeLike {
  transcript: string;
}

interface SpeechRecognitionResultLike {
  isFinal: boolean;
  0: SpeechRecognitionAlternativeLike;
}

interface SpeechRecognitionEventLike extends Event {
  resultIndex: number;
  results: ArrayLike<SpeechRecognitionResultLike>;
}

interface SpeechRecognitionErrorEventLike extends Event {
  error: string;
}

interface SpeechRecognitionLike {
  continuous: boolean;
  interimResults: boolean;
  lang: string;
  onresult: ((event: SpeechRecognitionEventLike) => void) | null;
  onerror: ((event: SpeechRecognitionErrorEventLike) => void) | null;
  onend: (() => void) | null;
  start: () => void;
  stop: () => void;
  abort: () => void;
}

type SpeechRecognitionCtor = new () => SpeechRecognitionLike;

function getSpeechRecognitionCtor(): SpeechRecognitionCtor | null {
  if (typeof window === 'undefined') return null;
  const w = window as unknown as {
    SpeechRecognition?: SpeechRecognitionCtor;
    webkitSpeechRecognition?: SpeechRecognitionCtor;
  };
  return w.SpeechRecognition || w.webkitSpeechRecognition || null;
}

function joinTranscript(base: string, addition: string): string {
  const b = base.trimEnd();
  const a = addition.trim();
  if (!b) return a;
  if (!a) return b;
  return `${b} ${a}`;
}

const DICTATION_LANGUAGES: Array<{ value: string; label: string }> = [
  { value: 'auto', label: 'Auto' },
  { value: 'en-US', label: 'EN-US' },
  { value: 'en-GB', label: 'EN-GB' },
  { value: 'en-NG', label: 'EN-NG' },
  { value: 'fr-FR', label: 'FR' },
  { value: 'es-ES', label: 'ES' },
  { value: 'ar-SA', label: 'AR' },
  { value: 'yo-NG', label: 'YO' },
  { value: 'ha-NG', label: 'HA' },
  { value: 'ig-NG', label: 'IG' },
  { value: 'pt-BR', label: 'PT-BR' },
  { value: 'hi-IN', label: 'HI' },
  { value: 'zh-CN', label: 'ZH' },
];

function buildSandboxedPreviewDoc(langOrExt: string, rawCode: string): string | null {
  const key = langOrExt.toLowerCase().replace(/^\./, '');
  if (key === 'html' || key === 'htm') {
    return rawCode;
  }
  if (key === 'svg') {
    return `<!doctype html><html><head><meta charset="utf-8"><style>html,body{margin:0;height:100%;display:flex;align-items:center;justify-content:center;background:#f8fafc;padding:12px;box-sizing:border-box}svg{max-width:100%;max-height:100%;height:auto}</style></head><body>${rawCode}</body></html>`;
  }
  if (key === 'css') {
    return `<!doctype html><html><head><meta charset="utf-8"><style>body{font-family:system-ui,-apple-system,sans-serif;margin:0;padding:20px;background:#f8fafc;color:#0f172a}.preview-shell{max-width:460px;margin:0 auto}.card{background:#fff;border:1px solid #e2e8f0;border-radius:12px;padding:18px;box-shadow:0 1px 3px rgba(0,0,0,.06)}button,.btn{padding:8px 14px;border-radius:8px;border:1px solid #cbd5e1;background:#2563eb;color:#fff;font-size:13px}</style><style>${rawCode}</style></head><body><div class="preview-shell"><div class="card"><h3>Live CSS preview</h3><p>Sample paragraph showing typography, spacing, and surface colors.</p><button class="btn" type="button">Primary action</button></div></div></body></html>`;
  }
  return null;
}

function getPreviewKindFromFilename(name: string, mimeType?: string): string | null {
  const lower = name.toLowerCase();
  if (lower.endsWith('.html') || lower.endsWith('.htm') || mimeType === 'text/html') return 'html';
  if (lower.endsWith('.svg') || mimeType === 'image/svg+xml') return 'svg';
  if (lower.endsWith('.css') || mimeType === 'text/css') return 'css';
  return null;
}

interface ChatViewProps {
  conversations: ConversationMeta[];
  activeConversationId: string | null;
  messages: MessageItem[];
  memories: MemoryEntry[];
  mode: RuntimeMode;
  brainManifest: RiaBrainManifest | null;
  pictureSamples: RiaPictureSample[];
  downloadedModels: DownloadedModelMeta[];
  selectedModelKey: string;
  onSelectModelKey: (key: string) => void;
  onLoadLocalModel: (version: string) => Promise<RiaBrainWeights | null>;
  onLoadLocalPictures: (version: string) => Promise<RiaPictureSample[]>;
  onGoToDownloads: () => void;
  isGuest?: boolean;
  onSignIn?: () => void;
  onLogout?: () => void;
  onModeChange: (m: RuntimeMode) => void;
  onSelectConversation: (id: string) => void;
  onNewConversation: () => void;
  onDeleteConversation: (id: string) => void;
  onAppendMessages: (convId: string, newMessages: MessageItem[], titleHint: string, model: string, thinkingLevel: ThinkingLevel) => Promise<void>;
  onSaveMemoryFromChat: (title: string, content: string) => Promise<void>;
  onSaveGeneratedFile: (file: GeneratedFile) => Promise<void>;
  onSuggestTraining: (prompt: string, response: string, feedback: 'positive' | 'correction' | 'usage' | 'unknown') => Promise<void>;
  onLearnLocally: (prompt: string, response: string) => Promise<void>;
  onRecordUsage: (entry: {
    source: 'chat' | 'audio' | 'image' | 'local';
    model: string;
    inputTokens: number;
    outputTokens: number;
    thinkingTokens: number;
    totalTokens: number;
    costUsd: number;
    latencyMs: number;
    status: 'ok' | 'error';
  }) => Promise<void>;
}

function CodeBlock({
  language,
  code,
}: {
  language: string;
  code: string;
}) {
  const [copied, setCopied] = useState(false);
  const [showPreview, setShowPreview] = useState(false);
  const previewDoc = buildSandboxedPreviewDoc(language, code);

  const handleCopy = async () => {
    try {
      await navigator.clipboard.writeText(code);
      setCopied(true);
      setTimeout(() => setCopied(false), 1600);
    } catch {
      // Ignore clipboard failures silently
    }
  };

  return (
    <div className="my-3 rounded-lg overflow-hidden border border-slate-700 bg-slate-950 w-full max-w-full">
      <div className="px-3 py-1.5 flex items-center justify-between gap-2 bg-slate-900 border-b border-slate-800 text-[11px] text-slate-400">
        <span className="font-mono uppercase tracking-wider">{language || 'code'}</span>
        <div className="flex items-center gap-1.5">
          {previewDoc && (
            <button
              type="button"
              onClick={() => setShowPreview((v) => !v)}
              className={`inline-flex items-center gap-1 px-2 py-0.5 rounded transition-colors whitespace-nowrap ${
                showPreview
                  ? 'bg-blue-600 text-white'
                  : 'hover:bg-slate-800 text-slate-300 hover:text-white'
              }`}
            >
              <Eye className="w-3 h-3" />
              {showPreview ? 'Code' : 'Preview'}
            </button>
          )}
          <button
            type="button"
            onClick={handleCopy}
            className="inline-flex items-center gap-1 px-2 py-0.5 rounded hover:bg-slate-800 text-slate-300 hover:text-white transition-colors whitespace-nowrap"
          >
            {copied ? <Check className="w-3 h-3 text-emerald-400" /> : <Copy className="w-3 h-3" />}
            {copied ? 'Copied' : 'Copy'}
          </button>
        </div>
      </div>
      {showPreview && previewDoc ? (
        <div className="bg-white">
          <iframe
            title={`Sandboxed ${language} preview`}
            sandbox=""
            srcDoc={previewDoc}
            className="w-full h-72 border-0 bg-white"
          />
        </div>
      ) : (
        <pre className="!m-0 !p-3 overflow-x-auto text-xs font-mono text-slate-100 leading-relaxed">
          <code>{code}</code>
        </pre>
      )}
    </div>
  );
}

function SvgPreviewCard({
  visual,
}: {
  visual: { title: string; svg: string; description: string; css?: string };
}) {
  const [blobUrl, setBlobUrl] = useState<string>('');
  const [copiedCss, setCopiedCss] = useState(false);

  useEffect(() => {
    const blob = new Blob([visual.svg], { type: 'image/svg+xml;charset=utf-8' });
    const url = URL.createObjectURL(blob);
    setBlobUrl(url);
    return () => URL.revokeObjectURL(url);
  }, [visual.svg]);

  const downloadSvg = () => {
    const blob = new Blob([visual.svg], { type: 'image/svg+xml;charset=utf-8' });
    triggerDownload(blob, `${visual.title.toLowerCase().replace(/[^a-z0-9]+/g, '_') || 'ria_visual'}.svg`);
  };

  const downloadPng = () => {
    if (!blobUrl) return;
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
            triggerDownload(pngBlob, `${visual.title.toLowerCase().replace(/[^a-z0-9]+/g, '_') || 'ria_visual'}.png`);
          }
        }, 'image/png');
      }
    };
    img.src = blobUrl;
  };

  const copyCss = async () => {
    const css = visual.css || svgToCssSnippet(visual.title, visual.svg);
    try {
      await navigator.clipboard.writeText(css);
      setCopiedCss(true);
      setTimeout(() => setCopiedCss(false), 1600);
    } catch {
      // Ignore clipboard failures
    }
  };

  return (
    <div className="mt-3 rounded-lg border border-slate-200 dark:border-slate-700 bg-white dark:bg-slate-900 overflow-hidden w-full max-w-full sm:max-w-xl">
      {blobUrl && (
        <img
          src={blobUrl}
          alt={visual.title}
          className="w-full max-w-full h-auto block bg-slate-50 dark:bg-slate-950 object-contain"
        />
      )}
      <div className="px-3.5 py-2.5 flex flex-wrap items-center justify-between gap-2 border-t border-slate-200 dark:border-slate-800">
        <div className="min-w-0 flex-1">
          <div className="text-xs font-medium text-slate-900 dark:text-slate-100 truncate">{visual.title}</div>
          <div className="text-xs text-slate-500 dark:text-slate-400 truncate">{visual.description}</div>
        </div>
        <div className="flex items-center gap-1.5 shrink-0">
          <button
            type="button"
            onClick={downloadSvg}
            className="px-2.5 py-1 text-xs font-medium border border-slate-200 dark:border-slate-700 rounded-md hover:bg-slate-50 dark:hover:bg-slate-800 text-slate-700 dark:text-slate-200 whitespace-nowrap"
          >
            SVG
          </button>
          <button
            type="button"
            onClick={downloadPng}
            className="px-2.5 py-1 text-xs font-medium bg-slate-900 dark:bg-white text-white dark:text-slate-900 rounded-md hover:opacity-90 whitespace-nowrap"
          >
            PNG
          </button>
          <button
            type="button"
            onClick={copyCss}
            className="px-2.5 py-1 inline-flex items-center gap-1 text-xs font-medium border border-slate-200 dark:border-slate-700 rounded-md hover:bg-slate-50 dark:hover:bg-slate-800 text-slate-700 dark:text-slate-200 whitespace-nowrap"
          >
            {copiedCss ? <Check className="w-3 h-3 text-emerald-500" /> : <Copy className="w-3 h-3" />}
            {copiedCss ? 'Copied' : 'CSS'}
          </button>
        </div>
      </div>
    </div>
  );
}

export function ChatView({
  conversations,
  activeConversationId,
  messages,
  memories,
  mode,
  brainManifest,
  pictureSamples,
  downloadedModels,
  selectedModelKey,
  onSelectModelKey,
  onLoadLocalModel,
  onLoadLocalPictures,
  onGoToDownloads,
  isGuest = false,
  onSignIn,
  onLogout,
  onModeChange,
  onSelectConversation,
  onNewConversation,
  onDeleteConversation,
  onAppendMessages,
  onSaveMemoryFromChat,
  onSaveGeneratedFile,
  onSuggestTraining,
  onLearnLocally,
  onRecordUsage,
}: ChatViewProps) {
  const [input, setInput] = useState('');
  const [thinkingLevel, setThinkingLevel] = useState<ThinkingLevel>(() => {
    try {
      const saved = localStorage.getItem('ria_thinking_level');
      if (saved === 'minimal' || saved === 'low' || saved === 'medium' || saved === 'high') return saved;
    } catch {
      // Ignore storage errors
    }
    return 'medium';
  });
  const [webSearch, setWebSearch] = useState<boolean>(() => {
    try {
      return localStorage.getItem('ria_web_search') === 'true';
    } catch {
      return false;
    }
  });
  const [systemPrompt, setSystemPrompt] = useState('');
  const [showSystemDrawer, setShowSystemDrawer] = useState(false);
  const [showChatsDrawer, setShowChatsDrawer] = useState(false);
  const [showHeaderMenu, setShowHeaderMenu] = useState(false);
  const [visualMode, setVisualMode] = useState(false);
  const headerMenuRef = useRef<HTMLDivElement | null>(null);
  const [attachments, setAttachments] = useState<Attachment[]>([]);
  const [isSending, setIsSending] = useState(false);
  const [isRecording, setIsRecording] = useState(false);
  const [isTranscribing, setIsTranscribing] = useState(false);
  const [isGeneratingVisual, setIsGeneratingVisual] = useState(false);
  const [playingMsgId, setPlayingMsgId] = useState<string | null>(null);
  const [expandedThoughts, setExpandedThoughts] = useState<Record<string, boolean>>({});
  const [notice, setNotice] = useState<string | null>(null);
  const [savedNoticeId, setSavedNoticeId] = useState<string | null>(null);
  const [queuedNoticeId, setQueuedNoticeId] = useState<string | null>(null);
  const [feedbackMsgId, setFeedbackMsgId] = useState<string | null>(null);
  const [feedbackCorrection, setFeedbackCorrection] = useState('');
  const [submittingFeedback, setSubmittingFeedback] = useState(false);
  const [chatSearch, setChatSearch] = useState('');
  const [previewFileId, setPreviewFileId] = useState<string | null>(null);
  const [editingFile, setEditingFile] = useState<{ id: string; name: string; mimeType: string; content: string } | null>(null);
  const [wakingStatus, setWakingStatus] = useState<{
    message: string;
    pct: number;
    elapsedSec: number;
  } | null>(null);
  const abortControllerRef = useRef<AbortController | null>(null);
  const [streamingDraft, setStreamingDraft] = useState<{
    prompt: string;
    text: string;
    model: string;
  } | null>(null);
  const [dictationLang, setDictationLang] = useState<string>(() => {
    try {
      return localStorage.getItem('ria_dictation_lang') || 'auto';
    } catch {
      return 'auto';
    }
  });
  const [voiceAutoSend, setVoiceAutoSend] = useState<boolean>(() => {
    try {
      return localStorage.getItem('ria_voice_autosend') === 'true';
    } catch {
      return false;
    }
  });

  useEffect(() => {
    try {
      localStorage.setItem('ria_dictation_lang', dictationLang);
    } catch {
      // Ignore storage errors
    }
  }, [dictationLang]);

  useEffect(() => {
    try {
      localStorage.setItem('ria_voice_autosend', String(voiceAutoSend));
    } catch {
      // Ignore storage errors
    }
  }, [voiceAutoSend]);

  useEffect(() => {
    try {
      localStorage.setItem('ria_thinking_level', thinkingLevel);
    } catch {
      // Ignore storage errors
    }
  }, [thinkingLevel]);

  useEffect(() => {
    try {
      localStorage.setItem('ria_web_search', String(webSearch));
    } catch {
      // Ignore storage errors
    }
  }, [webSearch]);

  // Keep ria strictly on its own brain (clear any stale external assist selection)
  useEffect(() => {
    if (selectedModelKey.startsWith('ext:')) {
      onSelectModelKey('cloud:ria-core');
    }
  }, [selectedModelKey, onSelectModelKey]);

  useEffect(() => {
    if (!showHeaderMenu) return;
    const onPointerDown = (e: MouseEvent) => {
      if (headerMenuRef.current && !headerMenuRef.current.contains(e.target as Node)) {
        setShowHeaderMenu(false);
      }
    };
    const onKeyDown = (e: KeyboardEvent) => {
      if (e.key === 'Escape') setShowHeaderMenu(false);
    };
    document.addEventListener('mousedown', onPointerDown);
    document.addEventListener('keydown', onKeyDown);
    return () => {
      document.removeEventListener('mousedown', onPointerDown);
      document.removeEventListener('keydown', onKeyDown);
    };
  }, [showHeaderMenu]);

  const filteredConversations = chatSearch.trim()
    ? conversations.filter((c) =>
        c.title.toLowerCase().includes(chatSearch.trim().toLowerCase())
      )
    : conversations;

  const exportActiveConversation = (format: 'md' | 'json') => {
    if (messages.length === 0) return;
    const activeMeta = conversations.find((c) => c.id === activeConversationId);
    const title = activeMeta?.title || 'ria-conversation';
    const slug = title.toLowerCase().replace(/[^a-z0-9]+/g, '_').replace(/^_|_$/g, '') || 'ria_chat';
    if (format === 'json') {
      const payload = JSON.stringify(
        { title, exportedAt: new Date().toISOString(), messages },
        null,
        2
      );
      triggerDownload(new Blob([payload], { type: 'application/json' }), `${slug}.json`);
      return;
    }
    const lines = [
      `# ${title}`,
      `_Exported ${new Date().toLocaleString()}_`,
      '',
      ...messages.flatMap((m) => [
        `## ${m.role === 'user' ? 'You' : `ria (${m.model})`}`,
        '',
        m.content,
        '',
      ]),
    ];
    triggerDownload(new Blob([lines.join('\n')], { type: 'text/markdown' }), `${slug}.md`);
  };

  const localSelectedVersion = selectedModelKey.startsWith('local:')
    ? selectedModelKey.slice(6)
    : downloadedModels[0]?.version || null;
  const isUsingCloudBrain = mode === 'cloud' && !selectedModelKey.startsWith('local:');

  const activeLabel = isUsingCloudBrain
    ? brainManifest
      ? `Cloud Brain (v${brainManifest.version})`
      : 'Cloud Brain (ria-core)'
    : localSelectedVersion
      ? `ria-core v${localSelectedVersion} (Local)`
      : 'ria-core (Local)';

  const fileInputRef = useRef<HTMLInputElement | null>(null);
  const mediaRecorderRef = useRef<MediaRecorder | null>(null);
  const recognitionRef = useRef<SpeechRecognitionLike | null>(null);
  const dictationBaseRef = useRef('');
  const dictationFinalRef = useRef('');
  const latestTranscriptRef = useRef('');
  const voiceAutoSendRef = useRef(voiceAutoSend);
  const submitOverrideRef = useRef<((overrideText?: string) => void) | null>(null);
  voiceAutoSendRef.current = voiceAutoSend;
  const audioChunksRef = useRef<Blob[]>([]);
  const audioElRef = useRef<HTMLAudioElement | null>(null);
  const scrollEndRef = useRef<HTMLDivElement | null>(null);
  const queuedUnknownRef = useRef<Set<string>>(new Set());

  const stopDictation = (discardPendingEvents = false) => {
    const rec = recognitionRef.current;
    if (rec) {
      if (discardPendingEvents) {
        rec.onresult = null;
        rec.onerror = null;
        rec.onend = null;
      }
      try {
        if (discardPendingEvents) rec.abort();
        else rec.stop();
      } catch {
        // Ignore already-stopped recognition instances
      }
      recognitionRef.current = null;
    }
    dictationBaseRef.current = '';
    dictationFinalRef.current = '';
    setIsRecording(false);
  };

  useEffect(() => {
    return () => {
      stopDictation(true);
      const mr = mediaRecorderRef.current;
      if (mr && mr.state !== 'inactive') {
        try {
          mr.stop();
        } catch {
          // Ignore already-stopped MediaRecorder
        }
      }
      mediaRecorderRef.current = null;
    };
  }, []);

  useEffect(() => {
    scrollEndRef.current?.scrollIntoView({ behavior: 'smooth' });
  }, [messages.length, isSending, streamingDraft?.text]);

  const handleFileChange = async (e: React.ChangeEvent<HTMLInputElement>) => {
    const files = Array.from(e.target.files || []);
    if (files.length === 0) return;

    const added: Attachment[] = [];
    for (const file of files.slice(0, 5 - attachments.length)) {
      if (file.size > 10 * 1024 * 1024) {
        setNotice(`"${file.name}" exceeds the 10 MB inline limit.`);
        continue;
      }
      const mime = file.type || 'application/octet-stream';
      const isImage = mime.startsWith('image/');
      const isAudio = mime.startsWith('audio/');
      const isPdf = mime === 'application/pdf' || /\.pdf$/i.test(file.name);
      const isDoc = mime === 'application/msword' || /\.doc$/i.test(file.name);
      const isText =
        mime.startsWith('text/') ||
        isDoc ||
        /\.(md|csv|json|js|ts|tsx|jsx|py|html|htm|css|sql|xml|yaml|yml|txt|log)$/i.test(file.name);

      const dataUrl = await new Promise<string>((resolve) => {
        const reader = new FileReader();
        reader.onload = () => resolve(String(reader.result || ''));
        reader.readAsDataURL(file);
      });
      const base64 = dataUrl.includes(',') ? dataUrl.split(',')[1] : '';
      let textContent: string | undefined;
      const isSvg = mime === 'image/svg+xml' || /\.svg$/i.test(file.name);
      if (isText || isSvg) {
        textContent = await file.text();
      }
      const imageAnalysis = isImage
        ? await analyzeImageInBrowser(dataUrl, mime, isSvg ? textContent : undefined).catch(() => undefined)
        : undefined;

      added.push({
        id: generateSafeId('att'),
        name: file.name,
        mimeType: mime,
        size: file.size,
        kind: isImage ? 'image' : isAudio ? 'audio' : isPdf ? 'document' : 'text',
        dataBase64: base64,
        textContent: textContent?.slice(0, 35000),
        previewUrl: isImage ? dataUrl : undefined,
        imageAnalysis,
      });
    }
    setAttachments((prev) => [...prev, ...added]);
    if (fileInputRef.current) fileInputRef.current.value = '';
  };

  const toggleRecording = async () => {
    if (isRecording) {
      if (recognitionRef.current) {
        stopDictation(false);
      } else {
        const mr = mediaRecorderRef.current;
        if (mr && mr.state !== 'inactive') {
          try {
            mr.stop();
          } catch {
            // Ignore already-stopped MediaRecorder
          }
        }
        mediaRecorderRef.current = null;
        setIsRecording(false);
      }
      return;
    }
    setNotice(null);

    // Prefer native browser Web Speech API for instant real-time voice-to-text dictation
    const SpeechRecognition = getSpeechRecognitionCtor();
    if (SpeechRecognition) {
      try {
        const recognition = new SpeechRecognition();
        recognition.continuous = true;
        recognition.interimResults = true;
        recognition.lang = dictationLang === 'auto' ? (navigator.language || 'en-US') : dictationLang;
        dictationBaseRef.current = input;
        dictationFinalRef.current = '';
        latestTranscriptRef.current = input;

        recognition.onresult = (event: SpeechRecognitionEventLike) => {
          let finalChunk = '';
          let interimChunk = '';
          for (let i = event.resultIndex; i < event.results.length; i++) {
            const result = event.results[i];
            const transcript = result[0]?.transcript || '';
            if (result.isFinal) {
              finalChunk += `${transcript} `;
            } else {
              interimChunk += transcript;
            }
          }
          if (finalChunk) {
            dictationFinalRef.current = joinTranscript(dictationFinalRef.current, finalChunk);
          }
          const combined = joinTranscript(dictationFinalRef.current, interimChunk);
          const merged = joinTranscript(dictationBaseRef.current, combined);
          latestTranscriptRef.current = merged;
          setInput(merged);
        };

        recognition.onerror = (event: SpeechRecognitionErrorEventLike) => {
          if (event.error === 'not-allowed' || event.error === 'service-not-allowed') {
            setNotice('Microphone permission was denied. Allow mic access in your browser to dictate.');
          } else if (event.error === 'audio-capture') {
            setNotice('No microphone was detected on this device.');
          } else if (event.error === 'network') {
            setNotice('Voice dictation hit a network error. Check your connection or type your message.');
          } else if (event.error !== 'no-speech' && event.error !== 'aborted') {
            setNotice(`Voice dictation stopped (${event.error}).`);
          }
          if (event.error !== 'no-speech') {
            stopDictation(true);
          }
        };

        recognition.onend = () => {
          if (recognitionRef.current === recognition) {
            const spoken = latestTranscriptRef.current.trim();
            const capturedNewSpeech = Boolean(dictationFinalRef.current.trim() || (spoken && spoken !== dictationBaseRef.current.trim()));
            recognitionRef.current = null;
            dictationBaseRef.current = '';
            dictationFinalRef.current = '';
            latestTranscriptRef.current = '';
            setIsRecording(false);
            if (voiceAutoSendRef.current && capturedNewSpeech && spoken) {
              setTimeout(() => submitOverrideRef.current?.(spoken), 60);
            }
          }
        };

        recognitionRef.current = recognition;
        setIsRecording(true);
        recognition.start();
        return;
      } catch {
        stopDictation(true);
        // Fall through to MediaRecorder fallback below
      }
    }

    try {
      const stream = await navigator.mediaDevices.getUserMedia({ audio: true });
      const recorder = new MediaRecorder(stream);
      audioChunksRef.current = [];
      recorder.ondataavailable = (ev) => {
        if (ev.data.size > 0) audioChunksRef.current.push(ev.data);
      };
      recorder.onstop = async () => {
        stream.getTracks().forEach((t) => t.stop());
        const blob = new Blob(audioChunksRef.current, { type: recorder.mimeType || 'audio/webm' });
        if (blob.size < 200) return;

        const base64 = await new Promise<string>((resolve) => {
          const reader = new FileReader();
          reader.onload = () => {
            const s = String(reader.result || '');
            resolve(s.includes(',') ? s.split(',')[1] : '');
          };
          reader.readAsDataURL(blob);
        });

        if (mode === 'cloud' && navigator.onLine) {
          setIsTranscribing(true);
          try {
            const res = await fetch('/api/ria/transcribe', {
              method: 'POST',
              headers: { 'Content-Type': 'application/json' },
              body: JSON.stringify({ audioBase64: base64, mimeType: blob.type || 'audio/webm' }),
            });
            const data = (await res.json()) as {
              text?: string;
              error?: string;
              model?: string;
              tokens?: { input: number; output: number; thinking: number; total: number };
              costUsd?: number;
              latencyMs?: number;
            };
            if (!res.ok) throw new Error(data.error || 'Transcription failed');
            if (data.text) {
              setInput((prev) => (prev ? `${prev} ${data.text}` : data.text || ''));
            }
            if (data.tokens) {
              await onRecordUsage({
                source: 'audio',
                model: data.model || 'gemini-3.5-transcribe',
                inputTokens: data.tokens.input,
                outputTokens: data.tokens.output,
                thinkingTokens: data.tokens.thinking,
                totalTokens: data.tokens.total,
                costUsd: data.costUsd || 0,
                latencyMs: data.latencyMs || 0,
                status: 'ok',
              });
            }
          } catch (err) {
            setNotice(err instanceof Error ? err.message : 'Audio transcription failed.');
          } finally {
            setIsTranscribing(false);
          }
        } else {
          setAttachments((prev) => [
            ...prev,
            {
              id: generateSafeId('att'),
              name: `recording_${Date.now()}.webm`,
              mimeType: blob.type || 'audio/webm',
              size: blob.size,
              kind: 'audio',
              dataBase64: base64,
            },
          ]);
          setNotice('Audio attached locally. Switch to Cloud mode to transcribe speech.');
        }
      };
      mediaRecorderRef.current = recorder;
      recorder.start();
      setIsRecording(true);
    } catch {
      setNotice('Microphone permission was denied or is unavailable in this browser.');
    }
  };

  const handleSpeak = async (msg: MessageItem) => {
    if (playingMsgId === msg.id) {
      audioElRef.current?.pause();
      window.speechSynthesis?.cancel();
      setPlayingMsgId(null);
      return;
    }
    setPlayingMsgId(msg.id);

    const plainText = msg.content.replace(/```[\s\S]*?```/g, ' [code block] ').slice(0, 1800);

    if (mode === 'cloud' && navigator.onLine) {
      try {
        const res = await fetch('/api/ria/tts', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ text: plainText, voice: 'Kore' }),
        });
        const data = (await res.json()) as {
          audioDataUrl?: string;
          error?: string;
          tokens?: { input: number; output: number; thinking: number; total: number };
          costUsd?: number;
          latencyMs?: number;
        };
        if (!res.ok || !data.audioDataUrl) throw new Error(data.error || 'TTS failed');
        const audio = new Audio(data.audioDataUrl);
        audioElRef.current = audio;
        audio.onended = () => setPlayingMsgId(null);
        await audio.play();
        if (data.tokens) {
          await onRecordUsage({
            source: 'audio',
            model: 'gemini-3.8-flash-lite-tts',
            inputTokens: data.tokens.input,
            outputTokens: data.tokens.output,
            thinkingTokens: 0,
            totalTokens: data.tokens.total,
            costUsd: data.costUsd || 0,
            latencyMs: data.latencyMs || 0,
            status: 'ok',
          });
        }
        return;
      } catch {
        // fallback cleanly to browser Web Speech API
      }
    }

    if ('speechSynthesis' in window) {
      window.speechSynthesis.cancel();
      const utter = new SpeechSynthesisUtterance(plainText);
      utter.onend = () => setPlayingMsgId(null);
      utter.onerror = () => setPlayingMsgId(null);
      window.speechSynthesis.speak(utter);
    } else {
      setPlayingMsgId(null);
      setNotice('Audio synthesis is unavailable in this browser.');
    }
  };

  const handleGenerateVisual = async (overridePrompt?: string) => {
    const prompt = (overridePrompt ?? input).trim();
    if (!prompt || isGeneratingVisual) {
      setVisualMode((v) => !v);
      setNotice(null);
      return;
    }
    setNotice(null);
    setVisualMode(false);
    setIsGeneratingVisual(true);
    const convId = activeConversationId || generateSafeId('conv');
    const activeModelName =
      localSelectedVersion && !isUsingCloudBrain
        ? `ria-core-v${localSelectedVersion}`
        : brainManifest
          ? `ria-core-v${brainManifest.version}`
          : 'ria-core-cloud';
    const userMsg: MessageItem = {
      id: generateSafeId('msg'),
      conversationId: convId,
      role: 'user',
      content: `Create visual: ${prompt}`,
      model: activeModelName,
      mode: mode === 'local' ? 'local' : 'cloud',
      tokens: { input: estimateTokenCount(prompt), output: 0, thinking: 0, total: estimateTokenCount(prompt) },
      costUsd: 0,
      latencyMs: 0,
      createdAt: Date.now(),
    };
    setInput('');

    try {
      const started = performance.now();
      const localPics =
        mode === 'local' && localSelectedVersion
          ? await onLoadLocalPictures(localSelectedVersion)
          : [];
      const pool = localPics.length > 0 ? localPics : pictureSamples;
      const matched = matchTrainedPicture(prompt, pool);
      const svg = matched || synthesizeProceduralSvg(prompt);
      const latencyMs = Math.max(2, Math.round(performance.now() - started));
      const text = matched
        ? `Found trained visual **${svg.title}**. Download it as SVG, PNG, or copy its CSS below.`
        : `Created vector visual **${svg.title}** directly with ria-core. Download it as SVG, PNG, or copy its CSS below.`;
      const outputTokens = estimateTokenCount(text);
      const assistantMsg: MessageItem = {
        id: generateSafeId('msg'),
        conversationId: convId,
        role: 'assistant',
        content: text,
        model: activeModelName,
        mode: mode === 'local' ? 'local' : 'cloud',
        thinkingSummary: matched
          ? `Matched trained picture "${matched.title}" from ${localPics.length > 0 ? 'offline IndexedDB bundle' : 'cloud picture collection'}.`
          : `No trained picture matched; synthesized procedural SVG fallback natively using ria-core.`,
        visualSvg: svg,
        tokens: {
          input: userMsg.tokens.input,
          output: outputTokens,
          thinking: 8,
          total: userMsg.tokens.input + outputTokens + 8,
        },
        costUsd: 0,
        latencyMs,
        createdAt: Date.now() + 1,
      };
      await onAppendMessages(convId, [userMsg, assistantMsg], prompt.slice(0, 48), activeModelName, thinkingLevel);
      await onSaveGeneratedFile({
        id: generateSafeId('file'),
        name: `${(svg.title || 'ria_visual').toLowerCase().replace(/[^a-z0-9]+/g, '_')}.svg`,
        mimeType: 'image/svg+xml',
        content: svg.svg,
        createdAt: Date.now(),
      });
      await onRecordUsage({
        source: 'image',
        model: activeModelName,
        inputTokens: assistantMsg.tokens.input,
        outputTokens: assistantMsg.tokens.output,
        thinkingTokens: assistantMsg.tokens.thinking,
        totalTokens: assistantMsg.tokens.total,
        costUsd: 0,
        latencyMs,
        status: 'ok',
      });
    } catch (err) {
      setNotice(err instanceof Error ? err.message : 'Failed to create visual.');
    } finally {
      setIsGeneratingVisual(false);
    }
  };

  const handleSubmit = async (e?: React.FormEvent, overrideText?: string) => {
    e?.preventDefault();
    const trimmed = (overrideText ?? input).trim();
    if ((!trimmed && attachments.length === 0) || isSending) return;
    if (visualMode && trimmed && attachments.length === 0) {
      await handleGenerateVisual(trimmed);
      return;
    }

    if (recognitionRef.current) {
      stopDictation(true);
    }
    setNotice(null);
    setIsSending(true);
    const convId = activeConversationId || generateSafeId('conv');
    const currentAttachments = [...attachments];
    setInput('');
    setAttachments([]);

    const historyPayload = messages.slice(-24).map((m) => ({
      role: m.role,
      content: m.content.slice(0, 6000),
    }));

    const memoryPayload = memories.slice(0, 12).map((m) => ({
      title: m.title,
      content: m.content.slice(0, 1200),
    }));

    const runCloudBrain = mode === 'cloud' && !selectedModelKey.startsWith('local:') && navigator.onLine;
    const runLocalModel = !runCloudBrain;
    const activeModelName = runCloudBrain
      ? brainManifest
        ? `ria-core-v${brainManifest.version}`
        : 'ria-core-cloud'
      : localSelectedVersion
        ? `ria-core-v${localSelectedVersion}`
        : 'ria-core-local';

    const userMsg: MessageItem = {
      id: generateSafeId('msg'),
      conversationId: convId,
      role: 'user',
      content: trimmed || `Analyze ${currentAttachments.length} attached file(s).`,
      model: activeModelName,
      mode: runLocalModel ? 'local' : 'cloud',
      attachments: currentAttachments.map((a) => ({ name: a.name, mimeType: a.mimeType, kind: a.kind, size: a.size })),
      tokens: { input: estimateTokenCount(trimmed || 'attachment'), output: 0, thinking: 0, total: estimateTokenCount(trimmed || 'attachment') },
      costUsd: 0,
      latencyMs: 0,
      createdAt: Date.now(),
    };

    try {
      // 1. Lightweight Cloud Brain (SSE token-by-token streaming with wake-up auto-retry & Stop support)
      if (runCloudBrain) {
        const controller = new AbortController();
        abortControllerRef.current = controller;
        setWakingStatus(null);
        setStreamingDraft({ prompt: userMsg.content, text: '', model: activeModelName });

        const bodyJson = JSON.stringify({
          message: userMsg.content,
          history: historyPayload,
          memories: memoryPayload,
          thinkingLevel,
          webSearch,
          stream: true,
          attachments: currentAttachments.map((a) => ({
            name: a.name,
            mimeType: a.mimeType,
            size: a.size,
            kind: a.kind,
            textContent: a.textContent,
            imageAnalysis: a.imageAnalysis,
          })),
        });

        let res: Response | null = null;
        const maxAttempts = 7;
        const wakeStartAt = Date.now();
        let wakeTickTimer: number | null = null;
        const startWakeTimer = () => {
          if (wakeTickTimer !== null) return;
          wakeTickTimer = window.setInterval(() => {
            const elapsedMs = Date.now() - wakeStartAt;
            const pct = Math.min(96, Math.round(6 + (elapsedMs / 52_000) * 90));
            setWakingStatus((prev) =>
              prev
                ? { ...prev, pct, elapsedSec: Math.round(elapsedMs / 1000) }
                : {
                    message: 'Waking up Cloud Brain server (~50s cold start)...',
                    pct,
                    elapsedSec: Math.round(elapsedMs / 1000),
                  }
            );
          }, 300);
        };
        const slowPromptTimer = window.setTimeout(() => {
          if (!controller.signal.aborted) {
            setWakingStatus({
              message: 'Connecting to Cloud Brain server...',
              pct: 8,
              elapsedSec: 2,
            });
            startWakeTimer();
          }
        }, 2000);

        try {
          for (let attempt = 1; attempt <= maxAttempts; attempt++) {
            try {
              res = await fetch('/api/brain/chat', {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: bodyJson,
                signal: controller.signal,
              });
              if (
                attempt < maxAttempts &&
                (res.status === 502 || res.status === 503 || res.status === 504)
              ) {
                startWakeTimer();
                const elapsedMs = Date.now() - wakeStartAt;
                setWakingStatus({
                  message: `Cloud Brain waking up (retry ${attempt + 1}/${maxAttempts})...`,
                  pct: Math.min(96, Math.round(6 + (elapsedMs / 52_000) * 90)),
                  elapsedSec: Math.round(elapsedMs / 1000),
                });
                await new Promise((resolve) => setTimeout(resolve, 7500));
                if (controller.signal.aborted) break;
                continue;
              }
              break;
            } catch (fetchErr) {
              if (controller.signal.aborted) throw fetchErr;
              if (attempt < maxAttempts) {
                startWakeTimer();
                const elapsedMs = Date.now() - wakeStartAt;
                setWakingStatus({
                  message: `Reconnecting to Cloud Brain (${attempt + 1}/${maxAttempts})...`,
                  pct: Math.min(96, Math.round(6 + (elapsedMs / 52_000) * 90)),
                  elapsedSec: Math.round(elapsedMs / 1000),
                });
                await new Promise((resolve) => setTimeout(resolve, 7500));
                continue;
              }
              throw fetchErr;
            }
          }
        } finally {
          window.clearTimeout(slowPromptTimer);
          if (wakeTickTimer !== null) window.clearInterval(wakeTickTimer);
          setWakingStatus(null);
        }
        if (!res) throw new Error('Request cancelled.');

        type CloudBrainResp = {
          text?: string;
          model?: string;
          thinkingSummary?: string;
          citations?: Array<{ url: string; title?: string }>;
          visualSvg?: { title: string; svg: string; description: string; css?: string };
          generatedFiles?: Array<{ id?: string; name: string; mimeType: string; content: string; createdAt?: number }>;
          confidence?: number;
          isUnknown?: boolean;
          strategy?: string;
          tokens?: { input: number; output: number; thinking: number; total: number };
          latencyMs?: number;
          error?: string;
        };

        if (!res.ok) {
          const errBody = (await res.json().catch(() => ({}))) as { error?: string };
          const wakeHint = res.status === 502 || res.status === 503 || res.status === 504
            ? ' The backend may still be waking up (~50s on Render Free) — please retry in a moment.'
            : '';
          throw new Error((errBody.error || `Cloud brain failed (HTTP ${res.status})`) + wakeHint);
        }

        let data: CloudBrainResp = {};
        let streamedText = '';
        const ctype = res.headers.get('content-type') || '';
        if (ctype.includes('text/event-stream') && res.body) {
          const reader = res.body.getReader();
          const decoder = new TextDecoder();
          let buffer = '';
          try {
            while (true) {
              const { done, value } = await reader.read();
              if (done) break;
              buffer += decoder.decode(value, { stream: true });
              const blocks = buffer.split('\n\n');
              buffer = blocks.pop() || '';
              for (const block of blocks) {
                const line = block
                  .split('\n')
                  .find((l) => l.startsWith('data:'));
                if (!line) continue;
                const rawJson = line.slice(5).trim();
                if (!rawJson) continue;
                try {
                  const evt = JSON.parse(rawJson) as CloudBrainResp & { type?: string };
                  if (evt.type === 'delta' && evt.text) {
                    streamedText += evt.text;
                    setStreamingDraft({ prompt: userMsg.content, text: streamedText, model: activeModelName });
                  } else if (evt.type === 'done') {
                    data = evt;
                  }
                } catch {
                  // Skip malformed SSE frame
                }
              }
            }
          } catch (readErr) {
            if (!controller.signal.aborted) throw readErr;
            if (streamedText.trim()) {
              data.text = `${streamedText}\n\n*(Stopped)*`;
            } else {
              throw readErr;
            }
          }
          if (!data.text && streamedText) data.text = streamedText;
        } else {
          data = (await res.json()) as CloudBrainResp;
        }

        abortControllerRef.current = null;
        setStreamingDraft(null);
        const cloudFiles: GeneratedFile[] = (data.generatedFiles || []).map((f) => ({
          id: f.id || generateSafeId('file'),
          name: f.name,
          mimeType: f.mimeType,
          content: f.content,
          createdAt: f.createdAt || Date.now(),
        }));
        for (const f of cloudFiles) {
          await onSaveGeneratedFile(f);
        }
        const assistantMsg: MessageItem = {
          id: generateSafeId('msg'),
          conversationId: convId,
          role: 'assistant',
          content: data.text || '',
          model: data.model || activeModelName,
          mode: 'cloud',
          thinkingSummary: data.thinkingSummary,
          citations: data.citations && data.citations.length > 0 ? data.citations : undefined,
          visualSvg: data.visualSvg,
          generatedFiles: cloudFiles.length > 0 ? cloudFiles : undefined,
          tokens: data.tokens || { input: userMsg.tokens.input, output: 10, thinking: 0, total: userMsg.tokens.input + 10 },
          costUsd: 0,
          latencyMs: data.latencyMs || 0,
          createdAt: Date.now() + 1,
        };
        await onAppendMessages(convId, [userMsg, assistantMsg], userMsg.content.slice(0, 48), assistantMsg.model, thinkingLevel);
        // Silent auto-learning is enabled by default for signed-in users (hidden from UI; guests stay ephemeral)
        if (!isGuest) {
          if (data.isUnknown) {
            const key = userMsg.content.trim().toLowerCase().slice(0, 160);
            if (key && !queuedUnknownRef.current.has(key)) {
              queuedUnknownRef.current.add(key);
              void onSuggestTraining(userMsg.content, assistantMsg.content, 'unknown').catch(() => {});
            }
          } else {
            await onLearnLocally(userMsg.content, assistantMsg.content).catch(() => {});
          }
        }
        await onRecordUsage({
          source: 'chat',
          model: assistantMsg.model,
          inputTokens: assistantMsg.tokens.input,
          outputTokens: assistantMsg.tokens.output,
          thinkingTokens: assistantMsg.tokens.thinking,
          totalTokens: assistantMsg.tokens.total,
          costUsd: 0,
          latencyMs: assistantMsg.latencyMs,
          status: 'ok',
        });
        return;
      }

      // 2. Downloaded local IndexedDB model (lazy-loaded on demand, smooth progressive token reveal)
      if (runLocalModel) {
        const loadedBrain = localSelectedVersion ? await onLoadLocalModel(localSelectedVersion) : null;
        const localPics = localSelectedVersion ? await onLoadLocalPictures(localSelectedVersion) : [];
        const res = await inferWithRiaBrain(
          loadedBrain,
          userMsg.content,
          memories,
          currentAttachments,
          historyPayload,
          localPics.length > 0 ? localPics : pictureSamples,
          { thinkingLevel }
        );
        const tokensOut = res.text.match(/\S+\s*|\n+/g) || [res.text];
        if (tokensOut.length > 4) {
          let shown = '';
          const step = tokensOut.length > 140 ? 6 : 3;
          for (let i = 0; i < tokensOut.length; i += step) {
            shown += tokensOut.slice(i, i + step).join('');
            setStreamingDraft({ prompt: userMsg.content, text: shown, model: res.model });
            await new Promise((resolve) => setTimeout(resolve, 14));
          }
        }
        setStreamingDraft(null);
        const assistantMsg: MessageItem = {
          id: generateSafeId('msg'),
          conversationId: convId,
          role: 'assistant',
          content: res.text,
          model: res.model,
          mode: 'local',
          thinkingSummary: res.thinkingSummary,
          generatedFiles: res.generatedFiles,
          visualSvg: res.visualSvg,
          tokens: res.tokens,
          costUsd: 0,
          latencyMs: res.latencyMs,
          createdAt: Date.now() + 1,
        };
        for (const f of res.generatedFiles) {
          await onSaveGeneratedFile(f);
        }
        await onAppendMessages(convId, [userMsg, assistantMsg], userMsg.content.slice(0, 48), res.model, thinkingLevel);
        // Silent auto-learning is enabled by default for signed-in users (hidden from UI; guests stay ephemeral)
        if (!isGuest) {
          if (res.isUnknown) {
            const key = userMsg.content.trim().toLowerCase().slice(0, 160);
            if (key && !queuedUnknownRef.current.has(key)) {
              queuedUnknownRef.current.add(key);
              void onSuggestTraining(userMsg.content, res.text, 'unknown').catch(() => {});
            }
          } else {
            await onLearnLocally(userMsg.content, res.text).catch(() => {});
          }
        }
        await onRecordUsage({
          source: 'local',
          model: res.model,
          inputTokens: res.tokens.input,
          outputTokens: res.tokens.output,
          thinkingTokens: res.tokens.thinking,
          totalTokens: res.tokens.total,
          costUsd: 0,
          latencyMs: res.latencyMs,
          status: 'ok',
        });
        return;
      }

      // 3. Optional External Web Assist (Gemini)
      // No external Gemini assist fallback — ria strictly uses its own Cloud Brain or local Offline model.
      throw new Error('Could not reach ria Cloud Brain. Switch to Offline mode or retry in a moment.');
    } catch (err) {
      if (abortControllerRef.current?.signal.aborted) {
        setNotice('Generation stopped.');
      } else {
        const errText = err instanceof Error ? err.message : 'Unable to reach ria backend.';
        setNotice(errText);
        await onRecordUsage({
          source: 'chat',
          model: activeModelName,
          inputTokens: userMsg.tokens.input,
          outputTokens: 0,
          thinkingTokens: 0,
          totalTokens: userMsg.tokens.input,
          costUsd: 0,
          latencyMs: 0,
          status: 'error',
        });
      }
    } finally {
      abortControllerRef.current = null;
      setWakingStatus(null);
      setStreamingDraft(null);
      setIsSending(false);
    }
  };
  submitOverrideRef.current = (txt?: string) => {
    void handleSubmit(undefined, txt);
  };

  return (
    <div className="flex flex-1 min-h-0">
      {/* Conversations Overlay Drawer (opened from vertical 3-dot menu) */}
      {showChatsDrawer && (
        <div className="fixed inset-0 z-40 flex">
          <div className="w-72 bg-white dark:bg-[#0F1623] border-r border-slate-200 dark:border-slate-800 flex flex-col shadow-xl">
            <div className="p-3 border-b border-slate-200 dark:border-slate-800 flex items-center justify-between gap-2">
              <span className="text-sm font-semibold text-slate-900 dark:text-white">Chats ({conversations.length})</span>
              <button
                type="button"
                onClick={() => setShowChatsDrawer(false)}
                className="p-1 rounded hover:bg-slate-100 dark:hover:bg-slate-800"
              >
                <X className="w-4 h-4" />
              </button>
            </div>
            <div className="p-3 border-b border-slate-200 dark:border-slate-800 space-y-2">
              <button
                type="button"
                onClick={() => {
                  onNewConversation();
                  setShowChatsDrawer(false);
                }}
                className="w-full h-9 px-3 flex items-center justify-center gap-2 text-xs font-medium bg-blue-600 hover:bg-blue-700 text-white rounded-lg"
              >
                <Plus className="w-3.5 h-3.5" />
                New chat
              </button>
              <div className="relative">
                <Search className="w-3.5 h-3.5 absolute left-2.5 top-1/2 -translate-y-1/2 text-slate-400" />
                <input
                  value={chatSearch}
                  onChange={(e) => setChatSearch(e.target.value)}
                  placeholder="Search chats..."
                  className="w-full h-8 pl-8 pr-2.5 text-xs bg-slate-50 dark:bg-slate-900 border border-slate-200 dark:border-slate-700 rounded-md text-slate-900 dark:text-slate-100"
                />
              </div>
            </div>
            <div className="flex-1 overflow-y-auto p-2 space-y-1">
              {filteredConversations.length === 0 ? (
                <p className="px-2 py-4 text-xs text-slate-500">
                  {chatSearch.trim()
                    ? 'No matching chats.'
                    : isGuest
                      ? 'Guest chats are temporary and disappear when you close this browser or app.'
                      : 'No saved chats yet.'}
                </p>
              ) : (
                filteredConversations.map((c) => (
                  <div
                    key={c.id}
                    onClick={() => {
                      onSelectConversation(c.id);
                      setShowChatsDrawer(false);
                    }}
                    className={`flex items-center justify-between gap-2 px-2.5 py-2 rounded-lg text-xs cursor-pointer ${
                      c.id === activeConversationId
                        ? 'bg-slate-100 dark:bg-slate-800 text-slate-900 dark:text-white font-medium'
                        : 'text-slate-600 dark:text-slate-400 hover:bg-slate-50 dark:hover:bg-slate-800/50'
                    }`}
                  >
                    <div className="min-w-0 flex-1">
                      <div className="truncate">{c.title}</div>
                      <div className="text-[11px] text-slate-400 tabular-nums">
                        {c.messageCount} msgs · {c.mode === 'local' ? 'Local' : 'Cloud'}
                      </div>
                    </div>
                    <button
                      type="button"
                      aria-label="Delete conversation"
                      onClick={(e) => {
                        e.stopPropagation();
                        onDeleteConversation(c.id);
                      }}
                      className="p-1 text-slate-400 hover:text-rose-500"
                    >
                      <Trash2 className="w-3.5 h-3.5" />
                    </button>
                  </div>
                ))
              )}
            </div>
          </div>
          <div className="flex-1 bg-slate-950/40" onClick={() => setShowChatsDrawer(false)} />
        </div>
      )}

      {/* Main Chat Pane */}
      <div className="flex-1 flex flex-col min-w-0 bg-[#F7F8FA] dark:bg-[#0B0F17]">
        {isGuest && (
          <div className="px-4 md:px-6 py-1.5 border-b border-amber-200 dark:border-amber-900/60 bg-amber-50 dark:bg-amber-950/30 flex items-center justify-between gap-3 text-xs text-amber-800 dark:text-amber-300">
            <span className="truncate">
              Guest Cloud Brain session — chats are not saved and clear when closed.
            </span>
            {onSignIn && (
              <button
                type="button"
                onClick={onSignIn}
                className="font-medium underline underline-offset-2 shrink-0 hover:opacity-80"
              >
                Sign in to save
              </button>
            )}
          </div>
        )}
        {/* Toolbar */}
        <div className="px-4 md:px-6 py-2.5 border-b border-slate-200 dark:border-slate-800 bg-white dark:bg-[#0F1623] flex items-center justify-between gap-2">
          <div className="flex items-center gap-2 min-w-0 flex-wrap">
            <div className="flex items-center p-0.5 rounded-lg bg-slate-100 dark:bg-slate-800">
              <button
                type="button"
                onClick={() => {
                  onModeChange('cloud');
                  if (selectedModelKey.startsWith('local:') && downloadedModels.length === 0) {
                    onSelectModelKey('cloud:ria-core');
                  }
                }}
                className={`px-3 py-1 text-xs font-medium rounded-md transition-colors whitespace-nowrap ${
                  mode === 'cloud'
                    ? 'bg-white dark:bg-slate-900 text-slate-900 dark:text-white shadow-xs'
                    : 'text-slate-600 dark:text-slate-400 hover:text-slate-900 dark:hover:text-white'
                }`}
              >
                Cloud Brain
              </button>
              <button
                type="button"
                onClick={() => {
                  onModeChange('local');
                  if (!selectedModelKey.startsWith('local:') && downloadedModels.length > 0) {
                    onSelectModelKey(`local:${downloadedModels[0].version}`);
                  }
                }}
                className={`px-3 py-1 text-xs font-medium rounded-md transition-colors whitespace-nowrap ${
                  mode === 'local'
                    ? 'bg-white dark:bg-slate-900 text-slate-900 dark:text-white shadow-xs'
                    : 'text-slate-600 dark:text-slate-400 hover:text-slate-900 dark:hover:text-white'
                }`}
              >
                Offline
              </button>
            </div>

            {mode === 'local' && downloadedModels.length === 0 && (
              <button
                type="button"
                onClick={onGoToDownloads}
                className="h-7 px-2.5 text-xs font-medium text-blue-600 dark:text-blue-400 border border-blue-200 dark:border-blue-800 rounded-md hover:bg-blue-50 dark:hover:bg-blue-950/40 whitespace-nowrap"
              >
                Download a model
              </button>
            )}

            {mode === 'cloud' && (
              <button
                type="button"
                onClick={() => setWebSearch((v) => !v)}
                className={`h-7 px-2.5 flex items-center gap-1.5 text-xs font-medium rounded-md border transition-colors whitespace-nowrap ${
                  webSearch
                    ? 'border-blue-600 bg-blue-50 dark:bg-blue-950/50 text-blue-700 dark:text-blue-300'
                    : 'border-slate-200 dark:border-slate-700 text-slate-600 dark:text-slate-400 hover:text-slate-900 dark:hover:text-white'
                }`}
                title="Search live with DuckDuckGo and Wikipedia (native, no external AI)"
              >
                <Globe className="w-3.5 h-3.5" />
                Web Search
              </button>
            )}
          </div>

          <div className="flex items-center gap-1.5 shrink-0">
            <button
              type="button"
              onClick={() => setShowSystemDrawer((v) => !v)}
              className="h-8 px-2.5 flex items-center gap-1.5 text-xs text-slate-600 dark:text-slate-400 hover:text-slate-900 dark:hover:text-white border border-slate-200 dark:border-slate-700 rounded-md whitespace-nowrap"
            >
              <Settings2 className="w-3.5 h-3.5" />
              <span className="hidden sm:inline">Instructions</span>
            </button>

            <div className="relative" ref={headerMenuRef}>
              <button
                type="button"
                aria-label="Chat options menu"
                aria-expanded={showHeaderMenu}
                onClick={() => setShowHeaderMenu((v) => !v)}
                className={`h-8 w-8 flex items-center justify-center rounded-md border transition-colors ${
                  showHeaderMenu
                    ? 'border-blue-500 bg-blue-50 dark:bg-blue-950/50 text-blue-600 dark:text-blue-400'
                    : 'border-slate-200 dark:border-slate-700 text-slate-600 dark:text-slate-300 hover:bg-slate-50 dark:hover:bg-slate-800'
                }`}
              >
                <MoreVertical className="w-4 h-4" />
              </button>

              {showHeaderMenu && (
                <div className="absolute right-0 mt-2 w-72 z-30 rounded-xl border border-slate-200 dark:border-slate-700 bg-white dark:bg-[#111827] shadow-xl p-2 space-y-2">
                  <div className="grid grid-cols-2 gap-1.5">
                    <button
                      type="button"
                      onClick={() => {
                        setShowHeaderMenu(false);
                        setShowChatsDrawer(true);
                      }}
                      className="h-8 px-2.5 flex items-center justify-center gap-1.5 text-xs font-medium border border-slate-200 dark:border-slate-700 rounded-lg text-slate-700 dark:text-slate-200 hover:bg-slate-50 dark:hover:bg-slate-800 whitespace-nowrap"
                    >
                      <MessageSquare className="w-3.5 h-3.5" />
                      Chats ({conversations.length})
                    </button>
                    <button
                      type="button"
                      onClick={() => {
                        setShowHeaderMenu(false);
                        onNewConversation();
                      }}
                      className="h-8 px-2.5 flex items-center justify-center gap-1.5 text-xs font-medium bg-blue-600 hover:bg-blue-700 text-white rounded-lg whitespace-nowrap"
                    >
                      <Plus className="w-3.5 h-3.5" />
                      New chat
                    </button>
                  </div>

                  <div className="border-t border-slate-100 dark:border-slate-800 pt-2 space-y-1.5">
                    <label className="block text-[11px] font-medium text-slate-500 px-0.5">
                      Model
                    </label>
                    <select
                      aria-label="Select model"
                      value={mode === 'local' && localSelectedVersion ? `local:${localSelectedVersion}` : selectedModelKey}
                      onChange={(e) => {
                        const val = e.target.value;
                        onSelectModelKey(val);
                        if (val.startsWith('local:')) {
                          onModeChange('local');
                        } else {
                          onModeChange('cloud');
                        }
                      }}
                      className="w-full h-8 px-2 text-xs bg-slate-50 dark:bg-slate-900 border border-slate-200 dark:border-slate-700 rounded-lg text-slate-800 dark:text-slate-100"
                    >
                      <option value="cloud:ria-core">
                        {brainManifest ? `Cloud Brain (ria-core v${brainManifest.version})` : 'Cloud Brain (ria-core)'}
                      </option>
                      {downloadedModels.length > 0 && (
                        <optgroup label="Downloaded (Offline IndexedDB)">
                          {downloadedModels.map((dm) => (
                            <option key={dm.version} value={`local:${dm.version}`}>
                              ria-core v{dm.version} (Local)
                            </option>
                          ))}
                        </optgroup>
                      )}
                    </select>
                  </div>

                  <div className="space-y-1.5">
                    <label className="block text-[11px] font-medium text-slate-500 px-0.5">
                      Thinking level
                    </label>
                    <select
                      aria-label="Thinking depth"
                      value={thinkingLevel}
                      onChange={(e) => setThinkingLevel(e.target.value as ThinkingLevel)}
                      className="w-full h-8 px-2 text-xs bg-slate-50 dark:bg-slate-900 border border-slate-200 dark:border-slate-700 rounded-lg text-slate-800 dark:text-slate-100"
                    >
                      <option value="minimal">Think: Minimal</option>
                      <option value="low">Think: Low</option>
                      <option value="medium">Think: Medium</option>
                      <option value="high">Think: High</option>
                    </select>
                  </div>

                  <div className="border-t border-slate-100 dark:border-slate-800 pt-2 space-y-1.5">
                    <div className="flex items-center justify-between text-[11px] font-medium text-slate-500 px-0.5">
                      <span>Export chat</span>
                      {messages.length > 0 && (
                        <span className="tabular-nums">{messages.length} turn{messages.length === 1 ? '' : 's'}</span>
                      )}
                    </div>
                    <div className="grid grid-cols-2 gap-1.5">
                      <button
                        type="button"
                        disabled={messages.length === 0}
                        onClick={() => {
                          setShowHeaderMenu(false);
                          exportActiveConversation('md');
                        }}
                        className="h-8 px-2 flex items-center justify-center gap-1.5 text-xs border border-slate-200 dark:border-slate-700 rounded-lg text-slate-700 dark:text-slate-200 hover:bg-slate-50 dark:hover:bg-slate-800 disabled:opacity-40 whitespace-nowrap"
                      >
                        <Download className="w-3.5 h-3.5" />
                        .md
                      </button>
                      <button
                        type="button"
                        disabled={messages.length === 0}
                        onClick={() => {
                          setShowHeaderMenu(false);
                          exportActiveConversation('json');
                        }}
                        className="h-8 px-2 flex items-center justify-center gap-1.5 text-xs border border-slate-200 dark:border-slate-700 rounded-lg text-slate-700 dark:text-slate-200 hover:bg-slate-50 dark:hover:bg-slate-800 disabled:opacity-40 whitespace-nowrap"
                      >
                        <Download className="w-3.5 h-3.5" />
                        .json
                      </button>
                    </div>
                  </div>

                  {onLogout && (
                    <div className="border-t border-slate-100 dark:border-slate-800 pt-2">
                      <button
                        type="button"
                        onClick={() => {
                          setShowHeaderMenu(false);
                          onLogout();
                        }}
                        className="w-full h-8 px-2.5 flex items-center justify-center gap-1.5 text-xs font-medium text-rose-600 dark:text-rose-400 border border-rose-200 dark:border-rose-900/60 hover:bg-rose-50 dark:hover:bg-rose-950/40 rounded-lg transition-colors whitespace-nowrap"
                      >
                        <LogOut className="w-3.5 h-3.5" />
                        {isGuest ? 'Exit guest mode' : 'Log out'}
                      </button>
                    </div>
                  )}
                </div>
              )}
            </div>
          </div>
        </div>

        {showSystemDrawer && (
          <div className="px-4 md:px-6 py-3 border-b border-slate-200 dark:border-slate-800 bg-slate-50 dark:bg-slate-900/60">
            <div className="max-w-3xl flex flex-col gap-1.5">
              <label className="text-xs font-medium text-slate-700 dark:text-slate-300">
                Custom system instruction ({memories.length} learned memories automatically included)
              </label>
              <textarea
                value={systemPrompt}
                onChange={(e) => setSystemPrompt(e.target.value)}
                rows={2}
                placeholder="Example: Respond concisely with TypeScript examples and always structure comparisons as tables."
                className="w-full px-3 py-2 text-xs bg-white dark:bg-slate-950 border border-slate-200 dark:border-slate-700 rounded-lg text-slate-900 dark:text-slate-100 focus:outline-none focus:ring-2 focus:ring-blue-500/40"
              />
            </div>
          </div>
        )}

        {/* Messages */}
        <div className="flex-1 overflow-y-auto px-4 md:px-6 py-6">
          <div className="max-w-3xl mx-auto space-y-6">
            {messages.length === 0 && (
              <div className="py-12 md:py-16 flex flex-col items-center text-center gap-5">
                <img
                  src={riaBrandIcon}
                  alt="ria mark"
                  referrerPolicy="no-referrer"
                  className="w-14 h-14 rounded-xl object-cover border border-slate-200 dark:border-slate-700"
                />
                <div className="space-y-1.5">
                  <h2 className="font-display text-2xl font-semibold text-slate-900 dark:text-white">
                    Ask ria anything
                  </h2>
                  <p className="text-sm text-slate-600 dark:text-slate-400 max-w-md">
                    {mode === 'local'
                      ? localSelectedVersion
                        ? `Offline mode using ${activeLabel} from IndexedDB. Remembers facts across turns in each chat.`
                        : 'No offline model downloaded yet. Visit Source & Offline to download ria-core, or switch to Cloud Brain.'
                      : `Running natively on ${activeLabel} with zero external AI assistance. Toggle Web Search above for live DuckDuckGo & Wikipedia lookups.`}
                  </p>
                </div>
                <div className="grid grid-cols-1 sm:grid-cols-2 gap-3 w-full max-w-xl text-left pt-2">
                  {[
                    'I am in the kitchen',
                    'Who are you and how are you trained?',
                    'Create a responsive HTML page saved as ria_page.html',
                    'Draw a flying fish over ocean waves at sunrise',
                  ].map((prompt) => (
                    <button
                      key={prompt}
                      type="button"
                      onClick={() => setInput(prompt)}
                      className="p-3.5 rounded-lg border border-slate-200 dark:border-slate-800 bg-white dark:bg-[#111827] hover:border-blue-400 dark:hover:border-blue-500 text-xs text-slate-700 dark:text-slate-300 leading-relaxed transition-colors text-left"
                    >
                      {prompt}
                    </button>
                  ))}
                </div>
              </div>
            )}

            {messages.map((msg, msgIdx) => (
              <div
                key={msg.id}
                className={`flex ${msg.role === 'user' ? 'justify-end' : 'justify-start'}`}
              >
                <div
                  className={`max-w-[88%] ${
                    msg.role === 'user'
                      ? 'bg-blue-600 text-white rounded-xl rounded-tr-sm px-4 py-3 text-sm'
                      : 'w-full text-slate-900 dark:text-slate-100'
                  }`}
                >
                  {msg.role === 'user' ? (
                    <div className="space-y-2">
                      {msg.attachments && msg.attachments.length > 0 && (
                        <div className="flex flex-wrap gap-2 text-xs text-blue-100">
                          {msg.attachments.map((att, i) => (
                            <span key={i} className="inline-flex items-center gap-1 underline decoration-blue-300/60">
                              <FileText className="w-3 h-3" />
                              {att.name}
                            </span>
                          ))}
                        </div>
                      )}
                      <div className="whitespace-pre-wrap leading-relaxed">{msg.content}</div>
                      <div className="flex justify-end pt-0.5">
                        <button
                          type="button"
                          onClick={() => {
                            setInput(msg.content);
                            setNotice('Loaded prompt into composer — edit and press Send.');
                          }}
                          className="inline-flex items-center gap-1 text-[11px] text-blue-100/80 hover:text-white transition-colors"
                          title="Edit and resend this message"
                        >
                          <Pencil className="w-3 h-3" />
                          Edit
                        </button>
                      </div>
                    </div>
                  ) : (
                    <div className="space-y-2.5">
                      <div className="flex items-center justify-between gap-2 text-xs text-slate-500 dark:text-slate-400">
                        <div className="flex items-center gap-2 tabular-nums">
                          <span className="font-medium text-slate-700 dark:text-slate-200">ria</span>
                          <span>·</span>
                          <span>{msg.model}</span>
                          <span>·</span>
                          <span>{msg.latencyMs} ms</span>
                          <span>·</span>
                          <span>{msg.tokens.total.toLocaleString()} tok</span>
                          {msg.costUsd > 0 && (
                            <>
                              <span>·</span>
                              <span>${msg.costUsd.toFixed(5)}</span>
                            </>
                          )}
                        </div>
                        <div className="flex items-center gap-1.5">
                          <button
                            type="button"
                            onClick={() => handleSpeak(msg)}
                            className="p-1 rounded hover:bg-slate-200 dark:hover:bg-slate-800 text-slate-500 hover:text-slate-900 dark:hover:text-white transition-colors"
                            title={playingMsgId === msg.id ? 'Stop audio' : 'Read aloud'}
                          >
                            {playingMsgId === msg.id ? <Square className="w-3.5 h-3.5" /> : <Volume2 className="w-3.5 h-3.5" />}
                          </button>
                          <button
                            type="button"
                            disabled={isSending}
                            onClick={() => {
                              const prevUser = [...messages.slice(0, msgIdx)].reverse().find((m) => m.role === 'user');
                              if (prevUser?.content) {
                                void handleSubmit(undefined, prevUser.content);
                              }
                            }}
                            className="p-1 rounded hover:bg-slate-200 dark:hover:bg-slate-800 text-slate-500 hover:text-blue-600 dark:hover:text-blue-400 transition-colors disabled:opacity-40"
                            title="Regenerate response"
                          >
                            <RotateCcw className="w-3.5 h-3.5" />
                          </button>
                          <button
                            type="button"
                            onClick={async () => {
                              try {
                                await onSaveMemoryFromChat(
                                  msg.content.slice(0, 60).replace(/[#*\n]/g, ' ').trim() || 'Saved note',
                                  msg.content.slice(0, 4000)
                                );
                                setSavedNoticeId(msg.id);
                                setTimeout(() => setSavedNoticeId(null), 1800);
                              } catch (err) {
                                setNotice(err instanceof Error ? err.message : 'Unable to save to memory.');
                              }
                            }}
                            className="p-1 rounded hover:bg-slate-200 dark:hover:bg-slate-800 text-slate-500 hover:text-slate-900 dark:hover:text-white transition-colors"
                            title="Save to ria memory"
                          >
                            <BookmarkPlus className="w-3.5 h-3.5" />
                          </button>
                          <button
                            type="button"
                            onClick={async () => {
                              const prevUser = [...messages.slice(0, msgIdx)].reverse().find((m) => m.role === 'user');
                              const promptText = prevUser?.content || 'Conversation example';
                              try {
                                await onSuggestTraining(promptText, msg.content, 'positive');
                                setQueuedNoticeId(msg.id);
                                setTimeout(() => setQueuedNoticeId(null), 2000);
                              } catch (err) {
                                setNotice(err instanceof Error ? err.message : 'Sign in to suggest examples for training.');
                              }
                            }}
                            className="p-1 rounded hover:bg-slate-200 dark:hover:bg-slate-800 text-slate-500 hover:text-emerald-600 dark:hover:text-emerald-400 transition-colors"
                            title="Helpful — suggest for training"
                          >
                            <ThumbsUp className="w-3.5 h-3.5" />
                          </button>
                          <button
                            type="button"
                            onClick={() => {
                              setFeedbackMsgId((curr) => (curr === msg.id ? null : msg.id));
                              setFeedbackCorrection('');
                            }}
                            className={`p-1 rounded hover:bg-slate-200 dark:hover:bg-slate-800 transition-colors ${
                              feedbackMsgId === msg.id
                                ? 'text-rose-600 dark:text-rose-400'
                                : 'text-slate-500 hover:text-rose-600 dark:hover:text-rose-400'
                            }`}
                            title="Report wrong answer / submit negative feedback to Admin"
                          >
                            <ThumbsDown className="w-3.5 h-3.5" />
                          </button>
                          {savedNoticeId === msg.id && (
                            <span className="text-[11px] text-emerald-600 dark:text-emerald-400 whitespace-nowrap">Saved</span>
                          )}
                          {queuedNoticeId === msg.id && (
                            <span className="text-[11px] text-blue-600 dark:text-blue-400 whitespace-nowrap">Sent to Admin</span>
                          )}
                        </div>
                      </div>

                      {feedbackMsgId === msg.id && (
                        <div className="p-3 rounded-lg border border-rose-200 dark:border-rose-900/60 bg-rose-50/70 dark:bg-rose-950/30 space-y-2">
                          <div className="text-xs font-medium text-rose-800 dark:text-rose-300">
                            Send negative feedback to Admin so ria can be corrected and retrained
                          </div>
                          <textarea
                            rows={2}
                            value={feedbackCorrection}
                            onChange={(e) => setFeedbackCorrection(e.target.value)}
                            placeholder="Optional: type what ria should have replied instead..."
                            className="w-full px-2.5 py-1.5 text-xs bg-white dark:bg-slate-950 border border-rose-200 dark:border-rose-800 rounded-md text-slate-900 dark:text-slate-100"
                          />
                          <div className="flex items-center justify-end gap-2">
                            <button
                              type="button"
                              onClick={() => setFeedbackMsgId(null)}
                              className="h-7 px-2.5 text-xs text-slate-600 dark:text-slate-300 hover:underline"
                            >
                              Cancel
                            </button>
                            <button
                              type="button"
                              disabled={submittingFeedback}
                              onClick={async () => {
                                const prevUser = [...messages.slice(0, msgIdx)].reverse().find((m) => m.role === 'user');
                                const promptText = prevUser?.content || 'Conversation example';
                                const submittedText = feedbackCorrection.trim()
                                  ? `${feedbackCorrection.trim()}\n\n[Previous model response: ${msg.content.slice(0, 600)}]`
                                  : msg.content;
                                setSubmittingFeedback(true);
                                try {
                                  await onSuggestTraining(promptText, submittedText, 'correction');
                                  setFeedbackMsgId(null);
                                  setFeedbackCorrection('');
                                  setQueuedNoticeId(msg.id);
                                  setTimeout(() => setQueuedNoticeId(null), 2400);
                                } catch (err) {
                                  setNotice(err instanceof Error ? err.message : 'Sign in to submit negative feedback.');
                                } finally {
                                  setSubmittingFeedback(false);
                                }
                              }}
                              className="h-7 px-3 text-xs font-medium bg-rose-600 hover:bg-rose-700 text-white rounded-md disabled:opacity-50"
                            >
                              {submittingFeedback ? 'Sending...' : 'Submit feedback'}
                            </button>
                          </div>
                        </div>
                      )}

                      {msg.thinkingSummary && (
                        <div className="border border-slate-200 dark:border-slate-800 rounded-lg bg-white dark:bg-[#111827] overflow-hidden">
                          <button
                            type="button"
                            onClick={() =>
                              setExpandedThoughts((prev) => ({ ...prev, [msg.id]: !prev[msg.id] }))
                            }
                            className="w-full px-3 py-2 flex items-center gap-1.5 text-xs text-slate-600 dark:text-slate-400 hover:text-slate-900 dark:hover:text-white"
                          >
                            {expandedThoughts[msg.id] ? (
                              <ChevronDown className="w-3.5 h-3.5" />
                            ) : (
                              <ChevronRight className="w-3.5 h-3.5" />
                            )}
                            Reasoning summary
                          </button>
                          {expandedThoughts[msg.id] && (
                            <div className="px-3 pb-3 text-xs text-slate-600 dark:text-slate-400 whitespace-pre-wrap border-t border-slate-100 dark:border-slate-800 pt-2">
                              {msg.thinkingSummary}
                            </div>
                          )}
                        </div>
                      )}

                      <div className="ria-prose bg-white dark:bg-[#111827] border border-slate-200 dark:border-slate-800 rounded-xl p-4 overflow-x-auto">
                        <ReactMarkdown
                          remarkPlugins={[remarkGfm]}
                          components={{
                            pre({ children }) {
                              const nodes = React.Children.toArray(children);
                              const codeEl = nodes.find((n): n is React.ReactElement<{ className?: string; children?: React.ReactNode }> =>
                                React.isValidElement(n)
                              );
                              if (!codeEl) {
                                return (
                                  <pre className="!my-3 !p-3 overflow-x-auto text-xs font-mono bg-slate-950 text-slate-100 rounded-lg leading-relaxed">
                                    {children}
                                  </pre>
                                );
                              }
                              const className = codeEl.props?.className || '';
                              const match = /language-([^\s]+)/.exec(className);
                              const rawCode = String(codeEl.props?.children ?? '').replace(/\n$/, '');
                              return <CodeBlock language={match?.[1] || 'code'} code={rawCode} />;
                            },
                          }}
                        >
                          {msg.content}
                        </ReactMarkdown>
                      </div>

                      {msg.visualSvg && <SvgPreviewCard visual={msg.visualSvg} />}

                      {msg.generatedFiles && msg.generatedFiles.length > 0 && (
                        <div className="space-y-2">
                          <div className="flex flex-wrap gap-2">
                            {msg.generatedFiles.map((file) => {
                              const previewKind = getPreviewKindFromFilename(file.name, file.mimeType);
                              const isOpen = previewFileId === file.id;
                              const isEditing = editingFile?.id === file.id;
                              const canEdit = isEditableTextFile(file.name, file.mimeType);
                              return (
                                <div key={file.id} className="inline-flex flex-wrap items-center gap-1">
                                  <button
                                    type="button"
                                    onClick={async () => {
                                      const blob = await generatedFileToBlob(file);
                                      triggerDownload(blob, file.name);
                                    }}
                                    className="inline-flex items-center gap-2 px-3 py-2 text-xs font-medium bg-white dark:bg-[#111827] border border-slate-200 dark:border-slate-700 hover:border-blue-500 rounded-lg text-slate-800 dark:text-slate-200 transition-colors"
                                  >
                                    <Download className="w-3.5 h-3.5 text-blue-600 dark:text-blue-400" />
                                    {file.name}
                                  </button>
                                  {previewKind && (
                                    <button
                                      type="button"
                                      onClick={() => setPreviewFileId(isOpen ? null : file.id)}
                                      className={`inline-flex items-center gap-1 px-2.5 py-2 text-xs font-medium rounded-lg border transition-colors ${
                                        isOpen
                                          ? 'bg-blue-600 border-blue-600 text-white'
                                          : 'bg-white dark:bg-[#111827] border-slate-200 dark:border-slate-700 text-slate-600 dark:text-slate-300 hover:border-blue-500'
                                      }`}
                                    >
                                      <Eye className="w-3.5 h-3.5" />
                                      {isOpen ? 'Hide' : 'Preview'}
                                    </button>
                                  )}
                                  {canEdit && (
                                    <button
                                      type="button"
                                      onClick={() =>
                                        setEditingFile(
                                          isEditing
                                            ? null
                                            : { id: file.id, name: file.name, mimeType: file.mimeType, content: file.content }
                                        )
                                      }
                                      className={`inline-flex items-center gap-1 px-2.5 py-2 text-xs font-medium rounded-lg border transition-colors ${
                                        isEditing
                                          ? 'bg-slate-900 dark:bg-white border-slate-900 dark:border-white text-white dark:text-slate-900'
                                          : 'bg-white dark:bg-[#111827] border-slate-200 dark:border-slate-700 text-slate-600 dark:text-slate-300 hover:border-blue-500'
                                      }`}
                                    >
                                      <Pencil className="w-3.5 h-3.5" />
                                      {isEditing ? 'Close editor' : 'Edit'}
                                    </button>
                                  )}
                                </div>
                              );
                            })}
                          </div>
                          {msg.generatedFiles.map((file) => {
                            const activeContent = editingFile?.id === file.id ? editingFile.content : file.content;
                            const kind = getPreviewKindFromFilename(file.name, file.mimeType);
                            const doc = kind ? buildSandboxedPreviewDoc(kind, activeContent) : null;
                            return (
                              <React.Fragment key={`${file.id}-extras`}>
                                {editingFile?.id === file.id && (
                                  <div className="rounded-xl overflow-hidden border border-slate-200 dark:border-slate-700 bg-white dark:bg-[#111827]">
                                    <div className="px-3 py-1.5 bg-slate-50 dark:bg-slate-900 border-b border-slate-200 dark:border-slate-700 flex items-center justify-between gap-2 text-[11px] text-slate-500">
                                      <span className="font-mono truncate">Editing {file.name}</span>
                                      <div className="flex items-center gap-2">
                                        <button
                                          type="button"
                                          onClick={async () => {
                                            const blob = await generatedFileToBlob({
                                              name: editingFile.name,
                                              mimeType: editingFile.mimeType,
                                              content: editingFile.content,
                                            });
                                            triggerDownload(blob, editingFile.name);
                                          }}
                                          className="px-2 py-0.5 rounded bg-blue-600 text-white font-medium hover:bg-blue-700"
                                        >
                                          Download edited
                                        </button>
                                        <button
                                          type="button"
                                          onClick={() => {
                                            setAttachments((prev) => [
                                              ...prev.slice(0, 4),
                                              {
                                                id: generateSafeId('att'),
                                                name: editingFile.name,
                                                mimeType: editingFile.mimeType,
                                                size: editingFile.content.length,
                                                kind: 'text',
                                                dataBase64: '',
                                                textContent: editingFile.content.slice(0, 35000),
                                              },
                                            ]);
                                            setEditingFile(null);
                                            setNotice(`Attached "${editingFile.name}" — describe edits for ria to apply.`);
                                          }}
                                          className="px-2 py-0.5 rounded border border-slate-300 dark:border-slate-600 text-slate-700 dark:text-slate-200 hover:bg-slate-100 dark:hover:bg-slate-800"
                                        >
                                          Send to ria
                                        </button>
                                      </div>
                                    </div>
                                    <textarea
                                      rows={8}
                                      value={editingFile.content}
                                      onChange={(e) =>
                                        setEditingFile((prev) => (prev ? { ...prev, content: e.target.value } : prev))
                                      }
                                      className="w-full p-3 font-mono text-xs bg-slate-950 text-slate-100 focus:outline-none"
                                    />
                                  </div>
                                )}
                                {previewFileId === file.id && doc && (
                                  <div className="rounded-xl overflow-hidden border border-slate-200 dark:border-slate-700 bg-white">
                                    <div className="px-3 py-1.5 bg-slate-50 dark:bg-slate-900 border-b border-slate-200 dark:border-slate-700 flex items-center justify-between text-[11px] text-slate-500">
                                      <span className="font-mono">{file.name} — sandboxed preview</span>
                                      <button type="button" onClick={() => setPreviewFileId(null)} className="hover:text-slate-900 dark:hover:text-white">
                                        Close
                                      </button>
                                    </div>
                                    <iframe
                                      title={`Preview ${file.name}`}
                                      sandbox=""
                                      srcDoc={doc}
                                      className="w-full h-72 border-0 bg-white"
                                    />
                                  </div>
                                )}
                              </React.Fragment>
                            );
                          })}
                        </div>
                      )}

                      {msg.citations && msg.citations.length > 0 && (
                        <div className="flex flex-wrap items-center gap-x-3 gap-y-1 text-xs text-slate-500 dark:text-slate-400">
                          <span className="font-medium text-slate-600 dark:text-slate-300">Sources:</span>
                          {msg.citations.map((c, idx) => (
                            <a
                              key={idx}
                              href={c.url}
                              target="_blank"
                              rel="noopener noreferrer"
                              className="text-blue-600 dark:text-blue-400 hover:underline truncate max-w-[220px]"
                            >
                              {c.title || c.url}
                            </a>
                          ))}
                        </div>
                      )}
                    </div>
                  )}
                </div>
              </div>
            ))}

            {streamingDraft && (
              <>
                <div className="flex flex-col items-end">
                  <div className="max-w-[85%] rounded-2xl px-4 py-2.5 text-sm bg-blue-600 text-white whitespace-pre-wrap">
                    {streamingDraft.prompt}
                  </div>
                </div>
                <div className="flex flex-col items-start">
                  <div className="w-full space-y-1.5">
                    <div className="text-[11px] text-slate-500 dark:text-slate-400 flex items-center gap-1.5">
                      <span className="font-medium text-slate-700 dark:text-slate-300">{streamingDraft.model}</span>
                      <span>· streaming</span>
                    </div>
                    <div className="prose prose-sm dark:prose-invert max-w-none text-slate-800 dark:text-slate-100 leading-relaxed">
                      <ReactMarkdown remarkPlugins={[remarkGfm]}>
                        {streamingDraft.text || '…'}
                      </ReactMarkdown>
                    </div>
                  </div>
                </div>
              </>
            )}

            {(isSending || isGeneratingVisual) && !streamingDraft && (
              <div className="flex items-center gap-2.5 text-sm text-slate-500 dark:text-slate-400">
                <Loader2 className="w-4 h-4 animate-spin text-blue-600" />
                <span>
                  {isGeneratingVisual
                    ? 'Synthesizing SVG with ria-core...'
                    : `Running ${activeLabel}...`}
                </span>
              </div>
            )}
            <div ref={scrollEndRef} />
          </div>
        </div>

        {/* Composer */}
        <div className="border-t border-slate-200 dark:border-slate-800 bg-white dark:bg-[#0F1623] px-4 md:px-6 py-3.5">
          <div className="max-w-3xl mx-auto space-y-2.5">
            {wakingStatus && (
              <div className="px-3 py-2 text-xs text-blue-800 dark:text-blue-200 bg-blue-50 dark:bg-blue-950/50 border border-blue-200 dark:border-blue-800 rounded-lg space-y-1.5">
                <div className="flex items-center justify-between gap-2">
                  <div className="flex items-center gap-2 min-w-0">
                    <Loader2 className="w-3.5 h-3.5 animate-spin shrink-0" />
                    <span className="truncate">
                      {wakingStatus.message}
                      {wakingStatus.elapsedSec > 0 ? ` · ${wakingStatus.elapsedSec}s` : ''}
                    </span>
                  </div>
                  <span className="font-mono font-semibold tabular-nums shrink-0">{wakingStatus.pct}%</span>
                </div>
                <svg viewBox="0 0 100 3" preserveAspectRatio="none" aria-label={`Cold start ${wakingStatus.pct}%`} className="w-full h-1.5 rounded-full bg-blue-200/70 dark:bg-blue-900/60 overflow-hidden">
                  <rect x="0" y="0" width={wakingStatus.pct} height="3" rx="1.5" className="fill-blue-600 dark:fill-blue-400 transition-all duration-300" />
                </svg>
              </div>
            )}
            {notice && (
              <div className="flex items-center justify-between gap-3 px-3 py-2 text-xs text-amber-800 dark:text-amber-300 bg-amber-50 dark:bg-amber-950/40 border border-amber-200 dark:border-amber-800 rounded-lg">
                <span>{notice}</span>
                <button type="button" onClick={() => setNotice(null)}>
                  <X className="w-3.5 h-3.5" />
                </button>
              </div>
            )}

            {attachments.length > 0 && (
              <div className="flex flex-wrap gap-2">
                {attachments.map((att) => (
                  <div
                    key={att.id}
                    className="flex items-center gap-2 pl-2 pr-1.5 py-1 rounded-lg bg-slate-100 dark:bg-slate-800 text-xs text-slate-700 dark:text-slate-200"
                  >
                    {att.previewUrl ? (
                      <img src={att.previewUrl} alt={att.name} className="w-5 h-5 rounded object-cover" />
                    ) : (
                      <FileText className="w-3.5 h-3.5 text-slate-500" />
                    )}
                    <span className="max-w-[140px] truncate">{att.name}</span>
                    <button
                      type="button"
                      onClick={() => setAttachments((prev) => prev.filter((a) => a.id !== att.id))}
                      className="p-0.5 hover:text-rose-500"
                    >
                      <X className="w-3 h-3" />
                    </button>
                  </div>
                ))}
              </div>
            )}

            <form
              onSubmit={handleSubmit}
              className="flex flex-col gap-2 rounded-xl border border-slate-200 dark:border-slate-700 bg-[#F7F8FA] dark:bg-[#0B0F17] p-2 focus-within:border-blue-500 transition-colors"
            >
              <textarea
                rows={2}
                value={input}
                onChange={(e) => setInput(e.target.value)}
                onKeyDown={(e) => {
                  if (e.key === 'Enter' && !e.shiftKey) {
                    e.preventDefault();
                    handleSubmit();
                  }
                }}
                placeholder={
                  isRecording
                    ? 'Listening — speak now...'
                    : isTranscribing
                      ? 'Transcribing voice recording...'
                      : visualMode
                        ? 'Describe the visual to create, then press Send...'
                        : mode === 'local'
                          ? 'Ask ria offline (WASM + IndexedDB)...'
                          : 'Message ria, ask to create files, or describe a visual...'
                }
                className="w-full resize-none bg-transparent px-2 py-1 text-sm text-slate-900 dark:text-slate-100 placeholder:text-slate-400 focus:outline-none"
              />
              <div className="flex items-center justify-between gap-2 pt-1">
                <div className="flex items-center gap-1">
                  <input
                    ref={fileInputRef}
                    type="file"
                    multiple
                    accept="image/*,.svg,.png,audio/*,.pdf,.doc,.docx,.txt,.md,.csv,.json,.js,.ts,.tsx,.py,.html,.htm,.css,.sql"
                    onChange={handleFileChange}
                    className="hidden"
                  />
                  <button
                    type="button"
                    onClick={() => fileInputRef.current?.click()}
                    className="h-8 px-2.5 flex items-center gap-1.5 text-xs text-slate-600 dark:text-slate-300 hover:bg-slate-200/70 dark:hover:bg-slate-800 rounded-md transition-colors whitespace-nowrap"
                    title="Attach image, PDF, audio, or document"
                  >
                    <Paperclip className="w-3.5 h-3.5" />
                    <span className="hidden sm:inline">Attach</span>
                  </button>
                  <button
                    type="button"
                    onClick={toggleRecording}
                    disabled={isTranscribing}
                    aria-pressed={isRecording}
                    className={`h-8 px-2.5 flex items-center gap-1.5 text-xs rounded-md transition-colors whitespace-nowrap ${
                      isRecording
                        ? 'bg-rose-600 text-white'
                        : 'text-slate-600 dark:text-slate-300 hover:bg-slate-200/70 dark:hover:bg-slate-800'
                    }`}
                    title={isRecording ? 'Stop dictation' : 'Voice dictation (Speech-to-Text)'}
                  >
                    {isRecording ? (
                      <MicOff className="w-3.5 h-3.5 animate-pulse" />
                    ) : (
                      <Mic className="w-3.5 h-3.5" />
                    )}
                    <span className="hidden sm:inline">
                      {isRecording ? 'Listening' : isTranscribing ? 'Transcribing' : 'Voice'}
                    </span>
                  </button>
                  <select
                    aria-label="Dictation language"
                    value={dictationLang}
                    onChange={(e) => setDictationLang(e.target.value)}
                    title="Voice dictation language"
                    className="h-7 px-1.5 text-[11px] bg-white dark:bg-slate-900 border border-slate-200 dark:border-slate-700 rounded-md text-slate-700 dark:text-slate-200 focus:outline-none focus:border-blue-500"
                  >
                    {DICTATION_LANGUAGES.map((l) => (
                      <option key={l.value} value={l.value}>
                        {l.label}
                      </option>
                    ))}
                  </select>
                  <label
                    className="hidden sm:inline-flex items-center gap-1 px-1.5 text-[11px] text-slate-500 dark:text-slate-400 cursor-pointer select-none whitespace-nowrap"
                    title="Automatically send message when voice dictation stops"
                  >
                    <input
                      type="checkbox"
                      checked={voiceAutoSend}
                      onChange={(e) => setVoiceAutoSend(e.target.checked)}
                      className="rounded border-slate-300 dark:border-slate-600 text-blue-600"
                    />
                    Auto-send
                  </label>
                  <button
                    type="button"
                    onClick={() => void handleGenerateVisual()}
                    disabled={isGeneratingVisual}
                    aria-pressed={visualMode || isGeneratingVisual}
                    className={`h-8 px-2.5 flex items-center gap-1.5 text-xs rounded-md transition-all whitespace-nowrap ${
                      isGeneratingVisual || visualMode
                        ? 'bg-gradient-to-r from-violet-600 to-fuchsia-600 text-white shadow-sm ring-2 ring-violet-400/40 font-medium'
                        : input.trim()
                          ? 'bg-violet-50 dark:bg-violet-950/60 text-violet-700 dark:text-violet-300 border border-violet-300 dark:border-violet-700 hover:bg-violet-100 dark:hover:bg-violet-900/60'
                          : 'text-slate-600 dark:text-slate-300 hover:bg-violet-50 dark:hover:bg-violet-950/40 hover:text-violet-600 dark:hover:text-violet-300'
                    }`}
                    title={visualMode ? 'Visual mode active — type a description and send (click to turn off)' : 'Synthesize vector visual (SVG/PNG)'}
                  >
                    {isGeneratingVisual ? (
                      <Loader2 className="w-3.5 h-3.5 animate-spin" />
                    ) : (
                      <ImageIcon className="w-3.5 h-3.5" />
                    )}
                    <span className="hidden sm:inline">Visual</span>
                  </button>
                </div>

                {isSending ? (
                  <button
                    type="button"
                    onClick={() => abortControllerRef.current?.abort()}
                    className="h-8 px-4 flex items-center gap-1.5 text-xs font-medium bg-rose-600 hover:bg-rose-700 text-white rounded-lg transition-colors whitespace-nowrap"
                    title="Stop streaming response"
                  >
                    <Square className="w-3.5 h-3.5" />
                    Stop
                  </button>
                ) : (
                  <button
                    type="submit"
                    disabled={!input.trim() && attachments.length === 0}
                    className="h-8 px-4 flex items-center gap-1.5 text-xs font-medium bg-blue-600 hover:bg-blue-700 disabled:opacity-50 text-white rounded-lg transition-colors whitespace-nowrap"
                  >
                    <Send className="w-3.5 h-3.5" />
                    Send
                  </button>
                )}
              </div>
            </form>
          </div>
        </div>
      </div>
    </div>
  );
}
