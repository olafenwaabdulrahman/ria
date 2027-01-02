import { useEffect, useRef, useState } from 'react';
import {
  BookOpen,
  Check,
  CloudUpload,
  Copy,
  Cpu,
  Download,
  FileCode,
  HardDrive,
  Loader2,
  Trash2,
} from 'lucide-react';
import {
  downloadOfflineHtml,
  downloadRiaSourceZip,
  getOpenSourceManifest,
  triggerDownload,
  type ExportResult,
} from '../lib/sourceExporter';
import {
  buildHuggingFaceInt8Package,
  type RiaBrainWeights,
} from '../lib/riaBrain';
import { idbStore } from '../lib/indexedDb';
import { initRiaWasm } from '../lib/riaLocalEngine';
import type {
  DownloadedModelMeta,
  RiaBrainManifest,
  SourceReleaseItem,
} from '../lib/types';

interface SourceOfflineViewProps {
  releases: SourceReleaseItem[];
  isSignedIn: boolean;
  isAdmin?: boolean;
  latestCloudVersion?: string | null;
  availableModels: RiaBrainManifest[];
  downloadedModels: DownloadedModelMeta[];
  cloudPictureCount: number;
  activeLocalVersion: string | null;
  activeBrain?: RiaBrainWeights | null;
  onLoadLocalModel?: (version: string) => Promise<RiaBrainWeights | null>;
  onEnsureExportableBrain?: (targetVersion?: string) => Promise<RiaBrainWeights | null>;
  onEnsureLatestOfflineWeights?: () => Promise<RiaBrainWeights | null>;
  onDownloadModel: (manifest: RiaBrainManifest) => Promise<void>;
  onDeleteDownloadedModel: (version: string) => Promise<void>;
  onSelectModelForChat: (version: string) => Promise<void>;
  onPublishRelease: (notes: string, version: string) => Promise<void>;
}

function formatBytes(bytes: number): string {
  if (bytes < 1024) return `${bytes} B`;
  if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`;
  return `${(bytes / (1024 * 1024)).toFixed(2)} MB`;
}

export function SourceOfflineView({
  releases,
  isSignedIn,
  isAdmin = false,
  latestCloudVersion = null,
  availableModels,
  downloadedModels,
  cloudPictureCount,
  activeLocalVersion,
  activeBrain,
  onLoadLocalModel,
  onEnsureExportableBrain,
  onEnsureLatestOfflineWeights,
  onDownloadModel,
  onDeleteDownloadedModel,
  onSelectModelForChat,
  onPublishRelease,
}: SourceOfflineViewProps) {
  const effectiveDisplayVersion = latestCloudVersion || availableModels[0]?.version || undefined;
  const manifest = getOpenSourceManifest(activeBrain, effectiveDisplayVersion);
  const [selectedPath, setSelectedPath] = useState(manifest[0].path);
  const [wasmReady, setWasmReady] = useState<boolean | null>(null);
  const [idbBytes, setIdbBytes] = useState<number>(0);
  const [version, setVersion] = useState(() => effectiveDisplayVersion || '1.0.0');
  const [notes, setNotes] = useState('Open-source ria release with Cloud Brain sync, WASM + IndexedDB offline runtime, API keys, and Paystack billing.');
  const [publishing, setPublishing] = useState(false);
  const [downloadingVer, setDownloadingVer] = useState<string | null>(null);
  const [modelNotice, setModelNotice] = useState<string | null>(null);
  const [exportBusy, setExportBusy] = useState<'html' | 'zip' | 'weights' | 'int8' | null>(null);
  const [exportNotice, setExportNotice] = useState<string | null>(null);
  const [lastExport, setLastExport] = useState<ExportResult | null>(null);
  const [tutorialTab, setTutorialTab] = useState<'node' | 'python' | 'android' | 'ios' | 'desktop' | 'flutter' | 'iframe'>('node');
  const [copiedTutorial, setCopiedTutorial] = useState<string | null>(null);

  const [publishNotice, setPublishNotice] = useState<string | null>(null);
  const hasEditedVersionRef = useRef(false);

  useEffect(() => {
    if (latestCloudVersion && !hasEditedVersionRef.current) {
      setVersion(latestCloudVersion);
    }
  }, [latestCloudVersion]);

  const resolveWeightsForExport = async (): Promise<RiaBrainWeights | null> => {
    const allowedSet = new Set(availableModels.filter((m) => m.offlineDownloadable).map((m) => m.version));
    if (isAdmin) {
      if (activeBrain && (!effectiveDisplayVersion || activeBrain.version === effectiveDisplayVersion)) {
        return activeBrain;
      }
      if (onEnsureExportableBrain) {
        const cloudWeights = await onEnsureExportableBrain(effectiveDisplayVersion);
        if (cloudWeights) return cloudWeights;
      }
    }
    if (activeBrain && (isAdmin || allowedSet.has(activeBrain.version))) return activeBrain;
    if (onLoadLocalModel) {
      const targetVer =
        (activeLocalVersion && (isAdmin || allowedSet.has(activeLocalVersion)) ? activeLocalVersion : null) ||
        downloadedModels.find((d) => isAdmin || allowedSet.has(d.version))?.version;
      if (targetVer) {
        const loaded = await onLoadLocalModel(targetVer);
        if (loaded) return loaded;
      }
    }
    if (onEnsureLatestOfflineWeights) {
      const offlineAllowed = await onEnsureLatestOfflineWeights();
      if (offlineAllowed) return offlineAllowed;
    }
    return null;
  };

  const handleDownloadOfflineHtml = async () => {
    setExportBusy('html');
    setExportNotice(null);
    try {
      const w = await resolveWeightsForExport();
      const res = downloadOfflineHtml(w, w?.version || effectiveDisplayVersion);
      setLastExport(res);
      setExportNotice(`Prepared ${res.filename} (${formatBytes(res.sizeBytes)}) with embedded ria-core v${res.weightsVersion || res.version} weights.`);
    } catch (err) {
      setExportNotice(err instanceof Error ? err.message : 'Failed to generate offline HTML.');
    } finally {
      setExportBusy(null);
    }
  };

  const handleDownloadSourceZip = async () => {
    setExportBusy('zip');
    setExportNotice(null);
    try {
      const w = await resolveWeightsForExport();
      const res = await downloadRiaSourceZip(w, effectiveDisplayVersion);
      setLastExport(res);
      const weightsDesc =
        res.weightsVersion && res.weightsVersion !== res.version
          ? `starter/approved v${res.weightsVersion} weights`
          : `ria-core v${res.weightsVersion || res.version} weights`;
      setExportNotice(
        `Prepared ${res.filename} (${formatBytes(res.sizeBytes)}, ${res.fileCount || 7} files incl. ${weightsDesc} & standalone HTML).`
      );
    } catch (err) {
      setExportNotice(err instanceof Error ? err.message : 'Failed to generate source ZIP.');
    } finally {
      setExportBusy(null);
    }
  };

  const handleAdminExportWeights = async (format: 'weights' | 'int8') => {
    if (!isAdmin) return;
    setExportBusy(format);
    setExportNotice(null);
    try {
      const w = onEnsureExportableBrain
        ? await onEnsureExportableBrain(effectiveDisplayVersion)
        : await resolveWeightsForExport();
      if (!w) {
        setExportNotice('No published Cloud Brain weights found to export yet.');
        return;
      }
      if (format === 'weights') {
        const json = JSON.stringify(w, null, 2);
        const blob = new Blob([json], { type: 'application/json' });
        const filename = `ria-core-v${w.version}-weights.json`;
        const url = triggerDownload(blob, filename);
        setLastExport({ url, filename, sizeBytes: blob.size, version: w.version, weightsVersion: w.version });
        setExportNotice(`Admin exported ${filename} (${formatBytes(blob.size)}) for Hugging Face deployment.`);
      } else {
        const pkg = buildHuggingFaceInt8Package(w);
        const blob = new Blob([pkg.json], { type: 'application/json' });
        const url = triggerDownload(blob, pkg.filename);
        setLastExport({ url, filename: pkg.filename, sizeBytes: blob.size, version: w.version, weightsVersion: w.version });
        setExportNotice(`Admin exported quantized ${pkg.filename} (${formatBytes(blob.size)}) for Hugging Face Hub.`);
      }
    } catch (err) {
      setExportNotice(err instanceof Error ? err.message : 'Failed to export weights.');
    } finally {
      setExportBusy(null);
    }
  };

  const tutorials: Record<
    typeof tutorialTab,
    { label: string; title: string; steps: string[]; code: string }
  > = {
    node: {
      label: 'Node / REST',
      title: 'Call ria from Node.js, Express, or any backend',
      steps: [
        'Create an API key (starts with ria_) inside the API & Sandbox tab.',
        'Keep the key in an environment variable on your server (never hardcode it in browser code).',
        'Send OpenAI-compatible requests to https://riamodel.netlify.app/api/v1/chat/completions (proxied to Render in the background).',
      ],
      code: `const res = await fetch('https://riamodel.netlify.app/api/v1/chat/completions', {
  method: 'POST',
  headers: {
    'Content-Type': 'application/json',
    Authorization: \`Bearer \${process.env.RIA_API_KEY}\`,
  },
  body: JSON.stringify({
    model: 'ria-core',
    messages: [{ role: 'user', content: 'Explain cosine similarity simply.' }],
  }),
});
const data = await res.json();
console.log(data.choices?.[0]?.message?.content);`,
    },
    python: {
      label: 'Python',
      title: 'Use ria inside Python scripts, bots, or notebooks',
      steps: [
        'Install requests: pip install requests',
        'Export your key in your shell: export RIA_API_KEY="ria_your_key"',
        'Call /api/v1/chat/completions or load exported ria-core weights JSON directly.',
      ],
      code: `import os, requests

resp = requests.post(
    "https://riamodel.netlify.app/api/v1/chat/completions",
    headers={
        "Authorization": f"Bearer {os.environ['RIA_API_KEY']}",
        "Content-Type": "application/json",
    },
    json={
        "model": "ria-core",
        "messages": [{"role": "user", "content": "Hello ria!"}],
    },
    timeout=60,
)
print(resp.json()["choices"][0]["message"]["content"])`,
    },
    android: {
      label: 'Android WebView',
      title: 'Package ria inside an Android app (Kotlin)',
      steps: [
        'Enable INTERNET permission in AndroidManifest.xml (optional if loading offline HTML).',
        'Enable JavaScript and DOM storage so IndexedDB offline models work inside the WebView.',
        'For 100% offline packaging, click "Download offline HTML" above, place it at app/src/main/assets/ria.html, and load file:///android_asset/ria.html.',
      ],
      code: `val webView = findViewById<WebView>(R.id.webView)
webView.settings.apply {
    javaScriptEnabled = true
    domStorageEnabled = true
    databaseEnabled = true
    allowFileAccess = true
}
// Online hosted UI (proxies /api/* in the background):
webView.loadUrl("https://riamodel.netlify.app")

// Or 100% offline single-file bundle:
// webView.loadUrl("file:///android_asset/ria.html")`,
    },
    ios: {
      label: 'iOS WKWebView',
      title: 'Embed ria in an iOS or macOS app (Swift)',
      steps: [
        'Add WebKit to your Swift / SwiftUI project.',
        'Create a WKWebView pointing at https://riamodel.netlify.app.',
        'For offline packaging, drag the downloaded ria-offline.html file into your Xcode target and load it with loadFileURL.',
      ],
      code: `import SwiftUI
import WebKit

struct RiaWebView: UIViewRepresentable {
    func makeUIView(context: Context) -> WKWebView {
        let webView = WKWebView()
        if let url = URL(string: "https://riamodel.netlify.app") {
            webView.load(URLRequest(url: url))
        }
        // Offline bundle alternative:
        // if let html = Bundle.main.url(forResource: "ria", withExtension: "html") {
        //     webView.loadFileURL(html, allowingReadAccessTo: html.deletingLastPathComponent())
        // }
        return webView
    }
    func updateUIView(_ uiView: WKWebView, context: Context) {}
}`,
    },
    desktop: {
      label: 'Electron / Tauri',
      title: 'Ship ria as a Windows, macOS, or Linux desktop app',
      steps: [
        'Download the source ZIP above and run npm install && npm run build to generate dist/.',
        'With Electron, load either dist/index.html or https://riamodel.netlify.app inside a BrowserWindow.',
        'With Tauri, set frontendDist: "../dist" in tauri.conf.json for a tiny ~5 MB native binary.',
      ],
      code: `// Electron main.js (with contextIsolation: true)
const { app, BrowserWindow } = require('electron');

function createWindow() {
  const win = new BrowserWindow({
    width: 1200,
    height: 800,
    webPreferences: { contextIsolation: true, nodeIntegration: false },
  });
  win.loadURL('https://riamodel.netlify.app');
  // Or offline: win.loadFile('dist/index.html');
}
app.whenReady().then(createWindow);`,
    },
    flutter: {
      label: 'Flutter WebView',
      title: 'Embed ria in Flutter (Android & iOS)',
      steps: [
        'Add webview_flutter to pubspec.yaml: flutter pub add webview_flutter',
        'Set JavaScriptMode.unrestricted so chat streaming and IndexedDB work properly.',
        'Point the controller at https://riamodel.netlify.app or serve your exported ria-offline.html via rootBundle.',
      ],
      code: `import 'package:flutter/material.dart';
import 'package:webview_flutter/webview_flutter.dart';

class RiaScreen extends StatefulWidget {
  const RiaScreen({super.key});
  @override
  State<RiaScreen> createState() => _RiaScreenState();
}

class _RiaScreenState extends State<RiaScreen> {
  late final WebViewController _ctrl = WebViewController()
    ..setJavaScriptMode(JavaScriptMode.unrestricted)
    ..loadRequest(Uri.parse('https://riamodel.netlify.app'));

  @override
  Widget build(BuildContext context) => Scaffold(
        body: SafeArea(child: WebViewWidget(controller: _ctrl)),
      );
}`,
    },
    iframe: {
      label: 'HTML iframe',
      title: 'Embed ria directly into any website or CMS',
      steps: [
        'Paste the iframe snippet into any HTML page, Notion/WordPress block, or docs portal.',
        'The mic permission allows optional voice dictation inside the embedded frame.',
        'Or drop the downloaded single-file ria-offline.html directly onto static hosting with zero backend required.',
      ],
      code: `<iframe
  src="https://riamodel.netlify.app"
  title="ria Workspace"
  allow="microphone; clipboard-write"
  style="width: 100%; height: 680px; border: 1px solid #e2e8f0; border-radius: 12px;"
></iframe>`,
    },
  };

  const copyTutorialCode = async (tab: string, code: string) => {
    try {
      await navigator.clipboard.writeText(code);
      setCopiedTutorial(tab);
      setTimeout(() => setCopiedTutorial(null), 1600);
    } catch {
      // Ignore clipboard failures
    }
  };

  useEffect(() => {
    initRiaWasm().then(setWasmReady);
    idbStore.estimateUsageBytes().then(setIdbBytes);
  }, [downloadedModels.length]);

  const selectedFile = manifest.find((f) => f.path === selectedPath) || manifest[0];
  const downloadedByVersion = new Map(downloadedModels.map((m) => [m.version, m]));

  // Only Admin-approved offline models are offered for new cloud-to-offline downloads;
  // already-downloaded local IndexedDB copies remain listed so the user can still open or delete them.
  const mergedVersions = new Map<string, { manifest?: RiaBrainManifest; downloaded?: DownloadedModelMeta }>();
  for (const m of availableModels) {
    const localCopy = downloadedByVersion.get(m.version);
    if (m.offlineDownloadable || localCopy || isAdmin) {
      mergedVersions.set(m.version, { manifest: m, downloaded: localCopy });
    }
  }
  for (const d of downloadedModels) {
    if (!mergedVersions.has(d.version)) {
      mergedVersions.set(d.version, { downloaded: d });
    }
  }
  const modelRows = Array.from(mergedVersions.entries()).sort((a, b) => {
    const tA = a[1].manifest?.updatedAt || a[1].downloaded?.downloadedAt || 0;
    const tB = b[1].manifest?.updatedAt || b[1].downloaded?.downloadedAt || 0;
    return tB - tA;
  });

  const handleDownload = async (m: RiaBrainManifest) => {
    setDownloadingVer(m.version);
    setModelNotice(null);
    try {
      await onDownloadModel(m);
      setModelNotice(
        `Downloaded ria-core v${m.version}${cloudPictureCount > 0 ? ` + ${cloudPictureCount} trained picture(s)` : ''} into IndexedDB for offline use.`
      );
    } catch (err) {
      setModelNotice(err instanceof Error ? err.message : `Failed to download v${m.version}.`);
    } finally {
      setDownloadingVer(null);
    }
  };

  const handlePublish = async () => {
    if (!version.trim() || !notes.trim()) return;
    setPublishing(true);
    setPublishNotice(null);
    try {
      await onPublishRelease(notes.trim(), version.trim());
      setPublishNotice(`Published release manifest v${version.trim()} to Firestore.`);
    } catch (err) {
      setPublishNotice(err instanceof Error ? err.message : 'Failed to publish release manifest.');
    } finally {
      setPublishing(false);
    }
  };

  return (
    <div className="max-w-6xl mx-auto px-6 py-8 space-y-8">
      <div className="flex flex-wrap items-end justify-between gap-4 border-b border-slate-200 dark:border-slate-800 pb-5">
        <div>
          <h1 className="font-display text-2xl font-semibold text-slate-900 dark:text-white">
            Open Source & Offline Runtime
          </h1>
          <p className="text-sm text-slate-600 dark:text-slate-400 mt-1">
            Keep the app fast by running on Cloud Brain, or download specific ria-core versions into IndexedDB for offline use.
          </p>
        </div>
        <div className="flex flex-wrap items-center gap-2">
          {isAdmin && (
            <>
              <button
                type="button"
                disabled={exportBusy !== null}
                onClick={() => handleAdminExportWeights('weights')}
                className="h-9 px-3.5 inline-flex items-center gap-1.5 text-xs font-medium bg-white dark:bg-[#111827] border border-slate-200 dark:border-slate-700 hover:border-blue-500 rounded-lg text-slate-800 dark:text-slate-100 whitespace-nowrap disabled:opacity-60"
                title="Admin only: export full Cloud Brain weights JSON for Hugging Face"
              >
                {exportBusy === 'weights' ? <Loader2 className="w-3.5 h-3.5 animate-spin" /> : <Download className="w-3.5 h-3.5" />}
                {exportBusy === 'weights' ? 'Exporting...' : `Export weights${effectiveDisplayVersion ? ` (v${effectiveDisplayVersion})` : ''}`}
              </button>
              <button
                type="button"
                disabled={exportBusy !== null}
                onClick={() => handleAdminExportWeights('int8')}
                className="h-9 px-3.5 inline-flex items-center gap-1.5 text-xs font-medium bg-white dark:bg-[#111827] border border-blue-200 dark:border-blue-800 hover:border-blue-500 rounded-lg text-blue-700 dark:text-blue-300 whitespace-nowrap disabled:opacity-60"
                title="Admin only: export Int8 quantized weights package for Hugging Face"
              >
                {exportBusy === 'int8' ? <Loader2 className="w-3.5 h-3.5 animate-spin" /> : <Download className="w-3.5 h-3.5" />}
                {exportBusy === 'int8' ? 'Quantizing...' : 'Export Int8 HF'}
              </button>
            </>
          )}
          <button
            type="button"
            disabled={exportBusy !== null}
            onClick={handleDownloadOfflineHtml}
            className="h-9 px-4 inline-flex items-center gap-1.5 text-xs font-medium bg-white dark:bg-[#111827] border border-slate-200 dark:border-slate-700 hover:border-blue-500 rounded-lg text-slate-800 dark:text-slate-100 whitespace-nowrap disabled:opacity-60"
          >
            {exportBusy === 'html' ? <Loader2 className="w-3.5 h-3.5 animate-spin" /> : <FileCode className="w-3.5 h-3.5" />}
            {exportBusy === 'html' ? 'Bundling HTML...' : 'Download offline HTML'}
          </button>
          <button
            type="button"
            disabled={exportBusy !== null}
            onClick={handleDownloadSourceZip}
            className="h-9 px-4 inline-flex items-center gap-1.5 text-xs font-medium bg-blue-600 hover:bg-blue-700 text-white rounded-lg whitespace-nowrap disabled:opacity-60"
          >
            {exportBusy === 'zip' ? <Loader2 className="w-3.5 h-3.5 animate-spin" /> : <Download className="w-3.5 h-3.5" />}
            {exportBusy === 'zip' ? 'Building ZIP...' : `Download source ZIP${effectiveDisplayVersion ? ` (v${effectiveDisplayVersion})` : ''}`}
          </button>
        </div>
      </div>

      {(exportNotice || lastExport) && (
        <div className="px-4 py-3 rounded-xl border border-blue-200 dark:border-blue-800 bg-blue-50 dark:bg-blue-950/40 flex flex-wrap items-center justify-between gap-3 text-xs text-blue-900 dark:text-blue-200">
          <span>{exportNotice}</span>
          {lastExport && (
            <a
              href={lastExport.url}
              download={lastExport.filename}
              rel="noopener"
              className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded-md bg-blue-600 hover:bg-blue-700 text-white font-medium whitespace-nowrap"
            >
              <Download className="w-3.5 h-3.5" />
              Save {lastExport.filename}
            </a>
          )}
        </div>
      )}

      {/* Downloadable ria-core Models (IndexedDB) */}
      <section className="bg-white dark:bg-[#111827] border border-slate-200 dark:border-slate-800 rounded-xl p-5 space-y-4">
        <div className="flex flex-wrap items-start justify-between gap-3">
          <div>
            <h2 className="font-display text-base font-semibold text-slate-900 dark:text-white flex items-center gap-2">
              <Cpu className="w-4 h-4 text-blue-600 dark:text-blue-400" />
              Downloadable ria-core models (IndexedDB)
            </h2>
            <p className="text-xs text-slate-500 dark:text-slate-400 mt-0.5">
              Cloud Brain automatically runs on the latest version{latestCloudVersion ? ` (v${latestCloudVersion})` : ''}. Below are the versions authorized by Admin for offline download into IndexedDB.
            </p>
          </div>
          <span className="text-xs text-slate-500 tabular-nums whitespace-nowrap">
            {downloadedModels.length} downloaded
          </span>
        </div>

        {modelNotice && (
          <div className="px-3.5 py-2.5 text-xs rounded-lg border border-blue-200 dark:border-blue-800 bg-blue-50 dark:bg-blue-950/40 text-blue-800 dark:text-blue-200">
            {modelNotice}
          </div>
        )}

        {modelRows.length === 0 ? (
          <div className="py-8 text-center text-sm text-slate-500 border border-dashed border-slate-200 dark:border-slate-800 rounded-lg">
            {isSignedIn
              ? 'No model versions are enabled for offline download right now. Cloud Brain runs on the latest model automatically; ask Admin to allow an offline version in Training Platform.'
              : 'Sign in to view Admin-approved ria-core versions available for offline download.'}
          </div>
        ) : (
          <div className="divide-y divide-slate-100 dark:divide-slate-800 border border-slate-200 dark:border-slate-800 rounded-lg overflow-hidden">
            {modelRows.map(([ver, entry]) => {
              const isDownloaded = Boolean(entry.downloaded);
              const isActive = activeLocalVersion === ver;
              const isBusy = downloadingVer === ver;
              const params = entry.manifest?.parameterCount ?? entry.downloaded?.parameterCount ?? 0;
              const qaCount = entry.manifest?.qaCount ?? entry.downloaded?.qaCount ?? 0;
              const estBytes = entry.downloaded?.sizeBytes;
              return (
                <div
                  key={ver}
                  className="p-4 flex flex-col sm:flex-row sm:items-center justify-between gap-3 bg-white dark:bg-[#111827]"
                >
                  <div className="min-w-0 space-y-1">
                    <div className="flex flex-wrap items-center gap-2">
                      <span className="font-mono text-sm font-semibold text-slate-900 dark:text-white">
                        ria-core v{ver}
                      </span>
                      <span className="text-[11px] font-medium text-slate-500">
                        {isDownloaded
                          ? `Downloaded · ${formatBytes(estBytes || 0)}`
                          : entry.manifest?.offlineDownloadable
                            ? `Offline approved · ${entry.manifest?.shardCount || 1} shard(s)`
                            : `Admin preview only · ${entry.manifest?.shardCount || 1} shard(s)`}
                      </span>
                      {isActive && (
                        <span className="inline-flex items-center gap-1 text-[11px] font-medium text-emerald-600 dark:text-emerald-400">
                          <Check className="w-3 h-3" />
                          Selected in Chat
                        </span>
                      )}
                    </div>
                    <div className="text-xs text-slate-500 dark:text-slate-400 tabular-nums">
                      {params.toLocaleString()} params · {qaCount.toLocaleString()} trained items
                      {isDownloaded && (entry.downloaded?.pictureCount ?? 0) > 0
                        ? ` · ${entry.downloaded!.pictureCount} picture(s) bundled`
                        : !isDownloaded && cloudPictureCount > 0
                          ? ` · bundles ${cloudPictureCount} picture(s)`
                          : ''}
                      {entry.manifest?.notes ? ` · ${entry.manifest.notes}` : ''}
                    </div>
                  </div>

                  <div className="flex items-center gap-2 shrink-0">
                    {isDownloaded ? (
                      <>
                        <button
                          type="button"
                          onClick={async () => {
                            setModelNotice(null);
                            try {
                              await onSelectModelForChat(ver);
                            } catch (err) {
                              setModelNotice(err instanceof Error ? err.message : `Failed to switch to v${ver}.`);
                            }
                          }}
                          className={`h-8 px-3 text-xs font-medium rounded-md transition-colors whitespace-nowrap ${
                            isActive
                              ? 'bg-emerald-600 text-white'
                              : 'bg-blue-600 hover:bg-blue-700 text-white'
                          }`}
                        >
                          {isActive ? 'Open in Chat' : 'Use in Chat'}
                        </button>
                        <button
                          type="button"
                          onClick={async () => {
                            setModelNotice(null);
                            try {
                              await onDeleteDownloadedModel(ver);
                            } catch (err) {
                              setModelNotice(err instanceof Error ? err.message : `Failed to delete v${ver}.`);
                            }
                          }}
                          className="h-8 px-2.5 text-xs border border-slate-200 dark:border-slate-700 rounded-md text-slate-600 dark:text-slate-300 hover:text-rose-500 hover:border-rose-300 transition-colors"
                          title="Delete from IndexedDB"
                        >
                          <Trash2 className="w-3.5 h-3.5" />
                        </button>
                      </>
                    ) : (
                      entry.manifest && (
                        <button
                          type="button"
                          disabled={isBusy}
                          onClick={() => handleDownload(entry.manifest!)}
                          className="h-8 px-3 inline-flex items-center gap-1.5 text-xs font-medium bg-slate-900 dark:bg-white text-white dark:text-slate-900 rounded-md hover:opacity-90 disabled:opacity-50 whitespace-nowrap"
                        >
                          {isBusy ? (
                            <Loader2 className="w-3.5 h-3.5 animate-spin" />
                          ) : (
                            <Download className="w-3.5 h-3.5" />
                          )}
                          {isBusy ? 'Downloading...' : 'Download'}
                        </button>
                      )
                    )}
                  </div>
                </div>
              );
            })}
          </div>
        )}
      </section>

      {/* Browser Runtime Snapshot */}
      <div className="grid grid-cols-1 md:grid-cols-3 gap-6">
        <div className="bg-white dark:bg-[#111827] border border-slate-200 dark:border-slate-800 rounded-xl p-5 space-y-1.5">
          <div className="text-xs text-slate-500">WebAssembly kernel</div>
          <div className="font-display text-lg font-semibold text-slate-900 dark:text-white">
            {wasmReady === null ? 'Checking...' : wasmReady ? 'Compiled & ready' : 'JS fallback active'}
          </div>
          <div className="text-xs text-slate-500">Cosine similarity & token scoring</div>
        </div>
        <div className="bg-white dark:bg-[#111827] border border-slate-200 dark:border-slate-800 rounded-xl p-5 space-y-1.5">
          <div className="text-xs text-slate-500">Browser IndexedDB usage</div>
          <div className="font-display text-lg font-semibold text-slate-900 dark:text-white tabular-nums">
            {formatBytes(idbBytes)}
          </div>
          <div className="text-xs text-slate-500 flex items-center gap-1">
            <HardDrive className="w-3 h-3" />
            {downloadedModels.length} offline model(s) cached
          </div>
        </div>
        <div className="bg-white dark:bg-[#111827] border border-slate-200 dark:border-slate-800 rounded-xl p-5 space-y-1.5">
          <div className="text-xs text-slate-500">License</div>
          <div className="font-display text-lg font-semibold text-slate-900 dark:text-white">MIT Open Source</div>
          <div className="text-xs text-slate-500">Use, customize, or self-host freely</div>
        </div>
      </div>

      {/* Interactive Source Explorer */}
      <div className="grid grid-cols-1 lg:grid-cols-12 border border-slate-200 dark:border-slate-800 rounded-xl overflow-hidden bg-white dark:bg-[#111827]">
        <div className="lg:col-span-4 border-b lg:border-b-0 lg:border-r border-slate-200 dark:border-slate-800 divide-y divide-slate-100 dark:divide-slate-800">
          {manifest.map((file) => (
            <button
              key={file.path}
              type="button"
              onClick={() => setSelectedPath(file.path)}
              className={`w-full text-left px-4 py-3 transition-colors ${
                selectedPath === file.path
                  ? 'bg-blue-50 dark:bg-blue-950/40 text-blue-700 dark:text-blue-300'
                  : 'hover:bg-slate-50 dark:hover:bg-slate-800/40 text-slate-700 dark:text-slate-300'
              }`}
            >
              <div className="font-mono text-xs font-medium">{file.path}</div>
              <div className="text-xs text-slate-500 dark:text-slate-400 mt-0.5 line-clamp-1">{file.description}</div>
            </button>
          ))}
        </div>
        <div className="lg:col-span-8 bg-slate-950 text-slate-200 p-4 overflow-auto max-h-[420px]">
          <div className="text-xs font-mono text-slate-400 pb-2 mb-3 border-b border-slate-800">
            {selectedFile.path}
          </div>
          <pre className="text-xs font-mono whitespace-pre-wrap">{selectedFile.content}</pre>
        </div>
      </div>

      {/* Firebase Source Release Manifest */}
      <div className="bg-white dark:bg-[#111827] border border-slate-200 dark:border-slate-800 rounded-xl p-5 space-y-4">
        <div className="flex flex-wrap items-center justify-between gap-3">
          <div>
            <h2 className="font-display text-base font-semibold text-slate-900 dark:text-white">
              Publish release manifest to Firebase
            </h2>
            <p className="text-xs text-slate-500 mt-0.5">
              Store public release metadata in Firestore so global deployments can inspect versioned ria builds.
            </p>
          </div>
          <button
            type="button"
            disabled={!isAdmin || publishing}
            onClick={handlePublish}
            title={isAdmin ? 'Publish release manifest' : 'Admin only'}
            className="h-9 px-4 inline-flex items-center gap-1.5 text-xs font-medium bg-slate-900 dark:bg-white text-white dark:text-slate-900 rounded-lg disabled:opacity-50"
          >
            <CloudUpload className="w-3.5 h-3.5" />
            {publishing ? 'Publishing...' : isAdmin ? 'Publish release' : 'Admin only'}
          </button>
        </div>
        {publishNotice && (
          <div className="px-3.5 py-2 text-xs rounded-lg border border-blue-200 dark:border-blue-800 bg-blue-50 dark:bg-blue-950/40 text-blue-800 dark:text-blue-200">
            {publishNotice}
          </div>
        )}
        <div className="grid grid-cols-1 md:grid-cols-4 gap-3">
          <input
            value={version}
            onChange={(e) => {
              hasEditedVersionRef.current = true;
              setVersion(e.target.value);
            }}
            placeholder="1.0.0"
            className="h-9 px-3 text-xs font-mono bg-slate-50 dark:bg-slate-950 border border-slate-200 dark:border-slate-700 rounded-lg text-slate-900 dark:text-slate-100"
          />
          <input
            value={notes}
            onChange={(e) => setNotes(e.target.value)}
            placeholder="Release notes"
            className="md:col-span-3 h-9 px-3 text-xs bg-slate-50 dark:bg-slate-950 border border-slate-200 dark:border-slate-700 rounded-lg text-slate-900 dark:text-slate-100"
          />
        </div>

        {releases.length > 0 && (
          <div className="border-t border-slate-100 dark:border-slate-800 pt-3 divide-y divide-slate-100 dark:divide-slate-800">
            {releases.map((rel) => (
              <div key={rel.id} className="py-2.5 flex items-center justify-between gap-4 text-xs">
                <div>
                  <span className="font-mono font-semibold text-slate-900 dark:text-white">v{rel.version}</span>
                  <span className="text-slate-500 ml-2">{rel.license} · {rel.runtime}</span>
                  <p className="text-slate-600 dark:text-slate-400 mt-0.5">{rel.notes}</p>
                </div>
                <span className="text-slate-400 tabular-nums shrink-0">{rel.fileCount} files</span>
              </div>
            ))}
          </div>
        )}
      </div>

      {/* Packaging & WebView Integration Tutorials */}
      <section className="bg-white dark:bg-[#111827] border border-slate-200 dark:border-slate-800 rounded-xl p-5 space-y-4">
        <div className="space-y-1">
          <h2 className="font-display text-base font-semibold text-slate-900 dark:text-white flex items-center gap-2">
            <BookOpen className="w-4 h-4 text-blue-600 dark:text-blue-400" />
            Packaging &amp; WebView integration tutorials
          </h2>
          <p className="text-xs text-slate-500 dark:text-slate-400">
            Embed ria in Android, iOS, Desktop, Flutter, Python, Node.js, or static HTML—online through the Netlify proxy or 100% offline using the downloadable HTML bundle.
          </p>
        </div>

        <div className="flex flex-wrap gap-1.5 border-b border-slate-200 dark:border-slate-800 pb-3">
          {(Object.keys(tutorials) as Array<keyof typeof tutorials>).map((key) => (
            <button
              key={key}
              type="button"
              onClick={() => setTutorialTab(key)}
              className={`px-3 py-1.5 text-xs font-medium rounded-md transition-colors whitespace-nowrap ${
                tutorialTab === key
                  ? 'bg-blue-600 text-white'
                  : 'bg-slate-100 dark:bg-slate-800 text-slate-700 dark:text-slate-300 hover:bg-slate-200 dark:hover:bg-slate-700'
              }`}
            >
              {tutorials[key].label}
            </button>
          ))}
        </div>

        {(() => {
          const active = tutorials[tutorialTab];
          return (
            <div className="space-y-3">
              <div className="flex flex-wrap items-center justify-between gap-2">
                <h3 className="text-sm font-semibold text-slate-900 dark:text-white">{active.title}</h3>
                <button
                  type="button"
                  onClick={() => copyTutorialCode(tutorialTab, active.code)}
                  className="h-8 px-3 inline-flex items-center gap-1.5 text-xs font-medium border border-slate-200 dark:border-slate-700 rounded-md text-slate-700 dark:text-slate-200 hover:border-blue-500 whitespace-nowrap"
                >
                  {copiedTutorial === tutorialTab ? (
                    <>
                      <Check className="w-3.5 h-3.5 text-emerald-500" />
                      Copied
                    </>
                  ) : (
                    <>
                      <Copy className="w-3.5 h-3.5" />
                      Copy code
                    </>
                  )}
                </button>
              </div>
              <ol className="list-decimal list-inside space-y-1 text-xs text-slate-600 dark:text-slate-400">
                {active.steps.map((step, idx) => (
                  <li key={idx}>{step}</li>
                ))}
              </ol>
              <div className="bg-slate-950 text-slate-200 rounded-lg p-4 overflow-x-auto">
                <pre className="text-xs font-mono leading-relaxed">{active.code}</pre>
              </div>
            </div>
          );
        })()}
      </section>
    </div>
  );
}
