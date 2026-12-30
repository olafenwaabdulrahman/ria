import React, { useState } from 'react';
import { Download, Plus, Search, Trash2, Upload } from 'lucide-react';
import type { GeneratedFile, MemoryEntry } from '../lib/types';
import { wasmSearchMemories } from '../lib/riaLocalEngine';
import { estimateTokenCount } from '../lib/plans';
import { triggerDownload } from '../lib/sourceExporter';

interface MemoryViewProps {
  memories: MemoryEntry[];
  files: GeneratedFile[];
  onAddMemory: (item: { title: string; content: string; category: MemoryEntry['category']; sourceType: MemoryEntry['sourceType'] }) => Promise<void>;
  onDeleteMemory: (id: string) => Promise<void>;
  onDeleteFile: (id: string) => Promise<void>;
}

export function MemoryView({
  memories,
  files,
  onAddMemory,
  onDeleteMemory,
  onDeleteFile,
}: MemoryViewProps) {
  const [title, setTitle] = useState('');
  const [content, setContent] = useState('');
  const [category, setCategory] = useState<MemoryEntry['category']>('fact');
  const [searchQuery, setSearchQuery] = useState('');
  const [wasmResults, setWasmResults] = useState<Array<{ item: MemoryEntry; score: number }> | null>(null);
  const [saving, setSaving] = useState(false);

  const handleSave = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!title.trim() || !content.trim()) return;
    setSaving(true);
    try {
      await onAddMemory({ title: title.trim(), content: content.trim(), category, sourceType: 'manual' });
      setTitle('');
      setContent('');
    } finally {
      setSaving(false);
    }
  };

  const handleImportTextFile = async (e: React.ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0];
    if (!file) return;
    const text = await file.text();
    await onAddMemory({
      title: file.name.slice(0, 140),
      content: text.slice(0, 18000),
      category: 'document',
      sourceType: 'file',
    });
    e.target.value = '';
  };

  const runVectorSearch = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!searchQuery.trim()) {
      setWasmResults(null);
      return;
    }
    const res = await wasmSearchMemories(searchQuery.trim(), memories, 8);
    setWasmResults(res);
  };

  const displayedMemories = wasmResults ? wasmResults.map((r) => r.item) : memories;

  return (
    <div className="max-w-6xl mx-auto px-6 py-8 space-y-8">
      <div className="flex flex-wrap items-end justify-between gap-4 border-b border-slate-200 dark:border-slate-800 pb-5">
        <div>
          <h1 className="font-display text-2xl font-semibold text-slate-900 dark:text-white">
            Memory & Files
          </h1>
          <p className="text-sm text-slate-600 dark:text-slate-400 mt-1">
            Teach ria facts, preferences, and documents stored in IndexedDB and synced to Firestore.
          </p>
        </div>
        <label className="h-9 px-4 inline-flex items-center gap-2 text-xs font-medium bg-white dark:bg-[#111827] border border-slate-200 dark:border-slate-700 hover:border-blue-500 rounded-lg cursor-pointer text-slate-800 dark:text-slate-200 whitespace-nowrap">
          <Upload className="w-3.5 h-3.5" />
          Import text file
          <input type="file" accept=".txt,.md,.csv,.json,.js,.ts,.py" onChange={handleImportTextFile} className="hidden" />
        </label>
      </div>

      {/* Teach ria form */}
      <form
        onSubmit={handleSave}
        className="bg-white dark:bg-[#111827] border border-slate-200 dark:border-slate-800 rounded-xl p-5 space-y-4"
      >
        <h2 className="font-display text-base font-semibold text-slate-900 dark:text-white">
          Add learned memory
        </h2>
        <div className="grid grid-cols-1 md:grid-cols-3 gap-4">
          <input
            value={title}
            onChange={(e) => setTitle(e.target.value)}
            placeholder="Memory title (e.g. Coding style preferences)"
            required
            className="md:col-span-2 h-10 px-3 text-sm bg-slate-50 dark:bg-slate-950 border border-slate-200 dark:border-slate-700 rounded-lg text-slate-900 dark:text-slate-100"
          />
          <select
            value={category}
            onChange={(e) => setCategory(e.target.value as MemoryEntry['category'])}
            className="h-10 px-3 text-sm bg-slate-50 dark:bg-slate-950 border border-slate-200 dark:border-slate-700 rounded-lg text-slate-900 dark:text-slate-100"
          >
            <option value="fact">Fact</option>
            <option value="preference">Preference</option>
            <option value="document">Document</option>
            <option value="code">Code snippet</option>
            <option value="contact">Contact note</option>
            <option value="email">Email context</option>
          </select>
        </div>
        <textarea
          value={content}
          onChange={(e) => setContent(e.target.value)}
          rows={3}
          required
          placeholder="Write the information ria should remember across conversations..."
          className="w-full px-3 py-2 text-sm bg-slate-50 dark:bg-slate-950 border border-slate-200 dark:border-slate-700 rounded-lg text-slate-900 dark:text-slate-100"
        />
        <div className="flex items-center justify-between gap-3">
          <span className="text-xs text-slate-500 dark:text-slate-400 tabular-nums">
            Estimated ~{estimateTokenCount(content)} tokens
          </span>
          <button
            type="submit"
            disabled={saving}
            className="h-9 px-4 inline-flex items-center gap-1.5 text-xs font-medium bg-blue-600 hover:bg-blue-700 text-white rounded-lg disabled:opacity-60"
          >
            <Plus className="w-3.5 h-3.5" />
            {saving ? 'Saving...' : 'Save to memory'}
          </button>
        </div>
      </form>

      {/* WASM Semantic Search */}
      <div className="space-y-4">
        <div className="flex flex-wrap items-center justify-between gap-3">
          <h2 className="font-display text-base font-semibold text-slate-900 dark:text-white tabular-nums">
            Indexed knowledge ({memories.length})
          </h2>
          <form onSubmit={runVectorSearch} className="flex items-center gap-2">
            <div className="relative">
              <Search className="w-3.5 h-3.5 absolute left-3 top-1/2 -translate-y-1/2 text-slate-400" />
              <input
                value={searchQuery}
                onChange={(e) => {
                  setSearchQuery(e.target.value);
                  if (!e.target.value.trim()) setWasmResults(null);
                }}
                placeholder="WASM vector search..."
                className="h-9 pl-8 pr-3 text-xs bg-white dark:bg-[#111827] border border-slate-200 dark:border-slate-700 rounded-lg text-slate-900 dark:text-slate-100 w-56"
              />
            </div>
            <button
              type="submit"
              className="h-9 px-3 text-xs font-medium bg-slate-900 dark:bg-white text-white dark:text-slate-900 rounded-lg"
            >
              Search
            </button>
          </form>
        </div>

        {displayedMemories.length === 0 ? (
          <div className="p-10 text-center bg-white dark:bg-[#111827] border border-slate-200 dark:border-slate-800 rounded-xl text-sm text-slate-500 dark:text-slate-400">
            {wasmResults ? 'No matching memories found for that query.' : 'No memories saved yet. Add a note above or import a text file to train ria locally.'}
          </div>
        ) : (
          <div className="bg-white dark:bg-[#111827] border border-slate-200 dark:border-slate-800 rounded-xl overflow-hidden divide-y divide-slate-100 dark:divide-slate-800">
            {displayedMemories.map((item) => {
              const scoreObj = wasmResults?.find((r) => r.item.id === item.id);
              return (
                <div key={item.id} className="p-4 flex items-start justify-between gap-4 hover:bg-slate-50/70 dark:hover:bg-slate-800/30">
                  <div className="min-w-0 space-y-1">
                    <div className="flex items-center gap-2 text-sm font-medium text-slate-900 dark:text-white">
                      <span className="truncate">{item.title}</span>
                    </div>
                    <div className="text-xs text-slate-500 dark:text-slate-400 tabular-nums">
                      {item.category} · {item.sourceType} · {item.tokenEstimate} tok
                      {scoreObj ? ` · cosine score ${scoreObj.score}` : ''}
                    </div>
                    <p className="text-sm text-slate-600 dark:text-slate-300 line-clamp-2 pt-0.5">
                      {item.content}
                    </p>
                  </div>
                  <button
                    type="button"
                    onClick={() => onDeleteMemory(item.id)}
                    aria-label="Delete memory"
                    className="p-1.5 text-slate-400 hover:text-rose-500 rounded-md hover:bg-slate-100 dark:hover:bg-slate-800 shrink-0"
                  >
                    <Trash2 className="w-4 h-4" />
                  </button>
                </div>
              );
            })}
          </div>
        )}
      </div>

      {/* Generated Files Library */}
      <div className="space-y-4">
        <h2 className="font-display text-base font-semibold text-slate-900 dark:text-white tabular-nums">
          Generated files ({files.length})
        </h2>
        {files.length === 0 ? (
          <div className="p-8 text-center bg-white dark:bg-[#111827] border border-slate-200 dark:border-slate-800 rounded-xl text-sm text-slate-500 dark:text-slate-400">
            Files created by ria inside Chat appear here for offline download.
          </div>
        ) : (
          <div className="bg-white dark:bg-[#111827] border border-slate-200 dark:border-slate-800 rounded-xl overflow-x-auto">
            <table className="w-full text-sm">
              <thead>
                <tr className="border-b border-slate-200 dark:border-slate-800 text-xs text-slate-500 dark:text-slate-400 text-left">
                  <th className="px-4 py-3 font-medium">File name</th>
                  <th className="px-4 py-3 font-medium">MIME type</th>
                  <th className="px-4 py-3 font-medium text-right">Size</th>
                  <th className="px-4 py-3 font-medium text-right">Actions</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-100 dark:divide-slate-800">
                {files.map((f) => (
                  <tr key={f.id} className="hover:bg-slate-50/70 dark:hover:bg-slate-800/30">
                    <td className="px-4 py-3 font-medium text-slate-900 dark:text-white">{f.name}</td>
                    <td className="px-4 py-3 text-xs text-slate-500 font-mono">{f.mimeType}</td>
                    <td className="px-4 py-3 text-xs text-slate-500 text-right tabular-nums">
                      {(new Blob([f.content]).size / 1024).toFixed(1)} KB
                    </td>
                    <td className="px-4 py-3 text-right whitespace-nowrap space-x-2">
                      <button
                        type="button"
                        onClick={() => triggerDownload(new Blob([f.content], { type: f.mimeType }), f.name)}
                        className="inline-flex items-center gap-1 text-xs font-medium text-blue-600 dark:text-blue-400 hover:underline"
                      >
                        <Download className="w-3.5 h-3.5" />
                        Download
                      </button>
                      <button
                        type="button"
                        onClick={() => onDeleteFile(f.id)}
                        className="inline-flex items-center text-xs text-slate-400 hover:text-rose-500"
                      >
                        <Trash2 className="w-3.5 h-3.5" />
                      </button>
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
      </div>
    </div>
  );
}
