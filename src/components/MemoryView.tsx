import React, { useMemo, useState } from 'react';
import { CheckSquare, Download, Plus, Search, Sparkles, Square, Trash2, Upload } from 'lucide-react';
import type { GeneratedFile, MemoryEntry } from '../lib/types';
import { wasmSearchMemories } from '../lib/riaLocalEngine';
import { estimateTokenCount } from '../lib/plans';
import { triggerDownload } from '../lib/sourceExporter';
import { generatedFileToBlob } from '../lib/fileExports';

interface MemoryViewProps {
  memories: MemoryEntry[];
  files: GeneratedFile[];
  onAddMemory: (item: { title: string; content: string; category: MemoryEntry['category']; sourceType: MemoryEntry['sourceType'] }) => Promise<void>;
  onDeleteMemory: (id: string) => Promise<void>;
  onBulkDeleteMemories?: (ids: string[]) => Promise<void>;
  onDeleteFile: (id: string) => Promise<void>;
}

const CATEGORIES: Array<{ id: 'all' | MemoryEntry['category']; label: string }> = [
  { id: 'all', label: 'All' },
  { id: 'fact', label: 'Fact' },
  { id: 'preference', label: 'Preference' },
  { id: 'document', label: 'Document' },
  { id: 'code', label: 'Code' },
  { id: 'contact', label: 'Contact' },
  { id: 'email', label: 'Email' },
];

export function MemoryView({
  memories,
  files,
  onAddMemory,
  onDeleteMemory,
  onBulkDeleteMemories,
  onDeleteFile,
}: MemoryViewProps) {
  const [title, setTitle] = useState('');
  const [content, setContent] = useState('');
  const [category, setCategory] = useState<MemoryEntry['category']>('fact');
  const [activeFilter, setActiveFilter] = useState<'all' | MemoryEntry['category']>('all');
  const [searchQuery, setSearchQuery] = useState('');
  const [wasmResults, setWasmResults] = useState<Array<{ item: MemoryEntry; score: number }> | null>(null);
  const [selectedIds, setSelectedIds] = useState<Set<string>>(new Set());
  const [cleanupNotice, setCleanupNotice] = useState<string | null>(null);
  const [saving, setSaving] = useState(false);
  const [cleaning, setCleaning] = useState(false);

  const duplicateIds = useMemo(() => {
    const sorted = [...memories].sort((a, b) => b.updatedAt - a.updatedAt);
    const seen = new Set<string>();
    const dupes: string[] = [];
    for (const m of sorted) {
      const sig = `${m.title.trim().toLowerCase()}||${m.content.trim().toLowerCase().replace(/\s+/g, ' ')}`;
      if (seen.has(sig)) dupes.push(m.id);
      else seen.add(sig);
    }
    return dupes;
  }, [memories]);

  const handleSave = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!title.trim() || !content.trim()) return;
    setSaving(true);
    setCleanupNotice(null);
    try {
      await onAddMemory({ title: title.trim(), content: content.trim(), category, sourceType: 'manual' });
      setTitle('');
      setContent('');
    } catch (err) {
      setCleanupNotice(err instanceof Error ? err.message : 'Unable to save memory.');
    } finally {
      setSaving(false);
    }
  };

  const handleImportTextFile = async (e: React.ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0];
    if (!file) return;
    setCleanupNotice(null);
    try {
      const text = await file.text();
      await onAddMemory({
        title: file.name.slice(0, 140),
        content: text.slice(0, 18000),
        category: 'document',
        sourceType: 'file',
      });
      setCleanupNotice(`Imported "${file.name}" into memory.`);
    } catch (err) {
      setCleanupNotice(err instanceof Error ? err.message : 'Unable to import text file.');
    } finally {
      e.target.value = '';
    }
  };

  const runVectorSearch = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!searchQuery.trim()) {
      setWasmResults(null);
      return;
    }
    const res = await wasmSearchMemories(searchQuery.trim(), memories, 16);
    setWasmResults(res);
  };

  const displayedMemories = useMemo(() => {
    let base = wasmResults ? wasmResults.map((r) => r.item) : memories;
    if (activeFilter !== 'all') {
      base = base.filter((m) => m.category === activeFilter);
    }
    if (!wasmResults && searchQuery.trim()) {
      const q = searchQuery.trim().toLowerCase();
      base = base.filter(
        (m) =>
          m.title.toLowerCase().includes(q) ||
          m.content.toLowerCase().includes(q) ||
          m.category.toLowerCase().includes(q)
      );
    }
    return base;
  }, [memories, wasmResults, activeFilter, searchQuery]);

  const toggleSelect = (id: string) => {
    setSelectedIds((prev) => {
      const next = new Set(prev);
      if (next.has(id)) next.delete(id);
      else next.add(id);
      return next;
    });
  };

  const allDisplayedSelected =
    displayedMemories.length > 0 && displayedMemories.every((m) => selectedIds.has(m.id));

  const toggleSelectAllDisplayed = () => {
    if (allDisplayedSelected) {
      setSelectedIds((prev) => {
        const next = new Set(prev);
        displayedMemories.forEach((m) => next.delete(m.id));
        return next;
      });
    } else {
      setSelectedIds((prev) => {
        const next = new Set(prev);
        displayedMemories.forEach((m) => next.add(m.id));
        return next;
      });
    }
  };

  const deleteIds = async (ids: string[]) => {
    if (ids.length === 0) return;
    setCleaning(true);
    try {
      if (onBulkDeleteMemories) {
        await onBulkDeleteMemories(ids);
      } else {
        for (const id of ids) {
          await onDeleteMemory(id);
        }
      }
      setSelectedIds((prev) => {
        const next = new Set(prev);
        ids.forEach((id) => next.delete(id));
        return next;
      });
      setWasmResults(null);
    } finally {
      setCleaning(false);
    }
  };

  const handleBulkDelete = async () => {
    const ids = Array.from(selectedIds);
    if (ids.length === 0) return;
    try {
      await deleteIds(ids);
      setCleanupNotice(`Deleted ${ids.length} selected memor${ids.length === 1 ? 'y' : 'ies'}.`);
    } catch (err) {
      setCleanupNotice(err instanceof Error ? err.message : 'Failed to delete selected memories.');
    }
  };

  const handleRemoveDuplicates = async () => {
    if (duplicateIds.length === 0) {
      setCleanupNotice('No duplicate memories found.');
      return;
    }
    try {
      await deleteIds(duplicateIds);
      setCleanupNotice(`Removed ${duplicateIds.length} duplicate entr${duplicateIds.length === 1 ? 'y' : 'ies'} (kept newest copy).`);
    } catch (err) {
      setCleanupNotice(err instanceof Error ? err.message : 'Failed to remove duplicate memories.');
    }
  };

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

      {/* Filter, Search & Cleanup Tools */}
      <div className="space-y-4">
        <div className="flex flex-wrap items-center justify-between gap-3">
          <h2 className="font-display text-base font-semibold text-slate-900 dark:text-white tabular-nums">
            Indexed knowledge ({displayedMemories.length}
            {displayedMemories.length !== memories.length ? ` of ${memories.length}` : ''})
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
                placeholder="Filter or WASM search..."
                className="h-9 pl-8 pr-3 text-xs bg-white dark:bg-[#111827] border border-slate-200 dark:border-slate-700 rounded-lg text-slate-900 dark:text-slate-100 w-56"
              />
            </div>
            <button
              type="submit"
              className="h-9 px-3 text-xs font-medium bg-slate-900 dark:bg-white text-white dark:text-slate-900 rounded-lg whitespace-nowrap"
            >
              Vector search
            </button>
          </form>
        </div>

        {/* Category Filter Tabs & Cleanup Actions */}
        <div className="flex flex-wrap items-center justify-between gap-3">
          <div className="flex flex-wrap items-center gap-1.5">
            {CATEGORIES.map((cat) => {
              const count = cat.id === 'all' ? memories.length : memories.filter((m) => m.category === cat.id).length;
              const active = activeFilter === cat.id;
              return (
                <button
                  key={cat.id}
                  type="button"
                  onClick={() => setActiveFilter(cat.id)}
                  className={`h-8 px-3 text-xs font-medium rounded-lg border transition-colors whitespace-nowrap tabular-nums ${
                    active
                      ? 'bg-blue-600 border-blue-600 text-white'
                      : 'bg-white dark:bg-[#111827] border-slate-200 dark:border-slate-700 text-slate-600 dark:text-slate-300 hover:border-blue-500'
                  }`}
                >
                  {cat.label} ({count})
                </button>
              );
            })}
          </div>

          <div className="flex flex-wrap items-center gap-2">
            {displayedMemories.length > 0 && (
              <button
                type="button"
                onClick={toggleSelectAllDisplayed}
                className="h-8 px-2.5 inline-flex items-center gap-1.5 text-xs border border-slate-200 dark:border-slate-700 rounded-lg text-slate-600 dark:text-slate-300 hover:border-blue-500 whitespace-nowrap"
              >
                {allDisplayedSelected ? <CheckSquare className="w-3.5 h-3.5 text-blue-600" /> : <Square className="w-3.5 h-3.5" />}
                {allDisplayedSelected ? 'Unselect shown' : 'Select shown'}
              </button>
            )}
            <button
              type="button"
              disabled={cleaning || duplicateIds.length === 0}
              onClick={handleRemoveDuplicates}
              className="h-8 px-2.5 inline-flex items-center gap-1.5 text-xs border border-slate-200 dark:border-slate-700 rounded-lg text-slate-700 dark:text-slate-200 hover:border-amber-500 disabled:opacity-45 whitespace-nowrap tabular-nums"
            >
              <Sparkles className="w-3.5 h-3.5 text-amber-500" />
              Remove duplicates{duplicateIds.length > 0 ? ` (${duplicateIds.length})` : ''}
            </button>
            {selectedIds.size > 0 && (
              <button
                type="button"
                disabled={cleaning}
                onClick={handleBulkDelete}
                className="h-8 px-3 inline-flex items-center gap-1.5 text-xs font-medium bg-rose-600 hover:bg-rose-700 text-white rounded-lg disabled:opacity-50 whitespace-nowrap tabular-nums"
              >
                <Trash2 className="w-3.5 h-3.5" />
                Delete selected ({selectedIds.size})
              </button>
            )}
          </div>
        </div>

        {cleanupNotice && (
          <div className="px-3.5 py-2 text-xs rounded-lg bg-blue-50 dark:bg-blue-950/40 border border-blue-200 dark:border-blue-900 text-blue-800 dark:text-blue-200 flex items-center justify-between gap-2">
            <span>{cleanupNotice}</span>
            <button type="button" onClick={() => setCleanupNotice(null)} className="font-medium underline">
              Dismiss
            </button>
          </div>
        )}

        {displayedMemories.length === 0 ? (
          <div className="p-10 text-center bg-white dark:bg-[#111827] border border-slate-200 dark:border-slate-800 rounded-xl text-sm text-slate-500 dark:text-slate-400">
            {wasmResults || searchQuery.trim() || activeFilter !== 'all'
              ? 'No matching memories found for this filter.'
              : 'No memories saved yet. Add a note above or import a text file to train ria locally.'}
          </div>
        ) : (
          <div className="bg-white dark:bg-[#111827] border border-slate-200 dark:border-slate-800 rounded-xl overflow-hidden divide-y divide-slate-100 dark:divide-slate-800">
            {displayedMemories.map((item) => {
              const scoreObj = wasmResults?.find((r) => r.item.id === item.id);
              const checked = selectedIds.has(item.id);
              return (
                <div
                  key={item.id}
                  className={`p-4 flex items-start justify-between gap-3 transition-colors ${
                    checked
                      ? 'bg-blue-50/50 dark:bg-blue-950/20'
                      : 'hover:bg-slate-50/70 dark:hover:bg-slate-800/30'
                  }`}
                >
                  <button
                    type="button"
                    aria-label={checked ? 'Deselect memory' : 'Select memory'}
                    onClick={() => toggleSelect(item.id)}
                    className="mt-0.5 text-slate-400 hover:text-blue-600 shrink-0"
                  >
                    {checked ? <CheckSquare className="w-4 h-4 text-blue-600" /> : <Square className="w-4 h-4" />}
                  </button>
                  <div className="min-w-0 flex-1 space-y-1">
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
                    onClick={async () => {
                      try {
                        await onDeleteMemory(item.id);
                      } catch (err) {
                        setCleanupNotice(err instanceof Error ? err.message : 'Failed to delete memory.');
                      }
                    }}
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
                        onClick={async () => {
                          try {
                            const blob = await generatedFileToBlob(f);
                            triggerDownload(blob, f.name);
                          } catch (err) {
                            setCleanupNotice(err instanceof Error ? err.message : 'Failed to download file.');
                          }
                        }}
                        className="inline-flex items-center gap-1 text-xs font-medium text-blue-600 dark:text-blue-400 hover:underline"
                      >
                        <Download className="w-3.5 h-3.5" />
                        Download
                      </button>
                      <button
                        type="button"
                        onClick={async () => {
                          try {
                            await onDeleteFile(f.id);
                          } catch (err) {
                            setCleanupNotice(err instanceof Error ? err.message : 'Failed to delete file.');
                          }
                        }}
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
