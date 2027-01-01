import { buildDictionaryWeights } from './riaDictionary';

export interface ConsolidatableKnowledgeItem {
  intent: string;
  prompt: string;
  response: string;
}

export interface ConsolidatablePictureItem {
  id?: string;
  title: string;
  tags: string;
  description?: string;
  svg?: string;
  css?: string;
}

export interface ConsolidatableBrain {
  version: string;
  vocab?: string[];
  ngrams?: Record<string, Array<[string, number]>>;
  trigrams?: Record<string, Array<[string, number]>>;
  dictionary?: Record<string, string>;
  knowledge: ConsolidatableKnowledgeItem[];
}

export interface PendingBridgeInsight {
  id: string;
  prompt: string;
  response: string;
  label: string;
  sharedTopics: string[];
  score: number;
  modality?: 'text' | 'image';
  createdAt: number;
}

export interface ConsolidationResult {
  newBridges: PendingBridgeInsight[];
  newBridgesAdded: number;
  visualInsightsAdded: number;
  vocabSize: number;
  ngramKeys: number;
  trigramKeys: number;
  dictionarySize: number;
  elapsedMs: number;
  insights: string[];
}

const MAX_VOCAB = 2200;
const MAX_NGRAMS = 1800;
const MAX_TRIGRAMS = 1600;

const STOPWORDS = new Set([
  'the', 'and', 'for', 'that', 'this', 'with', 'from', 'your', 'have', 'are', 'was',
  'were', 'will', 'would', 'could', 'should', 'what', 'when', 'where', 'which', 'who',
  'how', 'why', 'into', 'onto', 'about', 'above', 'below', 'under', 'over', 'been',
  'being', 'does', 'done', 'also', 'just', 'than', 'then', 'them', 'they', 'their',
  'there', 'here', 'some', 'more', 'most', 'only', 'very', 'even', 'much', 'such',
  'each', 'make', 'made', 'like', 'know', 'can', 'not', 'but', 'all', 'any', 'you',
  'our', 'out', 'use', 'used', 'using', 'yes', 'let', 'its', 'tell', 'give', 'show',
  'write', 'create', 'generate', 'build', 'need', 'want', 'one', 'two', 'new', 'way',
  'ways', 'keep', 'runs', 'run', 'based', 'directly', 'support', 'supports', 'built',
  'works', 'work',
]);

function tokenizeFast(text: string): string[] {
  return text
    .toLowerCase()
    .replace(/[^a-z0-9\s]/g, ' ')
    .split(/\s+/)
    .filter((t) => t.length >= 2);
}

function extractTopics(text: string): Set<string> {
  const out = new Set<string>();
  for (const tok of tokenizeFast(text)) {
    if (tok.length >= 4 && !STOPWORDS.has(tok) && !/^\d+$/.test(tok)) {
      out.add(tok);
      if (out.size >= 16) break;
    }
  }
  return out;
}

function extractSvgTraits(svg = ''): { colors: string[]; shapes: string[] } {
  const colorMatches = svg.match(/#[0-9a-fA-F]{3,6}\b/g) || [];
  const colors = Array.from(new Set(colorMatches.map((c) => c.toLowerCase()))).slice(0, 4);
  const shapes: string[] = [];
  if (/<circle\b/i.test(svg)) shapes.push('circles');
  if (/<rect\b/i.test(svg)) shapes.push('rectangles');
  if (/<polygon\b/i.test(svg)) shapes.push('polygons');
  if (/<path\b/i.test(svg)) shapes.push('curves');
  if (/<linearGradient|<radialGradient/i.test(svg)) shapes.push('gradients');
  if (/<text\b/i.test(svg)) shapes.push('typography');
  return { colors, shapes };
}

function pickKeySentence(text: string): string {
  const clean = text.replace(/```[\s\S]*?```/g, ' ').replace(/\s+/g, ' ').trim();
  const sents = clean.split(/(?<=[.!?])\s+/).map((s) => s.trim()).filter((s) => s.length >= 24 && s.length <= 220);
  return sents[0] || clean.slice(0, 180);
}

function stableInsightId(prompt: string): string {
  let h = 2166136261;
  for (let i = 0; i < prompt.length; i++) {
    h ^= prompt.charCodeAt(i);
    h = Math.imul(h, 16777619);
  }
  return `ins_${(h >>> 0).toString(36)}`;
}

/**
 * Lightweight, strictly bounded self-reflection pass over ria's own published weights
 * and trained images.
 * - Never touches guest chats or private user messages.
 * - Proposes text & image cross-modal insights for Admin review & approval.
 * - Refreshes dictionary, bigram, and trigram transition weights within strict RAM caps.
 */
export function consolidateBrainSnapshot(
  brain: ConsolidatableBrain,
  options: {
    maxNewBridges?: number;
    existingInsightPrompts?: Set<string>;
    pictures?: ConsolidatablePictureItem[];
  } = {}
): ConsolidationResult {
  const startedAt = performance.now();
  const maxNewBridges = Math.max(1, Math.min(6, options.maxNewBridges ?? 3));
  const pictures = options.pictures || [];

  const baseEntries = brain.knowledge.filter((k) => k.intent !== 'self_reflection');
  const existingPrompts = new Set<string>([
    ...brain.knowledge.map((k) => k.prompt.toLowerCase().trim()),
    ...(options.existingInsightPrompts ? Array.from(options.existingInsightPrompts) : []),
  ]);

  const candidates: Array<{
    score: number;
    prompt: string;
    response: string;
    label: string;
    sharedTopics: string[];
    modality: 'text' | 'image';
  }> = [];

  // 1. Text cross-concept bridge proposals (varied phrasing on each pass)
  const topicCache = baseEntries.map((k) => extractTopics(`${k.intent} ${k.prompt} ${k.response.slice(0, 320)}`));
  const textTemplates = [
    (s: string[], s1: string, s2: string) =>
      `Connecting **${s.join(', ')}**: ${s1} Alongside that, ${s2.charAt(0).toLowerCase()}${s2.slice(1)}`,
    (s: string[], s1: string, s2: string) =>
      `A fresh link across **${s.join(', ')}** — ${s1} Seen together: ${s2}`,
    (s: string[], s1: string, s2: string) =>
      `Synthesizing **${s.join(', ')}**: ${s1} Meanwhile, ${s2.charAt(0).toLowerCase()}${s2.slice(1)}`,
  ];

  for (let i = 0; i < baseEntries.length && i < 120; i++) {
    const ti = topicCache[i];
    if (ti.size < 2) continue;
    for (let j = i + 1; j < baseEntries.length && j < 120; j++) {
      if (baseEntries[i].intent === baseEntries[j].intent) continue;
      const tj = topicCache[j];
      if (tj.size < 2) continue;
      const shared: string[] = [];
      ti.forEach((tok) => {
        if (tj.has(tok)) shared.push(tok);
      });
      if (shared.length < 2) continue;
      const pairPrompt = `How do ${baseEntries[i].intent.replace(/_/g, ' ')} and ${baseEntries[j].intent.replace(/_/g, ' ')} connect through ${shared.slice(0, 2).join(' and ')}?`;
      if (existingPrompts.has(pairPrompt.toLowerCase())) continue;

      const s1 = pickKeySentence(baseEntries[i].response);
      const s2 = pickKeySentence(baseEntries[j].response);
      if (!s1 || !s2 || s1 === s2) continue;
      const template = textTemplates[Math.floor(Math.random() * textTemplates.length)];
      candidates.push({
        score: shared.length + Math.random() * 0.45,
        prompt: pairPrompt.slice(0, 300),
        response: template(shared.slice(0, 3), s1, s2).slice(0, 1200),
        label: `${baseEntries[i].intent} ↔ ${baseEntries[j].intent}`,
        sharedTopics: shared.slice(0, 4),
        modality: 'text',
      });
    }
  }

  // 2. Image thinking — analyze trained SVG pictures & bridge visuals with knowledge/style concepts
  const visualOpeners = [
    'Visual pattern insight:',
    'From inspecting trained imagery:',
    'Cross-modal visual reflection:',
  ];
  for (let p = 0; p < pictures.length && p < 40; p++) {
    const pic = pictures[p];
    const traits = extractSvgTraits(pic.svg);
    const picTopics = extractTopics(`${pic.title} ${pic.tags} ${pic.description || ''}`);
    const traitSummary = [
      traits.colors.length ? `palette (${traits.colors.join(', ')})` : '',
      traits.shapes.length ? `geometry (${traits.shapes.join(', ')})` : '',
    ]
      .filter(Boolean)
      .join(' and ');

    // Pair picture with a matching text concept if possible
    let matchedEntry: ConsolidatableKnowledgeItem | null = null;
    let sharedWithPic: string[] = [];
    for (let i = 0; i < baseEntries.length && i < 80; i++) {
      const overlap: string[] = [];
      picTopics.forEach((tok) => {
        if (topicCache[i].has(tok)) overlap.push(tok);
      });
      if (overlap.length > sharedWithPic.length) {
        sharedWithPic = overlap;
        matchedEntry = baseEntries[i];
      }
    }

    const promptText = matchedEntry
      ? `How should ria visualize ${matchedEntry.intent.replace(/_/g, ' ')} inspired by "${pic.title}"?`
      : `What visual style defines "${pic.title}" for future image synthesis?`;

    if (!existingPrompts.has(promptText.toLowerCase())) {
      const opener = visualOpeners[Math.floor(Math.random() * visualOpeners.length)];
      const body = matchedEntry
        ? `${opener} Pair the visual style of **${pic.title}**${traitSummary ? ` using ${traitSummary}` : ''} when explaining **${matchedEntry.intent.replace(/_/g, ' ')}**. Key concept: ${pickKeySentence(matchedEntry.response)}`
        : `${opener} **${pic.title}** (${pic.tags || 'custom artwork'})${traitSummary ? ` relies on ${traitSummary}` : ''}. ${pic.description || 'Reuse these balanced shapes and colors when generating related diagrams or posters.'}`;
      candidates.push({
        score: (matchedEntry ? 2.4 + sharedWithPic.length : 1.9) + Math.random() * 0.55,
        prompt: promptText.slice(0, 300),
        response: body.slice(0, 1200),
        label: matchedEntry ? `visual: ${pic.title} ↔ ${matchedEntry.intent}` : `visual: ${pic.title}`,
        sharedTopics: (sharedWithPic.length ? sharedWithPic : [...traits.shapes.slice(0, 2), ...Array.from(picTopics).slice(0, 2)]).slice(0, 4),
        modality: 'image',
      });
    }
  }

  candidates.sort((a, b) => b.score - a.score);
  const now = Date.now();
  const newBridges: PendingBridgeInsight[] = candidates.slice(0, maxNewBridges).map((c) => ({
    id: stableInsightId(c.prompt),
    prompt: c.prompt,
    response: c.response,
    label: c.label,
    sharedTopics: c.sharedTopics,
    score: Number(c.score.toFixed(2)),
    modality: c.modality,
    createdAt: now,
  }));

  const visualInsightsAdded = newBridges.filter((b) => b.modality === 'image').length;
  const insights = newBridges.map((b) =>
    `${b.modality === 'image' ? 'Image thought' : 'Proposed'} ${b.label} (${b.sharedTopics.slice(0, 2).join(', ')})`
  );

  // 3. Refresh vocabulary, dictionary, bigram, and trigram transition weights (strictly capped)
  const vocabCounts = new Map<string, number>();
  const bigramCounts = new Map<string, Map<string, number>>();
  const trigramCounts = new Map<string, Map<string, number>>();

  const textSources = [
    ...brain.knowledge.map((k) => k.response.slice(0, 1200)),
    ...pictures.map((p) => `${p.title} ${p.tags} ${p.description || ''}`),
  ];

  for (const src of textSources) {
    const toks = tokenizeFast(src);
    for (let i = 0; i < toks.length; i++) {
      const w = toks[i];
      vocabCounts.set(w, (vocabCounts.get(w) || 0) + 1);
      if (i + 1 < toks.length) {
        const next = toks[i + 1];
        let m = bigramCounts.get(w);
        if (!m) {
          m = new Map();
          bigramCounts.set(w, m);
        }
        m.set(next, (m.get(next) || 0) + 1);
      }
      if (i + 2 < toks.length) {
        const key = `${w} ${toks[i + 1]}`;
        const next = toks[i + 2];
        let m = trigramCounts.get(key);
        if (!m) {
          m = new Map();
          trigramCounts.set(key, m);
        }
        m.set(next, (m.get(next) || 0) + 1);
      }
    }
  }

  brain.vocab = Array.from(vocabCounts.entries())
    .sort((a, b) => b[1] - a[1])
    .slice(0, MAX_VOCAB)
    .map(([w]) => w);

  brain.dictionary = buildDictionaryWeights(brain.knowledge);

  const packTransitions = (source: Map<string, Map<string, number>>, limit: number) => {
    const out: Record<string, Array<[string, number]>> = {};
    const ranked = Array.from(source.entries())
      .map(([k, m]) => ({ k, total: Array.from(m.values()).reduce((s, v) => s + v, 0), m }))
      .sort((a, b) => b.total - a.total)
      .slice(0, limit);
    for (const entry of ranked) {
      out[entry.k] = Array.from(entry.m.entries())
        .sort((a, b) => b[1] - a[1])
        .slice(0, 8);
    }
    return out;
  };

  brain.ngrams = packTransitions(bigramCounts, MAX_NGRAMS);
  brain.trigrams = packTransitions(trigramCounts, MAX_TRIGRAMS);

  const elapsedMs = Math.max(1, Math.round(performance.now() - startedAt));
  return {
    newBridges,
    newBridgesAdded: newBridges.length,
    visualInsightsAdded,
    vocabSize: brain.vocab.length,
    ngramKeys: Object.keys(brain.ngrams).length,
    trigramKeys: Object.keys(brain.trigrams).length,
    dictionarySize: Object.keys(brain.dictionary).length,
    elapsedMs,
    insights,
  };
}
