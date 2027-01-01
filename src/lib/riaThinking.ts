import type { ThinkingLevel } from './types';
import { lookupDictionaryDefinition } from './riaDictionary';

export interface LightweightKnowledgeItem {
  id?: string;
  kind?: 'qa' | 'document' | 'dialog' | 'code';
  intent: string;
  prompt: string;
  response: string;
}

export interface LearnedBrainLike {
  version: string;
  vocab?: string[];
  intents?: string[];
  ngrams?: Record<string, Array<[string, number]>>;
  trigrams?: Record<string, Array<[string, number]>>;
  dictionary?: Record<string, string>;
  knowledge: LightweightKnowledgeItem[];
}

export interface PromptUnderstanding {
  intentType:
    | 'math'
    | 'visual_gen'
    | 'file_gen'
    | 'code_gen'
    | 'explain'
    | 'compare'
    | 'summarize'
    | 'brainstorm'
    | 'greeting'
    | 'question'
    | 'command'
    | 'statement';
  topics: string[];
  formatHints: {
    wantsList: boolean;
    wantsSteps: boolean;
    wantsShort: boolean;
    wantsDetailed: boolean;
    wantsCode: boolean;
    fileExt: 'html' | 'css' | 'js' | 'ts' | 'json' | 'csv' | 'md' | 'svg' | 'txt' | 'doc' | 'pdf' | 'png' | null;
  };
  colors: string[];
  questionWord: string | null;
}

export interface CreativeGenerationResult {
  text: string;
  confidence: number;
  isUnknown: boolean;
  reasoningSteps: string[];
  strategy: 'exact_match' | 'synthesized_blend' | 'ngram_creative' | 'tentative_unknown';
  temperature: number;
}

const STOPWORDS = new Set([
  'the', 'and', 'for', 'that', 'this', 'with', 'from', 'your', 'have', 'are', 'was',
  'were', 'will', 'would', 'could', 'should', 'what', 'when', 'where', 'which', 'who',
  'how', 'why', 'into', 'onto', 'upon', 'about', 'above', 'below', 'under', 'over',
  'been', 'being', 'does', 'done', 'also', 'just', 'than', 'then', 'them', 'they',
  'their', 'there', 'here', 'some', 'more', 'most', 'only', 'very', 'even', 'much',
  'such', 'each', 'make', 'made', 'like', 'know', 'can', 'not', 'but', 'all', 'any',
  'you', 'our', 'out', 'use', 'used', 'using', 'yes', 'let', 'its', 'it', 'is', 'in',
  'on', 'at', 'to', 'of', 'as', 'by', 'or', 'an', 'be', 'do', 'if', 'no', 'so', 'up',
  'we', 'me', 'my', 'he', 'she', 'his', 'her', 'him', 'please', 'tell', 'give', 'show',
  'write', 'create', 'generate', 'build', 'draw', 'need', 'want', 'thing', 'things',
  'explain', 'describe', 'define', 'meaning', 'understand', 'help', 'find', 'list',
  'plan', 'brainstorm', 'ideas', 'idea', 'creative', 'suggest', 'concept', 'concepts',
]);

const COLOR_MAP: Record<string, [string, string, string]> = {
  blue: ['#0f2942', '#2563eb', '#93c5fd'],
  ocean: ['#0c4a6e', '#0284c7', '#7dd3fc'],
  sky: ['#0369a1', '#38bdf8', '#e0f2fe'],
  green: ['#064e3b', '#10b981', '#a7f3d0'],
  emerald: ['#064e3b', '#059669', '#6ee7b7'],
  forest: ['#14532d', '#16a34a', '#bbf7d0'],
  red: ['#450a0a', '#dc2626', '#fca5a5'],
  crimson: ['#4c0519', '#e11d48', '#fda4af'],
  orange: ['#431407', '#ea580c', '#fdba74'],
  sunset: ['#7c2d12', '#f97316', '#fde68a'],
  amber: ['#451a03', '#d97706', '#fcd34d'],
  gold: ['#422006', '#eab308', '#fef08a'],
  yellow: ['#713f12', '#facc15', '#fef9c3'],
  purple: ['#2e1065', '#7c3aed', '#c4b5fd'],
  indigo: ['#1e1b4b', '#4f46e5', '#a5b4fc'],
  pink: ['#500724', '#db2777', '#f9a8d4'],
  teal: ['#134e4a', '#0d9488', '#99f6e4'],
  dark: ['#020617', '#1e293b', '#64748b'],
  night: ['#090d1a', '#1e3a5f', '#93c5fd'],
  slate: ['#0f172a', '#475569', '#cbd5e1'],
  warm: ['#431407', '#ea580c', '#fed7aa'],
  cool: ['#0c4a6e', '#2563eb', '#bae6fd'],
};

export function fastTokenize(text: string): string[] {
  return text
    .toLowerCase()
    .replace(/[^a-z0-9\s']/g, ' ')
    .split(/\s+/)
    .filter((t) => t.length > 0);
}

export function thinkingToTemperature(level?: ThinkingLevel | string): number {
  switch (level) {
    case 'minimal':
      return 0.15;
    case 'low':
      return 0.4;
    case 'high':
      return 0.95;
    case 'medium':
    default:
      return 0.68;
  }
}

export function createRng(seed?: number): () => number {
  if (seed === undefined || !Number.isFinite(seed)) {
    return () => Math.random();
  }
  let state = (Math.floor(seed * 100000) >>> 0) || 1;
  return () => {
    state = (Math.imul(state, 1664525) + 1013904223) >>> 0;
    return state / 4294967296;
  };
}

function pickOne<T>(arr: T[], rng: () => number): T {
  return arr[Math.floor(rng() * arr.length) % arr.length];
}

function sampleWeighted(
  candidates: Array<[string, number]>,
  temperature: number,
  rng: () => number
): string | null {
  if (!candidates || candidates.length === 0) return null;
  if (temperature <= 0.12 || candidates.length === 1) {
    return candidates[0][0];
  }
  // Temperature-scaled softmax with nucleus (top-p = 0.9) filtering
  const temp = Math.max(0.15, Math.min(1.5, temperature));
  const scaled = candidates.map(([tok, count]) => ({
    tok,
    w: Math.pow(Math.max(0.01, count), 1 / temp),
  }));
  const total = scaled.reduce((s, x) => s + x.w, 0) || 1;
  let probs = scaled.map((x) => ({ tok: x.tok, p: x.w / total })).sort((a, b) => b.p - a.p);

  let cum = 0;
  const filtered: typeof probs = [];
  for (const item of probs) {
    filtered.push(item);
    cum += item.p;
    if (cum >= 0.9) break;
  }
  const fTotal = filtered.reduce((s, x) => s + x.p, 0) || 1;
  let r = rng() * fTotal;
  for (const item of filtered) {
    r -= item.p;
    if (r <= 0) return item.tok;
  }
  return filtered[0].tok;
}

export function understandPrompt(prompt: string): PromptUnderstanding {
  const lower = prompt.toLowerCase().trim();
  const tokens = fastTokenize(prompt);
  const topics = tokens
    .filter((t) => t.length >= 3 && !STOPWORDS.has(t) && !/^\d+$/.test(t))
    .filter((v, i, a) => a.indexOf(v) === i)
    .slice(0, 10);

  const colors = Object.keys(COLOR_MAP).filter((c) => new RegExp(`\\b${c}\\b`, 'i').test(lower));

  const qMatch = lower.match(/^(what|why|how|when|where|who|which|can|could|should|is|are|do|does)\b/);
  const questionWord = qMatch ? qMatch[1] : null;

  let fileExt: PromptUnderstanding['formatHints']['fileExt'] = null;
  if (/\b(\.pdf|pdf)\b/.test(lower)) fileExt = 'pdf';
  else if (/\b(\.doc|\.docx|word doc|word document|doc file)\b/.test(lower)) fileExt = 'doc';
  else if (/\b(\.txt|text file|plain text|txt file|note file)\b/.test(lower)) fileExt = 'txt';
  else if (/\b(\.png|png file|png image)\b/.test(lower)) fileExt = 'png';
  else if (/\b(csv|spreadsheet|table file)\b/.test(lower)) fileExt = 'csv';
  else if (/\bjson\b/.test(lower)) fileExt = 'json';
  else if (/\b(\.html|html|webpage|web page|landing page|website)\b/.test(lower)) fileExt = 'html';
  else if (/\b(\.css|css)\b/.test(lower) && /\b(file|style|snippet|sheet|button|card|theme|image|export|create|make|generate)\b/.test(lower)) fileExt = 'css';
  else if (/\b(typescript|\.ts)\b/.test(lower) && /\b(file|script|module|function|code)\b/.test(lower)) fileExt = 'ts';
  else if (/\b(javascript|\.js|js file|script)\b/.test(lower) && /\b(file|script|module|function|code|create|make|generate)\b/.test(lower)) fileExt = 'js';
  else if (/\b(markdown|\.md|readme|report doc)\b/.test(lower)) fileExt = 'md';
  else if (/\b(\.svg|svg)\b/.test(lower) && /\b(file|export|code|create|make|generate|save)\b/.test(lower)) fileExt = 'svg';

  const wantsVisual =
    fileExt !== 'png' &&
    /(draw|create|generate|make|render|design|sketch|paint|illustrate|show)\s+(?:me\s+)?(?:an?\s+)?(?:[a-z]+\s+){0,2}(image|visual|svg|diagram|illustration|picture|art|poster|banner|logo|chart|icon|card|landscape|scene|graph)/i.test(
      lower
    );
  const wantsFile =
    !wantsVisual &&
    (Boolean(fileExt && /\b(create|generate|write|build|export|make|produce|save|send|convert)\b/i.test(lower)) ||
      /(create|generate|write|build|export|make|produce|save|send)\s+(?:me\s+)?(?:an?\s+)?(?:[a-z]+\s+){0,2}(file|pdf|doc|docx|word|txt|text|png|csv|json|html|webpage|web page|landing page|markdown|md|readme|stylesheet|css|js|javascript|svg|document|report)/i.test(
        lower
      ));
  const wantsCode =
    !wantsFile &&
    /(write|create|build|show|give|implement|code|function|snippet|class|algorithm|example)\b/i.test(lower) &&
    /\b(code|javascript|typescript|python|html|css|sql|react|function|api|fetch|loop|sort|array|component|script)\b/i.test(
      lower
    );

  let intentType: PromptUnderstanding['intentType'] = 'statement';
  if (/^(?:hi|hello|hey|yo|good morning|good afternoon|good evening|greetings|sup)\b/.test(lower) && tokens.length <= 6) {
    intentType = 'greeting';
  } else if (wantsVisual) {
    intentType = 'visual_gen';
  } else if (wantsFile) {
    intentType = 'file_gen';
  } else if (wantsCode) {
    intentType = 'code_gen';
  } else if (/\b(compare|versus|vs\.?|difference between|better than)\b/.test(lower)) {
    intentType = 'compare';
  } else if (/\b(summarize|summary|tl;dr|tldr|key points|recap)\b/.test(lower)) {
    intentType = 'summarize';
  } else if (/\b(brainstorm|ideas?|suggest|come up with|creative|invent|story|poem|slogan|names? for)\b/.test(lower)) {
    intentType = 'brainstorm';
  } else if (/\b(explain|describe|meaning of|what is|how does|how do|why is|why does|tell me about)\b/.test(lower)) {
    intentType = 'explain';
  } else if (lower.includes('?') || questionWord) {
    intentType = 'question';
  } else if (/^(create|make|list|plan|outline|design|help|find|check|analyze|inspect|fix|improve)\b/.test(lower)) {
    intentType = 'command';
  }

  return {
    intentType,
    topics,
    formatHints: {
      wantsList: /\b(list|bullets?|points?|items?|ideas?)\b/.test(lower),
      wantsSteps: /\b(steps?|guide|how to|tutorial|walkthrough)\b/.test(lower),
      wantsShort: /\b(short|brief|quick|concise|one line|tldr|tl;dr)\b/.test(lower),
      wantsDetailed: /\b(detailed|deep|thorough|explain well|in depth|comprehensive)\b/.test(lower),
      wantsCode: wantsCode || /\b(code|snippet|example)\b/.test(lower),
      fileExt,
    },
    colors,
    questionWord,
  };
}

function splitSentences(text: string): string[] {
  return text
    .replace(/```[\s\S]*?```/g, ' ')
    .split(/(?<=[.!?])\s+|\n+/)
    .map((s) => s.trim())
    .filter((s) => s.length >= 16 && s.length <= 280);
}

/**
 * Generates prose directly from ria's learned trigram/bigram weights & vocabulary
 * using temperature + top-p sampling so identical prompts yield varied, organic phrasing.
 */
export function generateFromLearnedModel(
  brain: LearnedBrainLike,
  seedTopics: string[],
  opts: { maxWords?: number; temperature?: number; seed?: number } = {}
): string {
  const ngrams = brain.ngrams || {};
  const trigrams = brain.trigrams || {};
  const keys = Object.keys(ngrams);
  if (keys.length === 0) return '';

  const temp = opts.temperature ?? 0.68;
  const maxWords = opts.maxWords ?? 32;
  const rng = createRng(opts.seed);

  // Pick a context start anchored to the prompt's topics when present in learned vocabulary
  const matchedStarts = seedTopics.filter((t) => ngrams[t]?.length);
  let w2 = matchedStarts.length > 0 ? pickOne(matchedStarts, rng) : '';
  let w1 = '';
  if (!w2) {
    const singleKeys = keys.filter((k) => !k.includes(' ') && k.length >= 3);
    if (singleKeys.length === 0) return '';
    w2 = pickOne(singleKeys, rng);
  }

  const out: string[] = [w2];
  const recent = new Set<string>([w2]);

  for (let i = 0; i < maxWords; i++) {
    const triKey = w1 ? `${w1} ${w2}` : '';
    const candidates =
      (triKey && trigrams[triKey]?.length ? trigrams[triKey] : undefined) ||
      (triKey && ngrams[triKey]?.length ? ngrams[triKey] : undefined) ||
      ngrams[w2];
    if (!candidates || candidates.length === 0) break;

    // Discourage short loops by gently penalizing immediately repeating words
    const adjusted: Array<[string, number]> = candidates.map(([tok, cnt]) => [
      tok,
      recent.has(tok) && out.length > 4 ? Math.max(0.1, cnt * 0.35) : cnt,
    ]);
    const next = sampleWeighted(adjusted, temp, rng);
    if (!next) break;
    out.push(next);
    if (out.length > 10) recent.delete(out[out.length - 10]);
    recent.add(next);
    w1 = w2;
    w2 = next;
  }

  const sentence = out.join(' ').trim();
  if (!sentence) return '';
  return sentence.charAt(0).toUpperCase() + sentence.slice(1).replace(/[,\s]+$/, '') + '.';
}

/**
 * Generates varied, context-aware responses using ria's learned knowledge, vocabulary,
 * and weights. Returns `isUnknown: true` when confidence is low so the client can
 * silently queue the prompt for Admin teaching.
 */
export function synthesizeIntelligentResponse(opts: {
  prompt: string;
  understanding: PromptUnderstanding;
  brain: LearnedBrainLike | null;
  rankedKnowledge: Array<{ item: LightweightKnowledgeItem; score: number }>;
  predictedIntent?: string;
  intentConfidence?: number;
  thinkingLevel?: ThinkingLevel;
  temperature?: number;
  seed?: number;
}): CreativeGenerationResult {
  const {
    prompt,
    understanding,
    brain,
    rankedKnowledge,
    predictedIntent = 'general',
    intentConfidence = 0,
    thinkingLevel = 'medium',
  } = opts;
  const temperature = opts.temperature ?? thinkingToTemperature(thinkingLevel);
  const rng = createRng(opts.seed);
  const reasoningSteps: string[] = [
    `Understanding: intent=${understanding.intentType}, topics=[${understanding.topics.slice(0, 5).join(', ') || 'none'}], temp=${temperature.toFixed(2)} (${thinkingLevel}).`,
  ];

  const top1 = rankedKnowledge[0];
  const top2 = rankedKnowledge[1];
  const hasRichBrain = Boolean(brain && brain.knowledge.length > 0);
  const isGreeting = understanding.intentType === 'greeting';

  // Friendly varied greeting (always varies even at the same thinking level)
  if (isGreeting && (!top1 || top1.score < 0.72 || rng() < 0.85)) {
    const greetings = [
      'Hey! Good to hear from you. What are we thinking through today?',
      'Hello! I am ria — ready to reason through questions, analyze files or images, or create something new.',
      'Hi there! Ask me a question, share an image or file, or tell me what you want to build.',
      'Good to see you! I am listening — what would you like to explore or create?',
      'Hey there! Bring me an idea, a word to define, or a visual to create.',
    ];
    const extra =
      brain && brain.vocab && brain.vocab.length > 20 && (thinkingLevel === 'high' || rng() < 0.4)
        ? ` My current brain holds ${brain.knowledge.length} learned concept(s) and ${brain.vocab.length.toLocaleString()} vocabulary token(s).`
        : '';
    reasoningSteps.push('Generated varied greeting from dialog policy.');
    return {
      text: pickOne(greetings, rng) + extra,
      confidence: 0.92,
      isUnknown: false,
      reasoningSteps,
      strategy: 'exact_match',
      temperature,
    };
  }

  // Dictionary weights lookup for explicit definitions or single-word lookups
  const dictHit = lookupDictionaryDefinition(prompt, brain?.dictionary);
  if (dictHit && (!top1 || top1.score < 0.65)) {
    const dictLeads = [
      `**${dictHit.term}** — ${dictHit.definition}`,
      `Here is the definition of **${dictHit.term}**: ${dictHit.definition}`,
      `From my dictionary weights, **${dictHit.term}** means: ${dictHit.definition}`,
      `In plain terms, **${dictHit.term}** is defined as: ${dictHit.definition}`,
    ];
    const vocabFollow = brain
      ? generateFromLearnedModel(brain, [dictHit.term, ...understanding.topics], {
          maxWords: 16,
          temperature: Math.max(0.45, temperature),
          seed: opts.seed,
        })
      : '';
    const extraNote =
      vocabFollow && !vocabFollow.toLowerCase().includes(dictHit.definition.slice(0, 18).toLowerCase()) && (thinkingLevel === 'high' || rng() < 0.5)
        ? `\n\n*Related context:* ${vocabFollow}`
        : '';
    reasoningSteps.push(`Resolved "${dictHit.term}" from dictionary weights.`);
    return {
      text: `${pickOne(dictLeads, rng)}${extraNote}`,
      confidence: 0.88,
      isUnknown: false,
      reasoningSteps,
      strategy: 'exact_match',
      temperature,
    };
  }

  const vocabHitRatio =
    brain?.vocab && brain.vocab.length > 0 && understanding.topics.length > 0
      ? understanding.topics.filter((t) => brain.vocab!.includes(t)).length / understanding.topics.length
      : 0;

  // Creative brainstorm prompts should always yield varied, shuffled angles + learned vocab phrasing
  if (understanding.intentType === 'brainstorm' && understanding.topics.length > 0) {
    const t = understanding.topics[0];
    const t2 = understanding.topics[1] || 'experience';
    const angleSeeds = [
      `Start simple: a clear, focused ${t} built around speed and everyday usability.`,
      `Flip the usual approach: reimagine ${t} as a collaborative ${t2} people can customize.`,
      `Pair ${t} with clear visual feedback so users see progress immediately.`,
      `Make a lightweight offline-first version of ${t} that works anywhere with zero setup.`,
      `Combine ${t} with smart presets that adapt as users interact with it.`,
      `Design ${t} around one unforgettable workflow before adding extra tools.`,
    ];
    const shuffled = [...angleSeeds].sort(() => rng() - 0.5).slice(0, thinkingLevel === 'high' ? 4 : 3);
    const vocabThought = brain
      ? generateFromLearnedModel(brain, understanding.topics, { maxWords: 20, temperature, seed: opts.seed })
      : '';
    const extraKnowledge =
      top1 && top1.score >= 0.3
        ? `\n\n*Grounded note from training:* ${pickOne(splitSentences(top1.item.response), rng) || top1.item.response.slice(0, 160)}`
        : '';
    const headers = [
      `Here are a few fresh directions for **${understanding.topics.slice(0, 3).join(' ')}**:`,
      `Thinking creatively about **${understanding.topics.slice(0, 3).join(' ')}** — try these angles:`,
      `A few distinct ways to approach **${understanding.topics.slice(0, 3).join(' ')}**:`,
    ];
    reasoningSteps.push('Creative brainstorm synthesized from prompt concepts + learned vocabulary.');
    return {
      text:
        `${pickOne(headers, rng)}\n\n` +
        shuffled.map((s, i) => `${i + 1}. ${s}`).join('\n') +
        extraKnowledge +
        (vocabThought ? `\n\n*From my learned phrasing:* ${vocabThought}` : ''),
      confidence: Number((0.48 + vocabHitRatio * 0.16).toFixed(2)),
      isUnknown: vocabHitRatio < 0.2,
      reasoningSteps,
      strategy: 'ngram_creative',
      temperature,
    };
  }

  // Strong single match — always generate varied framing & fresh angles even at the same thinking level
  if (top1 && top1.score >= 0.42) {
    const base = top1.item.response.trim();
    const isCode = /```/.test(base);
    let text = base;
    const effectiveTemp = Math.max(0.45, temperature);

    if (!isCode && understanding.intentType !== 'code_gen') {
      const sents = splitSentences(base);
      if (sents.length >= 3 && understanding.formatHints.wantsShort) {
        text = sents.slice(0, 2).join(' ');
        reasoningSteps.push('Condensed answer to match concise prompt intent.');
      } else {
        const openers = [
          'Looking at what I have learned: ',
          'Here is my take on that — ',
          'From my trained knowledge: ',
          'To put it clearly: ',
          'Based on my weights: ',
        ];
        const closers = [
          '',
          '\n\nAsk me to dive deeper, compare angles, or create a file/visual for this.',
          '\n\nI can also rephrase this or connect it to a related topic if you want.',
        ];
        const chosenOpener = pickOne(openers, rng);
        const chosenBody =
          sents.length >= 3 && rng() < 0.35
            ? [sents[0], ...sents.slice(1).sort(() => rng() - 0.5)].join(' ')
            : base;
        text = `${chosenOpener}${chosenBody}`;

        if (top2 && top2.score >= 0.22 && top2.item.response !== top1.item.response && rng() < 0.7) {
          const relatedSentences = splitSentences(top2.item.response);
          if (relatedSentences.length > 0) {
            const insight = pickOne(relatedSentences, rng);
            const connectors = [
              '\n\n**Related angle from my training:** ',
              '\n\n**Connecting another learned idea:** ',
              '\n\n**Worth noting alongside this:** ',
            ];
            text += `${pickOne(connectors, rng)}${insight}`;
            reasoningSteps.push(
              `Blended top knowledge "${top1.item.intent}" (${top1.score.toFixed(2)}) with related "${top2.item.intent}" (${top2.score.toFixed(2)}).`
            );
          }
        } else if (brain && rng() < 0.55) {
          const genLine = generateFromLearnedModel(brain, understanding.topics, {
            maxWords: 16,
            temperature: effectiveTemp,
            seed: opts.seed,
          });
          if (genLine && genLine.length > 18 && !text.toLowerCase().includes(genLine.slice(0, 16).toLowerCase())) {
            text += `\n\n*Additional thought:* ${genLine}`;
            reasoningSteps.push('Added varied n-gram continuation at same thinking level.');
          } else {
            text += pickOne(closers, rng);
          }
        } else {
          reasoningSteps.push(`Strong match on "${top1.item.intent}" (score ${top1.score.toFixed(2)}) with varied framing.`);
        }
      }
    } else {
      reasoningSteps.push(`Strong code/structured match on "${top1.item.intent}" (score ${top1.score.toFixed(2)}).`);
    }

    return {
      text,
      confidence: Math.min(0.98, Math.max(0.55, top1.score + 0.18)),
      isUnknown: false,
      reasoningSteps,
      strategy: text === base ? 'exact_match' : 'synthesized_blend',
      temperature,
    };
  }

  // Medium match — require real prompt-topic overlap before synthesizing a known answer
  const pool = rankedKnowledge.filter((r) => r.score >= 0.18).slice(0, 3);
  const pooledCorpusText = pool
    .map((r) => `${r.item.intent} ${r.item.prompt} ${r.item.response}`.toLowerCase())
    .join(' ');
  const topicMatchRatio =
    understanding.topics.length > 0
      ? understanding.topics.filter((t) => pooledCorpusText.includes(t)).length / understanding.topics.length
      : 0;

  if (top1 && top1.score >= 0.24 && hasRichBrain && (understanding.topics.length < 2 || topicMatchRatio >= 0.35)) {
    const sentences: string[] = [];
    for (const entry of pool) {
      const parts = splitSentences(entry.item.response);
      if (parts.length > 0) {
        sentences.push(parts[Math.floor(rng() * Math.min(2, parts.length))]);
      }
    }
    const uniqueSents = Array.from(new Set(sentences));
    const vocabDraft = brain
      ? generateFromLearnedModel(brain, understanding.topics, { maxWords: 22, temperature, seed: opts.seed })
      : '';

    const topicLabel = understanding.topics.slice(0, 3).join(', ') || prompt.slice(0, 40);
    const leadIns = [
      `Based on what I understand about **${topicLabel}**:`,
      `Connecting what I have learned related to **${topicLabel}**:`,
      `Here is my synthesis on **${topicLabel}** using my trained weights:`,
    ];

    const body =
      uniqueSents.length > 0
        ? understanding.formatHints.wantsList
          ? uniqueSents.map((s) => `- ${s}`).join('\n')
          : uniqueSents.join(' ')
        : top1.item.response;

    const draftNote =
      vocabDraft && thinkingLevel === 'high' && !body.includes(vocabDraft.slice(0, 20))
        ? `\n\n*Extended thought from learned vocabulary:* ${vocabDraft}`
        : '';

    reasoningSteps.push(
      `Synthesized response from ${pool.length} partial match(es) (top score ${top1.score.toFixed(2)}, topicOverlap=${(topicMatchRatio * 100).toFixed(0)}%, predicted intent "${predictedIntent}").`
    );

    const conf = Math.min(0.72, top1.score + 0.14 + topicMatchRatio * 0.18 + intentConfidence * 0.08);
    return {
      text: `${pickOne(leadIns, rng)}\n\n${body}${draftNote}`,
      confidence: Number(conf.toFixed(2)),
      isUnknown: conf < 0.44 || (understanding.topics.length >= 2 && topicMatchRatio < 0.4),
      reasoningSteps,
      strategy: 'synthesized_blend',
      temperature,
    };
  }

  // Low confidence / unknown prompt — transparently respond & flag `isUnknown: true` for Admin queue!
  const generated = brain
    ? generateFromLearnedModel(brain, understanding.topics, { maxWords: 26, temperature, seed: opts.seed })
    : '';
  const uncertainOpeners = [
    `I am still learning about **${understanding.topics.slice(0, 3).join(', ') || prompt.slice(0, 50)}**, so I don't want to guess wildly.`,
    `That topic (**${understanding.topics.slice(0, 3).join(', ') || prompt.slice(0, 50)}**) is outside what I have been strongly trained on yet.`,
    `I understand you're asking about **${understanding.topics.slice(0, 3).join(', ') || prompt.slice(0, 50)}**, though my trained memory doesn't cover it clearly yet.`,
  ];

  reasoningSteps.push(
    `Low confidence (top=${(top1?.score ?? 0).toFixed(2)}, vocabHit=${(vocabHitRatio * 100).toFixed(0)}%, intent="${predictedIntent}"). Marked unknown for Admin training.`
  );

  const tentativeText =
    pickOne(uncertainOpeners, rng) +
    (generated && vocabHitRatio > 0
      ? `\n\n**Tentative thought from my learned vocabulary:** ${generated}`
      : '') +
    `\n\nI've noted this gap so my training team can teach me how to answer it accurately.`;

  return {
    text: tentativeText,
    confidence: Number(Math.max(0.08, Math.min(0.32, (top1?.score ?? 0) + vocabHitRatio * 0.1)).toFixed(2)),
    isUnknown: true,
    reasoningSteps,
    strategy: 'tentative_unknown',
    temperature,
  };
}

function escapeXml(str: string): string {
  return str
    .replace(/&/g, '&amp;')
    .replace(/</g, '&lt;')
    .replace(/>/g, '&gt;')
    .replace(/"/g, '&quot;')
    .replace(/'/g, '&#39;');
}

function resolvePalette(colors: string[], lower: string, rng: () => number): [string, string, string] {
  for (const c of colors) {
    if (COLOR_MAP[c]) return COLOR_MAP[c];
  }
  if (/ocean|sea|water|wave|fish|sky/.test(lower)) return COLOR_MAP.ocean;
  if (/sun|fire|desert|autumn|sunset|sunrise|warm/.test(lower)) return COLOR_MAP.sunset;
  if (/forest|tree|leaf|plant|nature|garden|mountain/.test(lower)) return COLOR_MAP.emerald;
  if (/night|space|star|moon|galaxy|cosmos/.test(lower)) return COLOR_MAP.night;
  if (/royal|magic|abstract|dream/.test(lower)) return COLOR_MAP.indigo;
  const palettes = [COLOR_MAP.blue, COLOR_MAP.teal, COLOR_MAP.indigo, COLOR_MAP.emerald, COLOR_MAP.slate];
  return pickOne(palettes, rng);
}

/**
 * Creative, parameterized SVG synthesizer — varies layout, lighting, geometry, and palette
 * using the prompt's topics, requested colors, and a sampling seed.
 */
export function synthesizeCreativeSvg(
  prompt: string,
  options: { seed?: number; learnedWords?: string[] } = {}
): { title: string; svg: string; description: string } {
  const rng = createRng(options.seed);
  const understanding = understandPrompt(prompt);
  const lower = prompt.toLowerCase();
  const [dark, primary, light] = resolvePalette(understanding.colors, lower, rng);
  const safeTitle = escapeXml(prompt.replace(/^(draw|create|generate|make|render|design)\s+(me\s+)?(an?\s+)?/i, '').slice(0, 48) || 'ria Visual');
  const subtitle = escapeXml(
    understanding.topics.slice(0, 4).join(' · ') || (options.learnedWords?.slice(0, 3).join(' · ') || 'Created by ria')
  );

  // 1. Chart / Graph scene
  if (/\b(chart|graph|bar|plot|analytics|metrics|growth|trend|dashboard)\b/.test(lower)) {
    const bars = Array.from({ length: 6 }, (_, i) => {
      const h = Math.round(70 + rng() * 210);
      const x = 110 + i * 102;
      const y = 390 - h;
      const val = Math.round(h / 2.8);
      return `<rect x="${x}" y="${y}" width="64" height="${h}" rx="8" fill="url(#bar)" opacity="${(0.65 + (i % 3) * 0.15).toFixed(2)}"/>
        <text x="${x + 32}" y="${y - 10}" text-anchor="middle" font-family="system-ui,sans-serif" font-size="13" font-weight="600" fill="${light}">${val}</text>`;
    }).join('\n');
    const svg = `<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 800 500" width="800" height="500">
  <defs>
    <linearGradient id="bg" x1="0" y1="0" x2="1" y2="1"><stop offset="0%" stop-color="${dark}"/><stop offset="100%" stop-color="#0f172a"/></linearGradient>
    <linearGradient id="bar" x1="0" y1="0" x2="0" y2="1"><stop offset="0%" stop-color="${light}"/><stop offset="100%" stop-color="${primary}"/></linearGradient>
  </defs>
  <rect width="800" height="500" fill="url(#bg)"/>
  <text x="56" y="64" font-family="system-ui,sans-serif" font-size="24" font-weight="700" fill="#ffffff">${safeTitle}</text>
  <text x="56" y="90" font-family="system-ui,sans-serif" font-size="13" fill="${light}" opacity="0.8">${subtitle}</text>
  <line x1="80" y1="390" x2="730" y2="390" stroke="${light}" stroke-opacity="0.35" stroke-width="1.5"/>
  <line x1="80" y1="290" x2="730" y2="290" stroke="${light}" stroke-opacity="0.12" stroke-dasharray="6 6"/>
  <line x1="80" y1="190" x2="730" y2="190" stroke="${light}" stroke-opacity="0.12" stroke-dasharray="6 6"/>
  ${bars}
</svg>`;
    return { title: safeTitle, svg, description: 'Data chart composed creatively by ria.' };
  }

  // 2. Landscape / Ocean / Mountain / Sky scene
  if (/\b(ocean|sea|wave|fish|boat|sun|sunrise|sunset|sky|mountain|hill|landscape|forest|tree|island|nature)\b/.test(lower)) {
    const sunX = Math.round(180 + rng() * 440);
    const sunY = Math.round(105 + rng() * 85);
    const hasWater = /\b(ocean|sea|wave|fish|boat|water|island)\b/.test(lower);
    const ridge1 = Math.round(190 + rng() * 65);
    const ridge2 = Math.round(230 + rng() * 55);
    const svg = `<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 800 500" width="800" height="500">
  <defs>
    <linearGradient id="sky" x1="0" y1="0" x2="0" y2="1"><stop offset="0%" stop-color="${dark}"/><stop offset="65%" stop-color="${primary}"/><stop offset="100%" stop-color="${light}"/></linearGradient>
    <linearGradient id="ground" x1="0" y1="0" x2="0" y2="1"><stop offset="0%" stop-color="${primary}"/><stop offset="100%" stop-color="${dark}"/></linearGradient>
  </defs>
  <rect width="800" height="500" fill="url(#sky)"/>
  <circle cx="${sunX}" cy="${sunY}" r="96" fill="${light}" opacity="0.18"/>
  <circle cx="${sunX}" cy="${sunY}" r="54" fill="#fef3c7" opacity="0.92"/>
  ${
    hasWater
      ? `<path d="M0 315 Q200 280 400 315 T800 308 L800 500 L0 500 Z" fill="url(#ground)"/>
         <path d="M0 365 Q180 335 380 365 T800 355 L800 500 L0 500 Z" fill="${dark}" opacity="0.48"/>
         <ellipse cx="${sunX}" cy="350" rx="68" ry="8" fill="#fef3c7" opacity="0.35"/>`
      : `<polygon points="0,380 180,${ridge1} 360,360 560,${ridge2} 800,320 800,500 0,500" fill="${primary}" opacity="0.88"/>
         <polygon points="0,420 260,${ridge2 + 30} 480,390 670,${ridge1 + 70} 800,410 800,500 0,500" fill="${dark}"/>`
  }
  <text x="44" y="458" font-family="system-ui,sans-serif" font-size="22" font-weight="600" fill="#f8fafc">${safeTitle}</text>
</svg>`;
    return { title: safeTitle, svg, description: 'Scenic landscape composed creatively by ria.' };
  }

  // 3. Architecture / Network / Flow diagram
  if (/\b(architecture|diagram|flow|pipeline|network|brain|system|neural|workflow|map)\b/.test(lower)) {
    const labels = understanding.topics.length >= 3
      ? understanding.topics.slice(0, 3).map((t) => t.charAt(0).toUpperCase() + t.slice(1))
      : ['Input', 'Reasoning', 'Output'];
    const svg = `<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 800 500" width="800" height="500">
  <defs>
    <linearGradient id="bg" x1="0" y1="0" x2="1" y2="1"><stop offset="0%" stop-color="#f8fafc"/><stop offset="100%" stop-color="${light}" stop-opacity="0.35"/></linearGradient>
  </defs>
  <rect width="800" height="500" fill="url(#bg)"/>
  <rect x="48" y="54" width="704" height="392" rx="18" fill="#ffffff" stroke="#cbd5e1" stroke-width="1.5"/>
  <text x="84" y="114" font-family="system-ui,sans-serif" font-size="26" font-weight="700" fill="#0f172a">${safeTitle}</text>
  <text x="84" y="142" font-family="system-ui,sans-serif" font-size="13" fill="#64748b">${subtitle}</text>
  <rect x="84" y="218" width="176" height="92" rx="14" fill="${light}" fill-opacity="0.3" stroke="${primary}" stroke-width="1.5"/>
  <text x="172" y="270" text-anchor="middle" font-family="system-ui,sans-serif" font-size="15" font-weight="600" fill="${dark}">${escapeXml(labels[0])}</text>
  <line x1="260" y1="264" x2="312" y2="264" stroke="${primary}" stroke-width="2.5"/>
  <rect x="312" y="218" width="176" height="92" rx="14" fill="${dark}"/>
  <text x="400" y="270" text-anchor="middle" font-family="system-ui,sans-serif" font-size="15" font-weight="600" fill="#ffffff">${escapeXml(labels[1])}</text>
  <line x1="488" y1="264" x2="540" y2="264" stroke="${primary}" stroke-width="2.5"/>
  <rect x="540" y="218" width="176" height="92" rx="14" fill="#f1f5f9" stroke="#94a3b8" stroke-width="1.5"/>
  <text x="628" y="270" text-anchor="middle" font-family="system-ui,sans-serif" font-size="15" font-weight="600" fill="#0f172a">${escapeXml(labels[2])}</text>
</svg>`;
    return { title: safeTitle, svg, description: 'System diagram synthesized creatively by ria.' };
  }

  // 4. Generative geometric poster / emblem / card artwork (unique per seed)
  const shapes: string[] = [];
  const count = 4 + Math.floor(rng() * 4);
  for (let i = 0; i < count; i++) {
    const cx = Math.round(140 + rng() * 520);
    const cy = Math.round(90 + rng() * 300);
    const r = Math.round(36 + rng() * 96);
    const fill = i % 2 === 0 ? primary : light;
    const op = (0.14 + rng() * 0.28).toFixed(2);
    if (i % 3 === 0) {
      shapes.push(`<circle cx="${cx}" cy="${cy}" r="${r}" fill="${fill}" opacity="${op}"/>`);
    } else if (i % 3 === 1) {
      const rot = Math.round(rng() * 60 - 30);
      shapes.push(`<rect x="${cx - r}" y="${cy - r * 0.6}" width="${r * 2}" height="${r * 1.2}" rx="20" fill="${fill}" opacity="${op}" transform="rotate(${rot} ${cx} ${cy})"/>`);
    } else {
      shapes.push(`<polygon points="${cx},${cy - r} ${cx + r * 0.9},${cy + r * 0.65} ${cx - r * 0.9},${cy + r * 0.65}" fill="${fill}" opacity="${op}"/>`);
    }
  }
  const svg = `<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 800 500" width="800" height="500">
  <defs>
    <linearGradient id="bg" x1="0" y1="0" x2="1" y2="1"><stop offset="0%" stop-color="${dark}"/><stop offset="100%" stop-color="#0f172a"/></linearGradient>
  </defs>
  <rect width="800" height="500" fill="url(#bg)"/>
  ${shapes.join('\n  ')}
  <rect x="64" y="330" width="672" height="110" rx="16" fill="#0f172a" fill-opacity="0.55" stroke="${light}" stroke-opacity="0.28"/>
  <text x="96" y="382" font-family="system-ui,sans-serif" font-size="28" font-weight="700" fill="#ffffff">${safeTitle}</text>
  <text x="96" y="412" font-family="system-ui,sans-serif" font-size="14" fill="${light}">${subtitle}</text>
</svg>`;
  return { title: safeTitle, svg, description: 'Geometric poster composed creatively by ria.' };
}

/**
 * Generates tailored downloadable files (HTML, CSS, JS, TS, JSON, CSV, MD)
 * using the prompt's topic, palette, and learned knowledge.
 */
export function synthesizeCreativeFile(
  prompt: string,
  brain: LearnedBrainLike | null,
  options: { seed?: number } = {}
): { name: string; mimeType: string; content: string } {
  const rng = createRng(options.seed);
  const understanding = understandPrompt(prompt);
  const [dark, primary, light] = resolvePalette(understanding.colors, prompt.toLowerCase(), rng);
  const topicTitle =
    understanding.topics.slice(0, 4).map((w) => w.charAt(0).toUpperCase() + w.slice(1)).join(' ') || 'ria Document';
  const slug =
    understanding.topics.slice(0, 3).join('_').replace(/[^a-z0-9_]/g, '') || 'ria_output';
  const ext = understanding.formatHints.fileExt || 'html';

  const relevant = (brain?.knowledge || [])
    .filter((k) => understanding.topics.some((t) => `${k.prompt} ${k.response}`.toLowerCase().includes(t)))
    .slice(0, 6);

  if (ext === 'csv') {
    const rows =
      relevant.length > 0
        ? relevant.map((k) => `"${k.intent}","${k.prompt.replace(/"/g, '""').slice(0, 80)}","${k.response.replace(/"/g, '""').replace(/\n/g, ' ').slice(0, 120)}"`)
        : understanding.topics.length > 0
          ? understanding.topics.map((t, i) => `"${i + 1}","${t}","Generated by ria"`)
          : ['"1","overview","Ready for data"'];
    return {
      name: `${slug}.csv`,
      mimeType: 'text/csv',
      content: `category,item,notes\n${rows.join('\n')}`,
    };
  }

  if (ext === 'json') {
    return {
      name: `${slug}.json`,
      mimeType: 'application/json',
      content: JSON.stringify(
        {
          title: topicTitle,
          prompt,
          topics: understanding.topics,
          palette: { dark, primary, light },
          relatedKnowledge: relevant.map((r) => ({ intent: r.intent, prompt: r.prompt, response: r.response.slice(0, 260) })),
          model: brain ? `ria-core-v${brain.version}` : 'ria-core',
          createdAt: new Date().toISOString(),
        },
        null,
        2
      ),
    };
  }

  if (ext === 'md') {
    const sections =
      relevant.length > 0
        ? relevant.map((r) => `## ${r.intent}\n\n${r.response}`).join('\n\n')
        : understanding.topics.map((t) => `## ${t.charAt(0).toUpperCase() + t.slice(1)}\n\nOutline and notes for ${t}.`).join('\n\n') ||
          '## Overview\n\nGenerated natively by ria.';
    return {
      name: `${slug}.md`,
      mimeType: 'text/markdown',
      content: `# ${topicTitle}\n\n> Prompt: ${prompt}\n\n${sections}\n`,
    };
  }

  if (ext === 'css') {
    return {
      name: `${slug}.css`,
      mimeType: 'text/css',
      content: `:root {\n  --${slug}-dark: ${dark};\n  --${slug}-primary: ${primary};\n  --${slug}-light: ${light};\n}\n\n.${slug}-card {\n  padding: 24px;\n  border-radius: 16px;\n  background: linear-gradient(135deg, var(--${slug}-dark), var(--${slug}-primary));\n  color: #f8fafc;\n  font-family: system-ui, -apple-system, sans-serif;\n}\n\n.${slug}-button {\n  display: inline-flex;\n  align-items: center;\n  padding: 10px 18px;\n  border: none;\n  border-radius: 10px;\n  background: var(--${slug}-light);\n  color: var(--${slug}-dark);\n  font-weight: 600;\n  cursor: pointer;\n}\n`,
    };
  }

  if (ext === 'js' || ext === 'ts') {
    const fnName = slug.replace(/_([a-z])/g, (_, c) => c.toUpperCase()).replace(/[^a-zA-Z0-9]/g, '') || 'runTask';
    const content =
      ext === 'ts'
        ? `export interface ${topicTitle.replace(/\s+/g, '') || 'Task'}Result {\n  topic: string;\n  createdAt: string;\n  items: string[];\n}\n\nexport function ${fnName}(input: string[]): ${topicTitle.replace(/\s+/g, '') || 'Task'}Result {\n  const cleaned = input.map((item) => item.trim()).filter(Boolean);\n  return {\n    topic: ${JSON.stringify(topicTitle)},\n    createdAt: new Date().toISOString(),\n    items: cleaned,\n  };\n}\n`
        : `export function ${fnName}(input = []) {\n  const cleaned = input.map((item) => String(item).trim()).filter(Boolean);\n  return {\n    topic: ${JSON.stringify(topicTitle)},\n    createdAt: new Date().toISOString(),\n    items: cleaned,\n  };\n}\n`;
    return {
      name: `${slug}.${ext}`,
      mimeType: 'text/plain',
      content,
    };
  }

  if (ext === 'txt') {
    const bodyLines =
      relevant.length > 0
        ? relevant.map((r) => `[${r.intent.toUpperCase()}]\n${r.response}`)
        : understanding.topics.length > 0
          ? understanding.topics.map((t) => `- ${t.charAt(0).toUpperCase() + t.slice(1)}: notes prepared for ${topicTitle}.`)
          : ['Created natively by ria.'];
    return {
      name: `${slug}.txt`,
      mimeType: 'text/plain',
      content: `${topicTitle}\n${'='.repeat(Math.max(12, topicTitle.length))}\nPrompt: ${prompt}\nCreated: ${new Date().toISOString()}\n\n${bodyLines.join('\n\n')}\n`,
    };
  }

  if (ext === 'pdf') {
    const bodyLines =
      relevant.length > 0
        ? relevant.map((r) => `${r.intent.toUpperCase()}\n${r.response}`)
        : understanding.topics.length > 0
          ? understanding.topics.map((t) => `${t.charAt(0).toUpperCase() + t.slice(1)}: Structured overview and practical details for ${topicTitle}.`)
          : ['Structured PDF document generated natively by ria.'];
    return {
      name: `${slug}.pdf`,
      mimeType: 'application/pdf',
      content: `Prompt: ${prompt}\nDate: ${new Date().toLocaleDateString()}\n\n${bodyLines.join('\n\n')}\n`,
    };
  }

  if (ext === 'doc') {
    const bodyHtml = (
      relevant.length > 0
        ? relevant.map((r) => `<h2>${escapeXml(r.intent)}</h2><p>${escapeXml(r.response).replace(/\n/g, '<br/>')}</p>`)
        : understanding.topics.map((t) => `<h2>${escapeXml(t.charAt(0).toUpperCase() + t.slice(1))}</h2><p>Notes and key points for ${escapeXml(t)} in ${escapeXml(topicTitle)}.</p>`)
    ).join('\n');
    const docHtml = `<!DOCTYPE html>
<html xmlns:o="urn:schemas-microsoft-com:office:office" xmlns:w="urn:schemas-microsoft-com:office:word" xmlns="http://www.w3.org/TR/REC-html40">
<head>
  <meta charset="utf-8" />
  <title>${escapeXml(topicTitle)}</title>
  <style>
    body { font-family: Calibri, Arial, sans-serif; color: #0f172a; line-height: 1.6; margin: 32px; }
    h1 { color: ${dark}; border-bottom: 2px solid ${primary}; padding-bottom: 6px; }
    h2 { color: ${primary}; margin-top: 18px; }
    p { font-size: 11pt; }
    .meta { color: #64748b; font-size: 9.5pt; margin-bottom: 18px; }
  </style>
</head>
<body>
  <h1>${escapeXml(topicTitle)}</h1>
  <p class="meta">Prompt: ${escapeXml(prompt)} | Created by ria${brain ? ` v${escapeXml(brain.version)}` : ''}</p>
  ${bodyHtml || '<p>Generated natively by ria.</p>'}
</body>
</html>`;
    return { name: `${slug}.doc`, mimeType: 'application/msword', content: docHtml };
  }

  if (ext === 'svg' || ext === 'png') {
    const visual = synthesizeCreativeSvg(prompt, { seed: options.seed, learnedWords: brain?.vocab });
    if (ext === 'png') {
      return { name: `${slug}.png`, mimeType: 'image/png', content: visual.svg };
    }
    return { name: `${slug}.svg`, mimeType: 'image/svg+xml', content: visual.svg };
  }

  // Rich styled HTML page tailored to topic & color palette
  const cardsHtml = (
    understanding.topics.length > 0
      ? understanding.topics.slice(0, 3)
      : ['Overview', 'Highlights', 'Next Steps']
  )
    .map(
      (t, i) => `      <div class="card">
        <h3>${escapeXml(t.charAt(0).toUpperCase() + t.slice(1))}</h3>
        <p>${escapeXml(relevant[i]?.response.slice(0, 140) || `Focused section covering ${t} inside ${topicTitle}.`)}</p>
      </div>`
    )
    .join('\n');

  const html = `<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width,initial-scale=1" />
  <title>${escapeXml(topicTitle)}</title>
  <style>
    * { box-sizing: border-box; }
    body { margin: 0; font-family: system-ui, -apple-system, sans-serif; background: #f8fafc; color: #0f172a; }
    header { padding: 72px 24px; background: linear-gradient(135deg, ${dark}, ${primary}); color: #ffffff; }
    .wrap { max-width: 960px; margin: 0 auto; }
    h1 { margin: 0 0 12px; font-size: clamp(2rem, 4vw, 3rem); letter-spacing: -0.02em; }
    .lead { margin: 0; max-width: 620px; opacity: 0.9; line-height: 1.6; }
    main { padding: 48px 24px; }
    .grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(240px, 1fr)); gap: 20px; }
    .card { background: #ffffff; border: 1px solid #e2e8f0; border-radius: 14px; padding: 24px; }
    .card h3 { margin: 0 0 8px; color: ${dark}; }
    .card p { margin: 0; color: #475569; line-height: 1.55; font-size: 15px; }
    footer { padding: 24px; text-align: center; color: #64748b; font-size: 13px; }
  </style>
</head>
<body>
  <header>
    <div class="wrap">
      <h1>${escapeXml(topicTitle)}</h1>
      <p class="lead">${escapeXml(prompt)}</p>
    </div>
  </header>
  <main>
    <div class="wrap grid">
${cardsHtml}
    </div>
  </main>
  <footer>Created natively by ria${brain ? ` v${escapeXml(brain.version)}` : ''}</footer>
</body>
</html>`;

  return { name: `${slug}.html`, mimeType: 'text/html', content: html };
}

/**
 * Edits or converts a user-attached text/code/doc/svg file natively based on
 * the user's instruction, returning a downloadable updated file.
 */
export function editAttachedFile(
  prompt: string,
  file: { name: string; mimeType: string; content: string },
  brain: LearnedBrainLike | null
): { name: string; mimeType: string; content: string; summary: string } | null {
  const lower = prompt.toLowerCase();
  const isEditIntent = /\b(edit|modify|update|change|replace|rewrite|add|append|insert|improve|polish|clean|format|fix|convert|turn|export|save as|make it)\b/.test(
    lower
  );
  if (!isEditIntent || !file.content || !file.content.trim()) return null;

  const understanding = understandPrompt(prompt);
  const [dark, primary, light] = resolvePalette(understanding.colors, lower, createRng());
  const baseName = file.name.replace(/\.[^.]+$/, '').replace(/[^a-zA-Z0-9_-]/g, '_') || 'ria_edited';
  const origExt = (file.name.split('.').pop() || 'txt').toLowerCase();
  let targetExt = understanding.formatHints.fileExt || origExt;
  if (!['txt', 'doc', 'pdf', 'html', 'css', 'js', 'ts', 'svg', 'png', 'md', 'json', 'csv'].includes(targetExt)) {
    targetExt = origExt === 'htm' ? 'html' : 'txt';
  }

  let next = file.content;
  const changes: string[] = [];

  // 1. Explicit "replace X with Y" instruction
  const replaceMatch = prompt.match(/replace\s+["']?([^"']+?)["']?\s+(?:with|to)\s+["']?([^"']+?)["']?(?:$|[.!])/i);
  if (replaceMatch) {
    const [, fromText, toText] = replaceMatch;
    if (fromText && next.toLowerCase().includes(fromText.toLowerCase())) {
      const escaped = fromText.replace(/[.*+?^${}()|[\]\\]/g, '\\$&');
      next = next.replace(new RegExp(escaped, 'gi'), toText);
      changes.push(`replaced "${fromText}" with "${toText}"`);
    }
  }

  // 2. Explicit title change
  const titleMatch = prompt.match(/(?:title|heading)\s+(?:to|as)\s+["']?([^"'\n.]{2,80})["']?/i);
  if (titleMatch) {
    const newTitle = titleMatch[1].trim();
    if (origExt === 'html' || origExt === 'htm') {
      next = next.replace(/<title>[\s\S]*?<\/title>/i, `<title>${escapeXml(newTitle)}</title>`);
      next = next.replace(/<h1([^>]*)>[\s\S]*?<\/h1>/i, `<h1$1>${escapeXml(newTitle)}</h1>`);
      changes.push(`updated title to "${newTitle}"`);
    }
  }

  // 3. Theme / color styling updates for HTML, CSS, or SVG
  if ((origExt === 'html' || origExt === 'htm') && /\b(dark|night|theme|style|modern|responsive|footer|color)\b/.test(lower)) {
    if (/\b(dark|night)\b/.test(lower)) {
      const darkStyle = `<style data-ria-edit="dark">body{background:#0b0f17!important;color:#f1f5f9!important}header{background:linear-gradient(135deg,${dark},${primary})!important;color:#fff!important}.card,section,article{background:#111827!important;color:#e2e8f0!important;border-color:#1e293b!important}a{color:${light}!important}</style>`;
      next = /<\/head>/i.test(next) ? next.replace(/<\/head>/i, `${darkStyle}\n</head>`) : `${darkStyle}\n${next}`;
      changes.push('applied dark theme styling');
    } else if (understanding.colors.length > 0) {
      const colorStyle = `<style data-ria-edit="palette">header,.hero{background:linear-gradient(135deg,${dark},${primary})!important;color:#fff!important}a,h1,h2{color:${primary}}</style>`;
      next = /<\/head>/i.test(next) ? next.replace(/<\/head>/i, `${colorStyle}\n</head>`) : `${colorStyle}\n${next}`;
      changes.push(`updated palette (${understanding.colors.join(', ')})`);
    }
    if (/\bfooter\b/.test(lower) && !/<footer\b/i.test(next)) {
      const footer = `<footer style="padding:24px;text-align:center;font-size:13px;opacity:.75;">Edited with ria${brain ? ` v${escapeXml(brain.version)}` : ''}</footer>`;
      next = /<\/body>/i.test(next) ? next.replace(/<\/body>/i, `${footer}\n</body>`) : `${next}\n${footer}`;
      changes.push('added footer section');
    }
  } else if (origExt === 'css' && /\b(dark|theme|responsive|minify|clean|color)\b/.test(lower)) {
    if (/\bminify\b/.test(lower)) {
      next = next.replace(/\/\*[\s\S]*?\*\//g, '').replace(/\s+/g, ' ').replace(/\s*([{}:;,])\s*/g, '$1').trim();
      changes.push('minified CSS');
    } else if (understanding.colors.length > 0 || /\bdark\b/.test(lower)) {
      next = `:root {\n  --ria-dark: ${dark};\n  --ria-primary: ${primary};\n  --ria-light: ${light};\n}\n\n${next}`;
      changes.push('added theme color variables');
    }
  } else if ((origExt === 'js' || origExt === 'ts') && /\b(comment|header|clean|strict|export)\b/.test(lower)) {
    if (!next.trimStart().startsWith('//') && !next.trimStart().startsWith('/*')) {
      next = `// Edited by ria${brain ? ` v${brain.version}` : ''} — ${new Date().toISOString().slice(0, 10)}\n'use strict';\n\n${next}`;
      changes.push('added header comment and strict mode');
    }
  }

  // 4. Append explicit line if requested ("add line: ..." / "append ...")
  const appendMatch = prompt.match(/(?:add|append|insert)(?:\s+line|\s+note|\s+text)?[:\s]+["']?([^"'\n]{3,300})["']?$/i);
  if (appendMatch && !/\b(dark|footer|title|comment|theme|color)\b/i.test(appendMatch[1])) {
    const addition = appendMatch[1].trim();
    if (origExt === 'html' || origExt === 'htm') {
      const snippet = `<p>${escapeXml(addition)}</p>`;
      next = /<\/body>/i.test(next) ? next.replace(/<\/body>/i, `${snippet}\n</body>`) : `${next}\n${snippet}`;
    } else {
      next = `${next.trimEnd()}\n\n${addition}\n`;
    }
    changes.push('appended requested content');
  }

  // 5. Format conversion across .txt, .doc, .pdf, .html, .css, .svg, .png
  const plain = next.replace(/<style[\s\S]*?<\/style>/gi, '').replace(/<script[\s\S]*?<\/script>/gi, '').replace(/<[^>]+>/g, ' ').replace(/\s{2,}/g, ' ').trim();
  let mimeType = file.mimeType || 'text/plain';
  let outName = `${baseName}_edited.${targetExt}`;

  if (targetExt === 'txt') {
    if (origExt === 'html' || origExt === 'htm' || origExt === 'doc') next = plain;
    mimeType = 'text/plain';
    if (origExt !== 'txt') changes.push('converted to plain .txt');
  } else if (targetExt === 'pdf') {
    next = plain || next;
    mimeType = 'application/pdf';
    if (origExt !== 'pdf') changes.push('formatted for .pdf download');
  } else if (targetExt === 'doc') {
    if (origExt !== 'doc' && !/<!doctype\s+html/i.test(next)) {
      next = `<!DOCTYPE html><html xmlns:o="urn:schemas-microsoft-com:office:office" xmlns:w="urn:schemas-microsoft-com:office:word"><head><meta charset="utf-8"><title>${escapeXml(baseName)}</title><style>body{font-family:Calibri,Arial,sans-serif;line-height:1.55;margin:28px;color:#0f172a}h1{color:${primary}}</style></head><body><h1>${escapeXml(baseName.replace(/_/g, ' '))}</h1><p>${escapeXml(plain || next).replace(/\n/g, '<br/>')}</p></body></html>`;
    }
    mimeType = 'application/msword';
    if (origExt !== 'doc') changes.push('converted to Word .doc');
  } else if (targetExt === 'html') {
    if (origExt !== 'html' && origExt !== 'htm') {
      next = `<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>${escapeXml(baseName)}</title><style>body{font-family:system-ui,sans-serif;margin:0;padding:40px 24px;background:#f8fafc;color:#0f172a}main{max-width:820px;margin:0 auto;background:#fff;border:1px solid #e2e8f0;border-radius:14px;padding:28px}pre{white-space:pre-wrap;line-height:1.6}</style></head><body><main><h1>${escapeXml(baseName.replace(/_/g, ' '))}</h1><pre>${escapeXml(next)}</pre></main></body></html>`;
      changes.push('wrapped in previewable .html');
    }
    mimeType = 'text/html';
  } else if (targetExt === 'css') {
    if (origExt === 'svg') {
      const encoded = encodeURIComponent(next).replace(/'/g, '%27');
      next = `.ria-asset {\n  display: inline-block;\n  width: 100%;\n  min-height: 220px;\n  background: url("data:image/svg+xml,${encoded}") center / contain no-repeat;\n}\n`;
      changes.push('converted SVG to CSS background snippet');
    }
    mimeType = 'text/css';
  } else if (targetExt === 'svg') {
    mimeType = 'image/svg+xml';
  } else if (targetExt === 'png') {
    if (!next.trim().startsWith('<svg')) {
      const visual = synthesizeCreativeSvg(baseName.replace(/_/g, ' '), { learnedWords: brain?.vocab });
      next = visual.svg;
    }
    mimeType = 'image/png';
    changes.push('prepared for .png export');
  } else if (targetExt === 'js') {
    mimeType = 'text/javascript';
  } else if (targetExt === 'ts') {
    mimeType = 'text/plain';
  } else if (targetExt === 'json') {
    mimeType = 'application/json';
  } else if (targetExt === 'csv') {
    mimeType = 'text/csv';
  } else if (targetExt === 'md') {
    mimeType = 'text/markdown';
  }

  if (changes.length === 0) {
    next = `${next.trimEnd()}\n`;
    changes.push('cleaned whitespace and prepared updated copy');
  }

  return {
    name: outName,
    mimeType,
    content: next,
    summary: `Edited **${file.name}** → **${outName}** (${changes.join('; ')}).`,
  };
}

