/**
 * Compact dictionary weights for ria — stores concise word definitions directly inside
 * the exported brain JSON while staying tiny (well under a few KB).
 */

export const CORE_DICTIONARY_WEIGHTS: Record<string, string> = {
  algorithm: 'A step-by-step set of rules or instructions used to solve a problem or perform a calculation.',
  api: 'Application Programming Interface — a defined contract that lets two software programs communicate.',
  array: 'An ordered collection of items stored sequentially and accessed by index.',
  async: 'Non-blocking execution that lets a program keep running while waiting for a slow operation.',
  attention: 'A neural mechanism that lets a model weigh which words or features matter most in context.',
  authentication: 'Verifying who a user or service is, typically with a password, token, or cryptographic key.',
  authorization: 'Checking what an authenticated user or service is allowed to access or modify.',
  backend: 'The server-side part of an app responsible for logic, databases, security, and APIs.',
  bigram: 'A sequence of two consecutive words used to estimate next-word probability.',
  binary: 'A base-2 number system using only 0 and 1, representing data at the hardware level.',
  browser: 'Software that fetches, renders, and executes web pages and client-side apps.',
  cache: 'Temporary fast storage that keeps frequently used data ready to avoid repeating work.',
  class: 'A reusable blueprint in programming that bundles data and behavior into objects.',
  cloud: 'Remote servers accessed over the internet for hosting, storage, and computation.',
  compiler: 'A tool that translates source code into machine code or another runnable target language.',
  compression: 'Encoding data using fewer bits so it stores or transfers faster.',
  consolidation: 'Reviewing and connecting learned memories or weights to form stronger insights.',
  context: 'The surrounding words, history, or facts that clarify what a prompt means.',
  cosine: 'A similarity score measuring the angle between two vectors, ranging from -1 to 1.',
  cpu: 'Central Processing Unit — the main processor that executes program instructions.',
  css: 'Cascading Style Sheets — the language used to control layout, colors, and typography on the web.',
  database: 'An organized system for storing, querying, and updating structured or document data.',
  deployment: 'Publishing an application to a live server so users can access it.',
  dictionary: 'A mapping of words or terms to their concise definitions and meanings.',
  embedding: 'A numeric vector representing the semantic meaning of a word, sentence, or image.',
  encryption: 'Scrambling data with a secret key so only authorized parties can read it.',
  endpoint: 'A specific URL path on an API server that accepts requests and returns responses.',
  entropy: 'A measure of uncertainty or randomness across a set of probabilities.',
  epoch: 'One complete pass through the entire training dataset during model training.',
  firestore: 'A serverless cloud NoSQL document database designed for real-time sync across clients.',
  frontend: 'The visible, interactive user interface running inside a browser or device.',
  function: 'A reusable block of code that takes inputs, runs logic, and returns an output.',
  gradient: 'The slope of the loss function showing how to adjust neural weights to reduce error.',
  hash: 'A fixed-length fingerprint computed from input data, commonly used for lookup or security.',
  html: 'HyperText Markup Language — the structural markup defining elements on a web page.',
  http: 'HyperText Transfer Protocol — the request/response protocol used across the web.',
  inference: 'Running a trained model on a new prompt to produce an answer or prediction.',
  intent: 'The underlying goal behind a user prompt, such as asking, coding, or drawing.',
  javascript: 'A versatile programming language that runs in browsers and servers.',
  json: 'JavaScript Object Notation — a lightweight text format for structured data exchange.',
  latency: 'The delay between sending a request and receiving its first or complete response.',
  learning: 'Adjusting model weights or memory based on examples, corrections, or feedback.',
  llm: 'Large Language Model — a neural model trained to understand and generate human language.',
  loss: 'A numeric score measuring how far a model prediction is from the expected target.',
  memory: 'Stored facts, preferences, or context recalled to keep responses consistent over time.',
  metadata: 'Descriptive information about data, such as size, version, timestamp, or author.',
  model: 'A mathematical structure with learned weights used to make predictions or generate text.',
  multimodal: 'Capable of understanding or generating more than one data type, such as text, images, and files.',
  network: 'Connected nodes or layers that pass signals or data between each other.',
  neural: 'Inspired by interconnected neurons that transform weighted inputs into outputs.',
  ngram: 'A contiguous sequence of N words used for fast statistical language modeling.',
  offline: 'Working locally on a device without requiring an active internet connection.',
  optimization: 'Tuning code, memory, or model weights to run faster with fewer resources.',
  parameter: 'A single learned numerical weight or bias stored inside a model.',
  palette: 'A coordinated set of colors chosen for an image, design, or interface.',
  probability: 'A number from 0 to 1 expressing how likely an event or token is to occur.',
  prompt: 'The input message, question, or instruction given to a model.',
  quantization: 'Representing float weights with smaller integers (like Int8/Int4) to cut RAM and storage.',
  ram: 'Random Access Memory — fast working memory used while programs and models actively run.',
  recursion: 'A technique where a function calls itself to solve smaller subproblems.',
  render: 'Either drawing a visual/UI on screen, or a cloud hosting platform that runs web services.',
  request: 'A message sent by a client to a server asking for data or an action.',
  response: 'The reply returned by a server or model after processing a request.',
  routing: 'Directing an incoming URL or prompt to the right handler or strategy.',
  sandbox: 'An isolated environment that restricts untrusted code or previews from harming the host app.',
  schema: 'A formal description of the fields, types, and constraints allowed in stored data.',
  server: 'A computer or process that listens for client requests and returns responses.',
  shard: 'A smaller split chunk of a larger file or dataset so it fits within size limits.',
  softmax: 'A math function that converts raw scores into probabilities that sum to 1.',
  streaming: 'Sending output progressively chunk-by-chunk so users see results immediately.',
  svg: 'Scalable Vector Graphics — XML-based artwork that stays sharp at any screen size.',
  syntax: 'The grammar rules that govern valid statements in a programming or spoken language.',
  temperature: 'A sampling control that adjusts how predictable or varied generated words are.',
  token: 'A small unit of text (a word, subword, or character group) processed by a language model.',
  training: 'The process of teaching a model by updating its weights from example data.',
  trigram: 'A sequence of three consecutive words used for richer next-word prediction.',
  typescript: 'A typed superset of JavaScript that catches bugs before code runs.',
  vector: 'A list of numbers representing magnitude, direction, or semantic features.',
  vocabulary: 'The full set of unique words or tokens recognized by a language model.',
  wasm: 'WebAssembly — a compact binary format that runs fast, near-native code inside browsers.',
  weight: 'A learned numeric value controlling how strongly an input influences a model output.',
};

const MAX_DICTIONARY_ENTRIES = 320;

export interface CustomDictionaryState {
  entries: Record<string, string>;
  synonyms: Record<string, string[]>;
}

/**
 * Normalizes a custom Admin dictionary map (lowercased keys, trimmed values).
 */
export function normalizeCustomDictionary(
  raw?: Record<string, string>
): Record<string, string> {
  if (!raw) return {};
  const out: Record<string, string> = {};
  for (const [k, v] of Object.entries(raw)) {
    const term = k.trim().toLowerCase().slice(0, 40);
    const def = String(v || '').trim().slice(0, 280);
    if (term.length >= 2 && def.length >= 4) out[term] = def;
  }
  return out;
}

/**
 * Normalizes synonym groups so prompts using alternate words map to canonical terms.
 */
export function normalizeSynonyms(
  raw?: Record<string, string[]>
): Record<string, string[]> {
  if (!raw) return {};
  const out: Record<string, string[]> = {};
  for (const [k, list] of Object.entries(raw)) {
    const canonical = k.trim().toLowerCase().slice(0, 40);
    if (canonical.length < 2 || !Array.isArray(list)) continue;
    const cleaned = Array.from(
      new Set(
        list
          .map((s) => String(s || '').trim().toLowerCase().slice(0, 40))
          .filter((s) => s.length >= 2 && s !== canonical)
      )
    ).slice(0, 12);
    if (cleaned.length > 0) out[canonical] = cleaned;
  }
  return out;
}

/**
 * Extracts concise "X is ..." / "X means ..." definitions from training corpus text
 * and merges them with compact core + Admin custom dictionary weights.
 */
export function buildDictionaryWeights(
  samples: Array<{ prompt: string; response: string }>,
  customEntries?: Record<string, string>
): Record<string, string> {
  const dict: Record<string, string> = {
    ...CORE_DICTIONARY_WEIGHTS,
    ...normalizeCustomDictionary(customEntries),
  };
  const defPattern = /\b([a-z][a-z0-9_-]{2,24})\s+(?:is|means|refers to)\s+([^.!?\n]{14,140}[.!?]?)/gi;

  for (const s of samples) {
    if (Object.keys(dict).length >= MAX_DICTIONARY_ENTRIES) break;
    const text = s.response.replace(/```[\s\S]*?```/g, ' ').replace(/\*\*/g, '');
    let m: RegExpExecArray | null;
    while ((m = defPattern.exec(text)) !== null) {
      const term = m[1].toLowerCase().trim();
      const def = m[2].trim().replace(/\s+/g, ' ');
      if (
        !dict[term] &&
        term.length >= 3 &&
        !/^(this|that|there|here|what|which|when|where|who|how|why|it|they|you|we|ria|my|our|your|also|just|even|still|only|not|very|more|most|each|some|both|many|such)$/.test(term) &&
        def.length >= 14
      ) {
        dict[term] = def.endsWith('.') || def.endsWith('!') || def.endsWith('?') ? def : `${def}.`;
        if (Object.keys(dict).length >= MAX_DICTIONARY_ENTRIES) break;
      }
    }
  }
  return dict;
}

/**
 * Detects whether a prompt is asking for a word definition and resolves matching dictionary weights
 * (including optional synonym lookup).
 */
export function lookupDictionaryDefinition(
  prompt: string,
  dictionary?: Record<string, string>,
  synonyms?: Record<string, string[]>
): { term: string; definition: string } | null {
  const source = dictionary && Object.keys(dictionary).length > 0 ? dictionary : CORE_DICTIONARY_WEIGHTS;
  const lower = prompt.toLowerCase().trim().replace(/[?!.,;:]+$/g, '');

  const resolveKey = (rawKey: string): string | null => {
    const key = rawKey.toLowerCase();
    if (source[key]) return key;
    if (key.endsWith('s') && source[key.slice(0, -1)]) return key.slice(0, -1);
    if (synonyms) {
      for (const [canonical, alts] of Object.entries(synonyms)) {
        if (alts.includes(key) && source[canonical]) return canonical;
      }
    }
    return null;
  };

  const explicit = lower.match(
    /^(?:define|definition of|meaning of|what does|what is(?: a| an| the)?|explain(?: the word| the term)?|tell me the meaning of)\s+([a-z][a-z0-9_-]{1,28})(?:\s+mean)?$/
  );
  if (explicit) {
    const matched = resolveKey(explicit[1]);
    if (matched) return { term: matched, definition: source[matched] };
  }

  // Single-word direct lookup (e.g. user simply types "entropy" or "wasm")
  if (/^[a-z][a-z0-9_-]{2,24}$/.test(lower)) {
    const matched = resolveKey(lower);
    if (matched) return { term: matched, definition: source[matched] };
  }

  return null;
}
