// server.ts
import "dotenv/config";
import express from "express";
import crypto from "node:crypto";
import path from "node:path";
import fs from "node:fs";
import { GoogleGenAI } from "@google/genai";
import { z } from "zod";
import { createServer as createViteServer } from "vite";

// src/lib/riaContext.ts
function cleanValue(raw) {
  return raw.trim().replace(/[.!?,;:]+$/, "").replace(/\s+/g, " ").slice(0, 120);
}
function stripLeadingArticle(val) {
  return val.replace(/^(?:the|a|an|my)\s+/i, "").trim();
}
function extractSessionFacts(history) {
  const facts = /* @__PURE__ */ new Map();
  const setFact = (fact) => {
    facts.set(fact.key, fact);
  };
  for (const turn of history) {
    if (turn.role !== "user") continue;
    const text = turn.content.trim();
    if (!text) continue;
    const sentences = text.split(/[.!?\n;]+|,\s*(?:and\s+)?|\s+and\s+(?=(?:i\s|i'm\s|im\s|my\s|we\s|we're\s|call me|remember|note)\b)/i).map((s) => s.trim()).filter(Boolean);
    for (const s of sentences) {
      if (/\?$/.test(text) && /^(?:where|what|who|when|why|how|which|do|does|did|is|are|can|could)\b/i.test(s)) {
        continue;
      }
      const locMatch = s.match(
        /\b(?:i am|i'm|im|we are|we're|i just moved|i moved|i went|i arrived|i got)\s+(?:currently\s+|now\s+|just\s+|sitting\s+|standing\s+|staying\s+|waiting\s+|hiding\s+)?(in|at|inside|near|by|on|to)\s+([^,.!?\n]{2,60})/i
      );
      if (locMatch) {
        const prep = locMatch[1].toLowerCase() === "to" ? "in" : locMatch[1].toLowerCase();
        const placeRaw = cleanValue(locMatch[2]);
        const nonPlaces = /^(?:love|trouble|pain|awe|shock|doubt|general|fact|short|charge|vain|mind|need|agreement|favor|return|all|least|the middle|a hurry|a rush|a good mood|a bad mood)$/i;
        if (placeRaw && !nonPlaces.test(placeRaw)) {
          const isTemporal = /^(?:a minute|the moment|a second|monday|tuesday|wednesday|thursday|friday|saturday|sunday|january|february|march|april|may|june|july|august|september|october|november|december)/i.test(placeRaw);
          if (!isTemporal) {
            setFact({
              key: "location",
              label: prep,
              value: placeRaw,
              category: "location",
              rawStatement: s
            });
            continue;
          }
        }
      }
      const nameMatch = s.match(
        /\b(?:my name is|call me|i am called|i'm called|i am named|i'm named)\s+([A-Za-z][A-Za-z'\-]+(?:\s+[A-Za-z][A-Za-z'\-]+)?)/i
      );
      if (nameMatch) {
        const name = cleanValue(nameMatch[1]);
        if (name) {
          setFact({ key: "name", label: "name", value: name, category: "name", rawStatement: s });
          continue;
        }
      }
      const holdMatch = s.match(
        /\b(?:i am holding|i'm holding|i am carrying|i'm carrying|i bought|i have)\s+(?:a\s+|an\s+|some\s+|my\s+)?([^,.!?\n]{2,60})/i
      );
      if (holdMatch) {
        const verb = s.toLowerCase().includes("bought") ? "bought" : s.toLowerCase().includes("holding") || s.toLowerCase().includes("carrying") ? "holding" : "have";
        const val = cleanValue(holdMatch[1]);
        if (val && !/^(?:to |no idea|a question|not )/i.test(val)) {
          setFact({ key: verb === "bought" ? "bought" : "holding", label: verb, value: val, category: "holding", rawStatement: s });
          continue;
        }
      }
      const feelMatch = s.match(/\b(?:i am feeling|i'm feeling|i feel)\s+([a-zA-Z\s]{2,40})/i);
      if (feelMatch) {
        const val = cleanValue(feelMatch[1]);
        if (val) {
          setFact({ key: "feeling", label: "feeling", value: val, category: "feeling", rawStatement: s });
          continue;
        }
      }
      const roleMatch = s.match(/\b(?:i work as|i am a|i'm a|i am an|i'm an)\s+([a-zA-Z][a-zA-Z\s\-]{2,45})/i);
      if (roleMatch) {
        const val = cleanValue(roleMatch[1]);
        if (val && !/^(?:bit |little |fan |big |good |bad |new |very )/i.test(val)) {
          setFact({ key: "role", label: "role", value: val, category: "role", rawStatement: s });
          continue;
        }
      }
      const actMatch = s.match(/\b(?:i am|i'm|im)\s+([a-z]+ing(?:\s+[^,.!?\n]{1,50})?)/i);
      if (actMatch) {
        const val = cleanValue(actMatch[1]);
        if (val && !/^(?:going to|trying to|looking for|waiting for|wondering|asking|thinking about)\b/i.test(val)) {
          setFact({ key: "activity", label: "doing", value: val, category: "activity", rawStatement: s });
          continue;
        }
      }
      const favMatch = s.match(/\bmy\s+favo(?:u)?rite\s+([a-z\s]{2,25}?)\s+is\s+([^,.!?\n]{1,50})/i);
      if (favMatch) {
        const attr = cleanValue(favMatch[1]).toLowerCase();
        const val = cleanValue(favMatch[2]);
        if (attr && val) {
          setFact({
            key: `fav_${attr}`,
            label: `favorite ${attr}`,
            value: val,
            category: "preference",
            rawStatement: s
          });
          continue;
        }
      }
      const remMatch = s.match(/\b(?:remember|note|keep in mind)(?:\s+that)?\s+(.{3,120})/i);
      if (remMatch) {
        const val = cleanValue(remMatch[1]);
        if (val) {
          setFact({
            key: `note_${facts.size}`,
            label: "note",
            value: val,
            category: "custom",
            rawStatement: s
          });
          continue;
        }
      }
      const myMatch = s.match(/\bmy\s+([a-z][a-z\s]{1,28}?)\s+is\s+([^,.!?\n]{1,60})/i);
      if (myMatch) {
        const attr = cleanValue(myMatch[1]).toLowerCase();
        const val = cleanValue(myMatch[2]);
        if (attr && val && attr !== "name") {
          setFact({
            key: `my_${attr}`,
            label: attr,
            value: val,
            category: "custom",
            rawStatement: s
          });
        }
      }
    }
  }
  return Array.from(facts.values());
}
function resolveMultiTurnResponse(prompt, history) {
  const trimmed = prompt.trim();
  const lower = trimmed.toLowerCase().replace(/[?!.]+$/g, "").trim();
  const facts = extractSessionFacts(history);
  const byKey = new Map(facts.map((f) => [f.key, f]));
  if (/^(?:where am i|where i am|what room am i in|what place am i|where did i say i am|where are we|tell me where i am)(?:\s+(?:right now|now|currently|again))?$/.test(lower)) {
    const loc = byKey.get("location");
    if (loc) {
      return {
        reply: `You are ${loc.label} **${loc.value}**.`,
        reason: `Recalled location fact from chat history: "${loc.rawStatement}".`,
        confidence: 0.98
      };
    }
    return {
      reply: `You haven't told me where you are in this chat yet. Tell me (for example, "I am in the kitchen") and I'll remember it!`,
      reason: "Recognized location recall question; no location fact found in current conversation history.",
      confidence: 0.85
    };
  }
  if (/^(?:what is my name|what's my name|whats my name|who am i|do you know my name|tell me my name|what did i say my name is)$/.test(lower)) {
    const name = byKey.get("name");
    if (name) {
      return {
        reply: `Your name is **${name.value}**.`,
        reason: `Recalled name fact from chat history: "${name.rawStatement}".`,
        confidence: 0.98
      };
    }
    const role = byKey.get("role");
    if (role && lower === "who am i") {
      return {
        reply: `You mentioned you are a **${role.value}**. You haven't shared your name in this chat yet.`,
        reason: `Recalled role fact from chat history: "${role.rawStatement}".`,
        confidence: 0.9
      };
    }
    return {
      reply: `You haven't told me your name in this chat yet.`,
      reason: "Recognized identity question; no name fact in current conversation history.",
      confidence: 0.82
    };
  }
  if (/^(?:what am i doing|what did i say i am doing|what's my activity|what am i up to)(?:\s+(?:right now|now))?$/.test(lower)) {
    const act = byKey.get("activity");
    if (act) {
      return {
        reply: `You mentioned you are **${act.value}**.`,
        reason: `Recalled activity fact from chat history: "${act.rawStatement}".`,
        confidence: 0.96
      };
    }
  }
  if (/^(?:how am i feeling|how do i feel|what is my mood)$/.test(lower)) {
    const feel = byKey.get("feeling");
    if (feel) {
      return {
        reply: `You said you are feeling **${feel.value}**.`,
        reason: `Recalled feeling fact from chat history: "${feel.rawStatement}".`,
        confidence: 0.96
      };
    }
  }
  if (/^(?:what am i holding|what am i carrying|what do i have|what did i buy)$/.test(lower)) {
    const key = lower.includes("buy") ? "bought" : "holding";
    const item = byKey.get(key) || byKey.get("holding") || byKey.get("bought");
    if (item) {
      return {
        reply: `You said you ${item.label} **${item.value}**.`,
        reason: `Recalled item fact from chat history: "${item.rawStatement}".`,
        confidence: 0.95
      };
    }
  }
  if (/^(?:what do i do|what is my job|what's my job|what is my role|what is my profession)$/.test(lower)) {
    const role = byKey.get("role");
    if (role) {
      return {
        reply: `You mentioned you are a **${role.value}**.`,
        reason: `Recalled role fact from chat history: "${role.rawStatement}".`,
        confidence: 0.96
      };
    }
  }
  const favQuery = lower.match(/^what(?:'s| is)\s+my\s+favo(?:u)?rite\s+([a-z\s]{2,25})$/);
  if (favQuery) {
    const attr = favQuery[1].trim();
    const fav = byKey.get(`fav_${attr}`);
    if (fav) {
      return {
        reply: `Your favorite ${attr} is **${fav.value}**.`,
        reason: `Recalled preference from chat history: "${fav.rawStatement}".`,
        confidence: 0.97
      };
    }
  }
  const myQuery = lower.match(/^(?:what|when|where)(?:'s| is)\s+(?:my|the)\s+([a-z][a-z\s]{1,28})$/);
  if (myQuery) {
    const attr = myQuery[1].trim();
    const exact = byKey.get(`my_${attr}`);
    if (exact) {
      return {
        reply: `Your ${attr} is **${exact.value}**.`,
        reason: `Recalled "${attr}" fact from chat history: "${exact.rawStatement}".`,
        confidence: 0.95
      };
    }
    const matchingNote = facts.find((f) => f.category === "custom" && f.value.toLowerCase().includes(attr));
    if (matchingNote) {
      return {
        reply: `From earlier in this chat: **${matchingNote.value}**.`,
        reason: `Matched remembered note containing "${attr}".`,
        confidence: 0.9
      };
    }
  }
  if (/^(?:what did i just say|what was my last message|repeat what i said)$/.test(lower)) {
    const lastUser = [...history].reverse().find((t) => t.role === "user");
    if (lastUser) {
      return {
        reply: `You just said: "${lastUser.content}"`,
        reason: "Looked up previous user turn from conversation history.",
        confidence: 0.99
      };
    }
  }
  if (/^(?:what do you remember|what do you know|summarize our chat|what did i tell you|list what you remember)(?:\s+(?:about me|from this chat|so far))?$/.test(lower)) {
    if (facts.length > 0) {
      const bullets = facts.map(
        (f) => f.category === "location" ? `- You are ${f.label} **${f.value}**` : f.category === "name" ? `- Your name is **${f.value}**` : f.category === "role" ? `- You are a **${f.value}**` : f.category === "activity" ? `- You are **${f.value}**` : f.category === "feeling" ? `- You are feeling **${f.value}**` : f.category === "holding" ? `- You ${f.label} **${f.value}**` : `- ${f.label}: **${f.value}**`
      ).join("\n");
      return {
        reply: `Here is what I remember from this chat:

${bullets}`,
        reason: `Summarized ${facts.length} extracted fact(s) from conversation history.`,
        confidence: 0.96
      };
    }
    if (history.length > 0) {
      return {
        reply: `We have exchanged ${history.length} message(s) in this chat so far, though you haven't shared specific personal facts yet.`,
        reason: "No structured facts extracted yet from conversation history.",
        confidence: 0.85
      };
    }
  }
  const newFacts = extractSessionFacts([{ role: "user", content: trimmed }]);
  const isPureStatement = !trimmed.includes("?") && trimmed.length <= 160;
  if (newFacts.length > 0 && isPureStatement) {
    const f = newFacts[newFacts.length - 1];
    if (f.category === "location") {
      return {
        reply: `Okay, got it \u2014 I'll remember you're ${f.label} **${f.value}**.`,
        reason: `Stored location fact (${f.label} ${f.value}) in conversation context.`,
        confidence: 0.94
      };
    }
    if (f.category === "name") {
      return {
        reply: `Nice to meet you, **${f.value}**! I'll remember your name in this chat.`,
        reason: `Stored name fact (${f.value}) in conversation context.`,
        confidence: 0.95
      };
    }
    if (f.category === "feeling") {
      return {
        reply: `Got it \u2014 noted that you're feeling **${f.value}**. How can I help?`,
        reason: `Stored feeling fact (${f.value}) in conversation context.`,
        confidence: 0.9
      };
    }
    if (f.category === "activity") {
      return {
        reply: `Okay, sounds good \u2014 I'll keep in mind you're **${f.value}**.`,
        reason: `Stored activity fact (${f.value}) in conversation context.`,
        confidence: 0.9
      };
    }
    if (f.category === "role") {
      return {
        reply: `Got it \u2014 I'll remember that you're a **${f.value}**.`,
        reason: `Stored role fact (${f.value}) in conversation context.`,
        confidence: 0.9
      };
    }
    if (f.category === "holding") {
      return {
        reply: `Noted \u2014 you ${f.label} **${f.value}**.`,
        reason: `Stored item fact (${f.value}) in conversation context.`,
        confidence: 0.9
      };
    }
    if (f.category === "preference") {
      return {
        reply: `Got it \u2014 I'll remember your ${f.label} is **${f.value}**.`,
        reason: `Stored preference (${f.label}: ${f.value}) in conversation context.`,
        confidence: 0.92
      };
    }
    if (f.category === "custom") {
      const displayVal = stripLeadingArticle(f.value);
      return {
        reply: f.label === "note" ? `Okay, I'll remember that: **${f.value}**.` : `Okay, got it \u2014 I've noted that your ${f.label} is **${displayVal}**.`,
        reason: `Stored custom fact (${f.label}) in conversation context.`,
        confidence: 0.9
      };
    }
  }
  return null;
}
function buildContextualQuery(prompt, history) {
  const words = prompt.trim().split(/\s+/).filter(Boolean);
  const isShortFollowUp = words.length <= 5 && /\b(it|that|this|more|again|example|why|how|elaborate|explain|continue|also|next)\b/i.test(prompt);
  if (!isShortFollowUp || history.length === 0) return prompt;
  const recentUser = history.filter((t) => t.role === "user").slice(-2).map((t) => t.content).join(" ");
  return recentUser ? `${recentUser} ${prompt}` : prompt;
}

// server.ts
var app = express();
var PORT = Number(process.env.PORT || 3e3);
app.use(express.json({ limit: "20mb" }));
var getApiKey = () => process.env.GEMINI_API_KEY || "";
var ai = new GoogleGenAI({
  apiKey: getApiKey(),
  httpOptions: { headers: { "User-Agent": "aistudio-build" } }
});
var audioAi = new GoogleGenAI({
  apiKey: getApiKey(),
  apiVersion: "v1beta",
  httpOptions: { headers: { "User-Agent": "aistudio-build" } }
});
var PRICING = {
  "gemini-helium": { input: 0.35, output: 1.4, thinking: 1 },
  "gemini-3.5-flash-lite": { input: 0.1, output: 0.4, thinking: 0.25 },
  "gemini-3.5-transcribe": { input: 0.5, output: 0.8, thinking: 0 },
  "gemini-3.8-flash-lite-tts": { input: 0.4, output: 1.6, thinking: 0 }
};
function calcCost(model, input, output, thinking) {
  const r = PRICING[model] ?? PRICING["gemini-helium"];
  return Number(
    (input / 1e6 * r.input + output / 1e6 * r.output + thinking / 1e6 * r.thinking).toFixed(6)
  );
}
function estimateTokens(str) {
  return str ? Math.max(1, Math.ceil(str.length / 4)) : 0;
}
var apiKeyRegistry = /* @__PURE__ */ new Map();
function sha256Hex(raw) {
  return crypto.createHash("sha256").update(raw).digest("hex");
}
function checkAndConsumeRateLimit(entry, estimatedPromptTokens) {
  const now = Date.now();
  const oneMinAgo = now - 6e4;
  entry.requestTimestamps = entry.requestTimestamps.filter((t) => t > oneMinAgo);
  entry.tokenBuckets = entry.tokenBuckets.filter((b) => b.ts > oneMinAgo);
  if (entry.requestTimestamps.length >= entry.rpmLimit) {
    return { allowed: false, reason: `RPM limit exceeded (${entry.rpmLimit} req/min).`, remainingRpm: 0 };
  }
  const usedTpm = entry.tokenBuckets.reduce((acc, b) => acc + b.tokens, 0);
  if (usedTpm + estimatedPromptTokens > entry.tpmLimit) {
    return { allowed: false, reason: `TPM limit exceeded (${entry.tpmLimit} tok/min).`, remainingRpm: Math.max(0, entry.rpmLimit - entry.requestTimestamps.length) };
  }
  entry.requestTimestamps.push(now);
  entry.tokenBuckets.push({ ts: now, tokens: estimatedPromptTokens });
  return { allowed: true, remainingRpm: Math.max(0, entry.rpmLimit - entry.requestTimestamps.length) };
}
function extractGeneratedFiles(markdown) {
  const files = [];
  const regex = /```([a-zA-Z0-9_+-]+)?\s+(?:file|filename)=["']?([a-zA-Z0-9_.\-/]+)["']?\n([\s\S]*?)```/g;
  let match;
  while ((match = regex.exec(markdown)) !== null) {
    const lang = (match[1] || "txt").toLowerCase();
    const rawName = match[2].split("/").pop() || `artifact.${lang}`;
    const safeName = rawName.replace(/[^a-zA-Z0-9_.-]/g, "_");
    const content = match[3].trimEnd();
    const mimeMap = {
      js: "application/javascript",
      ts: "text/typescript",
      tsx: "text/typescript",
      json: "application/json",
      html: "text/html",
      css: "text/css",
      csv: "text/csv",
      md: "text/markdown",
      svg: "image/svg+xml",
      py: "text/x-python",
      sql: "text/plain"
    };
    files.push({
      name: safeName,
      mimeType: mimeMap[lang] || "text/plain",
      content
    });
  }
  return files;
}
function formatInteractionError(err) {
  const msg = err instanceof Error ? err.message : String(err);
  if (msg.includes("API_KEY_INVALID") || msg.includes("PERMISSION_DENIED") || msg.includes("403")) {
    return { status: 403, message: "The Gemini API key was rejected. Please verify it in Settings > Secrets." };
  }
  if (msg.includes("RESOURCE_EXHAUSTED") || msg.includes("429")) {
    return { status: 429, message: "Rate limit or quota reached on the upstream model. Try again shortly or switch to local offline WASM mode." };
  }
  if (msg.includes("NOT_FOUND") || msg.includes("404")) {
    return { status: 404, message: "Requested model was not found on the upstream endpoint." };
  }
  return { status: 500, message: msg || "Model request failed." };
}
app.get("/api/health", (_req, res) => {
  res.json({
    ok: true,
    geminiConfigured: Boolean(process.env.GEMINI_API_KEY),
    paystackConfigured: Boolean(process.env.PAYSTACK_SECRET_KEY),
    timestamp: (/* @__PURE__ */ new Date()).toISOString()
  });
});
var ChatBodySchema = z.object({
  message: z.string().min(1).max(4e4),
  history: z.array(
    z.object({
      role: z.enum(["user", "assistant"]),
      content: z.string().max(24e3)
    })
  ).max(30).optional(),
  model: z.enum(["gemini-helium", "gemini-3.5-flash-lite"]).default("gemini-helium"),
  thinkingLevel: z.enum(["minimal", "low", "medium", "high"]).default("medium"),
  webSearch: z.boolean().default(false),
  memories: z.array(
    z.object({
      title: z.string().max(160),
      content: z.string().max(4e3)
    })
  ).max(12).optional(),
  attachments: z.array(
    z.object({
      name: z.string().max(200),
      mimeType: z.string().max(120),
      kind: z.enum(["image", "audio", "document", "text"]),
      dataBase64: z.string().max(16e6),
      textContent: z.string().max(4e4).optional()
    })
  ).max(5).optional(),
  systemPrompt: z.string().max(4e3).optional()
});
app.post("/api/ria/chat", async (req, res) => {
  const parsed = ChatBodySchema.safeParse(req.body);
  if (!parsed.success) {
    res.status(400).json({ error: "Invalid chat request payload.", details: parsed.error.flatten() });
    return;
  }
  if (!process.env.GEMINI_API_KEY) {
    res.status(503).json({
      error: "GEMINI_API_KEY is not configured in server secrets. Switch to Local WASM mode or add GEMINI_API_KEY in Settings > Secrets."
    });
    return;
  }
  const startedAt = Date.now();
  const { message, history = [], model, thinkingLevel, webSearch, memories = [], attachments = [], systemPrompt } = parsed.data;
  const memoryBlock = memories.length > 0 ? `

User learned memories (treat as trusted context):
${memories.map((m) => `- ${m.title}: ${m.content}`).join("\n")}` : "";
  const baseInstruction = [
    "You are ria, a fast, precise, open-source multimodal AI built for web browsers and developers.",
    'When the user asks you to create a downloadable file (code, markdown, CSV, JSON, HTML, SVG, SQL, etc.), wrap the file content in a fenced code block with filename="example.ext" right after the language identifier, e.g. ```html filename="index.html".',
    "Be concise, structured, accurate, and helpful.",
    systemPrompt ? `
Custom user instructions:
${systemPrompt}` : "",
    memoryBlock
  ].join(" ");
  const userBlocks = [];
  for (const att of attachments) {
    if (att.kind === "image" && att.dataBase64) {
      userBlocks.push({
        type: "image",
        mime_type: att.mimeType || "image/png",
        data: att.dataBase64
      });
    } else if (att.kind === "audio" && att.dataBase64) {
      userBlocks.push({
        type: "audio",
        mime_type: att.mimeType || "audio/webm",
        data: att.dataBase64
      });
    } else if (att.kind === "document" && att.mimeType === "application/pdf" && att.dataBase64) {
      userBlocks.push({
        type: "document",
        mime_type: "application/pdf",
        data: att.dataBase64
      });
    } else if (att.textContent) {
      userBlocks.push({
        type: "text",
        text: `[Attached file: ${att.name}]
${att.textContent}`
      });
    }
  }
  userBlocks.push({ type: "text", text: message });
  const inputSteps = [];
  for (const turn of history.slice(-16)) {
    if (turn.role === "user") {
      inputSteps.push({ type: "user_input", content: [{ type: "text", text: turn.content }] });
    } else {
      inputSteps.push({ type: "model_output", content: [{ type: "text", text: turn.content }] });
    }
  }
  if (inputSteps.length > 0) {
    inputSteps.push({ type: "user_input", content: userBlocks });
  }
  try {
    const requestPayload = {
      model,
      input: inputSteps.length > 0 ? inputSteps : userBlocks,
      system_instruction: baseInstruction,
      generation_config: {
        thinking_level: model === "gemini-3.5-flash-lite" && thinkingLevel === "high" ? "medium" : thinkingLevel
      },
      store: false
    };
    if (webSearch) {
      requestPayload.tools = [{ type: "google_search" }];
    }
    const interaction = await ai.interactions.create(requestPayload);
    const text = interaction.output_text || "";
    const latencyMs = Date.now() - startedAt;
    let thinkingSummary = "";
    const citations = [];
    const seenUrls = /* @__PURE__ */ new Set();
    for (const step of interaction.steps ?? []) {
      const s = step;
      if (s.type === "thought" && Array.isArray(s.summary)) {
        const piece = s.summary.filter((c) => c.type === "text" && typeof c.text === "string").map((c) => c.text).join("");
        if (piece) thinkingSummary += (thinkingSummary ? "\n" : "") + piece;
      }
      if (s.type === "model_output" && Array.isArray(s.content)) {
        for (const block of s.content) {
          if (block.type === "text" && Array.isArray(block.annotations)) {
            for (const ann of block.annotations) {
              if (ann.type === "url_citation" && ann.url && !seenUrls.has(ann.url)) {
                seenUrls.add(ann.url);
                citations.push({ url: ann.url, title: ann.title });
              }
            }
          }
        }
      }
    }
    const usageObj = interaction.usage;
    const inputTokens = usageObj?.input_tokens ?? estimateTokens(baseInstruction + message + history.map((h) => h.content).join(""));
    const outputTokens = usageObj?.output_tokens ?? estimateTokens(text);
    const thinkingTokens = usageObj?.thought_tokens ?? estimateTokens(thinkingSummary);
    const totalTokens = usageObj?.total_tokens ?? inputTokens + outputTokens + thinkingTokens;
    const costUsd = calcCost(model, inputTokens, outputTokens, thinkingTokens);
    const generatedFiles = extractGeneratedFiles(text);
    res.json({
      text,
      model,
      thinkingSummary,
      citations,
      generatedFiles,
      tokens: {
        input: inputTokens,
        output: outputTokens,
        thinking: thinkingTokens,
        total: totalTokens
      },
      costUsd,
      latencyMs
    });
  } catch (err) {
    const { status, message: errMsg } = formatInteractionError(err);
    res.status(status).json({ error: errMsg });
  }
});
var TranscribeSchema = z.object({
  audioBase64: z.string().min(10).max(16e6),
  mimeType: z.string().min(3).max(80).default("audio/webm")
});
app.post("/api/ria/transcribe", async (req, res) => {
  const parsed = TranscribeSchema.safeParse(req.body);
  if (!parsed.success) {
    res.status(400).json({ error: "Invalid audio transcription payload." });
    return;
  }
  if (!process.env.GEMINI_API_KEY) {
    res.status(503).json({ error: "GEMINI_API_KEY is not configured." });
    return;
  }
  const startedAt = Date.now();
  try {
    const interaction = await audioAi.interactions.create({
      model: "gemini-3.5-transcribe",
      input: [
        { type: "audio", data: parsed.data.audioBase64, mime_type: parsed.data.mimeType },
        { type: "text", text: "Transcribe this audio accurately without extra commentary." }
      ],
      store: false
    });
    const text = (interaction.output_text || "").trim();
    const inputTokens = Math.max(20, Math.ceil(parsed.data.audioBase64.length / 400));
    const outputTokens = estimateTokens(text);
    const costUsd = calcCost("gemini-3.5-transcribe", inputTokens, outputTokens, 0);
    res.json({
      text,
      model: "gemini-3.5-transcribe",
      tokens: { input: inputTokens, output: outputTokens, thinking: 0, total: inputTokens + outputTokens },
      costUsd,
      latencyMs: Date.now() - startedAt
    });
  } catch (err) {
    const { status, message } = formatInteractionError(err);
    res.status(status).json({ error: message });
  }
});
var TtsSchema = z.object({
  text: z.string().min(1).max(3e3),
  voice: z.enum(["Kore", "Puck", "Charon", "Fenrir", "Zephyr"]).default("Kore")
});
app.post("/api/ria/tts", async (req, res) => {
  const parsed = TtsSchema.safeParse(req.body);
  if (!parsed.success) {
    res.status(400).json({ error: "Invalid TTS request payload." });
    return;
  }
  if (!process.env.GEMINI_API_KEY) {
    res.status(503).json({ error: "GEMINI_API_KEY is not configured." });
    return;
  }
  const startedAt = Date.now();
  try {
    const interaction = await audioAi.interactions.create({
      model: "gemini-3.8-flash-lite-tts",
      input: [
        {
          type: "text",
          text: parsed.data.text,
          annotations: [{ type: "speech_metadata", style: "Clear, natural, articulate assistant voice" }]
        }
      ],
      response_format: { type: "audio" },
      generation_config: {
        speech_config: [{ language: "en-US", voice: parsed.data.voice }]
      },
      store: false
    });
    const audio = interaction.output_audio;
    if (!audio?.data) {
      res.status(502).json({ error: "No audio data returned by TTS model." });
      return;
    }
    const inputTokens = estimateTokens(parsed.data.text);
    const outputTokens = Math.max(40, Math.ceil(audio.data.length / 800));
    res.json({
      audioDataUrl: `data:${audio.mime_type || "audio/wav"};base64,${audio.data}`,
      model: "gemini-3.8-flash-lite-tts",
      tokens: { input: inputTokens, output: outputTokens, thinking: 0, total: inputTokens + outputTokens },
      costUsd: calcCost("gemini-3.8-flash-lite-tts", inputTokens, outputTokens, 0),
      latencyMs: Date.now() - startedAt
    });
  } catch (err) {
    const { status, message } = formatInteractionError(err);
    res.status(status).json({ error: message });
  }
});
var VisualSchema = z.object({
  prompt: z.string().min(2).max(1200)
});
app.post("/api/ria/visual", async (req, res) => {
  const parsed = VisualSchema.safeParse(req.body);
  if (!parsed.success) {
    res.status(400).json({ error: "Invalid visual prompt." });
    return;
  }
  if (!process.env.GEMINI_API_KEY) {
    res.status(503).json({ error: "GEMINI_API_KEY is not configured." });
    return;
  }
  const startedAt = Date.now();
  try {
    const interaction = await ai.interactions.create({
      model: "gemini-helium",
      input: `Create a clean, crisp, self-contained SVG illustration (viewBox="0 0 800 500") representing: "${parsed.data.prompt}". Use refined gradients, balanced geometric shapes, clean typography if helpful, and zero external images or scripts.`,
      system_instruction: "Return valid JSON matching the requested schema. Do NOT include <script>, onload, onclick, or external href attributes inside the SVG.",
      response_format: {
        type: "text",
        mime_type: "application/json",
        schema: {
          type: "object",
          properties: {
            title: { type: "string" },
            description: { type: "string" },
            svg: { type: "string" }
          },
          required: ["title", "description", "svg"]
        }
      },
      store: false
    });
    const raw = JSON.parse((interaction.output_text || "{}").trim());
    const cleanSvg = (raw.svg || "").replace(/<script[\s\S]*?<\/script>/gi, "").replace(/on[a-z]+\s*=\s*("[^"]*"|'[^']*'|[^\s>]+)/gi, "").replace(/javascript:/gi, "");
    if (!cleanSvg.includes("<svg")) {
      res.status(502).json({ error: "Model did not return valid SVG markup." });
      return;
    }
    const inputTokens = estimateTokens(parsed.data.prompt);
    const outputTokens = estimateTokens(cleanSvg);
    res.json({
      title: raw.title || "Generated Visual",
      description: raw.description || parsed.data.prompt,
      svg: cleanSvg,
      model: "gemini-helium",
      tokens: { input: inputTokens, output: outputTokens, thinking: 0, total: inputTokens + outputTokens },
      costUsd: calcCost("gemini-helium", inputTokens, outputTokens, 0),
      latencyMs: Date.now() - startedAt
    });
  } catch (err) {
    const { status, message } = formatInteractionError(err);
    res.status(status).json({ error: message });
  }
});
var RegisterKeySchema = z.object({
  keyHash: z.string().regex(/^[a-f0-9]{64}$/),
  keyPrefix: z.string().min(4).max(24),
  ownerId: z.string().min(1).max(128),
  rpmLimit: z.number().min(1).max(1e4),
  tpmLimit: z.number().min(100).max(1e7),
  dailyTokenLimit: z.number().min(1e3).max(5e8),
  status: z.enum(["active", "revoked"]).default("active")
});
app.post("/api/keys/register", (req, res) => {
  const parsed = RegisterKeySchema.safeParse(req.body);
  if (!parsed.success) {
    res.status(400).json({ error: "Invalid key registration payload." });
    return;
  }
  const existing = apiKeyRegistry.get(parsed.data.keyHash);
  apiKeyRegistry.set(parsed.data.keyHash, {
    ...parsed.data,
    requestTimestamps: existing?.requestTimestamps ?? [],
    tokenBuckets: existing?.tokenBuckets ?? []
  });
  res.json({ ok: true });
});
app.delete("/api/keys/:keyHash", (req, res) => {
  const keyHash = String(req.params.keyHash || "");
  if (!/^[a-f0-9]{64}$/.test(keyHash)) {
    res.status(400).json({ error: "Invalid key hash." });
    return;
  }
  const existing = apiKeyRegistry.get(keyHash);
  if (existing) {
    existing.status = "revoked";
  }
  res.json({ ok: true });
});
var serverBrain = null;
function scoreLocalTokens(query, doc) {
  const norm = (s) => s.toLowerCase().replace(/[^a-z0-9\s]/g, " ").split(/\s+/).filter(Boolean);
  const qSet = new Set(norm(query));
  const dSet = new Set(norm(doc));
  if (qSet.size === 0 || dSet.size === 0) return 0;
  let hits = 0;
  qSet.forEach((t) => {
    if (dSet.has(t)) hits++;
  });
  return hits / Math.sqrt(qSet.size * dSet.size);
}
app.post("/api/brain/sync", (req, res) => {
  const body = req.body;
  if (!body || typeof body.version !== "string" || !Array.isArray(body.knowledge)) {
    res.status(400).json({ error: "Invalid brain sync payload." });
    return;
  }
  serverBrain = {
    version: body.version.slice(0, 32),
    knowledge: body.knowledge.slice(0, 250).map((k) => ({
      intent: String(k.intent || "general").slice(0, 64),
      prompt: String(k.prompt || "").slice(0, 600),
      response: String(k.response || "").slice(0, 4e3)
    })),
    updatedAt: Date.now()
  };
  res.json({ ok: true, version: serverBrain.version, knowledgeCount: serverBrain.knowledge.length });
});
app.get("/api/brain/status", (_req, res) => {
  res.json({
    deployed: Boolean(serverBrain),
    version: serverBrain?.version || null,
    knowledgeCount: serverBrain?.knowledge.length || 0
  });
});
function serverSafeEvalArithmetic(expr) {
  const cleaned = expr.replace(/\s+/g, "");
  if (!cleaned || !/^[0-9+\-*/().]+$/.test(cleaned) || !/[+\-*/]/.test(cleaned)) return null;
  try {
    const tokens = cleaned.match(/\d+(?:\.\d+)?|[+\-*/()]/g);
    if (!tokens) return null;
    const out = [];
    const ops = [];
    const prec = { "+": 1, "-": 1, "*": 2, "/": 2 };
    for (const t of tokens) {
      if (/^\d/.test(t)) out.push(parseFloat(t));
      else if (t === "(") ops.push(t);
      else if (t === ")") {
        while (ops.length && ops[ops.length - 1] !== "(") out.push(ops.pop());
        ops.pop();
      } else {
        while (ops.length && prec[ops[ops.length - 1]] >= prec[t]) out.push(ops.pop());
        ops.push(t);
      }
    }
    while (ops.length) out.push(ops.pop());
    const stack = [];
    for (const t of out) {
      if (typeof t === "number") stack.push(t);
      else {
        const b = stack.pop();
        const a = stack.pop();
        if (a === void 0 || b === void 0) return null;
        if (t === "+") stack.push(a + b);
        else if (t === "-") stack.push(a - b);
        else if (t === "*") stack.push(a * b);
        else if (t === "/") stack.push(b === 0 ? NaN : a / b);
      }
    }
    return stack.length === 1 && Number.isFinite(stack[0]) ? stack[0] : null;
  } catch {
    return null;
  }
}
var BrainChatSchema = z.object({
  message: z.string().min(1).max(2e4),
  history: z.array(
    z.object({
      role: z.enum(["user", "assistant"]),
      content: z.string().max(12e3)
    })
  ).max(40).optional(),
  memories: z.array(
    z.object({
      title: z.string().max(160),
      content: z.string().max(4e3)
    })
  ).max(20).optional(),
  attachments: z.array(
    z.object({
      name: z.string().max(200),
      mimeType: z.string().max(120),
      size: z.number().max(2e7).optional(),
      textContent: z.string().max(4e4).optional()
    })
  ).max(5).optional()
});
app.post("/api/brain/chat", (req, res) => {
  const parsed = BrainChatSchema.safeParse(req.body);
  if (!parsed.success) {
    res.status(400).json({ error: "Invalid cloud brain request payload." });
    return;
  }
  const startedAt = Date.now();
  const { message, history = [], memories = [], attachments = [] } = parsed.data;
  const chatHistory = history.map((h) => ({ role: h.role, content: h.content }));
  const modelName = serverBrain ? `ria-core-v${serverBrain.version}` : "ria-core-cloud";
  const thoughts = [
    `Cloud Brain: ${modelName} (0 bytes downloaded to browser) \xB7 History: ${chatHistory.length} turn(s)`
  ];
  const strippedMath = message.replace(/^(?:what is|calculate|compute|solve|=)\s+/i, "").replace(/\?$/, "").trim();
  const mathVal = serverSafeEvalArithmetic(strippedMath);
  if (mathVal !== null) {
    const text2 = `**Result:** \`${mathVal}\`

Computed natively by ria Cloud Brain from \`${strippedMath}\`.`;
    const input2 = estimateTokens(message);
    const output2 = estimateTokens(text2);
    thoughts.push(`Evaluated arithmetic: ${strippedMath} = ${mathVal}`);
    res.json({
      text: text2,
      model: modelName,
      thinkingSummary: thoughts.join("\n"),
      generatedFiles: [],
      tokens: { input: input2, output: output2, thinking: 8, total: input2 + output2 + 8 },
      latencyMs: Math.max(1, Date.now() - startedAt)
    });
    return;
  }
  const parts = [];
  if (attachments.length > 0) {
    thoughts.push(`Inspected ${attachments.length} attachment(s) on Cloud Brain.`);
    const notes = attachments.map(
      (a) => a.textContent ? `- **${a.name}** (${a.textContent.split("\n").length} lines)
  Preview: \`${a.textContent.slice(0, 160).replace(/\n/g, " ")}\`` : `- **${a.name}** (${a.mimeType}, ${((a.size || 0) / 1024).toFixed(1)} KB)`
    );
    parts.push(`### Attachment Inspection
${notes.join("\n")}`);
  }
  if (attachments.length === 0) {
    const multiTurn = resolveMultiTurnResponse(message, chatHistory);
    if (multiTurn) {
      thoughts.push(multiTurn.reason);
      const input2 = estimateTokens(message + chatHistory.slice(-6).map((h) => h.content).join(" "));
      const output2 = estimateTokens(multiTurn.reply);
      const thinking2 = estimateTokens(thoughts.join(" "));
      res.json({
        text: multiTurn.reply,
        model: modelName,
        thinkingSummary: thoughts.join("\n"),
        generatedFiles: [],
        tokens: { input: input2, output: output2, thinking: thinking2, total: input2 + output2 + thinking2 },
        latencyMs: Math.max(1, Date.now() - startedAt)
      });
      return;
    }
  }
  const contextualQuery = buildContextualQuery(message, chatHistory);
  if (contextualQuery !== message) {
    thoughts.push("Expanded short follow-up using recent conversation turns.");
  }
  const bestMem = memories.map((m) => ({ m, score: scoreLocalTokens(contextualQuery, `${m.title} ${m.content}`) })).sort((a, b) => b.score - a.score)[0];
  const bestKnow = serverBrain ? serverBrain.knowledge.map((k) => ({ k, score: scoreLocalTokens(contextualQuery, `${k.prompt} ${k.intent} ${k.response.slice(0, 200)}`) })).sort((a, b) => b.score - a.score)[0] : void 0;
  if (bestMem && bestMem.score >= 0.28 && (!bestKnow || bestMem.score >= bestKnow.score)) {
    thoughts.push(`Matched user memory "${bestMem.m.title}" (score ${bestMem.score.toFixed(2)}).`);
    parts.push(`${bestMem.m.content}

*Retrieved from your memory (${bestMem.m.title}).*`);
  } else if (bestKnow && bestKnow.score >= 0.16) {
    thoughts.push(`Matched cloud brain "${bestKnow.k.intent}" (score ${bestKnow.score.toFixed(2)}).`);
    parts.push(bestKnow.k.response);
  } else if (parts.length === 0) {
    if (!serverBrain || serverBrain.knowledge.length === 0) {
      parts.push(
        `I'm running on **ria Cloud Brain** (keeping your browser lightweight with zero model download). I can remember facts you share in this chat\u2014try telling me *"I am in the kitchen"* and then ask *"where am I?"*.

No trained checkpoint has been synced to the cloud server yet. Admin can deploy a checkpoint in **Brain & Training**, or download a model in **Source & Offline**.`
      );
    } else {
      parts.push(
        `I have not been trained directly on "${message.slice(0, 80)}" yet. Click **Suggest for training** below to send this to the Admin **Learning Queue**, or keep chatting\u2014I track facts across turns inside each conversation.`
      );
    }
  }
  const text = parts.join("\n\n");
  const input = estimateTokens(message + chatHistory.slice(-4).map((h) => h.content).join(" "));
  const output = estimateTokens(text);
  const thinking = estimateTokens(thoughts.join(" "));
  res.json({
    text,
    model: modelName,
    thinkingSummary: thoughts.join("\n"),
    generatedFiles: [],
    tokens: { input, output, thinking, total: input + output + thinking },
    latencyMs: Math.max(1, Date.now() - startedAt)
  });
});
var V1ChatSchema = z.object({
  model: z.string().default("ria-core"),
  messages: z.array(
    z.object({
      role: z.enum(["system", "user", "assistant"]),
      content: z.string().max(32e3)
    })
  ).min(1).max(30),
  thinking_level: z.enum(["minimal", "low", "medium", "high"]).optional(),
  web_search: z.boolean().optional()
});
app.post("/api/v1/chat/completions", async (req, res) => {
  const authHeader = req.headers.authorization || "";
  if (!authHeader.startsWith("Bearer ria_live_")) {
    res.status(401).json({ error: { message: "Missing or invalid Bearer API key. Expected format: Bearer ria_live_...", type: "auth_error" } });
    return;
  }
  const rawKey = authHeader.slice("Bearer ".length).trim();
  const keyHash = sha256Hex(rawKey);
  const reg = apiKeyRegistry.get(keyHash);
  if (!reg) {
    res.status(401).json({ error: { message: "API key not registered or session restarted. Re-sync keys from the API Keys tab.", type: "auth_error" } });
    return;
  }
  if (reg.status !== "active") {
    res.status(403).json({ error: { message: "API key has been revoked.", type: "auth_error" } });
    return;
  }
  const parsed = V1ChatSchema.safeParse(req.body);
  if (!parsed.success) {
    res.status(400).json({ error: { message: "Invalid request body.", type: "invalid_request_error" } });
    return;
  }
  const promptText = parsed.data.messages.map((m) => m.content).join("\n");
  const estPrompt = estimateTokens(promptText);
  const rateCheck = checkAndConsumeRateLimit(reg, estPrompt);
  if (!rateCheck.allowed) {
    res.status(429).json({
      error: { message: rateCheck.reason, type: "rate_limit_error" },
      ria_meta: { key_prefix: reg.keyPrefix, rpm_limit: reg.rpmLimit, tpm_limit: reg.tpmLimit }
    });
    return;
  }
  const startedAt = Date.now();
  if (parsed.data.model === "ria-core" || parsed.data.model.startsWith("ria-core")) {
    const msgs = parsed.data.messages;
    const lastUserIdx = [...msgs].map((m) => m.role).lastIndexOf("user");
    const lastUser = lastUserIdx >= 0 ? msgs[lastUserIdx].content : "";
    const historyTurns = msgs.slice(0, Math.max(0, lastUserIdx)).filter((m) => m.role !== "system");
    const multiTurn = resolveMultiTurnResponse(lastUser, historyTurns);
    let content = "";
    if (multiTurn) {
      content = multiTurn.reply;
    } else if (!serverBrain || serverBrain.knowledge.length === 0) {
      content = "ria-core has not been trained and deployed yet. Open Brain & Training as Admin to deploy model weights to Firestore.";
    } else {
      const contextual = buildContextualQuery(lastUser, historyTurns);
      const scored = serverBrain.knowledge.map((k) => ({ k, score: scoreLocalTokens(contextual, `${k.prompt} ${k.intent} ${k.response.slice(0, 180)}`) })).sort((a, b) => b.score - a.score);
      if (scored[0] && scored[0].score > 0.14) {
        content = scored[0].k.response;
      } else {
        content = `ria-core v${serverBrain.version} has not been trained directly on "${lastUser.slice(0, 80)}". Train a matching example in Brain & Training to improve coverage.`;
      }
    }
    const outputTokens = estimateTokens(content);
    const totalTokens = estPrompt + outputTokens;
    const costUsd = Number((estPrompt / 1e6 * 0.08 + outputTokens / 1e6 * 0.16).toFixed(6));
    res.json({
      id: `chatcmpl_${crypto.randomBytes(8).toString("hex")}`,
      object: "chat.completion",
      created: Math.floor(Date.now() / 1e3),
      model: serverBrain ? `ria-core-v${serverBrain.version}` : "ria-core-untrained",
      choices: [{ index: 0, message: { role: "assistant", content }, finish_reason: "stop" }],
      usage: { prompt_tokens: estPrompt, completion_tokens: outputTokens, total_tokens: totalTokens },
      ria_meta: {
        key_prefix: reg.keyPrefix,
        upstream_model: serverBrain ? `ria-core-v${serverBrain.version}` : "ria-core-untrained",
        latency_ms: Math.max(1, Date.now() - startedAt),
        cost_usd: costUsd,
        rate_limit_remaining_rpm: rateCheck.remainingRpm
      }
    });
    return;
  }
  if (!process.env.GEMINI_API_KEY) {
    res.status(503).json({ error: { message: `Optional external web model requires GEMINI_API_KEY. Use model "ria-core" for ria's own brain.`, type: "server_error" } });
    return;
  }
  const upstreamModel = parsed.data.model === "ria-1-lite" ? "gemini-3.5-flash-lite" : "gemini-helium";
  const systemMsg = parsed.data.messages.find((m) => m.role === "system")?.content;
  const nonSystem = parsed.data.messages.filter((m) => m.role !== "system");
  const inputSteps = nonSystem.map((m) => ({
    type: m.role === "user" ? "user_input" : "model_output",
    content: [{ type: "text", text: m.content }]
  }));
  try {
    const payload = {
      model: upstreamModel,
      input: inputSteps,
      system_instruction: systemMsg || "You are ria, accessed via the ria Developer REST API.",
      generation_config: {
        thinking_level: parsed.data.thinking_level || "low"
      },
      store: false
    };
    if (parsed.data.web_search) {
      payload.tools = [{ type: "google_search" }];
    }
    const interaction = await ai.interactions.create(payload);
    const content = interaction.output_text || "";
    const latencyMs = Date.now() - startedAt;
    const outputTokens = estimateTokens(content);
    const totalTokens = estPrompt + outputTokens;
    const costUsd = calcCost(upstreamModel, estPrompt, outputTokens, 0);
    res.json({
      id: `chatcmpl_${crypto.randomBytes(8).toString("hex")}`,
      object: "chat.completion",
      created: Math.floor(Date.now() / 1e3),
      model: parsed.data.model,
      choices: [
        {
          index: 0,
          message: { role: "assistant", content },
          finish_reason: "stop"
        }
      ],
      usage: {
        prompt_tokens: estPrompt,
        completion_tokens: outputTokens,
        total_tokens: totalTokens
      },
      ria_meta: {
        key_prefix: reg.keyPrefix,
        upstream_model: upstreamModel,
        latency_ms: latencyMs,
        cost_usd: costUsd,
        rate_limit_remaining_rpm: rateCheck.remainingRpm
      }
    });
  } catch (err) {
    const { status, message } = formatInteractionError(err);
    res.status(status).json({ error: { message, type: "upstream_error" } });
  }
});
var PaystackInitSchema = z.object({
  email: z.string().email().max(200),
  amountNgn: z.number().min(100).max(5e7),
  planId: z.enum(["starter", "developer", "scale", "enterprise", "topup"]),
  tokensCredited: z.number().min(1e3).max(1e9),
  reference: z.string().regex(/^[a-zA-Z0-9_-]{6,100}$/).optional()
});
app.post("/api/paystack/initialize", async (req, res) => {
  const parsed = PaystackInitSchema.safeParse(req.body);
  if (!parsed.success) {
    res.status(400).json({ error: "Invalid Paystack checkout payload." });
    return;
  }
  const reference = parsed.data.reference || `ria_${Date.now()}_${crypto.randomBytes(4).toString("hex")}`;
  const secretKey = process.env.PAYSTACK_SECRET_KEY;
  if (!secretKey) {
    res.json({
      configured: false,
      reference,
      amountNgn: parsed.data.amountNgn,
      message: "PAYSTACK_SECRET_KEY is not configured in server secrets. Transaction recorded as pending checkout."
    });
    return;
  }
  try {
    const response = await fetch("https://api.paystack.co/transaction/initialize", {
      method: "POST",
      headers: {
        Authorization: `Bearer ${secretKey}`,
        "Content-Type": "application/json"
      },
      body: JSON.stringify({
        email: parsed.data.email,
        amount: Math.round(parsed.data.amountNgn * 100),
        // Paystack expects kobo
        currency: "NGN",
        reference,
        metadata: {
          planId: parsed.data.planId,
          tokensCredited: parsed.data.tokensCredited
        }
      })
    });
    const data = await response.json();
    if (!response.ok || !data.status) {
      res.status(502).json({ error: data.message || "Paystack rejected initialization." });
      return;
    }
    res.json({
      configured: true,
      reference: data.data?.reference || reference,
      authorization_url: data.data?.authorization_url,
      access_code: data.data?.access_code
    });
  } catch (err) {
    res.status(500).json({ error: err instanceof Error ? err.message : "Paystack request failed." });
  }
});
app.get("/api/paystack/verify/:reference", async (req, res) => {
  const reference = String(req.params.reference || "");
  if (!/^[a-zA-Z0-9_-]{6,100}$/.test(reference)) {
    res.status(400).json({ error: "Invalid transaction reference." });
    return;
  }
  const secretKey = process.env.PAYSTACK_SECRET_KEY;
  if (!secretKey) {
    res.json({
      configured: false,
      verified: false,
      status: "pending",
      message: "Add PAYSTACK_SECRET_KEY in Settings > Secrets to verify live Paystack payments."
    });
    return;
  }
  try {
    const response = await fetch(`https://api.paystack.co/transaction/verify/${encodeURIComponent(reference)}`, {
      headers: { Authorization: `Bearer ${secretKey}` }
    });
    const data = await response.json();
    const txStatus = data.data?.status;
    res.json({
      configured: true,
      verified: txStatus === "success",
      status: txStatus === "success" ? "success" : txStatus === "failed" ? "failed" : "pending",
      channel: data.data?.channel || "card",
      amountNgn: (data.data?.amount || 0) / 100
    });
  } catch (err) {
    res.status(500).json({ error: err instanceof Error ? err.message : "Paystack verification failed." });
  }
});
async function startServer() {
  if (process.env.NODE_ENV !== "production") {
    const vite = await createViteServer({
      server: { middlewareMode: true },
      appType: "spa"
    });
    app.use(vite.middlewares);
  } else {
    const distDir = path.resolve(process.cwd(), "dist");
    app.use(express.static(distDir));
    app.get("*", (_req, res) => {
      const indexFile = path.join(distDir, "index.html");
      if (fs.existsSync(indexFile)) {
        res.sendFile(indexFile);
      } else {
        res.status(404).send("Build output missing. Run npm run build.");
      }
    });
  }
  app.listen(PORT, "0.0.0.0", () => {
    console.log(`ria server running on http://localhost:${PORT}`);
  });
}
startServer();
