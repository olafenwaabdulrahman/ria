// server.ts
import "dotenv/config";
import express from "express";
import crypto from "node:crypto";
import path from "node:path";
import fs from "node:fs";
import { GoogleGenAI } from "@google/genai";
import { z } from "zod";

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
  if (/^(?:(?:can you\s+)?(?:guess|tell me)\s+)?where\s+(?:(?:do|did)\s+you\s+think|would\s+you\s+say|did\s+i\s+say)?\s*(?:(?:am|are)\s+(?:i|we)|(?:i|we)\s+(?:am|are))(?:\s+(?:located|currently|sitting|standing|staying|supposed to be|right now|now|again))*$/.test(
    lower
  ) || /^(?:what room am i in|what place am i|what location am i in|do you know where i am|where are we)(?:\s+(?:right now|now|currently|again))?$/.test(
    lower
  )) {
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
  if (/^(?:what\s+(?:is|'s|s|do you think|did i say)\s+(?:is\s+)?my name(?:\s+is)?|who\s+(?:am i|do you think i am)|do you (?:know|remember) my name|tell me my name|guess my name)$/.test(
    lower
  )) {
    const name = byKey.get("name");
    if (name) {
      return {
        reply: `Your name is **${name.value}**.`,
        reason: `Recalled name fact from chat history: "${name.rawStatement}".`,
        confidence: 0.98
      };
    }
    const role = byKey.get("role");
    if (role && lower.includes("who")) {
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
  if (/^(?:what\s+(?:am i|do you think i am|do you think i'm|did i say i am|did i say i'm)\s+(?:doing|up to)|what's my activity|do you know what i am doing|do you know what i'm doing)(?:\s+(?:right now|now))?$/.test(
    lower
  )) {
    const act = byKey.get("activity");
    if (act) {
      return {
        reply: `You mentioned you are **${act.value}**.`,
        reason: `Recalled activity fact from chat history: "${act.rawStatement}".`,
        confidence: 0.96
      };
    }
  }
  if (/^(?:how\s+(?:am i|do i|do you think i am|do you think i'm|did i say i am)\s+feel(?:ing)?|what is my mood|what's my mood)$/.test(lower)) {
    const feel = byKey.get("feeling");
    if (feel) {
      return {
        reply: `You said you are feeling **${feel.value}**.`,
        reason: `Recalled feeling fact from chat history: "${feel.rawStatement}".`,
        confidence: 0.96
      };
    }
  }
  if (/^(?:what\s+(?:am i|do you think i am|did i say i am)\s+(?:holding|carrying)|what\s+(?:do i|did i)\s+(?:have|buy)|what do you think i bought)$/.test(lower)) {
    const key = lower.includes("buy") || lower.includes("bought") ? "bought" : "holding";
    const item = byKey.get(key) || byKey.get("holding") || byKey.get("bought");
    if (item) {
      return {
        reply: `You said you ${item.label} **${item.value}**.`,
        reason: `Recalled item fact from chat history: "${item.rawStatement}".`,
        confidence: 0.95
      };
    }
  }
  if (/^(?:what\s+(?:do i do|do you think i do|is my job|'s my job|is my role|is my profession|did i say i do))$/.test(lower)) {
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

// src/lib/riaMultimodal.ts
var STOPWORDS = /* @__PURE__ */ new Set([
  "the",
  "and",
  "for",
  "that",
  "this",
  "with",
  "from",
  "your",
  "have",
  "are",
  "was",
  "were",
  "will",
  "would",
  "could",
  "should",
  "what",
  "when",
  "where",
  "which",
  "who",
  "how",
  "why",
  "into",
  "onto",
  "upon",
  "about",
  "above",
  "below",
  "under",
  "over",
  "been",
  "being",
  "does",
  "done",
  "also",
  "just",
  "than",
  "then",
  "them",
  "they",
  "their",
  "there",
  "here",
  "some",
  "more",
  "most",
  "only",
  "very",
  "even",
  "much",
  "such",
  "each",
  "make",
  "made",
  "like",
  "know",
  "can",
  "not",
  "but",
  "all",
  "any",
  "you",
  "our",
  "out",
  "use",
  "used",
  "using",
  "yes",
  "let",
  "its",
  "it",
  "is",
  "in",
  "on",
  "at",
  "to",
  "of",
  "as",
  "by",
  "or",
  "an",
  "be",
  "do",
  "if",
  "no",
  "so",
  "up",
  "we",
  "me",
  "my",
  "he",
  "she",
  "his",
  "her",
  "him"
]);
function extractKeywords(text, limit = 8) {
  const tokens = text.toLowerCase().replace(/[^a-z0-9\s_'-]/g, " ").split(/\s+/).filter((t) => t.length >= 3 && !STOPWORDS.has(t) && !/^\d+$/.test(t));
  const counts = /* @__PURE__ */ new Map();
  for (const t of tokens) counts.set(t, (counts.get(t) || 0) + 1);
  return Array.from(counts.entries()).sort((a, b) => b[1] - a[1]).slice(0, limit).map(([w]) => w);
}
function analyzeFileContent(name, content, mimeType = "") {
  const lowerName = name.toLowerCase();
  const linesArr = content.split(/\r?\n/);
  const lines = linesArr.length;
  const words = content.split(/\s+/).filter(Boolean).length;
  const chars = content.length;
  const keyTerms = extractKeywords(content, 8);
  const details = [];
  let kind = "text";
  if (lowerName.endsWith(".csv") || mimeType.includes("csv")) kind = "csv";
  else if (lowerName.endsWith(".json") || mimeType.includes("json")) kind = "json";
  else if (lowerName.endsWith(".svg") || mimeType.includes("svg")) kind = "svg";
  else if (lowerName.endsWith(".html") || lowerName.endsWith(".htm")) kind = "html";
  else if (lowerName.endsWith(".css")) kind = "css";
  else if (lowerName.endsWith(".md") || lowerName.endsWith(".markdown")) kind = "markdown";
  else if (/\.(js|ts|tsx|jsx|py|java|go|rs|sql|c|cpp|sh|php|rb)$/i.test(lowerName)) kind = "code";
  let summary = `${kind.toUpperCase()} file with ${lines} line(s) and ${words} word(s).`;
  if (kind === "csv") {
    const nonEmpty = linesArr.filter((l) => l.trim().length > 0);
    if (nonEmpty.length > 0) {
      const headers = nonEmpty[0].split(",").map((h) => h.trim().replace(/^"|"$/g, ""));
      const dataRows = nonEmpty.slice(1).map((r) => r.split(",").map((c) => c.trim().replace(/^"|"$/g, "")));
      summary = `CSV dataset with ${dataRows.length} row(s) and ${headers.length} column(s): ${headers.slice(0, 8).join(", ")}.`;
      headers.slice(0, 6).forEach((col, ci) => {
        const nums = dataRows.map((r) => parseFloat(r[ci] || "")).filter((n) => Number.isFinite(n));
        if (nums.length >= Math.max(1, Math.floor(dataRows.length * 0.5))) {
          const min = Math.min(...nums);
          const max = Math.max(...nums);
          const avg = nums.reduce((a, b) => a + b, 0) / nums.length;
          details.push(`Column **${col}** (numeric): min ${min}, max ${max}, avg ${avg.toFixed(2)}`);
        } else {
          const unique = new Set(dataRows.map((r) => r[ci]).filter(Boolean)).size;
          details.push(`Column **${col}** (text): ${unique} unique value(s)`);
        }
      });
    }
  } else if (kind === "json") {
    try {
      const parsed = JSON.parse(content);
      if (Array.isArray(parsed)) {
        summary = `JSON array containing ${parsed.length} item(s).`;
        if (parsed[0] && typeof parsed[0] === "object") {
          details.push(`Sample item keys: ${Object.keys(parsed[0]).slice(0, 12).join(", ")}`);
        }
      } else if (parsed && typeof parsed === "object") {
        const keys = Object.keys(parsed);
        summary = `JSON object with ${keys.length} top-level key(s): ${keys.slice(0, 10).join(", ")}.`;
        for (const k of keys.slice(0, 6)) {
          const v = parsed[k];
          const t = Array.isArray(v) ? `array(${v.length})` : v === null ? "null" : typeof v;
          details.push(`\`${k}\`: ${t}`);
        }
      }
    } catch {
      summary = `JSON file (${lines} lines) \u2014 contains syntax issues that prevented strict parsing.`;
    }
  } else if (kind === "code") {
    const fnNames = Array.from(
      content.matchAll(/(?:function|def|fn|class|interface|type|export\s+(?:async\s+)?function|const)\s+([A-Za-z_][A-Za-z0-9_]*)/g)
    ).map((m) => m[1]).filter((v, i, arr) => arr.indexOf(v) === i).slice(0, 10);
    const imports = (content.match(/^(?:import|from|require\()/gm) || []).length;
    const todos = (content.match(/\b(TODO|FIXME|HACK)\b/g) || []).length;
    summary = `Source code (${lines} lines, ${imports} import(s))` + (fnNames.length ? ` defining: ${fnNames.join(", ")}.` : ".");
    if (fnNames.length) details.push(`Symbols: ${fnNames.map((n) => `\`${n}\``).join(", ")}`);
    if (todos > 0) details.push(`Found ${todos} TODO/FIXME marker(s).`);
  } else if (kind === "svg") {
    const shapes = (content.match(/<(rect|circle|ellipse|polygon|polyline|line)\b/gi) || []).length;
    const paths = (content.match(/<path\b/gi) || []).length;
    summary = `SVG vector graphic (${shapes} shape(s), ${paths} path(s), ${chars} bytes).`;
  } else if (kind === "markdown") {
    const headings = linesArr.filter((l) => /^#{1,4}\s+/.test(l)).map((l) => l.replace(/^#+\s+/, "").trim()).slice(0, 8);
    const bullets = linesArr.filter((l) => /^\s*[-*]\s+/.test(l)).length;
    summary = `Markdown document (${lines} lines, ${words} words, ${bullets} bullet item(s)).`;
    if (headings.length) details.push(`Headings: ${headings.join(" \xB7 ")}`);
  } else if (kind === "html") {
    const titleMatch = content.match(/<title[^>]*>([\s\S]*?)<\/title>/i);
    const tags = (content.match(/<[a-z][a-z0-9]*\b/gi) || []).length;
    summary = `HTML document (${lines} lines, ~${tags} element(s))` + (titleMatch ? ` titled "${titleMatch[1].trim()}".` : ".");
  } else if (kind === "css") {
    const rules = (content.match(/\{/g) || []).length;
    const vars = (content.match(/--[a-z0-9-]+/gi) || []).length;
    summary = `CSS stylesheet (${lines} lines, ~${rules} rule block(s), ${vars} custom property usage(s)).`;
  } else if (keyTerms.length > 0) {
    details.push(`Key themes: ${keyTerms.join(", ")}`);
  }
  return { name, kind, lines, words, chars, keyTerms, summary, details };
}

// src/lib/riaDictionary.ts
var CORE_DICTIONARY_WEIGHTS = {
  algorithm: "A step-by-step set of rules or instructions used to solve a problem or perform a calculation.",
  api: "Application Programming Interface \u2014 a defined contract that lets two software programs communicate.",
  array: "An ordered collection of items stored sequentially and accessed by index.",
  async: "Non-blocking execution that lets a program keep running while waiting for a slow operation.",
  attention: "A neural mechanism that lets a model weigh which words or features matter most in context.",
  authentication: "Verifying who a user or service is, typically with a password, token, or cryptographic key.",
  authorization: "Checking what an authenticated user or service is allowed to access or modify.",
  backend: "The server-side part of an app responsible for logic, databases, security, and APIs.",
  bigram: "A sequence of two consecutive words used to estimate next-word probability.",
  binary: "A base-2 number system using only 0 and 1, representing data at the hardware level.",
  browser: "Software that fetches, renders, and executes web pages and client-side apps.",
  cache: "Temporary fast storage that keeps frequently used data ready to avoid repeating work.",
  class: "A reusable blueprint in programming that bundles data and behavior into objects.",
  cloud: "Remote servers accessed over the internet for hosting, storage, and computation.",
  compiler: "A tool that translates source code into machine code or another runnable target language.",
  compression: "Encoding data using fewer bits so it stores or transfers faster.",
  consolidation: "Reviewing and connecting learned memories or weights to form stronger insights.",
  context: "The surrounding words, history, or facts that clarify what a prompt means.",
  cosine: "A similarity score measuring the angle between two vectors, ranging from -1 to 1.",
  cpu: "Central Processing Unit \u2014 the main processor that executes program instructions.",
  css: "Cascading Style Sheets \u2014 the language used to control layout, colors, and typography on the web.",
  database: "An organized system for storing, querying, and updating structured or document data.",
  deployment: "Publishing an application to a live server so users can access it.",
  dictionary: "A mapping of words or terms to their concise definitions and meanings.",
  embedding: "A numeric vector representing the semantic meaning of a word, sentence, or image.",
  encryption: "Scrambling data with a secret key so only authorized parties can read it.",
  endpoint: "A specific URL path on an API server that accepts requests and returns responses.",
  entropy: "A measure of uncertainty or randomness across a set of probabilities.",
  epoch: "One complete pass through the entire training dataset during model training.",
  firestore: "A serverless cloud NoSQL document database designed for real-time sync across clients.",
  frontend: "The visible, interactive user interface running inside a browser or device.",
  function: "A reusable block of code that takes inputs, runs logic, and returns an output.",
  gradient: "The slope of the loss function showing how to adjust neural weights to reduce error.",
  hash: "A fixed-length fingerprint computed from input data, commonly used for lookup or security.",
  html: "HyperText Markup Language \u2014 the structural markup defining elements on a web page.",
  http: "HyperText Transfer Protocol \u2014 the request/response protocol used across the web.",
  inference: "Running a trained model on a new prompt to produce an answer or prediction.",
  intent: "The underlying goal behind a user prompt, such as asking, coding, or drawing.",
  javascript: "A versatile programming language that runs in browsers and servers.",
  json: "JavaScript Object Notation \u2014 a lightweight text format for structured data exchange.",
  latency: "The delay between sending a request and receiving its first or complete response.",
  learning: "Adjusting model weights or memory based on examples, corrections, or feedback.",
  llm: "Large Language Model \u2014 a neural model trained to understand and generate human language.",
  loss: "A numeric score measuring how far a model prediction is from the expected target.",
  memory: "Stored facts, preferences, or context recalled to keep responses consistent over time.",
  metadata: "Descriptive information about data, such as size, version, timestamp, or author.",
  model: "A mathematical structure with learned weights used to make predictions or generate text.",
  multimodal: "Capable of understanding or generating more than one data type, such as text, images, and files.",
  network: "Connected nodes or layers that pass signals or data between each other.",
  neural: "Inspired by interconnected neurons that transform weighted inputs into outputs.",
  ngram: "A contiguous sequence of N words used for fast statistical language modeling.",
  offline: "Working locally on a device without requiring an active internet connection.",
  optimization: "Tuning code, memory, or model weights to run faster with fewer resources.",
  parameter: "A single learned numerical weight or bias stored inside a model.",
  palette: "A coordinated set of colors chosen for an image, design, or interface.",
  probability: "A number from 0 to 1 expressing how likely an event or token is to occur.",
  prompt: "The input message, question, or instruction given to a model.",
  quantization: "Representing float weights with smaller integers (like Int8/Int4) to cut RAM and storage.",
  ram: "Random Access Memory \u2014 fast working memory used while programs and models actively run.",
  recursion: "A technique where a function calls itself to solve smaller subproblems.",
  render: "Either drawing a visual/UI on screen, or a cloud hosting platform that runs web services.",
  request: "A message sent by a client to a server asking for data or an action.",
  response: "The reply returned by a server or model after processing a request.",
  routing: "Directing an incoming URL or prompt to the right handler or strategy.",
  sandbox: "An isolated environment that restricts untrusted code or previews from harming the host app.",
  schema: "A formal description of the fields, types, and constraints allowed in stored data.",
  server: "A computer or process that listens for client requests and returns responses.",
  shard: "A smaller split chunk of a larger file or dataset so it fits within size limits.",
  softmax: "A math function that converts raw scores into probabilities that sum to 1.",
  streaming: "Sending output progressively chunk-by-chunk so users see results immediately.",
  svg: "Scalable Vector Graphics \u2014 XML-based artwork that stays sharp at any screen size.",
  syntax: "The grammar rules that govern valid statements in a programming or spoken language.",
  temperature: "A sampling control that adjusts how predictable or varied generated words are.",
  token: "A small unit of text (a word, subword, or character group) processed by a language model.",
  training: "The process of teaching a model by updating its weights from example data.",
  trigram: "A sequence of three consecutive words used for richer next-word prediction.",
  typescript: "A typed superset of JavaScript that catches bugs before code runs.",
  vector: "A list of numbers representing magnitude, direction, or semantic features.",
  vocabulary: "The full set of unique words or tokens recognized by a language model.",
  wasm: "WebAssembly \u2014 a compact binary format that runs fast, near-native code inside browsers.",
  weight: "A learned numeric value controlling how strongly an input influences a model output."
};
var MAX_DICTIONARY_ENTRIES = 320;
function normalizeCustomDictionary(raw) {
  if (!raw) return {};
  const out = {};
  for (const [k, v] of Object.entries(raw)) {
    const term = k.trim().toLowerCase().slice(0, 40);
    const def = String(v || "").trim().slice(0, 280);
    if (term.length >= 2 && def.length >= 4) out[term] = def;
  }
  return out;
}
function buildDictionaryWeights(samples, customEntries) {
  const dict = {
    ...CORE_DICTIONARY_WEIGHTS,
    ...normalizeCustomDictionary(customEntries)
  };
  const defPattern = /\b([a-z][a-z0-9_-]{2,24})\s+(?:is|means|refers to)\s+([^.!?\n]{14,140}[.!?]?)/gi;
  for (const s of samples) {
    if (Object.keys(dict).length >= MAX_DICTIONARY_ENTRIES) break;
    const text = s.response.replace(/```[\s\S]*?```/g, " ").replace(/\*\*/g, "");
    let m;
    while ((m = defPattern.exec(text)) !== null) {
      const term = m[1].toLowerCase().trim();
      const def = m[2].trim().replace(/\s+/g, " ");
      if (!dict[term] && term.length >= 3 && !/^(this|that|there|here|what|which|when|where|who|how|why|it|they|you|we|ria|my|our|your|also|just|even|still|only|not|very|more|most|each|some|both|many|such)$/.test(term) && def.length >= 14) {
        dict[term] = def.endsWith(".") || def.endsWith("!") || def.endsWith("?") ? def : `${def}.`;
        if (Object.keys(dict).length >= MAX_DICTIONARY_ENTRIES) break;
      }
    }
  }
  return dict;
}
function lookupDictionaryDefinition(prompt, dictionary, synonyms) {
  const source = dictionary && Object.keys(dictionary).length > 0 ? dictionary : CORE_DICTIONARY_WEIGHTS;
  const lower = prompt.toLowerCase().trim().replace(/[?!.,;:]+$/g, "");
  const resolveKey = (rawKey) => {
    const key = rawKey.toLowerCase();
    if (source[key]) return key;
    if (key.endsWith("s") && source[key.slice(0, -1)]) return key.slice(0, -1);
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
  if (/^[a-z][a-z0-9_-]{2,24}$/.test(lower)) {
    const matched = resolveKey(lower);
    if (matched) return { term: matched, definition: source[matched] };
  }
  return null;
}

// src/lib/riaThinking.ts
var STOPWORDS2 = /* @__PURE__ */ new Set([
  "the",
  "and",
  "for",
  "that",
  "this",
  "with",
  "from",
  "your",
  "have",
  "are",
  "was",
  "were",
  "will",
  "would",
  "could",
  "should",
  "what",
  "when",
  "where",
  "which",
  "who",
  "how",
  "why",
  "into",
  "onto",
  "upon",
  "about",
  "above",
  "below",
  "under",
  "over",
  "been",
  "being",
  "does",
  "done",
  "also",
  "just",
  "than",
  "then",
  "them",
  "they",
  "their",
  "there",
  "here",
  "some",
  "more",
  "most",
  "only",
  "very",
  "even",
  "much",
  "such",
  "each",
  "make",
  "made",
  "like",
  "know",
  "can",
  "not",
  "but",
  "all",
  "any",
  "you",
  "our",
  "out",
  "use",
  "used",
  "using",
  "yes",
  "let",
  "its",
  "it",
  "is",
  "in",
  "on",
  "at",
  "to",
  "of",
  "as",
  "by",
  "or",
  "an",
  "be",
  "do",
  "if",
  "no",
  "so",
  "up",
  "we",
  "me",
  "my",
  "he",
  "she",
  "his",
  "her",
  "him",
  "please",
  "tell",
  "give",
  "show",
  "write",
  "create",
  "generate",
  "build",
  "draw",
  "need",
  "want",
  "thing",
  "things",
  "explain",
  "describe",
  "define",
  "meaning",
  "understand",
  "help",
  "find",
  "list",
  "plan",
  "brainstorm",
  "ideas",
  "idea",
  "creative",
  "suggest",
  "concept",
  "concepts"
]);
var COLOR_MAP = {
  blue: ["#0f2942", "#2563eb", "#93c5fd"],
  ocean: ["#0c4a6e", "#0284c7", "#7dd3fc"],
  sky: ["#0369a1", "#38bdf8", "#e0f2fe"],
  green: ["#064e3b", "#10b981", "#a7f3d0"],
  emerald: ["#064e3b", "#059669", "#6ee7b7"],
  forest: ["#14532d", "#16a34a", "#bbf7d0"],
  red: ["#450a0a", "#dc2626", "#fca5a5"],
  crimson: ["#4c0519", "#e11d48", "#fda4af"],
  orange: ["#431407", "#ea580c", "#fdba74"],
  sunset: ["#7c2d12", "#f97316", "#fde68a"],
  amber: ["#451a03", "#d97706", "#fcd34d"],
  gold: ["#422006", "#eab308", "#fef08a"],
  yellow: ["#713f12", "#facc15", "#fef9c3"],
  purple: ["#2e1065", "#7c3aed", "#c4b5fd"],
  indigo: ["#1e1b4b", "#4f46e5", "#a5b4fc"],
  pink: ["#500724", "#db2777", "#f9a8d4"],
  teal: ["#134e4a", "#0d9488", "#99f6e4"],
  dark: ["#020617", "#1e293b", "#64748b"],
  night: ["#090d1a", "#1e3a5f", "#93c5fd"],
  slate: ["#0f172a", "#475569", "#cbd5e1"],
  warm: ["#431407", "#ea580c", "#fed7aa"],
  cool: ["#0c4a6e", "#2563eb", "#bae6fd"]
};
function fastTokenize(text) {
  return text.toLowerCase().replace(/[^a-z0-9\s']/g, " ").split(/\s+/).filter((t) => t.length > 0);
}
function thinkingToTemperature(level) {
  switch (level) {
    case "minimal":
      return 0.15;
    case "low":
      return 0.4;
    case "high":
      return 0.95;
    case "medium":
    default:
      return 0.68;
  }
}
function createRng(seed) {
  if (seed === void 0 || !Number.isFinite(seed)) {
    return () => Math.random();
  }
  let state = Math.floor(seed * 1e5) >>> 0 || 1;
  return () => {
    state = Math.imul(state, 1664525) + 1013904223 >>> 0;
    return state / 4294967296;
  };
}
function pickOne(arr, rng) {
  return arr[Math.floor(rng() * arr.length) % arr.length];
}
function sampleWeighted(candidates, temperature, rng) {
  if (!candidates || candidates.length === 0) return null;
  if (temperature <= 0.12 || candidates.length === 1) {
    return candidates[0][0];
  }
  const temp = Math.max(0.15, Math.min(1.5, temperature));
  const scaled = candidates.map(([tok, count]) => ({
    tok,
    w: Math.pow(Math.max(0.01, count), 1 / temp)
  }));
  const total = scaled.reduce((s, x) => s + x.w, 0) || 1;
  let probs = scaled.map((x) => ({ tok: x.tok, p: x.w / total })).sort((a, b) => b.p - a.p);
  let cum = 0;
  const filtered = [];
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
function understandPrompt(prompt) {
  const lower = prompt.toLowerCase().trim();
  const tokens = fastTokenize(prompt);
  const topics = tokens.filter((t) => t.length >= 3 && !STOPWORDS2.has(t) && !/^\d+$/.test(t)).filter((v, i, a) => a.indexOf(v) === i).slice(0, 10);
  const colors = Object.keys(COLOR_MAP).filter((c) => new RegExp(`\\b${c}\\b`, "i").test(lower));
  const qMatch = lower.match(/^(what|why|how|when|where|who|which|can|could|should|is|are|do|does)\b/);
  const questionWord = qMatch ? qMatch[1] : null;
  let fileExt = null;
  if (/\b(\.pdf|pdf)\b/.test(lower)) fileExt = "pdf";
  else if (/\b(\.doc|\.docx|word doc|word document|doc file)\b/.test(lower)) fileExt = "doc";
  else if (/\b(\.txt|text file|plain text|txt file|note file)\b/.test(lower)) fileExt = "txt";
  else if (/\b(\.png|png file|png image)\b/.test(lower)) fileExt = "png";
  else if (/\b(csv|spreadsheet|table file)\b/.test(lower)) fileExt = "csv";
  else if (/\bjson\b/.test(lower)) fileExt = "json";
  else if (/\b(\.html|html|webpage|web page|landing page|website)\b/.test(lower)) fileExt = "html";
  else if (/\b(\.css|css)\b/.test(lower) && /\b(file|style|snippet|sheet|button|card|theme|image|export|create|make|generate)\b/.test(lower)) fileExt = "css";
  else if (/\b(typescript|\.ts)\b/.test(lower) && /\b(file|script|module|function|code)\b/.test(lower)) fileExt = "ts";
  else if (/\b(javascript|\.js|js file|script)\b/.test(lower) && /\b(file|script|module|function|code|create|make|generate)\b/.test(lower)) fileExt = "js";
  else if (/\b(markdown|\.md|readme|report doc)\b/.test(lower)) fileExt = "md";
  else if (/\b(\.svg|svg)\b/.test(lower) && /\b(file|export|code|create|make|generate|save)\b/.test(lower)) fileExt = "svg";
  const wantsVisual = fileExt !== "png" && /(draw|create|generate|make|render|design|sketch|paint|illustrate|show)\s+(?:me\s+)?(?:an?\s+)?(?:[a-z]+\s+){0,2}(image|visual|svg|diagram|illustration|picture|art|poster|banner|logo|chart|icon|card|landscape|scene|graph)/i.test(
    lower
  );
  const wantsFile = !wantsVisual && (Boolean(fileExt && /\b(create|generate|write|build|export|make|produce|save|send|convert)\b/i.test(lower)) || /(create|generate|write|build|export|make|produce|save|send)\s+(?:me\s+)?(?:an?\s+)?(?:[a-z]+\s+){0,2}(file|pdf|doc|docx|word|txt|text|png|csv|json|html|webpage|web page|landing page|markdown|md|readme|stylesheet|css|js|javascript|svg|document|report)/i.test(
    lower
  ));
  const wantsCode = !wantsFile && /(write|create|build|show|give|implement|code|function|snippet|class|algorithm|example)\b/i.test(lower) && /\b(code|javascript|typescript|python|html|css|sql|react|function|api|fetch|loop|sort|array|component|script)\b/i.test(
    lower
  );
  let intentType = "statement";
  if (/^(?:hi|hello|hey|yo|good morning|good afternoon|good evening|greetings|sup)\b/.test(lower) && tokens.length <= 6) {
    intentType = "greeting";
  } else if (wantsVisual) {
    intentType = "visual_gen";
  } else if (wantsFile) {
    intentType = "file_gen";
  } else if (wantsCode) {
    intentType = "code_gen";
  } else if (/\b(compare|versus|vs\.?|difference between|better than)\b/.test(lower)) {
    intentType = "compare";
  } else if (/\b(summarize|summary|tl;dr|tldr|key points|recap)\b/.test(lower)) {
    intentType = "summarize";
  } else if (/\b(brainstorm|ideas?|suggest|come up with|creative|invent|story|poem|slogan|names? for)\b/.test(lower)) {
    intentType = "brainstorm";
  } else if (/\b(explain|describe|meaning of|what is|how does|how do|why is|why does|tell me about)\b/.test(lower)) {
    intentType = "explain";
  } else if (lower.includes("?") || questionWord) {
    intentType = "question";
  } else if (/^(create|make|list|plan|outline|design|help|find|check|analyze|inspect|fix|improve)\b/.test(lower)) {
    intentType = "command";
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
      fileExt
    },
    colors,
    questionWord
  };
}
function splitSentences(text) {
  return text.replace(/```[\s\S]*?```/g, " ").split(/(?<=[.!?])\s+|\n+/).map((s) => s.trim()).filter((s) => s.length >= 16 && s.length <= 280);
}
function generateFromLearnedModel(brain, seedTopics, opts = {}) {
  const ngrams = brain.ngrams || {};
  const trigrams = brain.trigrams || {};
  const keys = Object.keys(ngrams);
  if (keys.length === 0) return "";
  const temp = opts.temperature ?? 0.68;
  const maxWords = opts.maxWords ?? 32;
  const rng = createRng(opts.seed);
  const matchedStarts = seedTopics.filter((t) => ngrams[t]?.length);
  let w2 = matchedStarts.length > 0 ? pickOne(matchedStarts, rng) : "";
  let w1 = "";
  if (!w2) {
    const singleKeys = keys.filter((k) => !k.includes(" ") && k.length >= 3);
    if (singleKeys.length === 0) return "";
    w2 = pickOne(singleKeys, rng);
  }
  const out = [w2];
  const recent = /* @__PURE__ */ new Set([w2]);
  for (let i = 0; i < maxWords; i++) {
    const triKey = w1 ? `${w1} ${w2}` : "";
    const candidates = (triKey && trigrams[triKey]?.length ? trigrams[triKey] : void 0) || (triKey && ngrams[triKey]?.length ? ngrams[triKey] : void 0) || ngrams[w2];
    if (!candidates || candidates.length === 0) break;
    const adjusted = candidates.map(([tok, cnt]) => [
      tok,
      recent.has(tok) && out.length > 4 ? Math.max(0.1, cnt * 0.35) : cnt
    ]);
    const next = sampleWeighted(adjusted, temp, rng);
    if (!next) break;
    out.push(next);
    if (out.length > 10) recent.delete(out[out.length - 10]);
    recent.add(next);
    w1 = w2;
    w2 = next;
  }
  const sentence = out.join(" ").trim();
  if (!sentence) return "";
  return sentence.charAt(0).toUpperCase() + sentence.slice(1).replace(/[,\s]+$/, "") + ".";
}
function synthesizeIntelligentResponse(opts) {
  const {
    prompt,
    understanding,
    brain,
    rankedKnowledge,
    predictedIntent = "general",
    intentConfidence = 0,
    thinkingLevel = "medium"
  } = opts;
  const temperature = opts.temperature ?? thinkingToTemperature(thinkingLevel);
  const rng = createRng(opts.seed);
  const reasoningSteps = [
    `Understanding: intent=${understanding.intentType}, topics=[${understanding.topics.slice(0, 5).join(", ") || "none"}], temp=${temperature.toFixed(2)} (${thinkingLevel}).`
  ];
  const top1 = rankedKnowledge[0];
  const top2 = rankedKnowledge[1];
  const hasRichBrain = Boolean(brain && brain.knowledge.length > 0);
  const isGreeting = understanding.intentType === "greeting";
  if (isGreeting && (!top1 || top1.score < 0.72 || rng() < 0.85)) {
    const greetings = [
      "Hey! Good to hear from you. What are we thinking through today?",
      "Hello! I am ria \u2014 ready to reason through questions, analyze files or images, or create something new.",
      "Hi there! Ask me a question, share an image or file, or tell me what you want to build.",
      "Good to see you! I am listening \u2014 what would you like to explore or create?",
      "Hey there! Bring me an idea, a word to define, or a visual to create."
    ];
    const extra = brain && brain.vocab && brain.vocab.length > 20 && (thinkingLevel === "high" || rng() < 0.4) ? ` My current brain holds ${brain.knowledge.length} learned concept(s) and ${brain.vocab.length.toLocaleString()} vocabulary token(s).` : "";
    reasoningSteps.push("Generated varied greeting from dialog policy.");
    return {
      text: pickOne(greetings, rng) + extra,
      confidence: 0.92,
      isUnknown: false,
      reasoningSteps,
      strategy: "exact_match",
      temperature
    };
  }
  const dictHit = lookupDictionaryDefinition(prompt, brain?.dictionary);
  if (dictHit && (!top1 || top1.score < 0.65)) {
    const dictLeads = [
      `**${dictHit.term}** \u2014 ${dictHit.definition}`,
      `Here is the definition of **${dictHit.term}**: ${dictHit.definition}`,
      `From my dictionary weights, **${dictHit.term}** means: ${dictHit.definition}`,
      `In plain terms, **${dictHit.term}** is defined as: ${dictHit.definition}`
    ];
    const vocabFollow = brain ? generateFromLearnedModel(brain, [dictHit.term, ...understanding.topics], {
      maxWords: 16,
      temperature: Math.max(0.45, temperature),
      seed: opts.seed
    }) : "";
    const extraNote = vocabFollow && !vocabFollow.toLowerCase().includes(dictHit.definition.slice(0, 18).toLowerCase()) && (thinkingLevel === "high" || rng() < 0.5) ? `

*Related context:* ${vocabFollow}` : "";
    reasoningSteps.push(`Resolved "${dictHit.term}" from dictionary weights.`);
    return {
      text: `${pickOne(dictLeads, rng)}${extraNote}`,
      confidence: 0.88,
      isUnknown: false,
      reasoningSteps,
      strategy: "exact_match",
      temperature
    };
  }
  const vocabHitRatio = brain?.vocab && brain.vocab.length > 0 && understanding.topics.length > 0 ? understanding.topics.filter((t) => brain.vocab.includes(t)).length / understanding.topics.length : 0;
  if (understanding.intentType === "brainstorm" && understanding.topics.length > 0) {
    const t = understanding.topics[0];
    const t2 = understanding.topics[1] || "experience";
    const angleSeeds = [
      `Start simple: a clear, focused ${t} built around speed and everyday usability.`,
      `Flip the usual approach: reimagine ${t} as a collaborative ${t2} people can customize.`,
      `Pair ${t} with clear visual feedback so users see progress immediately.`,
      `Make a lightweight offline-first version of ${t} that works anywhere with zero setup.`,
      `Combine ${t} with smart presets that adapt as users interact with it.`,
      `Design ${t} around one unforgettable workflow before adding extra tools.`
    ];
    const shuffled = [...angleSeeds].sort(() => rng() - 0.5).slice(0, thinkingLevel === "high" ? 4 : 3);
    const vocabThought = brain ? generateFromLearnedModel(brain, understanding.topics, { maxWords: 20, temperature, seed: opts.seed }) : "";
    const extraKnowledge = top1 && top1.score >= 0.3 ? `

*Grounded note from training:* ${pickOne(splitSentences(top1.item.response), rng) || top1.item.response.slice(0, 160)}` : "";
    const headers = [
      `Here are a few fresh directions for **${understanding.topics.slice(0, 3).join(" ")}**:`,
      `Thinking creatively about **${understanding.topics.slice(0, 3).join(" ")}** \u2014 try these angles:`,
      `A few distinct ways to approach **${understanding.topics.slice(0, 3).join(" ")}**:`
    ];
    reasoningSteps.push("Creative brainstorm synthesized from prompt concepts + learned vocabulary.");
    return {
      text: `${pickOne(headers, rng)}

` + shuffled.map((s, i) => `${i + 1}. ${s}`).join("\n") + extraKnowledge + (vocabThought ? `

*From my learned phrasing:* ${vocabThought}` : ""),
      confidence: Number((0.48 + vocabHitRatio * 0.16).toFixed(2)),
      isUnknown: vocabHitRatio < 0.2,
      reasoningSteps,
      strategy: "ngram_creative",
      temperature
    };
  }
  if (top1 && top1.score >= 0.42) {
    const base = top1.item.response.trim();
    const isCode = /```/.test(base);
    let text = base;
    const effectiveTemp = Math.max(0.45, temperature);
    if (!isCode && understanding.intentType !== "code_gen") {
      const sents = splitSentences(base);
      if (sents.length >= 3 && understanding.formatHints.wantsShort) {
        text = sents.slice(0, 2).join(" ");
        reasoningSteps.push("Condensed answer to match concise prompt intent.");
      } else {
        const openers = [
          "Looking at what I have learned: ",
          "Here is my take on that \u2014 ",
          "From my trained knowledge: ",
          "To put it clearly: ",
          "Based on my weights: "
        ];
        const closers = [
          "",
          "\n\nAsk me to dive deeper, compare angles, or create a file/visual for this.",
          "\n\nI can also rephrase this or connect it to a related topic if you want."
        ];
        const chosenOpener = pickOne(openers, rng);
        const chosenBody = sents.length >= 3 && rng() < 0.35 ? [sents[0], ...sents.slice(1).sort(() => rng() - 0.5)].join(" ") : base;
        text = `${chosenOpener}${chosenBody}`;
        if (top2 && top2.score >= 0.22 && top2.item.response !== top1.item.response && rng() < 0.7) {
          const relatedSentences = splitSentences(top2.item.response);
          if (relatedSentences.length > 0) {
            const insight = pickOne(relatedSentences, rng);
            const connectors = [
              "\n\n**Related angle from my training:** ",
              "\n\n**Connecting another learned idea:** ",
              "\n\n**Worth noting alongside this:** "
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
            seed: opts.seed
          });
          if (genLine && genLine.length > 18 && !text.toLowerCase().includes(genLine.slice(0, 16).toLowerCase())) {
            text += `

*Additional thought:* ${genLine}`;
            reasoningSteps.push("Added varied n-gram continuation at same thinking level.");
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
      strategy: text === base ? "exact_match" : "synthesized_blend",
      temperature
    };
  }
  const pool = rankedKnowledge.filter((r) => r.score >= 0.18).slice(0, 3);
  const pooledCorpusText = pool.map((r) => `${r.item.intent} ${r.item.prompt} ${r.item.response}`.toLowerCase()).join(" ");
  const topicMatchRatio = understanding.topics.length > 0 ? understanding.topics.filter((t) => pooledCorpusText.includes(t)).length / understanding.topics.length : 0;
  if (top1 && top1.score >= 0.24 && hasRichBrain && (understanding.topics.length < 2 || topicMatchRatio >= 0.35)) {
    const sentences = [];
    for (const entry of pool) {
      const parts = splitSentences(entry.item.response);
      if (parts.length > 0) {
        sentences.push(parts[Math.floor(rng() * Math.min(2, parts.length))]);
      }
    }
    const uniqueSents = Array.from(new Set(sentences));
    const vocabDraft = brain ? generateFromLearnedModel(brain, understanding.topics, { maxWords: 22, temperature, seed: opts.seed }) : "";
    const topicLabel = understanding.topics.slice(0, 3).join(", ") || prompt.slice(0, 40);
    const leadIns = [
      `Based on what I understand about **${topicLabel}**:`,
      `Connecting what I have learned related to **${topicLabel}**:`,
      `Here is my synthesis on **${topicLabel}** using my trained weights:`
    ];
    const body = uniqueSents.length > 0 ? understanding.formatHints.wantsList ? uniqueSents.map((s) => `- ${s}`).join("\n") : uniqueSents.join(" ") : top1.item.response;
    const draftNote = vocabDraft && thinkingLevel === "high" && !body.includes(vocabDraft.slice(0, 20)) ? `

*Extended thought from learned vocabulary:* ${vocabDraft}` : "";
    reasoningSteps.push(
      `Synthesized response from ${pool.length} partial match(es) (top score ${top1.score.toFixed(2)}, topicOverlap=${(topicMatchRatio * 100).toFixed(0)}%, predicted intent "${predictedIntent}").`
    );
    const conf = Math.min(0.72, top1.score + 0.14 + topicMatchRatio * 0.18 + intentConfidence * 0.08);
    return {
      text: `${pickOne(leadIns, rng)}

${body}${draftNote}`,
      confidence: Number(conf.toFixed(2)),
      isUnknown: conf < 0.44 || understanding.topics.length >= 2 && topicMatchRatio < 0.4,
      reasoningSteps,
      strategy: "synthesized_blend",
      temperature
    };
  }
  const generated = brain ? generateFromLearnedModel(brain, understanding.topics, { maxWords: 26, temperature, seed: opts.seed }) : "";
  const uncertainOpeners = [
    `I am still learning about **${understanding.topics.slice(0, 3).join(", ") || prompt.slice(0, 50)}**, so I don't want to guess wildly.`,
    `That topic (**${understanding.topics.slice(0, 3).join(", ") || prompt.slice(0, 50)}**) is outside what I have been strongly trained on yet.`,
    `I understand you're asking about **${understanding.topics.slice(0, 3).join(", ") || prompt.slice(0, 50)}**, though my trained memory doesn't cover it clearly yet.`
  ];
  reasoningSteps.push(
    `Low confidence (top=${(top1?.score ?? 0).toFixed(2)}, vocabHit=${(vocabHitRatio * 100).toFixed(0)}%, intent="${predictedIntent}"). Marked unknown for Admin training.`
  );
  const tentativeText = pickOne(uncertainOpeners, rng) + (generated && vocabHitRatio > 0 ? `

**Tentative thought from my learned vocabulary:** ${generated}` : "") + `

I've noted this gap so my training team can teach me how to answer it accurately.`;
  return {
    text: tentativeText,
    confidence: Number(Math.max(0.08, Math.min(0.32, (top1?.score ?? 0) + vocabHitRatio * 0.1)).toFixed(2)),
    isUnknown: true,
    reasoningSteps,
    strategy: "tentative_unknown",
    temperature
  };
}
function escapeXml(str) {
  return str.replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;").replace(/"/g, "&quot;").replace(/'/g, "&#39;");
}
function resolvePalette(colors, lower, rng) {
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
function synthesizeCreativeSvg(prompt, options = {}) {
  const rng = createRng(options.seed);
  const understanding = understandPrompt(prompt);
  const lower = prompt.toLowerCase();
  const [dark, primary, light] = resolvePalette(understanding.colors, lower, rng);
  const safeTitle = escapeXml(prompt.replace(/^(draw|create|generate|make|render|design)\s+(me\s+)?(an?\s+)?/i, "").slice(0, 48) || "ria Visual");
  const subtitle = escapeXml(
    understanding.topics.slice(0, 4).join(" \xB7 ") || (options.learnedWords?.slice(0, 3).join(" \xB7 ") || "Created by ria")
  );
  if (/\b(chart|graph|bar|plot|analytics|metrics|growth|trend|dashboard)\b/.test(lower)) {
    const bars = Array.from({ length: 6 }, (_, i) => {
      const h = Math.round(70 + rng() * 210);
      const x = 110 + i * 102;
      const y = 390 - h;
      const val = Math.round(h / 2.8);
      return `<rect x="${x}" y="${y}" width="64" height="${h}" rx="8" fill="url(#bar)" opacity="${(0.65 + i % 3 * 0.15).toFixed(2)}"/>
        <text x="${x + 32}" y="${y - 10}" text-anchor="middle" font-family="system-ui,sans-serif" font-size="13" font-weight="600" fill="${light}">${val}</text>`;
    }).join("\n");
    const svg2 = `<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 800 500" width="800" height="500">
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
    return { title: safeTitle, svg: svg2, description: "Data chart composed creatively by ria." };
  }
  if (/\b(ocean|sea|wave|fish|boat|sun|sunrise|sunset|sky|mountain|hill|landscape|forest|tree|island|nature)\b/.test(lower)) {
    const sunX = Math.round(180 + rng() * 440);
    const sunY = Math.round(105 + rng() * 85);
    const hasWater = /\b(ocean|sea|wave|fish|boat|water|island)\b/.test(lower);
    const ridge1 = Math.round(190 + rng() * 65);
    const ridge2 = Math.round(230 + rng() * 55);
    const svg2 = `<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 800 500" width="800" height="500">
  <defs>
    <linearGradient id="sky" x1="0" y1="0" x2="0" y2="1"><stop offset="0%" stop-color="${dark}"/><stop offset="65%" stop-color="${primary}"/><stop offset="100%" stop-color="${light}"/></linearGradient>
    <linearGradient id="ground" x1="0" y1="0" x2="0" y2="1"><stop offset="0%" stop-color="${primary}"/><stop offset="100%" stop-color="${dark}"/></linearGradient>
  </defs>
  <rect width="800" height="500" fill="url(#sky)"/>
  <circle cx="${sunX}" cy="${sunY}" r="96" fill="${light}" opacity="0.18"/>
  <circle cx="${sunX}" cy="${sunY}" r="54" fill="#fef3c7" opacity="0.92"/>
  ${hasWater ? `<path d="M0 315 Q200 280 400 315 T800 308 L800 500 L0 500 Z" fill="url(#ground)"/>
         <path d="M0 365 Q180 335 380 365 T800 355 L800 500 L0 500 Z" fill="${dark}" opacity="0.48"/>
         <ellipse cx="${sunX}" cy="350" rx="68" ry="8" fill="#fef3c7" opacity="0.35"/>` : `<polygon points="0,380 180,${ridge1} 360,360 560,${ridge2} 800,320 800,500 0,500" fill="${primary}" opacity="0.88"/>
         <polygon points="0,420 260,${ridge2 + 30} 480,390 670,${ridge1 + 70} 800,410 800,500 0,500" fill="${dark}"/>`}
  <text x="44" y="458" font-family="system-ui,sans-serif" font-size="22" font-weight="600" fill="#f8fafc">${safeTitle}</text>
</svg>`;
    return { title: safeTitle, svg: svg2, description: "Scenic landscape composed creatively by ria." };
  }
  if (/\b(architecture|diagram|flow|pipeline|network|brain|system|neural|workflow|map)\b/.test(lower)) {
    const labels = understanding.topics.length >= 3 ? understanding.topics.slice(0, 3).map((t) => t.charAt(0).toUpperCase() + t.slice(1)) : ["Input", "Reasoning", "Output"];
    const svg2 = `<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 800 500" width="800" height="500">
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
    return { title: safeTitle, svg: svg2, description: "System diagram synthesized creatively by ria." };
  }
  const shapes = [];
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
  ${shapes.join("\n  ")}
  <rect x="64" y="330" width="672" height="110" rx="16" fill="#0f172a" fill-opacity="0.55" stroke="${light}" stroke-opacity="0.28"/>
  <text x="96" y="382" font-family="system-ui,sans-serif" font-size="28" font-weight="700" fill="#ffffff">${safeTitle}</text>
  <text x="96" y="412" font-family="system-ui,sans-serif" font-size="14" fill="${light}">${subtitle}</text>
</svg>`;
  return { title: safeTitle, svg, description: "Geometric poster composed creatively by ria." };
}
function synthesizeCreativeFile(prompt, brain, options = {}) {
  const rng = createRng(options.seed);
  const understanding = understandPrompt(prompt);
  const [dark, primary, light] = resolvePalette(understanding.colors, prompt.toLowerCase(), rng);
  const topicTitle = understanding.topics.slice(0, 4).map((w) => w.charAt(0).toUpperCase() + w.slice(1)).join(" ") || "ria Document";
  const slug = understanding.topics.slice(0, 3).join("_").replace(/[^a-z0-9_]/g, "") || "ria_output";
  const ext = understanding.formatHints.fileExt || "html";
  const relevant = (brain?.knowledge || []).filter((k) => understanding.topics.some((t) => `${k.prompt} ${k.response}`.toLowerCase().includes(t))).slice(0, 6);
  if (ext === "csv") {
    const rows = relevant.length > 0 ? relevant.map((k) => `"${k.intent}","${k.prompt.replace(/"/g, '""').slice(0, 80)}","${k.response.replace(/"/g, '""').replace(/\n/g, " ").slice(0, 120)}"`) : understanding.topics.length > 0 ? understanding.topics.map((t, i) => `"${i + 1}","${t}","Generated by ria"`) : ['"1","overview","Ready for data"'];
    return {
      name: `${slug}.csv`,
      mimeType: "text/csv",
      content: `category,item,notes
${rows.join("\n")}`
    };
  }
  if (ext === "json") {
    return {
      name: `${slug}.json`,
      mimeType: "application/json",
      content: JSON.stringify(
        {
          title: topicTitle,
          prompt,
          topics: understanding.topics,
          palette: { dark, primary, light },
          relatedKnowledge: relevant.map((r) => ({ intent: r.intent, prompt: r.prompt, response: r.response.slice(0, 260) })),
          model: brain ? `ria-core-v${brain.version}` : "ria-core",
          createdAt: (/* @__PURE__ */ new Date()).toISOString()
        },
        null,
        2
      )
    };
  }
  if (ext === "md") {
    const sections = relevant.length > 0 ? relevant.map((r) => `## ${r.intent}

${r.response}`).join("\n\n") : understanding.topics.map((t) => `## ${t.charAt(0).toUpperCase() + t.slice(1)}

Outline and notes for ${t}.`).join("\n\n") || "## Overview\n\nGenerated natively by ria.";
    return {
      name: `${slug}.md`,
      mimeType: "text/markdown",
      content: `# ${topicTitle}

> Prompt: ${prompt}

${sections}
`
    };
  }
  if (ext === "css") {
    return {
      name: `${slug}.css`,
      mimeType: "text/css",
      content: `:root {
  --${slug}-dark: ${dark};
  --${slug}-primary: ${primary};
  --${slug}-light: ${light};
}

.${slug}-card {
  padding: 24px;
  border-radius: 16px;
  background: linear-gradient(135deg, var(--${slug}-dark), var(--${slug}-primary));
  color: #f8fafc;
  font-family: system-ui, -apple-system, sans-serif;
}

.${slug}-button {
  display: inline-flex;
  align-items: center;
  padding: 10px 18px;
  border: none;
  border-radius: 10px;
  background: var(--${slug}-light);
  color: var(--${slug}-dark);
  font-weight: 600;
  cursor: pointer;
}
`
    };
  }
  if (ext === "js" || ext === "ts") {
    const fnName = slug.replace(/_([a-z])/g, (_, c) => c.toUpperCase()).replace(/[^a-zA-Z0-9]/g, "") || "runTask";
    const content = ext === "ts" ? `export interface ${topicTitle.replace(/\s+/g, "") || "Task"}Result {
  topic: string;
  createdAt: string;
  items: string[];
}

export function ${fnName}(input: string[]): ${topicTitle.replace(/\s+/g, "") || "Task"}Result {
  const cleaned = input.map((item) => item.trim()).filter(Boolean);
  return {
    topic: ${JSON.stringify(topicTitle)},
    createdAt: new Date().toISOString(),
    items: cleaned,
  };
}
` : `export function ${fnName}(input = []) {
  const cleaned = input.map((item) => String(item).trim()).filter(Boolean);
  return {
    topic: ${JSON.stringify(topicTitle)},
    createdAt: new Date().toISOString(),
    items: cleaned,
  };
}
`;
    return {
      name: `${slug}.${ext}`,
      mimeType: "text/plain",
      content
    };
  }
  if (ext === "txt") {
    const bodyLines = relevant.length > 0 ? relevant.map((r) => `[${r.intent.toUpperCase()}]
${r.response}`) : understanding.topics.length > 0 ? understanding.topics.map((t) => `- ${t.charAt(0).toUpperCase() + t.slice(1)}: notes prepared for ${topicTitle}.`) : ["Created natively by ria."];
    return {
      name: `${slug}.txt`,
      mimeType: "text/plain",
      content: `${topicTitle}
${"=".repeat(Math.max(12, topicTitle.length))}
Prompt: ${prompt}
Created: ${(/* @__PURE__ */ new Date()).toISOString()}

${bodyLines.join("\n\n")}
`
    };
  }
  if (ext === "pdf") {
    const bodyLines = relevant.length > 0 ? relevant.map((r) => `${r.intent.toUpperCase()}
${r.response}`) : understanding.topics.length > 0 ? understanding.topics.map((t) => `${t.charAt(0).toUpperCase() + t.slice(1)}: Structured overview and practical details for ${topicTitle}.`) : ["Structured PDF document generated natively by ria."];
    return {
      name: `${slug}.pdf`,
      mimeType: "application/pdf",
      content: `Prompt: ${prompt}
Date: ${(/* @__PURE__ */ new Date()).toLocaleDateString()}

${bodyLines.join("\n\n")}
`
    };
  }
  if (ext === "doc") {
    const bodyHtml = (relevant.length > 0 ? relevant.map((r) => `<h2>${escapeXml(r.intent)}</h2><p>${escapeXml(r.response).replace(/\n/g, "<br/>")}</p>`) : understanding.topics.map((t) => `<h2>${escapeXml(t.charAt(0).toUpperCase() + t.slice(1))}</h2><p>Notes and key points for ${escapeXml(t)} in ${escapeXml(topicTitle)}.</p>`)).join("\n");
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
  <p class="meta">Prompt: ${escapeXml(prompt)} | Created by ria${brain ? ` v${escapeXml(brain.version)}` : ""}</p>
  ${bodyHtml || "<p>Generated natively by ria.</p>"}
</body>
</html>`;
    return { name: `${slug}.doc`, mimeType: "application/msword", content: docHtml };
  }
  if (ext === "svg" || ext === "png") {
    const visual = synthesizeCreativeSvg(prompt, { seed: options.seed, learnedWords: brain?.vocab });
    if (ext === "png") {
      return { name: `${slug}.png`, mimeType: "image/png", content: visual.svg };
    }
    return { name: `${slug}.svg`, mimeType: "image/svg+xml", content: visual.svg };
  }
  const cardsHtml = (understanding.topics.length > 0 ? understanding.topics.slice(0, 3) : ["Overview", "Highlights", "Next Steps"]).map(
    (t, i) => `      <div class="card">
        <h3>${escapeXml(t.charAt(0).toUpperCase() + t.slice(1))}</h3>
        <p>${escapeXml(relevant[i]?.response.slice(0, 140) || `Focused section covering ${t} inside ${topicTitle}.`)}</p>
      </div>`
  ).join("\n");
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
  <footer>Created natively by ria${brain ? ` v${escapeXml(brain.version)}` : ""}</footer>
</body>
</html>`;
  return { name: `${slug}.html`, mimeType: "text/html", content: html };
}
function editAttachedFile(prompt, file, brain) {
  const lower = prompt.toLowerCase();
  const isEditIntent = /\b(edit|modify|update|change|replace|rewrite|add|append|insert|improve|polish|clean|format|fix|convert|turn|export|save as|make it)\b/.test(
    lower
  );
  if (!isEditIntent || !file.content || !file.content.trim()) return null;
  const understanding = understandPrompt(prompt);
  const [dark, primary, light] = resolvePalette(understanding.colors, lower, createRng());
  const baseName = file.name.replace(/\.[^.]+$/, "").replace(/[^a-zA-Z0-9_-]/g, "_") || "ria_edited";
  const origExt = (file.name.split(".").pop() || "txt").toLowerCase();
  let targetExt = understanding.formatHints.fileExt || origExt;
  if (!["txt", "doc", "pdf", "html", "css", "js", "ts", "svg", "png", "md", "json", "csv"].includes(targetExt)) {
    targetExt = origExt === "htm" ? "html" : "txt";
  }
  let next = file.content;
  const changes = [];
  const replaceMatch = prompt.match(/replace\s+["']?([^"']+?)["']?\s+(?:with|to)\s+["']?([^"']+?)["']?(?:$|[.!])/i);
  if (replaceMatch) {
    const [, fromText, toText] = replaceMatch;
    if (fromText && next.toLowerCase().includes(fromText.toLowerCase())) {
      const escaped = fromText.replace(/[.*+?^${}()|[\]\\]/g, "\\$&");
      next = next.replace(new RegExp(escaped, "gi"), toText);
      changes.push(`replaced "${fromText}" with "${toText}"`);
    }
  }
  const titleMatch = prompt.match(/(?:title|heading)\s+(?:to|as)\s+["']?([^"'\n.]{2,80})["']?/i);
  if (titleMatch) {
    const newTitle = titleMatch[1].trim();
    if (origExt === "html" || origExt === "htm") {
      next = next.replace(/<title>[\s\S]*?<\/title>/i, `<title>${escapeXml(newTitle)}</title>`);
      next = next.replace(/<h1([^>]*)>[\s\S]*?<\/h1>/i, `<h1$1>${escapeXml(newTitle)}</h1>`);
      changes.push(`updated title to "${newTitle}"`);
    }
  }
  if ((origExt === "html" || origExt === "htm") && /\b(dark|night|theme|style|modern|responsive|footer|color)\b/.test(lower)) {
    if (/\b(dark|night)\b/.test(lower)) {
      const darkStyle = `<style data-ria-edit="dark">body{background:#0b0f17!important;color:#f1f5f9!important}header{background:linear-gradient(135deg,${dark},${primary})!important;color:#fff!important}.card,section,article{background:#111827!important;color:#e2e8f0!important;border-color:#1e293b!important}a{color:${light}!important}</style>`;
      next = /<\/head>/i.test(next) ? next.replace(/<\/head>/i, `${darkStyle}
</head>`) : `${darkStyle}
${next}`;
      changes.push("applied dark theme styling");
    } else if (understanding.colors.length > 0) {
      const colorStyle = `<style data-ria-edit="palette">header,.hero{background:linear-gradient(135deg,${dark},${primary})!important;color:#fff!important}a,h1,h2{color:${primary}}</style>`;
      next = /<\/head>/i.test(next) ? next.replace(/<\/head>/i, `${colorStyle}
</head>`) : `${colorStyle}
${next}`;
      changes.push(`updated palette (${understanding.colors.join(", ")})`);
    }
    if (/\bfooter\b/.test(lower) && !/<footer\b/i.test(next)) {
      const footer = `<footer style="padding:24px;text-align:center;font-size:13px;opacity:.75;">Edited with ria${brain ? ` v${escapeXml(brain.version)}` : ""}</footer>`;
      next = /<\/body>/i.test(next) ? next.replace(/<\/body>/i, `${footer}
</body>`) : `${next}
${footer}`;
      changes.push("added footer section");
    }
  } else if (origExt === "css" && /\b(dark|theme|responsive|minify|clean|color)\b/.test(lower)) {
    if (/\bminify\b/.test(lower)) {
      next = next.replace(/\/\*[\s\S]*?\*\//g, "").replace(/\s+/g, " ").replace(/\s*([{}:;,])\s*/g, "$1").trim();
      changes.push("minified CSS");
    } else if (understanding.colors.length > 0 || /\bdark\b/.test(lower)) {
      next = `:root {
  --ria-dark: ${dark};
  --ria-primary: ${primary};
  --ria-light: ${light};
}

${next}`;
      changes.push("added theme color variables");
    }
  } else if ((origExt === "js" || origExt === "ts") && /\b(comment|header|clean|strict|export)\b/.test(lower)) {
    if (!next.trimStart().startsWith("//") && !next.trimStart().startsWith("/*")) {
      next = `// Edited by ria${brain ? ` v${brain.version}` : ""} \u2014 ${(/* @__PURE__ */ new Date()).toISOString().slice(0, 10)}
'use strict';

${next}`;
      changes.push("added header comment and strict mode");
    }
  }
  const appendMatch = prompt.match(/(?:add|append|insert)(?:\s+line|\s+note|\s+text)?[:\s]+["']?([^"'\n]{3,300})["']?$/i);
  if (appendMatch && !/\b(dark|footer|title|comment|theme|color)\b/i.test(appendMatch[1])) {
    const addition = appendMatch[1].trim();
    if (origExt === "html" || origExt === "htm") {
      const snippet = `<p>${escapeXml(addition)}</p>`;
      next = /<\/body>/i.test(next) ? next.replace(/<\/body>/i, `${snippet}
</body>`) : `${next}
${snippet}`;
    } else {
      next = `${next.trimEnd()}

${addition}
`;
    }
    changes.push("appended requested content");
  }
  const plain = next.replace(/<style[\s\S]*?<\/style>/gi, "").replace(/<script[\s\S]*?<\/script>/gi, "").replace(/<[^>]+>/g, " ").replace(/\s{2,}/g, " ").trim();
  let mimeType = file.mimeType || "text/plain";
  let outName = `${baseName}_edited.${targetExt}`;
  if (targetExt === "txt") {
    if (origExt === "html" || origExt === "htm" || origExt === "doc") next = plain;
    mimeType = "text/plain";
    if (origExt !== "txt") changes.push("converted to plain .txt");
  } else if (targetExt === "pdf") {
    next = plain || next;
    mimeType = "application/pdf";
    if (origExt !== "pdf") changes.push("formatted for .pdf download");
  } else if (targetExt === "doc") {
    if (origExt !== "doc" && !/<!doctype\s+html/i.test(next)) {
      next = `<!DOCTYPE html><html xmlns:o="urn:schemas-microsoft-com:office:office" xmlns:w="urn:schemas-microsoft-com:office:word"><head><meta charset="utf-8"><title>${escapeXml(baseName)}</title><style>body{font-family:Calibri,Arial,sans-serif;line-height:1.55;margin:28px;color:#0f172a}h1{color:${primary}}</style></head><body><h1>${escapeXml(baseName.replace(/_/g, " "))}</h1><p>${escapeXml(plain || next).replace(/\n/g, "<br/>")}</p></body></html>`;
    }
    mimeType = "application/msword";
    if (origExt !== "doc") changes.push("converted to Word .doc");
  } else if (targetExt === "html") {
    if (origExt !== "html" && origExt !== "htm") {
      next = `<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>${escapeXml(baseName)}</title><style>body{font-family:system-ui,sans-serif;margin:0;padding:40px 24px;background:#f8fafc;color:#0f172a}main{max-width:820px;margin:0 auto;background:#fff;border:1px solid #e2e8f0;border-radius:14px;padding:28px}pre{white-space:pre-wrap;line-height:1.6}</style></head><body><main><h1>${escapeXml(baseName.replace(/_/g, " "))}</h1><pre>${escapeXml(next)}</pre></main></body></html>`;
      changes.push("wrapped in previewable .html");
    }
    mimeType = "text/html";
  } else if (targetExt === "css") {
    if (origExt === "svg") {
      const encoded = encodeURIComponent(next).replace(/'/g, "%27");
      next = `.ria-asset {
  display: inline-block;
  width: 100%;
  min-height: 220px;
  background: url("data:image/svg+xml,${encoded}") center / contain no-repeat;
}
`;
      changes.push("converted SVG to CSS background snippet");
    }
    mimeType = "text/css";
  } else if (targetExt === "svg") {
    mimeType = "image/svg+xml";
  } else if (targetExt === "png") {
    if (!next.trim().startsWith("<svg")) {
      const visual = synthesizeCreativeSvg(baseName.replace(/_/g, " "), { learnedWords: brain?.vocab });
      next = visual.svg;
    }
    mimeType = "image/png";
    changes.push("prepared for .png export");
  } else if (targetExt === "js") {
    mimeType = "text/javascript";
  } else if (targetExt === "ts") {
    mimeType = "text/plain";
  } else if (targetExt === "json") {
    mimeType = "application/json";
  } else if (targetExt === "csv") {
    mimeType = "text/csv";
  } else if (targetExt === "md") {
    mimeType = "text/markdown";
  }
  if (changes.length === 0) {
    next = `${next.trimEnd()}
`;
    changes.push("cleaned whitespace and prepared updated copy");
  }
  return {
    name: outName,
    mimeType,
    content: next,
    summary: `Edited **${file.name}** \u2192 **${outName}** (${changes.join("; ")}).`
  };
}

// src/lib/riaConsolidation.ts
var MAX_VOCAB = 2200;
var MAX_NGRAMS = 1800;
var MAX_TRIGRAMS = 1600;
var STOPWORDS3 = /* @__PURE__ */ new Set([
  "the",
  "and",
  "for",
  "that",
  "this",
  "with",
  "from",
  "your",
  "have",
  "are",
  "was",
  "were",
  "will",
  "would",
  "could",
  "should",
  "what",
  "when",
  "where",
  "which",
  "who",
  "how",
  "why",
  "into",
  "onto",
  "about",
  "above",
  "below",
  "under",
  "over",
  "been",
  "being",
  "does",
  "done",
  "also",
  "just",
  "than",
  "then",
  "them",
  "they",
  "their",
  "there",
  "here",
  "some",
  "more",
  "most",
  "only",
  "very",
  "even",
  "much",
  "such",
  "each",
  "make",
  "made",
  "like",
  "know",
  "can",
  "not",
  "but",
  "all",
  "any",
  "you",
  "our",
  "out",
  "use",
  "used",
  "using",
  "yes",
  "let",
  "its",
  "tell",
  "give",
  "show",
  "write",
  "create",
  "generate",
  "build",
  "need",
  "want",
  "one",
  "two",
  "new",
  "way",
  "ways",
  "keep",
  "runs",
  "run",
  "based",
  "directly",
  "support",
  "supports",
  "built",
  "works",
  "work"
]);
function tokenizeFast(text) {
  return text.toLowerCase().replace(/[^a-z0-9\s]/g, " ").split(/\s+/).filter((t) => t.length >= 2);
}
function extractTopics(text) {
  const out = /* @__PURE__ */ new Set();
  for (const tok of tokenizeFast(text)) {
    if (tok.length >= 4 && !STOPWORDS3.has(tok) && !/^\d+$/.test(tok)) {
      out.add(tok);
      if (out.size >= 16) break;
    }
  }
  return out;
}
function extractSvgTraits(svg = "") {
  const colorMatches = svg.match(/#[0-9a-fA-F]{3,6}\b/g) || [];
  const colors = Array.from(new Set(colorMatches.map((c) => c.toLowerCase()))).slice(0, 4);
  const shapes = [];
  if (/<circle\b/i.test(svg)) shapes.push("circles");
  if (/<rect\b/i.test(svg)) shapes.push("rectangles");
  if (/<polygon\b/i.test(svg)) shapes.push("polygons");
  if (/<path\b/i.test(svg)) shapes.push("curves");
  if (/<linearGradient|<radialGradient/i.test(svg)) shapes.push("gradients");
  if (/<text\b/i.test(svg)) shapes.push("typography");
  return { colors, shapes };
}
function pickKeySentence(text) {
  const clean = text.replace(/```[\s\S]*?```/g, " ").replace(/\s+/g, " ").trim();
  const sents = clean.split(/(?<=[.!?])\s+/).map((s) => s.trim()).filter((s) => s.length >= 24 && s.length <= 220);
  return sents[0] || clean.slice(0, 180);
}
function stableInsightId(prompt) {
  let h = 2166136261;
  for (let i = 0; i < prompt.length; i++) {
    h ^= prompt.charCodeAt(i);
    h = Math.imul(h, 16777619);
  }
  return `ins_${(h >>> 0).toString(36)}`;
}
function consolidateBrainSnapshot(brain, options = {}) {
  const startedAt = performance.now();
  const maxNewBridges = Math.max(1, Math.min(6, options.maxNewBridges ?? 3));
  const pictures = options.pictures || [];
  const baseEntries = brain.knowledge.filter((k) => k.intent !== "self_reflection");
  const existingPrompts = /* @__PURE__ */ new Set([
    ...brain.knowledge.map((k) => k.prompt.toLowerCase().trim()),
    ...options.existingInsightPrompts ? Array.from(options.existingInsightPrompts) : []
  ]);
  const candidates = [];
  const topicCache = baseEntries.map((k) => extractTopics(`${k.intent} ${k.prompt} ${k.response.slice(0, 320)}`));
  const textTemplates = [
    (s, s1, s2) => `Connecting **${s.join(", ")}**: ${s1} Alongside that, ${s2.charAt(0).toLowerCase()}${s2.slice(1)}`,
    (s, s1, s2) => `A fresh link across **${s.join(", ")}** \u2014 ${s1} Seen together: ${s2}`,
    (s, s1, s2) => `Synthesizing **${s.join(", ")}**: ${s1} Meanwhile, ${s2.charAt(0).toLowerCase()}${s2.slice(1)}`
  ];
  for (let i = 0; i < baseEntries.length && i < 120; i++) {
    const ti = topicCache[i];
    if (ti.size < 2) continue;
    for (let j = i + 1; j < baseEntries.length && j < 120; j++) {
      if (baseEntries[i].intent === baseEntries[j].intent) continue;
      const tj = topicCache[j];
      if (tj.size < 2) continue;
      const shared = [];
      ti.forEach((tok) => {
        if (tj.has(tok)) shared.push(tok);
      });
      if (shared.length < 2) continue;
      const pairPrompt = `How do ${baseEntries[i].intent.replace(/_/g, " ")} and ${baseEntries[j].intent.replace(/_/g, " ")} connect through ${shared.slice(0, 2).join(" and ")}?`;
      if (existingPrompts.has(pairPrompt.toLowerCase())) continue;
      const s1 = pickKeySentence(baseEntries[i].response);
      const s2 = pickKeySentence(baseEntries[j].response);
      if (!s1 || !s2 || s1 === s2) continue;
      const template = textTemplates[Math.floor(Math.random() * textTemplates.length)];
      candidates.push({
        score: shared.length + Math.random() * 0.45,
        prompt: pairPrompt.slice(0, 300),
        response: template(shared.slice(0, 3), s1, s2).slice(0, 1200),
        label: `${baseEntries[i].intent} \u2194 ${baseEntries[j].intent}`,
        sharedTopics: shared.slice(0, 4),
        modality: "text"
      });
    }
  }
  const visualOpeners = [
    "Visual pattern insight:",
    "From inspecting trained imagery:",
    "Cross-modal visual reflection:"
  ];
  for (let p = 0; p < pictures.length && p < 40; p++) {
    const pic = pictures[p];
    const traits = extractSvgTraits(pic.svg);
    const picTopics = extractTopics(`${pic.title} ${pic.tags} ${pic.description || ""}`);
    const traitSummary = [
      traits.colors.length ? `palette (${traits.colors.join(", ")})` : "",
      traits.shapes.length ? `geometry (${traits.shapes.join(", ")})` : ""
    ].filter(Boolean).join(" and ");
    let matchedEntry = null;
    let sharedWithPic = [];
    for (let i = 0; i < baseEntries.length && i < 80; i++) {
      const overlap = [];
      picTopics.forEach((tok) => {
        if (topicCache[i].has(tok)) overlap.push(tok);
      });
      if (overlap.length > sharedWithPic.length) {
        sharedWithPic = overlap;
        matchedEntry = baseEntries[i];
      }
    }
    const promptText = matchedEntry ? `How should ria visualize ${matchedEntry.intent.replace(/_/g, " ")} inspired by "${pic.title}"?` : `What visual style defines "${pic.title}" for future image synthesis?`;
    if (!existingPrompts.has(promptText.toLowerCase())) {
      const opener = visualOpeners[Math.floor(Math.random() * visualOpeners.length)];
      const body = matchedEntry ? `${opener} Pair the visual style of **${pic.title}**${traitSummary ? ` using ${traitSummary}` : ""} when explaining **${matchedEntry.intent.replace(/_/g, " ")}**. Key concept: ${pickKeySentence(matchedEntry.response)}` : `${opener} **${pic.title}** (${pic.tags || "custom artwork"})${traitSummary ? ` relies on ${traitSummary}` : ""}. ${pic.description || "Reuse these balanced shapes and colors when generating related diagrams or posters."}`;
      candidates.push({
        score: (matchedEntry ? 2.4 + sharedWithPic.length : 1.9) + Math.random() * 0.55,
        prompt: promptText.slice(0, 300),
        response: body.slice(0, 1200),
        label: matchedEntry ? `visual: ${pic.title} \u2194 ${matchedEntry.intent}` : `visual: ${pic.title}`,
        sharedTopics: (sharedWithPic.length ? sharedWithPic : [...traits.shapes.slice(0, 2), ...Array.from(picTopics).slice(0, 2)]).slice(0, 4),
        modality: "image"
      });
    }
  }
  candidates.sort((a, b) => b.score - a.score);
  const now = Date.now();
  const newBridges = candidates.slice(0, maxNewBridges).map((c) => ({
    id: stableInsightId(c.prompt),
    prompt: c.prompt,
    response: c.response,
    label: c.label,
    sharedTopics: c.sharedTopics,
    score: Number(c.score.toFixed(2)),
    modality: c.modality,
    createdAt: now
  }));
  const visualInsightsAdded = newBridges.filter((b) => b.modality === "image").length;
  const insights = newBridges.map(
    (b) => `${b.modality === "image" ? "Image thought" : "Proposed"} ${b.label} (${b.sharedTopics.slice(0, 2).join(", ")})`
  );
  const vocabCounts = /* @__PURE__ */ new Map();
  const bigramCounts = /* @__PURE__ */ new Map();
  const trigramCounts = /* @__PURE__ */ new Map();
  const textSources = [
    ...brain.knowledge.map((k) => k.response.slice(0, 1200)),
    ...pictures.map((p) => `${p.title} ${p.tags} ${p.description || ""}`)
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
          m = /* @__PURE__ */ new Map();
          bigramCounts.set(w, m);
        }
        m.set(next, (m.get(next) || 0) + 1);
      }
      if (i + 2 < toks.length) {
        const key = `${w} ${toks[i + 1]}`;
        const next = toks[i + 2];
        let m = trigramCounts.get(key);
        if (!m) {
          m = /* @__PURE__ */ new Map();
          trigramCounts.set(key, m);
        }
        m.set(next, (m.get(next) || 0) + 1);
      }
    }
  }
  brain.vocab = Array.from(vocabCounts.entries()).sort((a, b) => b[1] - a[1]).slice(0, MAX_VOCAB).map(([w]) => w);
  brain.dictionary = buildDictionaryWeights(brain.knowledge);
  const packTransitions = (source, limit) => {
    const out = {};
    const ranked = Array.from(source.entries()).map(([k, m]) => ({ k, total: Array.from(m.values()).reduce((s, v) => s + v, 0), m })).sort((a, b) => b.total - a.total).slice(0, limit);
    for (const entry of ranked) {
      out[entry.k] = Array.from(entry.m.entries()).sort((a, b) => b[1] - a[1]).slice(0, 8);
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
    insights
  };
}

// server.ts
var ADMIN_EMAILS = /* @__PURE__ */ new Set([
  "mulikatolafenwa822@gmail.com",
  "olafenwaabdulrahman@gmail.com"
]);
var app = express();
var PORT = Number(process.env.PORT || 3e3);
var IS_PROD = process.env.NODE_ENV === "production";
app.set("trust proxy", 1);
app.disable("x-powered-by");
app.use((_req, res, next) => {
  res.setHeader("X-Content-Type-Options", "nosniff");
  res.setHeader("Referrer-Policy", "strict-origin-when-cross-origin");
  res.setHeader("Permissions-Policy", "camera=(), geolocation=(), microphone=(self)");
  next();
});
app.use(express.json({ limit: "20mb" }));
var getApiKey = () => process.env.GEMINI_API_KEY || "";
var cachedAiClient = null;
var cachedAudioClient = null;
function getAiClient() {
  const key = getApiKey();
  if (!cachedAiClient || cachedAiClient.key !== key) {
    cachedAiClient = {
      key,
      client: new GoogleGenAI({
        apiKey: key,
        httpOptions: { headers: { "User-Agent": "aistudio-build" } }
      })
    };
  }
  return cachedAiClient.client;
}
function getAudioAiClient() {
  const key = getApiKey();
  if (!cachedAudioClient || cachedAudioClient.key !== key) {
    cachedAudioClient = {
      key,
      client: new GoogleGenAI({
        apiKey: key,
        apiVersion: "v1beta",
        httpOptions: { headers: { "User-Agent": "aistudio-build" } }
      })
    };
  }
  return cachedAudioClient.client;
}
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
var MAX_KEY_CACHE = 1e4;
var KEY_CACHE_TTL_MS = 6e4;
var NEG_KEY_CACHE_TTL_MS = 15e3;
var UPSTREAM_TIMEOUT_MS = 8e3;
var apiKeyRegistry = /* @__PURE__ */ new Map();
var negativeKeyCache = /* @__PURE__ */ new Map();
var inflightKeyLookups = /* @__PURE__ */ new Map();
var KEY_CACHE_FILE = path.resolve(process.cwd(), ".ria_api_keys.json");
function evictOldestIfNeeded(map, maxSize) {
  while (map.size >= maxSize) {
    const oldest = map.keys().next().value;
    if (oldest === void 0) break;
    map.delete(oldest);
  }
}
setInterval(() => {
  const now = Date.now();
  const oneMinAgo = now - 6e4;
  for (const [hash, ts] of negativeKeyCache.entries()) {
    if (now - ts > NEG_KEY_CACHE_TTL_MS) negativeKeyCache.delete(hash);
  }
  for (const [hash, entry] of apiKeyRegistry.entries()) {
    entry.requestTimestamps = entry.requestTimestamps.filter((t) => t > oneMinAgo);
    entry.tokenBuckets = entry.tokenBuckets.filter((b) => b.ts > oneMinAgo);
    if (apiKeyRegistry.size > MAX_KEY_CACHE / 2 && now - entry.cachedAt > 10 * 6e4 && entry.requestTimestamps.length === 0) {
      apiKeyRegistry.delete(hash);
    }
  }
}, 6e4).unref();
function loadPersistedKeys() {
  try {
    if (!fs.existsSync(KEY_CACHE_FILE)) return;
    const raw = JSON.parse(fs.readFileSync(KEY_CACHE_FILE, "utf8"));
    if (!Array.isArray(raw)) return;
    for (const k of raw) {
      if (k && /^[a-f0-9]{64}$/.test(k.keyHash)) {
        apiKeyRegistry.set(k.keyHash, {
          ...k,
          requestTimestamps: [],
          tokenBuckets: [],
          cachedAt: Date.now()
        });
      }
    }
  } catch {
  }
}
function savePersistedKeys() {
  try {
    const serialized = Array.from(apiKeyRegistry.values()).map((k) => ({
      keyHash: k.keyHash,
      keyPrefix: k.keyPrefix,
      ownerId: k.ownerId,
      rpmLimit: k.rpmLimit,
      tpmLimit: k.tpmLimit,
      dailyTokenLimit: k.dailyTokenLimit,
      status: k.status
    }));
    fs.writeFileSync(KEY_CACHE_FILE, JSON.stringify(serialized), "utf8");
  } catch {
  }
}
loadPersistedKeys();
function sha256Hex(raw) {
  return crypto.createHash("sha256").update(raw).digest("hex");
}
function getEnvKeyHashes() {
  const raw = process.env.RIA_API_KEYS || "";
  return raw.split(",").map((s) => s.trim()).filter(Boolean).map((entry) => /^[a-f0-9]{64}$/i.test(entry) ? entry.toLowerCase() : sha256Hex(entry));
}
function matchesHashTimingSafe(candidateHex, targetHex) {
  const a = Buffer.from(candidateHex, "hex");
  const b = Buffer.from(targetHex, "hex");
  if (a.length !== b.length) return false;
  return crypto.timingSafeEqual(a, b);
}
function getFirebaseRestConfig() {
  try {
    const cfgPath = path.resolve(process.cwd(), "firebase-applet-config.json");
    if (fs.existsSync(cfgPath)) {
      const cfg = JSON.parse(fs.readFileSync(cfgPath, "utf8"));
      if (cfg.projectId && cfg.firestoreDatabaseId) {
        return { projectId: cfg.projectId, databaseId: cfg.firestoreDatabaseId };
      }
    }
  } catch {
  }
  return {
    projectId: process.env.FIREBASE_PROJECT_ID || "gen-lang-client-0543446963",
    databaseId: process.env.FIREBASE_DATABASE_ID || "ai-studio-78d70e61-5b49-4c50-9997-f8fd5dbf4409"
  };
}
var FIREBASE_JWKS_URL = "https://www.googleapis.com/service_accounts/v1/jwk/securetoken@system.gserviceaccount.com";
var cachedJwks = null;
var inflightJwksFetch = null;
async function getFirebasePublicKeys(forceRefresh = false) {
  const now = Date.now();
  if (!forceRefresh && cachedJwks && now < cachedJwks.expiresAt) {
    return cachedJwks.keys;
  }
  if (inflightJwksFetch) return inflightJwksFetch;
  inflightJwksFetch = (async () => {
    try {
      const res = await fetch(FIREBASE_JWKS_URL, { signal: AbortSignal.timeout(UPSTREAM_TIMEOUT_MS) });
      if (!res.ok) throw new Error(`JWKS HTTP ${res.status}`);
      const cacheHeader = res.headers.get("cache-control") || "";
      const maxAgeMatch = cacheHeader.match(/max-age=(\d+)/i);
      const ttlMs = maxAgeMatch ? Math.min(36e5, Math.max(6e4, Number(maxAgeMatch[1]) * 1e3)) : 36e5;
      const body = await res.json();
      const map = /* @__PURE__ */ new Map();
      for (const jwk of body.keys ?? []) {
        if (!jwk.kid || jwk.kty !== "RSA") continue;
        try {
          map.set(jwk.kid, crypto.createPublicKey({ key: jwk, format: "jwk" }));
        } catch {
        }
      }
      cachedJwks = { keys: map, expiresAt: Date.now() + ttlMs };
      return map;
    } catch {
      return cachedJwks?.keys ?? /* @__PURE__ */ new Map();
    } finally {
      inflightJwksFetch = null;
    }
  })();
  return inflightJwksFetch;
}
function decodeJwtPart(segment) {
  try {
    return JSON.parse(Buffer.from(segment, "base64url").toString("utf8"));
  } catch {
    return null;
  }
}
async function verifyFirebaseIdToken(req) {
  const header = req.headers.authorization || "";
  if (!header.startsWith("Bearer ")) return null;
  const token = header.slice(7).trim();
  if (!token || token.startsWith("ria_live_")) return null;
  const parts = token.split(".");
  if (parts.length !== 3) return null;
  const [headerB64, payloadB64, sigB64] = parts;
  const jwtHeader = decodeJwtPart(headerB64);
  if (!jwtHeader || jwtHeader.alg !== "RS256" || !jwtHeader.kid) return null;
  const payload = decodeJwtPart(payloadB64);
  if (!payload) return null;
  const { projectId } = getFirebaseRestConfig();
  const nowSec = Math.floor(Date.now() / 1e3);
  if (payload.aud !== projectId) return null;
  if (payload.iss !== `https://securetoken.google.com/${projectId}`) return null;
  if (typeof payload.sub !== "string" || payload.sub.length === 0 || payload.sub.length > 128) return null;
  if (typeof payload.exp !== "number" || payload.exp <= nowSec) return null;
  if (typeof payload.iat !== "number" || payload.iat > nowSec + 60) return null;
  let keys = await getFirebasePublicKeys(false);
  let pubKey = keys.get(jwtHeader.kid);
  if (!pubKey) {
    keys = await getFirebasePublicKeys(true);
    pubKey = keys.get(jwtHeader.kid);
  }
  if (!pubKey) return null;
  try {
    const signedData = Buffer.from(`${headerB64}.${payloadB64}`, "utf8");
    const signature = Buffer.from(sigB64, "base64url");
    const valid = crypto.verify("RSA-SHA256", signedData, pubKey, signature);
    if (!valid) return null;
  } catch {
    return null;
  }
  return {
    uid: payload.sub,
    email: typeof payload.email === "string" ? payload.email.toLowerCase() : "",
    emailVerified: payload.email_verified === true
  };
}
function isAdminUser(user) {
  return Boolean(user && user.emailVerified && ADMIN_EMAILS.has(user.email.toLowerCase()));
}
async function requireVerifiedUser(req, res) {
  const user = await verifyFirebaseIdToken(req);
  if (!user) {
    res.status(401).json({ error: "Authentication required. Please sign in and retry." });
    return null;
  }
  return user;
}
async function requireAdmin(req, res) {
  const user = await requireVerifiedUser(req, res);
  if (!user) return null;
  if (!isAdminUser(user)) {
    res.status(403).json({ error: "Admin privileges with verified email are required for this action." });
    return null;
  }
  return user;
}
async function verifyApiKeyInFirestore(keyHash) {
  if (!/^[a-f0-9]{64}$/.test(keyHash)) return null;
  const inflight = inflightKeyLookups.get(keyHash);
  if (inflight) return inflight;
  const task = (async () => {
    try {
      const { projectId, databaseId } = getFirebaseRestConfig();
      const url = `https://firestore.googleapis.com/v1/projects/${encodeURIComponent(projectId)}/databases/${encodeURIComponent(databaseId)}/documents/apiKeyLookup/${keyHash}`;
      const res = await fetch(url, { signal: AbortSignal.timeout(UPSTREAM_TIMEOUT_MS) });
      if (res.status === 404) {
        evictOldestIfNeeded(negativeKeyCache, MAX_KEY_CACHE);
        negativeKeyCache.set(keyHash, Date.now());
        return null;
      }
      if (!res.ok) return null;
      const data = await res.json();
      const f = data.fields;
      if (!f) return null;
      const num = (k, fallback) => {
        const v = f[k];
        if (!v) return fallback;
        if (typeof v.doubleValue === "number") return v.doubleValue;
        if (v.integerValue !== void 0) return Number(v.integerValue) || fallback;
        return fallback;
      };
      negativeKeyCache.delete(keyHash);
      return {
        keyHash,
        keyPrefix: f.keyPrefix?.stringValue || "ria_live_",
        ownerId: f.ownerId?.stringValue || "user",
        rpmLimit: Math.max(1, num("rpmLimit", 60)),
        tpmLimit: Math.max(100, num("tpmLimit", 12e4)),
        dailyTokenLimit: Math.max(1e3, num("dailyTokenLimit", 1e6)),
        status: f.status?.stringValue === "revoked" ? "revoked" : "active",
        requestTimestamps: [],
        tokenBuckets: [],
        cachedAt: Date.now()
      };
    } catch {
      return null;
    } finally {
      inflightKeyLookups.delete(keyHash);
    }
  })();
  inflightKeyLookups.set(keyHash, task);
  return task;
}
async function recordApiKeyUsageInFirestore(opts) {
  if (!/^[a-f0-9]{64}$/.test(opts.keyHash)) return;
  try {
    const { projectId, databaseId } = getFirebaseRestConfig();
    const docName = `projects/${projectId}/databases/${databaseId}/documents/apiKeyLookup/${opts.keyHash}`;
    const url = `https://firestore.googleapis.com/v1/projects/${encodeURIComponent(projectId)}/databases/${encodeURIComponent(databaseId)}/documents:commit`;
    const pTok = Math.max(0, Math.min(2e5, Math.round(opts.promptTokens)));
    const oTok = Math.max(0, Math.min(1e5, Math.round(opts.outputTokens)));
    const tTok = Math.max(0, Math.min(25e4, pTok + oTok));
    const lat = Math.max(0, Math.min(3e5, Math.round(opts.latencyMs)));
    const safeModel = String(opts.model || "ria-core").slice(0, 64);
    await fetch(url, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      signal: AbortSignal.timeout(5e3),
      body: JSON.stringify({
        writes: [
          {
            update: {
              name: docName,
              fields: {
                lastModel: { stringValue: safeModel },
                lastLatencyMs: { integerValue: String(lat) }
              }
            },
            updateMask: { fieldPaths: ["lastModel", "lastLatencyMs"] },
            updateTransforms: [
              { fieldPath: "totalRequests", increment: { integerValue: "1" } },
              { fieldPath: "totalTokens", increment: { integerValue: String(tTok) } },
              { fieldPath: "inputTokens", increment: { integerValue: String(pTok) } },
              { fieldPath: "outputTokens", increment: { integerValue: String(oTok) } },
              { fieldPath: "lastUsedAt", setToServerValue: "REQUEST_TIME" },
              { fieldPath: "updatedAt", setToServerValue: "REQUEST_TIME" }
            ],
            currentDocument: { exists: true }
          }
        ]
      })
    });
  } catch {
  }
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
  const mem = process.memoryUsage();
  res.json({
    ok: true,
    uptimeSec: Math.round(process.uptime()),
    memoryMb: Math.round(mem.rss / (1024 * 1024)),
    brainLoaded: Boolean(serverBrain),
    brainVersion: serverBrain?.version || null,
    picturesLoaded: serverPictures.length,
    consolidationCycles: consolidationState.cycles,
    lastConsolidationAt: consolidationState.lastRunAt ? new Date(consolidationState.lastRunAt).toISOString() : null,
    geminiConfigured: Boolean(process.env.GEMINI_API_KEY),
    paystackConfigured: Boolean(process.env.PAYSTACK_SECRET_KEY),
    paystackPublicKey: process.env.PAYSTACK_PUBLIC_KEY || "pk_live_744b0fe25fa9ba815187b596d19376cba7a9d3f0",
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
    const interaction = await getAudioAiClient().interactions.create({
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
    const interaction = await getAudioAiClient().interactions.create({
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
var RegisterKeySchema = z.object({
  keyHash: z.string().regex(/^[a-f0-9]{64}$/),
  keyPrefix: z.string().min(4).max(24),
  ownerId: z.string().min(1).max(128),
  rpmLimit: z.number().min(1).max(1e4),
  tpmLimit: z.number().min(100).max(1e7),
  dailyTokenLimit: z.number().min(1e3).max(5e8),
  status: z.enum(["active", "revoked"]).default("active")
});
app.post("/api/keys/register", async (req, res) => {
  const user = await requireVerifiedUser(req, res);
  if (!user) return;
  const parsed = RegisterKeySchema.safeParse(req.body);
  if (!parsed.success) {
    res.status(400).json({ error: "Invalid key registration payload." });
    return;
  }
  if (parsed.data.ownerId !== user.uid && !isAdminUser(user)) {
    res.status(403).json({ error: "You can only register API keys for your own account." });
    return;
  }
  const existing = apiKeyRegistry.get(parsed.data.keyHash);
  if (existing && existing.ownerId !== user.uid && !isAdminUser(user)) {
    res.status(403).json({ error: "Cannot overwrite an API key owned by another account." });
    return;
  }
  evictOldestIfNeeded(apiKeyRegistry, MAX_KEY_CACHE);
  apiKeyRegistry.set(parsed.data.keyHash, {
    ...parsed.data,
    ownerId: isAdminUser(user) ? parsed.data.ownerId : user.uid,
    requestTimestamps: existing?.requestTimestamps ?? [],
    tokenBuckets: existing?.tokenBuckets ?? [],
    cachedAt: Date.now()
  });
  negativeKeyCache.delete(parsed.data.keyHash);
  savePersistedKeys();
  res.json({ ok: true });
});
app.delete("/api/keys/:keyHash", async (req, res) => {
  const user = await requireVerifiedUser(req, res);
  if (!user) return;
  const keyHash = String(req.params.keyHash || "");
  if (!/^[a-f0-9]{64}$/.test(keyHash)) {
    res.status(400).json({ error: "Invalid key hash." });
    return;
  }
  const existing = apiKeyRegistry.get(keyHash);
  let ownerId = existing?.ownerId;
  if (!ownerId) {
    const fsEntry = await verifyApiKeyInFirestore(keyHash);
    ownerId = fsEntry?.ownerId;
  }
  if (ownerId && ownerId !== user.uid && !isAdminUser(user)) {
    res.status(403).json({ error: "You can only revoke API keys owned by your account." });
    return;
  }
  if (existing) {
    existing.status = "revoked";
    existing.cachedAt = Date.now();
    savePersistedKeys();
  }
  negativeKeyCache.set(keyHash, Date.now());
  res.json({ ok: true });
});
var serverBrain = null;
var MAX_PENDING_INSIGHTS = 25;
var MAX_DISMISSED_PROMPTS = 200;
var consolidationState = {
  cycles: 0,
  lastRunAt: 0,
  lastDurationMs: 0,
  totalApproved: 0,
  pendingInsights: [],
  dismissedPrompts: /* @__PURE__ */ new Set(),
  recentInsights: []
};
var CONSOLIDATION_INTERVAL_MS = 10 * 6e4;
var CONSOLIDATION_COOLDOWN_MS = 3e4;
function serializeConsolidationState(includePending) {
  return {
    cycles: consolidationState.cycles,
    lastRunAt: consolidationState.lastRunAt || null,
    lastDurationMs: consolidationState.lastDurationMs,
    totalApproved: consolidationState.totalApproved,
    pendingInsightCount: consolidationState.pendingInsights.length,
    recentInsights: consolidationState.recentInsights,
    ...includePending ? { pendingInsights: consolidationState.pendingInsights } : {}
  };
}
function runServerConsolidation(maxNewBridges = 3) {
  if (!serverBrain || serverBrain.knowledge.length < 2) return null;
  const existingInsightPrompts = /* @__PURE__ */ new Set([
    ...consolidationState.pendingInsights.map((p) => p.prompt.toLowerCase().trim()),
    ...Array.from(consolidationState.dismissedPrompts)
  ]);
  const result = consolidateBrainSnapshot(serverBrain, {
    maxNewBridges,
    existingInsightPrompts,
    pictures: serverPictures
  });
  consolidationState.cycles += 1;
  consolidationState.lastRunAt = Date.now();
  consolidationState.lastDurationMs = result.elapsedMs;
  if (result.newBridges.length > 0) {
    const existingIds = new Set(consolidationState.pendingInsights.map((p) => p.id));
    for (const bridge of result.newBridges) {
      if (existingIds.has(bridge.id)) continue;
      consolidationState.pendingInsights.unshift(bridge);
      existingIds.add(bridge.id);
    }
    if (consolidationState.pendingInsights.length > MAX_PENDING_INSIGHTS) {
      consolidationState.pendingInsights = consolidationState.pendingInsights.slice(0, MAX_PENDING_INSIGHTS);
    }
  }
  if (result.insights.length > 0) {
    consolidationState.recentInsights = [...result.insights, ...consolidationState.recentInsights].slice(0, 10);
  }
  return result;
}
setInterval(() => {
  if (!serverBrain) return;
  try {
    runServerConsolidation(2);
  } catch {
  }
}, CONSOLIDATION_INTERVAL_MS).unref();
var serverPictures = [];
var serverPicturesFetchedAt = 0;
var inflightBrainFetch = null;
var inflightPicturesFetch = null;
var BRAIN_REFRESH_TTL_MS = 6e4;
function fsStr(fields, key) {
  return fields?.[key]?.stringValue ?? "";
}
function fsNum(fields, key) {
  const f = fields?.[key];
  if (!f) return 0;
  if (typeof f.doubleValue === "number") return f.doubleValue;
  if (f.integerValue !== void 0) return Number(f.integerValue) || 0;
  return 0;
}
function fsBool(fields, key) {
  return Boolean(fields?.[key]?.booleanValue);
}
function fsStrMap(fields, key) {
  const raw = fields?.[key]?.mapValue?.fields;
  if (!raw || typeof raw !== "object") return {};
  const out = {};
  for (const [k, v] of Object.entries(raw)) {
    if (typeof v?.stringValue === "string") out[k] = v.stringValue;
  }
  return out;
}
function fsSynMap(fields, key) {
  const raw = fields?.[key]?.mapValue?.fields;
  if (!raw || typeof raw !== "object") return {};
  const out = {};
  for (const [k, v] of Object.entries(raw)) {
    const vals = v?.arrayValue?.values;
    if (Array.isArray(vals)) {
      const list = vals.map((item) => item?.stringValue).filter((s) => typeof s === "string" && s.length > 0);
      if (list.length > 0) out[k] = list;
    }
  }
  return out;
}
var MAX_EXTERNAL_WEIGHTS_BYTES = 180 * 1024 * 1024;
var HF_TIMEOUT_MS = 15e3;
function isAllowedHuggingFaceHost(hostname) {
  const h = hostname.toLowerCase();
  return h === "huggingface.co" || h === "cdn-lfs.huggingface.co" || h === "cdn-lfs-us-1.huggingface.co" || h.endsWith(".hf.co");
}
async function fetchHuggingFaceWeights(weightsUrl) {
  let currentUrl = weightsUrl.trim();
  for (let hops = 0; hops < 4; hops++) {
    let parsed;
    try {
      parsed = new URL(currentUrl);
    } catch {
      return null;
    }
    if (parsed.protocol !== "https:" || !isAllowedHuggingFaceHost(parsed.hostname)) {
      return null;
    }
    const res = await fetch(parsed.toString(), {
      redirect: "manual",
      signal: AbortSignal.timeout(HF_TIMEOUT_MS),
      headers: { Accept: "application/json" }
    });
    if (res.status >= 300 && res.status < 400) {
      const loc = res.headers.get("location");
      if (!loc) return null;
      currentUrl = new URL(loc, parsed).toString();
      continue;
    }
    if (!res.ok) return null;
    const lenHeader = Number(res.headers.get("content-length") || "0");
    if (Number.isFinite(lenHeader) && lenHeader > MAX_EXTERNAL_WEIGHTS_BYTES) {
      console.warn(`Blocked Hugging Face weights exceeding ${MAX_EXTERNAL_WEIGHTS_BYTES} byte RAM safety cap.`);
      return null;
    }
    if (!res.body) return null;
    const reader = res.body.getReader();
    const chunks = [];
    let totalBytes = 0;
    while (true) {
      const { done, value } = await reader.read();
      if (done) break;
      if (value) {
        totalBytes += value.byteLength;
        if (totalBytes > MAX_EXTERNAL_WEIGHTS_BYTES) {
          await reader.cancel();
          console.warn("Aborted Hugging Face weights stream exceeding RAM safety cap.");
          return null;
        }
        chunks.push(value);
      }
    }
    return Buffer.concat(chunks.map((c) => Buffer.from(c))).toString("utf8");
  }
  return null;
}
var DEFAULT_HF_REPO_ID = "Olafenwa/ria-core-1";
function parseHfRepoId(rawRepoOrUrl) {
  const candidate = (rawRepoOrUrl || "").trim();
  if (candidate) {
    if (/^[a-zA-Z0-9._-]+\/[a-zA-Z0-9._-]+$/.test(candidate)) {
      return candidate;
    }
    try {
      const parsed = new URL(candidate);
      if (parsed.protocol === "https:" && isAllowedHuggingFaceHost(parsed.hostname)) {
        const segs = parsed.pathname.split("/").filter(Boolean);
        if (segs.length >= 2 && /^[a-zA-Z0-9._-]+$/.test(segs[0]) && /^[a-zA-Z0-9._-]+$/.test(segs[1])) {
          return `${segs[0]}/${segs[1]}`;
        }
      }
    } catch {
    }
  }
  const envRepo = (process.env.HF_REPO_ID || "").trim();
  if (/^[a-zA-Z0-9._-]+\/[a-zA-Z0-9._-]+$/.test(envRepo)) return envRepo;
  return DEFAULT_HF_REPO_ID;
}
var hfSyncState = {
  repoId: parseHfRepoId(),
  lastSyncedAt: null,
  lastCommitUrl: null,
  lastStatus: process.env.HF_TOKEN?.trim() ? "idle" : "unconfigured",
  lastError: null,
  lastSummary: null
};
var hfSyncTimer = null;
var inflightHfCommit = null;
var latestFullWeightsOverride = null;
var latestInt8PackageOverride = null;
function getHfPublicStatus() {
  const configured = Boolean(process.env.HF_TOKEN && process.env.HF_TOKEN.trim().length > 5);
  return {
    configured,
    autoSyncEnabled: configured,
    repoId: hfSyncState.repoId,
    repoUrl: `https://huggingface.co/${hfSyncState.repoId}`,
    lastSyncedAt: hfSyncState.lastSyncedAt,
    lastCommitUrl: hfSyncState.lastCommitUrl,
    lastStatus: configured ? hfSyncState.lastStatus : "unconfigured",
    lastError: hfSyncState.lastError,
    lastSummary: hfSyncState.lastSummary
  };
}
async function ensureHfRepoExists(repoId, token) {
  const [owner, name] = repoId.split("/");
  if (!owner || !name) return;
  try {
    await fetch("https://huggingface.co/api/repos/create", {
      method: "POST",
      signal: AbortSignal.timeout(1e4),
      headers: {
        Authorization: `Bearer ${token}`,
        "Content-Type": "application/json"
      },
      body: JSON.stringify({
        type: "model",
        name,
        organization: owner,
        private: false
      })
    });
  } catch {
  }
}
async function commitServerBrainToHuggingFace(reason, opts) {
  const token = (process.env.HF_TOKEN || "").trim();
  if (opts?.repoId) hfSyncState.repoId = parseHfRepoId(opts.repoId);
  if (opts?.fullWeightsJson) latestFullWeightsOverride = opts.fullWeightsJson;
  if (opts?.int8PackageJson) latestInt8PackageOverride = opts.int8PackageJson;
  if (!token) {
    hfSyncState.lastStatus = "unconfigured";
    hfSyncState.lastError = "Set HF_TOKEN (with Hugging Face write access) in server secrets to enable automatic commits.";
    return { ok: false, error: hfSyncState.lastError };
  }
  if (inflightHfCommit) return inflightHfCommit;
  inflightHfCommit = (async () => {
    hfSyncState.lastStatus = "syncing";
    hfSyncState.lastError = null;
    try {
      await Promise.all([ensureServerBrain(), ensureServerPictures()]);
      if (!serverBrain) {
        throw new Error("No Cloud Brain weights loaded yet to commit.");
      }
      const repoId = hfSyncState.repoId;
      const [owner, name] = repoId.split("/");
      if (!owner || !name) {
        throw new Error(`Invalid Hugging Face repository ID: ${repoId}`);
      }
      await ensureHfRepoExists(repoId, token);
      const version = serverBrain.version || "1.0.0";
      const canonicalWeightsJson = latestFullWeightsOverride || JSON.stringify({
        version,
        architecture: "ria-core-cloud-snapshot",
        vocab: serverBrain.vocab,
        ngrams: serverBrain.ngrams,
        trigrams: serverBrain.trigrams,
        dictionary: serverBrain.dictionary,
        synonyms: serverBrain.synonyms || {},
        knowledge: serverBrain.knowledge,
        updatedAt: serverBrain.updatedAt
      });
      const dictPayloadJson = JSON.stringify(
        {
          version,
          entries: serverBrain.dictionary || {},
          synonyms: serverBrain.synonyms || {},
          updatedAt: Date.now()
        },
        null,
        2
      );
      const picturesJson = JSON.stringify(serverPictures, null, 2);
      const configJson = JSON.stringify(
        {
          model_type: "ria-core",
          architecture: "128x48 ReLU MLP + Adam + Trigram/Bigram + Dictionary",
          version,
          vocab_size: serverBrain.vocab?.length || 0,
          knowledge_count: serverBrain.knowledge.length,
          dictionary_count: Object.keys(serverBrain.dictionary || {}).length,
          synonym_groups: Object.keys(serverBrain.synonyms || {}).length,
          picture_count: serverPictures.length,
          updated_at: (/* @__PURE__ */ new Date()).toISOString()
        },
        null,
        2
      );
      const readmeMd = [
        `---`,
        `license: mit`,
        `tags:`,
        `- ria-core`,
        `- pure-js`,
        `- wasm`,
        `---`,
        `# ria-core (\`v${version}\`)`,
        ``,
        `Open-source pure-JS/WebAssembly neural workspace weights automatically synced from **ria Cloud Brain**.`,
        ``,
        `- **Version**: \`v${version}\``,
        `- **Vocabulary size**: ${serverBrain.vocab?.length || 0}`,
        `- **Knowledge concepts**: ${serverBrain.knowledge.length}`,
        `- **Dictionary definitions**: ${Object.keys(serverBrain.dictionary || {}).length}`,
        `- **Trained visual assets**: ${serverPictures.length}`,
        `- **Last sync trigger**: \`${reason}\` (${(/* @__PURE__ */ new Date()).toISOString()})`,
        ``,
        `## Files`,
        `- \`ria-core-weights.json\` \u2014 Latest live Cloud Brain weights`,
        `- \`ria-core-v${version}-weights.json\` \u2014 Versioned checkpoint snapshot`,
        ...latestInt8PackageOverride ? [`- \`ria-core-v${version}-hf-int8.json\` \u2014 Int8-quantized weights package`] : [],
        `- \`dictionary.json\` \u2014 Admin-curated dictionary & synonyms`,
        `- \`pictures.json\` \u2014 Public SVG/CSS trained visual assets`,
        ``
      ].join("\n");
      const summary = `Sync ria-core v${version} (${reason})`;
      const fileEntries = [
        { path: "ria-core-weights.json", content: canonicalWeightsJson },
        { path: `ria-core-v${version}-weights.json`, content: canonicalWeightsJson },
        { path: "dictionary.json", content: dictPayloadJson },
        { path: "pictures.json", content: picturesJson },
        { path: "config.json", content: configJson },
        { path: "README.md", content: readmeMd }
      ];
      if (latestInt8PackageOverride) {
        fileEntries.push({
          path: `ria-core-v${version}-hf-int8.json`,
          content: latestInt8PackageOverride
        });
      }
      const ndjsonLines = [
        JSON.stringify({ key: "header", value: { summary } }),
        ...fileEntries.map(
          (f) => JSON.stringify({
            key: "file",
            value: {
              path: f.path,
              encoding: "base64",
              content: Buffer.from(f.content, "utf8").toString("base64")
            }
          })
        )
      ].join("\n");
      const commitEndpoint = `https://huggingface.co/api/models/${encodeURIComponent(owner)}/${encodeURIComponent(name)}/commit/main`;
      const res = await fetch(commitEndpoint, {
        method: "POST",
        signal: AbortSignal.timeout(25e3),
        headers: {
          Authorization: `Bearer ${token}`,
          "Content-Type": "application/x-ndjson"
        },
        body: ndjsonLines
      });
      if (!res.ok) {
        const errText = (await res.text().catch(() => "")).slice(0, 260);
        throw new Error(`Hugging Face Hub HTTP ${res.status}${errText ? `: ${errText}` : ""}`);
      }
      const data = await res.json().catch(() => ({}));
      const commitUrl = data.commitUrl || (data.commitOid ? `https://huggingface.co/${repoId}/commit/${data.commitOid}` : `https://huggingface.co/${repoId}`);
      hfSyncState.lastSyncedAt = Date.now();
      hfSyncState.lastCommitUrl = commitUrl;
      hfSyncState.lastStatus = "synced";
      hfSyncState.lastError = null;
      hfSyncState.lastSummary = summary;
      return { ok: true, commitUrl };
    } catch (err) {
      const msg = err instanceof Error ? err.message : "Hugging Face commit failed.";
      hfSyncState.lastStatus = "error";
      hfSyncState.lastError = msg;
      return { ok: false, error: msg };
    } finally {
      inflightHfCommit = null;
    }
  })();
  return inflightHfCommit;
}
function scheduleHuggingFaceSync(reason, delayMs = 6e3) {
  if (!process.env.HF_TOKEN?.trim()) return;
  if (hfSyncTimer) clearTimeout(hfSyncTimer);
  hfSyncTimer = setTimeout(() => {
    hfSyncTimer = null;
    void commitServerBrainToHuggingFace(reason).catch(() => {
    });
  }, delayMs);
}
function sanitizeDictionaryPayload(raw, maxEntries = 220) {
  if (!raw || typeof raw !== "object" || Array.isArray(raw)) return {};
  const out = {};
  let count = 0;
  for (const [k, v] of Object.entries(raw)) {
    if (count >= maxEntries) break;
    const key = String(k || "").toLowerCase().trim().slice(0, 64);
    const val = String(v || "").trim().slice(0, 420);
    if (key.length >= 2 && val.length >= 6) {
      out[key] = val;
      count += 1;
    }
  }
  return out;
}
function sanitizeSynonymsPayload(raw, maxGroups = 240) {
  if (!raw || typeof raw !== "object" || Array.isArray(raw)) return {};
  const out = {};
  let count = 0;
  for (const [k, v] of Object.entries(raw)) {
    if (count >= maxGroups || !Array.isArray(v)) continue;
    const key = String(k || "").toLowerCase().trim().slice(0, 48);
    const list = v.map((item) => String(item || "").toLowerCase().trim().slice(0, 48)).filter((s) => s.length >= 2).slice(0, 20);
    if (key.length >= 2 && list.length > 0) {
      out[key] = list;
      count += 1;
    }
  }
  return out;
}
function hydrateServerBrainPayload(version, assembled) {
  if (!Array.isArray(assembled.knowledge)) return null;
  return {
    version: version.slice(0, 32),
    vocab: Array.isArray(assembled.vocab) ? assembled.vocab.slice(0, 2200) : [],
    ngrams: assembled.ngrams && typeof assembled.ngrams === "object" ? assembled.ngrams : {},
    trigrams: assembled.trigrams && typeof assembled.trigrams === "object" ? assembled.trigrams : {},
    dictionary: sanitizeDictionaryPayload(assembled.dictionary, 220),
    synonyms: sanitizeSynonymsPayload(assembled.synonyms, 240),
    knowledge: assembled.knowledge.slice(0, 380).map((k) => ({
      intent: String(k.intent || "general").slice(0, 64),
      prompt: String(k.prompt || "").slice(0, 600),
      response: String(k.response || "").slice(0, 4e3)
    })),
    updatedAt: Date.now()
  };
}
async function hydrateGlobalDictionary(base, target) {
  try {
    const dictRes = await fetch(`${base}/riaDictionary/global`, {
      signal: AbortSignal.timeout(UPSTREAM_TIMEOUT_MS)
    });
    if (!dictRes.ok) return;
    const dictDoc = await dictRes.json();
    const persistedEntries = sanitizeDictionaryPayload(fsStrMap(dictDoc.fields, "entries"), 320);
    const persistedSyn = sanitizeSynonymsPayload(fsSynMap(dictDoc.fields, "synonyms"), 240);
    target.dictionary = { ...target.dictionary || {}, ...persistedEntries };
    if (Object.keys(persistedSyn).length > 0) {
      target.synonyms = { ...target.synonyms || {}, ...persistedSyn };
    }
  } catch {
  }
}
function computeServerMemoryStats() {
  const mem = process.memoryUsage();
  const brainJsonBytes = serverBrain ? Buffer.byteLength(JSON.stringify(serverBrain), "utf8") : 0;
  const pictureBytes = serverPictures.length > 0 ? Buffer.byteLength(JSON.stringify(serverPictures), "utf8") : 0;
  return {
    rssMb: Number((mem.rss / (1024 * 1024)).toFixed(1)),
    heapUsedMb: Number((mem.heapUsed / (1024 * 1024)).toFixed(1)),
    renderLimitMb: 512,
    brainJsonBytes,
    pictureBytes,
    vocabSize: serverBrain?.vocab?.length || 0,
    ngramKeys: serverBrain?.ngrams ? Object.keys(serverBrain.ngrams).length : 0,
    trigramKeys: serverBrain?.trigrams ? Object.keys(serverBrain.trigrams).length : 0,
    dictionaryCount: serverBrain?.dictionary ? Object.keys(serverBrain.dictionary).length : 0
  };
}
function pruneServerNgramTable(table, maxKeys, maxEdgesPerKey) {
  if (!table) return {};
  const entries = Object.entries(table).map(([k, list]) => {
    const trimmed = list.filter(([, cnt]) => cnt >= 1).sort((a, b) => b[1] - a[1]).slice(0, maxEdgesPerKey);
    const total = trimmed.reduce((s, [, cnt]) => s + cnt, 0);
    return { k, trimmed, total };
  }).filter((e) => e.trimmed.length > 0).sort((a, b) => b.total - a.total).slice(0, maxKeys);
  const out = {};
  for (const e of entries) out[e.k] = e.trimmed;
  return out;
}
function compareModelVersions(a, b) {
  const segA = a.replace(/^v/i, "").split(/[^0-9]+/).filter(Boolean).map(Number);
  const segB = b.replace(/^v/i, "").split(/[^0-9]+/).filter(Boolean).map(Number);
  const len = Math.max(segA.length, segB.length);
  for (let i = 0; i < len; i++) {
    const na = segA[i] || 0;
    const nb = segB[i] || 0;
    if (na !== nb) return na - nb;
  }
  return a.localeCompare(b);
}
async function ensureServerBrain() {
  if (serverBrain && Date.now() - serverBrain.updatedAt < BRAIN_REFRESH_TTL_MS) {
    return serverBrain;
  }
  if (inflightBrainFetch) return inflightBrainFetch;
  inflightBrainFetch = (async () => {
    try {
      const { projectId, databaseId } = getFirebaseRestConfig();
      const docRoot = `https://firestore.googleapis.com/v1/projects/${encodeURIComponent(projectId)}/databases/${encodeURIComponent(databaseId)}/documents`;
      const base = docRoot;
      let chosenFields;
      try {
        const qRes = await fetch(`${docRoot}:runQuery`, {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({
            structuredQuery: {
              from: [{ collectionId: "riaBrain" }],
              where: {
                fieldFilter: {
                  field: { fieldPath: "isPublic" },
                  op: "EQUAL",
                  value: { booleanValue: true }
                }
              },
              limit: 25
            }
          }),
          signal: AbortSignal.timeout(UPSTREAM_TIMEOUT_MS)
        });
        if (qRes.ok) {
          const rows = await qRes.json();
          const candidates = rows.map((r) => r.document).filter((d) => Boolean(d?.fields && fsBool(d.fields, "isPublic")));
          if (candidates.length > 0) {
            candidates.sort((a, b) => {
              const verCmp = compareModelVersions(
                fsStr(b.fields, "version") || "0.0.0",
                fsStr(a.fields, "version") || "0.0.0"
              );
              if (verCmp !== 0) return verCmp;
              const tA = Date.parse(a.updateTime || "") || 0;
              const tB = Date.parse(b.updateTime || "") || 0;
              if (tB !== tA) return tB - tA;
              return (b.name || "").endsWith("/global") ? 1 : -1;
            });
            chosenFields = candidates[0]?.fields;
          }
        }
      } catch {
      }
      if (!chosenFields) {
        const manifestRes = await fetch(`${base}/riaBrain/global`, { signal: AbortSignal.timeout(UPSTREAM_TIMEOUT_MS) });
        if (!manifestRes.ok) return serverBrain;
        const manifestDoc = await manifestRes.json();
        chosenFields = manifestDoc.fields;
      }
      const fields = chosenFields;
      if (!fields || !fsBool(fields, "isPublic")) return serverBrain;
      const version = fsStr(fields, "version") || "1.0.0";
      const storageBackend = fsStr(fields, "storageBackend");
      const weightsUrl = fsStr(fields, "weightsUrl");
      if (storageBackend === "huggingface" && weightsUrl) {
        hfSyncState.repoId = parseHfRepoId(weightsUrl);
        const hfJson = await fetchHuggingFaceWeights(weightsUrl);
        if (hfJson) {
          try {
            const parsed = JSON.parse(hfJson);
            const hydrated2 = hydrateServerBrainPayload(version, parsed);
            if (hydrated2) {
              await hydrateGlobalDictionary(base, hydrated2);
              serverBrain = hydrated2;
              return serverBrain;
            }
          } catch {
          }
        }
      }
      const shardCount = Math.min(20, Math.max(1, fsNum(fields, "shardCount") || 1));
      const safeVer = version.trim().replace(/[^a-zA-Z0-9_-]/g, "_");
      const parts = [];
      for (let i = 0; i < shardCount; i++) {
        let shardRes = await fetch(`${base}/riaBrainShards/v_${safeVer}_shard_${i}`, {
          signal: AbortSignal.timeout(UPSTREAM_TIMEOUT_MS)
        });
        if (!shardRes.ok && i === 0) {
          shardRes = await fetch(`${base}/riaBrainShards/shard_0`, { signal: AbortSignal.timeout(UPSTREAM_TIMEOUT_MS) });
        }
        if (!shardRes.ok) continue;
        const shardDoc = await shardRes.json();
        const payload = fsStr(shardDoc.fields, "payload");
        if (payload) parts.push(payload);
      }
      if (parts.length === 0) return serverBrain;
      const assembled = JSON.parse(parts.join(""));
      const hydrated = hydrateServerBrainPayload(version, assembled);
      if (hydrated) {
        await hydrateGlobalDictionary(base, hydrated);
        if (storageBackend === "huggingface" && weightsUrl) {
          hfSyncState.repoId = parseHfRepoId(weightsUrl);
        }
        serverBrain = hydrated;
      }
      return serverBrain;
    } catch {
      return serverBrain;
    } finally {
      inflightBrainFetch = null;
    }
  })();
  return inflightBrainFetch;
}
async function ensureServerPictures() {
  if (serverPicturesFetchedAt > 0 && Date.now() - serverPicturesFetchedAt < BRAIN_REFRESH_TTL_MS) {
    return serverPictures;
  }
  if (inflightPicturesFetch) return inflightPicturesFetch;
  inflightPicturesFetch = (async () => {
    try {
      const { projectId, databaseId } = getFirebaseRestConfig();
      const docRoot = `https://firestore.googleapis.com/v1/projects/${encodeURIComponent(projectId)}/databases/${encodeURIComponent(databaseId)}/documents`;
      const res = await fetch(`${docRoot}:runQuery`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          structuredQuery: {
            from: [{ collectionId: "riaPictureTraining" }],
            where: {
              fieldFilter: {
                field: { fieldPath: "isPublic" },
                op: "EQUAL",
                value: { booleanValue: true }
              }
            },
            limit: 50
          }
        }),
        signal: AbortSignal.timeout(UPSTREAM_TIMEOUT_MS)
      });
      if (!res.ok) return serverPictures;
      const rows = await res.json();
      const items = [];
      for (const row of rows) {
        const docItem = row.document;
        const f = docItem?.fields;
        if (!docItem || !f || !fsBool(f, "isPublic")) continue;
        const svg = serverSanitizeSvg(fsStr(f, "svg")).slice(0, 25e4);
        if (!svg.includes("<svg")) continue;
        items.push({
          id: (docItem.name || "").split("/").pop() || `pic_${items.length}`,
          title: fsStr(f, "title").slice(0, 120) || "Untitled",
          tags: fsStr(f, "tags").slice(0, 500),
          svg,
          css: fsStr(f, "css").slice(0, 35e4),
          description: fsStr(f, "description").slice(0, 400)
        });
      }
      serverPictures = items;
      serverPicturesFetchedAt = Date.now();
      return serverPictures;
    } catch {
      return serverPictures;
    } finally {
      inflightPicturesFetch = null;
    }
  })();
  return inflightPicturesFetch;
}
function serverSanitizeSvg(raw) {
  return raw.replace(/<script[\s\S]*?<\/script>/gi, "").replace(/<foreignObject[\s\S]*?<\/foreignObject>/gi, "").replace(/\son[a-z]+\s*=\s*("[^"]*"|'[^']*'|[^\s>]+)/gi, "").replace(/javascript:/gi, "").trim();
}
function serverMatchPicture(prompt) {
  if (serverPictures.length === 0) return null;
  const stop = /* @__PURE__ */ new Set(["draw", "create", "generate", "make", "render", "show", "me", "an", "a", "the", "image", "visual", "svg", "diagram", "illustration", "picture", "art", "of"]);
  const norm = (s) => s.toLowerCase().replace(/[^a-z0-9\s]/g, " ").split(/\s+/).filter(Boolean);
  const qTokens = norm(prompt).filter((t) => !stop.has(t));
  if (qTokens.length === 0) return null;
  const qSet = new Set(qTokens);
  let best = null;
  for (const pic of serverPictures) {
    const dTokens = norm(`${pic.title} ${pic.tags} ${pic.description}`);
    if (dTokens.length === 0) continue;
    const dSet = new Set(dTokens);
    let hits = 0;
    qSet.forEach((t) => {
      if (dSet.has(t) || dTokens.some((dt) => dt.length >= 3 && (dt.includes(t) || t.includes(dt)))) hits++;
    });
    const bonus = prompt.toLowerCase().includes(pic.title.toLowerCase()) && pic.title.length >= 3 ? 0.35 : 0;
    const score = hits / Math.max(1, qSet.size) + bonus;
    if (score >= 0.45 && (!best || score > best.score)) best = { pic, score };
  }
  return best ? best.pic : null;
}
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
app.post("/api/brain/sync", async (req, res) => {
  const admin = await requireAdmin(req, res);
  if (!admin) return;
  const body = req.body;
  if (!body || typeof body.version !== "string" || !Array.isArray(body.knowledge)) {
    res.status(400).json({ error: "Invalid brain sync payload." });
    return;
  }
  if (!body.force && serverBrain && compareModelVersions(body.version, serverBrain.version) < 0) {
    res.json({
      ok: true,
      keptLatest: true,
      version: serverBrain.version,
      knowledgeCount: serverBrain.knowledge.length
    });
    return;
  }
  const hydrated = hydrateServerBrainPayload(body.version, body);
  if (!hydrated) {
    res.status(400).json({ error: "Invalid brain knowledge entries." });
    return;
  }
  if (body.synonyms && typeof body.synonyms === "object") {
    hydrated.synonyms = body.synonyms;
  }
  serverBrain = hydrated;
  if (typeof body.weightsUrl === "string" && body.weightsUrl.trim()) {
    hfSyncState.repoId = parseHfRepoId(body.weightsUrl);
  }
  if (typeof body.fullWeightsJson === "string" && body.fullWeightsJson.length <= 15e6) {
    latestFullWeightsOverride = body.fullWeightsJson;
  }
  if (typeof body.int8PackageJson === "string" && body.int8PackageJson.length <= 15e6) {
    latestInt8PackageOverride = body.int8PackageJson;
  }
  scheduleHuggingFaceSync("admin_checkpoint_deploy", 1500);
  res.json({
    ok: true,
    version: serverBrain.version,
    knowledgeCount: serverBrain.knowledge.length,
    huggingFace: getHfPublicStatus()
  });
});
app.post("/api/brain/learn-sample", async (req, res) => {
  const admin = await requireAdmin(req, res);
  if (!admin) return;
  await ensureServerBrain();
  const parsed = z.object({
    intent: z.string().min(1).max(64).default("general"),
    prompt: z.string().min(1).max(1200),
    response: z.string().min(1).max(6e3)
  }).safeParse(req.body);
  if (!parsed.success) {
    res.status(400).json({ error: "Invalid training sample payload." });
    return;
  }
  if (serverBrain) {
    const cleanPrompt = parsed.data.prompt.trim().slice(0, 600);
    const cleanResp = parsed.data.response.trim().slice(0, 4e3);
    const idx = serverBrain.knowledge.findIndex(
      (k) => k.prompt.toLowerCase().trim() === cleanPrompt.toLowerCase()
    );
    const entry = { intent: parsed.data.intent, prompt: cleanPrompt, response: cleanResp };
    if (idx >= 0) {
      serverBrain.knowledge[idx] = entry;
    } else {
      serverBrain.knowledge.unshift(entry);
      if (serverBrain.knowledge.length > 380) {
        serverBrain.knowledge = serverBrain.knowledge.slice(0, 380);
      }
    }
    latestFullWeightsOverride = null;
    latestInt8PackageOverride = null;
    serverBrain.updatedAt = Date.now();
    scheduleHuggingFaceSync("cloud_brain_learned_sample", 5e3);
  }
  res.json({ ok: true, knowledgeCount: serverBrain?.knowledge.length || 0 });
});
app.get("/api/brain/export-weights", async (req, res) => {
  const admin = await requireAdmin(req, res);
  if (!admin) return;
  await ensureServerBrain();
  if (!serverBrain) {
    res.status(404).json({ error: "No published Cloud Brain loaded yet." });
    return;
  }
  res.json({
    ok: true,
    weights: {
      version: serverBrain.version,
      architecture: "ria-core-cloud-snapshot",
      vocab: serverBrain.vocab,
      ngrams: serverBrain.ngrams,
      trigrams: serverBrain.trigrams,
      dictionary: serverBrain.dictionary,
      synonyms: serverBrain.synonyms || {},
      knowledge: serverBrain.knowledge,
      updatedAt: serverBrain.updatedAt
    }
  });
});
app.post("/api/brain/hf-sync", async (req, res) => {
  const admin = await requireAdmin(req, res);
  if (!admin) return;
  const body = req.body;
  const result = await commitServerBrainToHuggingFace(body?.reason || "manual_admin_commit", {
    repoId: typeof body?.repoId === "string" ? body.repoId : void 0,
    fullWeightsJson: typeof body?.fullWeightsJson === "string" && body.fullWeightsJson.length <= 15e6 ? body.fullWeightsJson : void 0,
    int8PackageJson: typeof body?.int8PackageJson === "string" && body.int8PackageJson.length <= 15e6 ? body.int8PackageJson : void 0
  });
  if (!result.ok) {
    res.status(hfSyncState.lastStatus === "unconfigured" ? 400 : 502).json({
      ok: false,
      error: result.error,
      huggingFace: getHfPublicStatus()
    });
    return;
  }
  res.json({ ok: true, commitUrl: result.commitUrl, huggingFace: getHfPublicStatus() });
});
app.post("/api/brain/pictures-sync", async (req, res) => {
  const admin = await requireAdmin(req, res);
  if (!admin) return;
  const body = req.body;
  if (!body || !Array.isArray(body.pictures)) {
    res.status(400).json({ error: "Invalid pictures sync payload." });
    return;
  }
  serverPictures = body.pictures.slice(0, 100).map((p, idx) => ({
    id: String(p.id || `pic_${idx}`).slice(0, 128),
    title: String(p.title || "Untitled").slice(0, 120),
    tags: String(p.tags || "").slice(0, 500),
    svg: serverSanitizeSvg(String(p.svg || "")).slice(0, 25e4),
    css: String(p.css || "").slice(0, 35e4),
    description: String(p.description || "").slice(0, 400)
  })).filter((p) => p.svg.includes("<svg"));
  serverPicturesFetchedAt = Date.now();
  scheduleHuggingFaceSync("pictures_update", 5e3);
  res.json({ ok: true, count: serverPictures.length });
});
app.post("/api/brain/dictionary-sync", async (req, res) => {
  const admin = await requireAdmin(req, res);
  if (!admin) return;
  await ensureServerBrain();
  const body = req.body;
  if (!body || !body.entries || typeof body.entries !== "object") {
    res.status(400).json({ error: "Invalid dictionary payload." });
    return;
  }
  const sourceDict = body.replace ? body.entries : { ...serverBrain?.dictionary || {}, ...body.entries };
  const merged = sanitizeDictionaryPayload(sourceDict, 320);
  let synonymCount = serverBrain?.synonyms ? Object.keys(serverBrain.synonyms).length : 0;
  if (body.synonyms && typeof body.synonyms === "object") {
    const cleanSyn = {};
    for (const [k, list] of Object.entries(body.synonyms).slice(0, 120)) {
      const key = String(k).toLowerCase().replace(/[^a-z0-9_-]/g, "").slice(0, 32);
      if (!key || !Array.isArray(list)) continue;
      const alts = Array.from(
        new Set(
          list.map((item) => String(item).toLowerCase().replace(/[^a-z0-9_-]/g, "").slice(0, 32)).filter((item) => item && item !== key)
        )
      ).slice(0, 12);
      if (alts.length > 0) cleanSyn[key] = alts;
    }
    if (serverBrain) {
      serverBrain.synonyms = cleanSyn;
    }
    synonymCount = Object.keys(cleanSyn).length;
  }
  if (serverBrain) {
    serverBrain.dictionary = merged;
    serverBrain.updatedAt = Date.now();
    latestFullWeightsOverride = null;
    scheduleHuggingFaceSync("dictionary_update", 3e3);
  }
  res.json({ ok: true, dictionaryCount: Object.keys(merged).length, synonymCount });
});
app.post("/api/brain/web-hits/decision", async (req, res) => {
  const admin = await requireAdmin(req, res);
  if (!admin) return;
  const parsed = z.object({ id: z.string().min(1).max(120), decision: z.enum(["approve", "reject"]) }).safeParse(req.body);
  if (!parsed.success) {
    res.status(400).json({ error: "Invalid web hit decision payload." });
    return;
  }
  const idx = pendingWebHits.findIndex((h) => h.id === parsed.data.id);
  if (idx === -1) {
    res.status(404).json({ error: "Web hit not found or already reviewed." });
    return;
  }
  const [hit] = pendingWebHits.splice(idx, 1);
  if (parsed.data.decision === "approve" && serverBrain) {
    serverBrain.knowledge.unshift({
      intent: "web_verified",
      prompt: hit.query,
      response: `${hit.snippet}

Source: ${hit.title} (${hit.url})`
    });
    if (serverBrain.knowledge.length > 350) {
      serverBrain.knowledge = serverBrain.knowledge.slice(0, 350);
    }
    serverBrain.updatedAt = Date.now();
    latestFullWeightsOverride = null;
    scheduleHuggingFaceSync("approved_web_hit", 4e3);
  } else if (parsed.data.decision === "reject") {
    dismissedWebHitUrls.add(hit.url);
    if (dismissedWebHitUrls.size > 120) {
      const oldest = dismissedWebHitUrls.values().next().value;
      if (oldest) dismissedWebHitUrls.delete(oldest);
    }
  }
  res.json({
    ok: true,
    decision: parsed.data.decision,
    hit,
    pendingWebHits
  });
});
app.get("/api/brain/status", async (req, res) => {
  const [user] = await Promise.all([
    verifyFirebaseIdToken(req),
    ensureServerBrain(),
    ensureServerPictures()
  ]);
  const admin = isAdminUser(user);
  res.json({
    deployed: Boolean(serverBrain),
    version: serverBrain?.version || null,
    knowledgeCount: serverBrain?.knowledge.length || 0,
    pictureCount: serverPictures.length,
    pendingInsightCount: consolidationState.pendingInsights.length,
    consolidation: serializeConsolidationState(admin),
    ...admin ? { memory: computeServerMemoryStats(), pendingWebHits, huggingFace: getHfPublicStatus() } : {}
  });
});
app.post("/api/brain/optimize", async (req, res) => {
  const admin = await requireAdmin(req, res);
  if (!admin) return;
  await Promise.all([ensureServerBrain(), ensureServerPictures()]);
  if (!serverBrain) {
    res.status(409).json({ error: "No published brain loaded to optimize yet." });
    return;
  }
  const beforeBytes = Buffer.byteLength(JSON.stringify(serverBrain), "utf8");
  serverBrain.vocab = Array.isArray(serverBrain.vocab) ? serverBrain.vocab.slice(0, 1200) : [];
  serverBrain.ngrams = pruneServerNgramTable(serverBrain.ngrams, 900, 5);
  serverBrain.trigrams = pruneServerNgramTable(serverBrain.trigrams, 750, 5);
  serverBrain.dictionary = sanitizeDictionaryPayload(serverBrain.dictionary, 140);
  serverBrain.updatedAt = Date.now();
  const afterBytes = Buffer.byteLength(JSON.stringify(serverBrain), "utf8");
  if (typeof globalThis.gc === "function") {
    try {
      globalThis.gc();
    } catch {
    }
  }
  res.json({
    ok: true,
    beforeBytes,
    afterBytes,
    savedBytes: Math.max(0, beforeBytes - afterBytes),
    memory: computeServerMemoryStats()
  });
  latestFullWeightsOverride = null;
  scheduleHuggingFaceSync("memory_optimization", 4e3);
});
app.post("/api/brain/consolidate", async (req, res) => {
  const admin = await requireAdmin(req, res);
  if (!admin) return;
  await Promise.all([ensureServerBrain(), ensureServerPictures()]);
  if (!serverBrain || serverBrain.knowledge.length < 2) {
    res.status(409).json({ error: "No published brain loaded to consolidate yet." });
    return;
  }
  const waitMs = CONSOLIDATION_COOLDOWN_MS - (Date.now() - consolidationState.lastRunAt);
  if (consolidationState.lastRunAt > 0 && waitMs > 0) {
    res.status(429).json({
      error: `Consolidation cooldown active. Retry in ${Math.ceil(waitMs / 1e3)}s.`,
      consolidation: serializeConsolidationState(true)
    });
    return;
  }
  const result = runServerConsolidation(3);
  res.json({
    ok: true,
    result,
    consolidation: serializeConsolidationState(true),
    memory: computeServerMemoryStats()
  });
});
var InsightDecisionSchema = z.object({
  id: z.string().min(3).max(64),
  decision: z.enum(["approve", "reject"])
});
app.post("/api/brain/consolidate/decision", async (req, res) => {
  const admin = await requireAdmin(req, res);
  if (!admin) return;
  const parsed = InsightDecisionSchema.safeParse(req.body);
  if (!parsed.success) {
    res.status(400).json({ error: "Invalid insight decision payload." });
    return;
  }
  const idx = consolidationState.pendingInsights.findIndex((p) => p.id === parsed.data.id);
  if (idx === -1) {
    res.status(404).json({ error: "Pending insight not found or already reviewed." });
    return;
  }
  const [insight] = consolidationState.pendingInsights.splice(idx, 1);
  if (parsed.data.decision === "approve") {
    if (serverBrain) {
      const exists = serverBrain.knowledge.some(
        (k) => k.prompt.toLowerCase().trim() === insight.prompt.toLowerCase().trim()
      );
      if (!exists) {
        serverBrain.knowledge.push({
          intent: insight.modality === "image" ? "visual_reflection" : "self_reflection",
          prompt: insight.prompt,
          response: insight.response
        });
        if (serverBrain.knowledge.length > 380) {
          serverBrain.knowledge = serverBrain.knowledge.slice(-380);
        }
        serverBrain.updatedAt = Date.now();
      }
    }
    consolidationState.totalApproved += 1;
    consolidationState.recentInsights = [
      `Approved ${insight.label}`,
      ...consolidationState.recentInsights
    ].slice(0, 10);
    latestFullWeightsOverride = null;
    scheduleHuggingFaceSync("approved_consolidation_insight", 4e3);
  } else {
    consolidationState.dismissedPrompts.add(insight.prompt.toLowerCase().trim());
    if (consolidationState.dismissedPrompts.size > MAX_DISMISSED_PROMPTS) {
      const oldest = consolidationState.dismissedPrompts.values().next().value;
      if (oldest !== void 0) consolidationState.dismissedPrompts.delete(oldest);
    }
  }
  res.json({
    ok: true,
    decision: parsed.data.decision,
    insight,
    knowledgeCount: serverBrain?.knowledge.length || 0,
    consolidation: serializeConsolidationState(true)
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
function stripHtmlTags(raw) {
  return raw.replace(/<[^>]+>/g, "").replace(/&quot;/g, '"').replace(/&#039;/g, "'").replace(/&amp;/g, "&").replace(/&lt;/g, "<").replace(/&gt;/g, ">").replace(/\s+/g, " ").trim();
}
var MAX_PENDING_WEB_HITS = 30;
var pendingWebHits = [];
var dismissedWebHitUrls = /* @__PURE__ */ new Set();
function queueWebHitForReview(hit) {
  if (!hit.snippet || hit.snippet.length < 40) return;
  if (dismissedWebHitUrls.has(hit.url)) return;
  if (pendingWebHits.some((h) => h.url === hit.url)) return;
  pendingWebHits.unshift({
    ...hit,
    id: `web_${Date.now()}_${Math.random().toString(36).slice(2, 7)}`,
    createdAt: Date.now()
  });
  if (pendingWebHits.length > MAX_PENDING_WEB_HITS) {
    pendingWebHits.length = MAX_PENDING_WEB_HITS;
  }
}
function expandSearchQueries(raw) {
  const clean = raw.trim().replace(/[?!.]+$/g, "").slice(0, 200);
  if (!clean) return [];
  const core = clean.replace(
    /^(?:what is|what are|who is|who was|tell me about|explain|define|can you explain|search for|look up|find info about|how does|how do|why is)\s+/i,
    ""
  ).replace(/\b(?:work|mean|exactly|please|simply|in detail)\b/gi, "").replace(/\s+/g, " ").trim();
  const out = [clean];
  if (core && core.length >= 2 && core.toLowerCase() !== clean.toLowerCase()) {
    out.push(core);
  }
  return out;
}
async function runNativeWebSearch(query) {
  const expanded = expandSearchQueries(query);
  if (expanded.length === 0) return { snippets: [], citations: [] };
  const primaryQuery = expanded[expanded.length - 1];
  const snippets = [];
  const citations = [];
  const seenUrls = /* @__PURE__ */ new Set();
  const pushResult = (title, snippet, url, source) => {
    if (!url || !/^https:\/\//i.test(url) || seenUrls.has(url) || citations.length >= 5) return;
    seenUrls.add(url);
    const cleanTitle = stripHtmlTags(title).slice(0, 120) || url;
    const cleanSnippet = stripHtmlTags(snippet).slice(0, 280);
    if (cleanSnippet) {
      snippets.push(`- **${cleanTitle}**: ${cleanSnippet}`);
      if (citations.length < 2) {
        queueWebHitForReview({
          query: primaryQuery,
          title: cleanTitle,
          snippet: cleanSnippet,
          url,
          source
        });
      }
    }
    citations.push({ title: cleanTitle, url });
  };
  const fetchJsonWithTimeout = async (url, timeoutMs = 5e3) => {
    const controller = new AbortController();
    const timer = setTimeout(() => controller.abort(), timeoutMs);
    try {
      const resp = await fetch(url, {
        signal: controller.signal,
        headers: {
          Accept: "application/json",
          "User-Agent": "ria-cloud-brain/1.0 (native-search)"
        }
      });
      if (!resp.ok) return null;
      return await resp.json();
    } catch {
      return null;
    } finally {
      clearTimeout(timer);
    }
  };
  const fetches = [];
  for (const q of expanded) {
    const ddgUrl = `https://api.duckduckgo.com/?q=${encodeURIComponent(q)}&format=json&no_html=1&skip_disambig=1`;
    const wikiUrl = `https://en.wikipedia.org/w/api.php?action=query&list=search&srsearch=${encodeURIComponent(q)}&srlimit=3&utf8=&format=json&origin=*`;
    fetches.push(fetchJsonWithTimeout(ddgUrl).then((data) => ({ kind: "ddg", data })));
    fetches.push(fetchJsonWithTimeout(wikiUrl).then((data) => ({ kind: "wiki", data })));
  }
  const results = await Promise.all(fetches);
  for (const r of results) {
    if (r.kind !== "ddg" || !r.data) continue;
    const ddgData = r.data;
    const heading = typeof ddgData.Heading === "string" ? ddgData.Heading : "";
    const abstractText = typeof ddgData.AbstractText === "string" ? ddgData.AbstractText : "";
    const abstractUrl = typeof ddgData.AbstractURL === "string" ? ddgData.AbstractURL : "";
    if (abstractText && abstractUrl) {
      pushResult(heading || primaryQuery, abstractText, abstractUrl, "duckduckgo");
    }
    const related = Array.isArray(ddgData.RelatedTopics) ? ddgData.RelatedTopics : [];
    for (const item of related) {
      if (citations.length >= 5) break;
      if (!item || typeof item !== "object") continue;
      const obj = item;
      if (typeof obj.Text === "string" && typeof obj.FirstURL === "string") {
        const titlePart = obj.Text.split(" - ")[0] || obj.Text.slice(0, 60);
        pushResult(titlePart, obj.Text, obj.FirstURL, "duckduckgo");
      }
    }
  }
  for (const r of results) {
    if (r.kind !== "wiki" || !r.data || citations.length >= 5) continue;
    const queryObj = r.data.query;
    const searchItems = Array.isArray(queryObj?.search) ? queryObj.search : [];
    for (const item of searchItems) {
      if (citations.length >= 5) break;
      if (!item || typeof item !== "object") continue;
      const rec = item;
      if (typeof rec.title === "string") {
        const url = `https://en.wikipedia.org/wiki/${encodeURIComponent(rec.title.replace(/ /g, "_"))}`;
        pushResult(rec.title, typeof rec.snippet === "string" ? rec.snippet : "", url, "wikipedia");
      }
    }
  }
  return { snippets, citations };
}
var BrainChatSchema = z.object({
  message: z.string().min(1).max(2e4),
  thinkingLevel: z.enum(["minimal", "low", "medium", "high"]).optional(),
  temperature: z.number().min(0.05).max(1.5).optional(),
  webSearch: z.boolean().optional(),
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
  stream: z.boolean().optional(),
  attachments: z.array(
    z.object({
      name: z.string().max(200),
      mimeType: z.string().max(120),
      size: z.number().max(2e7).optional(),
      textContent: z.string().max(4e4).optional(),
      imageAnalysis: z.any().optional()
    })
  ).max(5).optional()
});
async function sendBrainChatPayload(res, wantStream, payload) {
  if (!wantStream) {
    res.json(payload);
    return;
  }
  res.setHeader("Content-Type", "text/event-stream; charset=utf-8");
  res.setHeader("Cache-Control", "no-cache, no-transform");
  res.setHeader("Connection", "keep-alive");
  res.setHeader("X-Accel-Buffering", "no");
  res.flushHeaders?.();
  const text = payload.text || "";
  const pieces = text.match(/\S+\s*|\n+/g) || [text];
  const chunkSize = pieces.length > 160 ? 5 : pieces.length > 60 ? 3 : 2;
  let closed = false;
  res.on("close", () => {
    closed = true;
  });
  for (let i = 0; i < pieces.length; i += chunkSize) {
    if (closed) return;
    const chunk = pieces.slice(i, i + chunkSize).join("");
    res.write(`data: ${JSON.stringify({ type: "delta", text: chunk })}

`);
    if (i + chunkSize < pieces.length) {
      await new Promise((resolve) => setTimeout(resolve, 16));
    }
  }
  if (!closed) {
    res.write(`data: ${JSON.stringify({ type: "done", ...payload })}

`);
    res.end();
  }
}
app.post("/api/brain/chat", async (req, res) => {
  const parsed = BrainChatSchema.safeParse(req.body);
  if (!parsed.success) {
    res.status(400).json({ error: "Invalid cloud brain request payload." });
    return;
  }
  const wantStream = parsed.data.stream === true;
  const startedAt = Date.now();
  await ensureServerBrain();
  if (understandPrompt(parsed.data.message).intentType === "visual_gen") {
    await ensureServerPictures();
  }
  const { message, history = [], memories = [], attachments = [], thinkingLevel = "medium", webSearch = false } = parsed.data;
  const temperature = parsed.data.temperature ?? thinkingToTemperature(thinkingLevel);
  const chatHistory = history.map((h) => ({ role: h.role, content: h.content }));
  const modelName = serverBrain ? `ria-core-v${serverBrain.version}` : "ria-core-cloud";
  const understanding = understandPrompt(message);
  const thoughts = [
    `Cloud Brain: ${modelName} \xB7 Intent: ${understanding.intentType} \xB7 Temp: ${temperature.toFixed(2)} (${thinkingLevel})${webSearch ? " \xB7 Web Search: on" : ""}`
  ];
  const strippedMath = message.replace(/^(?:what is|calculate|compute|solve|=)\s+/i, "").replace(/\?$/, "").trim();
  const mathVal = serverSafeEvalArithmetic(strippedMath);
  if (mathVal !== null) {
    const text2 = `**Result:** \`${mathVal}\`

Computed natively by ria Cloud Brain from \`${strippedMath}\`.`;
    const input2 = estimateTokens(message);
    const output2 = estimateTokens(text2);
    thoughts.push(`Evaluated arithmetic: ${strippedMath} = ${mathVal}`);
    await sendBrainChatPayload(res, wantStream, {
      text: text2,
      model: modelName,
      thinkingSummary: thoughts.join("\n"),
      confidence: 1,
      isUnknown: false,
      strategy: "exact_match",
      generatedFiles: [],
      tokens: { input: input2, output: output2, thinking: 8, total: input2 + output2 + 8 },
      latencyMs: Math.max(1, Date.now() - startedAt)
    });
    return;
  }
  const parts = [];
  const generatedFiles = [];
  if (attachments.length > 0) {
    thoughts.push(`Analyzed ${attachments.length} attachment(s) on Cloud Brain.`);
    const notes = attachments.map((a) => {
      const ia = a.imageAnalysis;
      if (ia && ia.dominantColors) {
        const swatches = ia.dominantColors.slice(0, 4).map((c) => `${c.name} (\`${c.hex}\`, ${c.share}%)`).join(", ");
        return `- **${a.name}** \u2014 ${ia.orientation} ${ia.isSvg ? "vector SVG" : "image"}, **${ia.width}\xD7${ia.height}px** (${ia.aspectRatio})
  Tone: ${ia.brightnessLabel} (${Math.round(ia.brightness * 100)}% luminance), ${ia.detailDensity} detail
  Palette: ${swatches}`;
      }
      if (a.textContent) {
        const fa = analyzeFileContent(a.name, a.textContent, a.mimeType);
        return `- **${a.name}** \u2014 ${fa.summary}${fa.details.length ? `
  ${fa.details.join("\n  ")}` : ""}`;
      }
      return `- **${a.name}** (${a.mimeType}, ${((a.size || 0) / 1024).toFixed(1)} KB)`;
    });
    parts.push(`### File & Image Understanding
${notes.join("\n")}`);
  }
  for (const a of attachments) {
    if (a.textContent) {
      const edited = editAttachedFile(
        message,
        { name: a.name, mimeType: a.mimeType, content: a.textContent },
        serverBrain
      );
      if (edited) {
        generatedFiles.push({
          id: `file_${Date.now()}_${generatedFiles.length}`,
          name: edited.name,
          mimeType: edited.mimeType,
          content: edited.content,
          createdAt: Date.now()
        });
        parts.push(`${edited.summary} Use the download or preview button below.`);
        thoughts.push(`Edited attached file "${a.name}" -> "${edited.name}".`);
        break;
      }
    }
  }
  if (generatedFiles.length === 0 && understanding.intentType === "file_gen") {
    const created = synthesizeCreativeFile(message, serverBrain);
    generatedFiles.push({
      id: `file_${Date.now()}`,
      name: created.name,
      mimeType: created.mimeType,
      content: created.content,
      createdAt: Date.now()
    });
    parts.push(`Created **${created.name}** tailored to your prompt. Use the download or preview button below.`);
    thoughts.push(`Synthesized downloadable file "${created.name}".`);
  }
  let visualSvg;
  if (understanding.intentType === "visual_gen") {
    const matched = serverMatchPicture(message);
    if (matched) {
      visualSvg = {
        title: matched.title,
        svg: matched.svg,
        description: matched.description || `Matched trained picture (${matched.tags || matched.title}).`,
        css: matched.css || void 0
      };
      thoughts.push(`Matched trained picture "${matched.title}" from Cloud Brain picture collection.`);
      parts.push(`Here is the trained visual **${matched.title}**. Download it as SVG, PNG, or copy its CSS below.`);
    } else {
      const created = synthesizeCreativeSvg(message, { learnedWords: serverBrain?.vocab });
      visualSvg = { title: created.title, svg: serverSanitizeSvg(created.svg), description: created.description };
      thoughts.push("Composed new SVG visual creatively from prompt.");
      parts.push(`Created visual **${created.title}**. Download it as SVG or PNG below.`);
    }
  }
  const webSearchPromise = webSearch && generatedFiles.length === 0 && !visualSvg ? runNativeWebSearch(message) : Promise.resolve({ snippets: [], citations: [] });
  if (!webSearch && attachments.length === 0 && generatedFiles.length === 0 && !visualSvg) {
    const multiTurn = resolveMultiTurnResponse(message, chatHistory);
    if (multiTurn) {
      thoughts.push(multiTurn.reason);
      const input2 = estimateTokens(message + chatHistory.slice(-6).map((h) => h.content).join(" "));
      const output2 = estimateTokens(multiTurn.reply);
      const thinking2 = estimateTokens(thoughts.join(" "));
      await sendBrainChatPayload(res, wantStream, {
        text: multiTurn.reply,
        model: modelName,
        thinkingSummary: thoughts.join("\n"),
        confidence: multiTurn.confidence,
        isUnknown: false,
        strategy: "exact_match",
        generatedFiles: [],
        tokens: { input: input2, output: output2, thinking: thinking2, total: input2 + output2 + thinking2 },
        latencyMs: Math.max(1, Date.now() - startedAt)
      });
      return;
    }
  }
  let confidence = 0.85;
  let isUnknown = false;
  let strategy = "exact_match";
  let citations = [];
  if (!visualSvg && generatedFiles.length === 0) {
    const contextualQuery = buildContextualQuery(message, chatHistory);
    const bestMem = memories.map((m) => ({ m, score: scoreLocalTokens(contextualQuery, `${m.title} ${m.content}`) })).sort((a, b) => b.score - a.score)[0];
    const rankedKnow = serverBrain ? serverBrain.knowledge.map((k) => ({ item: k, score: scoreLocalTokens(contextualQuery, `${k.prompt} ${k.intent} ${k.response.slice(0, 220)}`) })).sort((a, b) => b.score - a.score) : [];
    if (bestMem && bestMem.score >= 0.3 && (!rankedKnow[0] || bestMem.score >= rankedKnow[0].score)) {
      thoughts.push(`Matched user memory "${bestMem.m.title}" (score ${bestMem.score.toFixed(2)}).`);
      parts.push(`${bestMem.m.content}

*Retrieved from your memory (${bestMem.m.title}).*`);
      confidence = Math.min(0.95, bestMem.score + 0.15);
    } else if (attachments.length === 0) {
      const creative = synthesizeIntelligentResponse({
        prompt: message,
        understanding,
        brain: serverBrain,
        rankedKnowledge: rankedKnow,
        thinkingLevel,
        temperature
      });
      thoughts.push(...creative.reasoningSteps);
      parts.push(creative.text);
      confidence = creative.confidence;
      isUnknown = creative.isUnknown;
      strategy = creative.strategy;
    }
    if (webSearch) {
      const webResults = await webSearchPromise;
      if (webResults.snippets.length > 0) {
        citations = webResults.citations;
        thoughts.push(`Native web search retrieved ${webResults.citations.length} source(s) via DuckDuckGo/Wikipedia.`);
        const findingsBlock = `### Live Web Findings
${webResults.snippets.join("\n")}`;
        if (isUnknown) {
          parts.length = 0;
          parts.push(
            `${findingsBlock}

*Searched live with ria's native web lookup (DuckDuckGo & Wikipedia). Sources are linked below.*`
          );
          confidence = 0.78;
          isUnknown = false;
          strategy = "web_search";
        } else {
          parts.push(findingsBlock);
        }
      } else {
        thoughts.push("Native web search returned no instant matches for this query.");
        parts.push("*Live web search checked DuckDuckGo and Wikipedia but found no direct summary for this query.*");
      }
    }
  }
  const text = parts.join("\n\n");
  const input = estimateTokens(message + chatHistory.slice(-4).map((h) => h.content).join(" "));
  const output = estimateTokens(text);
  const thinking = estimateTokens(thoughts.join(" "));
  await sendBrainChatPayload(res, wantStream, {
    text,
    model: modelName,
    thinkingSummary: thoughts.join("\n"),
    confidence,
    isUnknown,
    strategy,
    citations,
    generatedFiles,
    visualSvg,
    tokens: { input, output, thinking, total: input + output + thinking },
    latencyMs: Math.max(1, Date.now() - startedAt)
  });
});
app.use("/api/v1", (req, res, next) => {
  res.setHeader("Access-Control-Allow-Origin", "*");
  res.setHeader("Access-Control-Allow-Headers", "Content-Type, Authorization, X-Requested-With");
  res.setHeader("Access-Control-Allow-Methods", "GET, POST, OPTIONS");
  if (req.method === "OPTIONS") {
    res.status(204).end();
    return;
  }
  next();
});
function getAvailableV1Models() {
  const created = Math.floor(Date.now() / 1e3);
  const models = [
    { id: "ria-core", object: "model", created, owned_by: "ria" },
    { id: "ria-1-fast", object: "model", created, owned_by: "ria" },
    { id: "ria-1-lite", object: "model", created, owned_by: "ria" }
  ];
  if (serverBrain?.version) {
    models.push({ id: `ria-core-v${serverBrain.version}`, object: "model", created, owned_by: "ria" });
  }
  return models;
}
app.get("/api/v1/models", (_req, res) => {
  res.json({
    object: "list",
    data: getAvailableV1Models()
  });
});
app.get("/api/v1/models/:model", (req, res) => {
  const requested = String(req.params.model || "");
  const found = getAvailableV1Models().find((m) => m.id === requested);
  if (!found) {
    res.status(404).json({ error: { message: `Model "${requested}" not found.`, type: "invalid_request_error" } });
    return;
  }
  res.json(found);
});
var V1ContentPartSchema = z.union([
  z.string(),
  z.array(
    z.object({
      type: z.string(),
      text: z.string().optional()
    })
  )
]);
var V1ChatSchema = z.object({
  model: z.string().default("ria-core"),
  messages: z.array(
    z.object({
      role: z.enum(["system", "user", "assistant", "developer", "tool"]),
      content: V1ContentPartSchema.nullable().optional()
    })
  ).min(1).max(60),
  stream: z.boolean().optional(),
  temperature: z.number().min(0).max(2).optional(),
  thinking_level: z.enum(["minimal", "low", "medium", "high"]).optional(),
  web_search: z.boolean().optional()
}).passthrough();
function extractMessageText(content) {
  if (typeof content === "string") return content;
  if (Array.isArray(content)) {
    return content.filter((p) => p && typeof p.text === "string").map((p) => p.text).join("\n");
  }
  return "";
}
function sendOpenAiCompletion(res, opts) {
  const created = Math.floor(Date.now() / 1e3);
  if (opts.stream) {
    res.setHeader("Content-Type", "text/event-stream; charset=utf-8");
    res.setHeader("Cache-Control", "no-cache, no-transform");
    res.setHeader("Connection", "keep-alive");
    const chunk1 = {
      id: opts.id,
      object: "chat.completion.chunk",
      created,
      model: opts.model,
      choices: [{ index: 0, delta: { role: "assistant", content: opts.content }, finish_reason: null }]
    };
    const chunk2 = {
      id: opts.id,
      object: "chat.completion.chunk",
      created,
      model: opts.model,
      choices: [{ index: 0, delta: {}, finish_reason: "stop" }]
    };
    res.write(`data: ${JSON.stringify(chunk1)}

`);
    res.write(`data: ${JSON.stringify(chunk2)}

`);
    res.write("data: [DONE]\n\n");
    res.end();
    return;
  }
  res.json({
    id: opts.id,
    object: "chat.completion",
    created,
    model: opts.model,
    choices: [{ index: 0, message: { role: "assistant", content: opts.content }, finish_reason: "stop" }],
    usage: {
      prompt_tokens: opts.promptTokens,
      completion_tokens: opts.outputTokens,
      total_tokens: opts.promptTokens + opts.outputTokens
    },
    ria_meta: opts.riaMeta
  });
}
app.post("/api/v1/chat/completions", async (req, res) => {
  const authHeader = req.headers.authorization || "";
  if (!authHeader.startsWith("Bearer ria_live_")) {
    res.status(401).json({ error: { message: "Missing or invalid Bearer API key. Expected format: Bearer ria_live_...", type: "auth_error" } });
    return;
  }
  const rawKey = authHeader.slice("Bearer ".length).trim();
  const keyHash = sha256Hex(rawKey);
  let reg = apiKeyRegistry.get(keyHash);
  const nowMs = Date.now();
  const negHit = negativeKeyCache.get(keyHash);
  const cacheFresh = Boolean(reg && nowMs - reg.cachedAt < KEY_CACHE_TTL_MS);
  if (!cacheFresh && !(negHit && nowMs - negHit < NEG_KEY_CACHE_TTL_MS)) {
    const firestoreLookup = await verifyApiKeyInFirestore(keyHash);
    if (firestoreLookup) {
      evictOldestIfNeeded(apiKeyRegistry, MAX_KEY_CACHE);
      reg = {
        ...firestoreLookup,
        requestTimestamps: reg?.requestTimestamps ?? [],
        tokenBuckets: reg?.tokenBuckets ?? []
      };
      apiKeyRegistry.set(keyHash, reg);
    } else if (!reg) {
      const envMatch = getEnvKeyHashes().some((h) => matchesHashTimingSafe(keyHash, h));
      if (envMatch) {
        evictOldestIfNeeded(apiKeyRegistry, MAX_KEY_CACHE);
        reg = {
          keyHash,
          keyPrefix: rawKey.slice(0, 16),
          ownerId: "env",
          rpmLimit: 120,
          tpmLimit: 24e4,
          dailyTokenLimit: 1e7,
          status: "active",
          requestTimestamps: [],
          tokenBuckets: [],
          cachedAt: nowMs
        };
        apiKeyRegistry.set(keyHash, reg);
      }
    }
  }
  if (!reg) {
    res.status(401).json({ error: { message: "Invalid or unrecognized API key. Generate a key in ria under API & Sandbox and try again.", type: "auth_error" } });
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
  const normalizedMessages = parsed.data.messages.map((m) => ({
    role: m.role === "developer" ? "system" : m.role === "tool" ? "user" : m.role,
    content: extractMessageText(m.content)
  }));
  const promptText = normalizedMessages.map((m) => m.content).join("\n");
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
  const reqId = `chatcmpl_${crypto.randomBytes(8).toString("hex")}`;
  const modelName = parsed.data.model || "ria-core";
  if (modelName === "ria-core" || modelName.startsWith("ria-core")) {
    await ensureServerBrain();
    const lastUserIdx = [...normalizedMessages].map((m) => m.role).lastIndexOf("user");
    const lastUser = lastUserIdx >= 0 ? normalizedMessages[lastUserIdx].content : "";
    const historyTurns = normalizedMessages.slice(0, Math.max(0, lastUserIdx)).filter((m) => m.role !== "system");
    const multiTurn = resolveMultiTurnResponse(lastUser, historyTurns);
    let content = "";
    if (multiTurn) {
      content = multiTurn.reply;
    } else {
      const understanding = understandPrompt(lastUser);
      const contextual = buildContextualQuery(lastUser, historyTurns);
      const ranked = serverBrain ? serverBrain.knowledge.map((k) => ({ item: k, score: scoreLocalTokens(contextual, `${k.prompt} ${k.intent} ${k.response.slice(0, 220)}`) })).sort((a, b) => b.score - a.score) : [];
      const creative = synthesizeIntelligentResponse({
        prompt: lastUser,
        understanding,
        brain: serverBrain,
        rankedKnowledge: ranked,
        thinkingLevel: parsed.data.thinking_level || "medium",
        temperature: parsed.data.temperature
      });
      content = creative.text;
    }
    const outputTokens = estimateTokens(content);
    const latencyMs = Math.max(1, Date.now() - startedAt);
    const upstreamLabel = serverBrain ? `ria-core-v${serverBrain.version}` : "ria-core-untrained";
    const costUsd = Number((estPrompt / 1e6 * 0.08 + outputTokens / 1e6 * 0.16).toFixed(6));
    if (reg.ownerId !== "env") {
      void recordApiKeyUsageInFirestore({
        keyHash,
        promptTokens: estPrompt,
        outputTokens,
        model: upstreamLabel,
        latencyMs
      });
    }
    sendOpenAiCompletion(res, {
      id: reqId,
      model: modelName,
      content,
      stream: parsed.data.stream,
      promptTokens: estPrompt,
      outputTokens,
      riaMeta: {
        key_prefix: reg.keyPrefix,
        upstream_model: upstreamLabel,
        latency_ms: latencyMs,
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
  const upstreamModel = modelName === "ria-1-lite" ? "gemini-3.5-flash-lite" : "gemini-helium";
  const systemMsg = normalizedMessages.find((m) => m.role === "system")?.content;
  const nonSystem = normalizedMessages.filter((m) => m.role !== "system");
  const inputSteps = nonSystem.map((m) => ({
    type: m.role === "user" ? "user_input" : "model_output",
    content: [{ type: "text", text: m.content || " " }]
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
    const interaction = await getAiClient().interactions.create(payload);
    const content = interaction.output_text || "";
    const latencyMs = Math.max(1, Date.now() - startedAt);
    const outputTokens = estimateTokens(content);
    const costUsd = calcCost(upstreamModel, estPrompt, outputTokens, 0);
    if (reg.ownerId !== "env") {
      void recordApiKeyUsageInFirestore({
        keyHash,
        promptTokens: estPrompt,
        outputTokens,
        model: upstreamModel,
        latencyMs
      });
    }
    sendOpenAiCompletion(res, {
      id: reqId,
      model: modelName,
      content,
      stream: parsed.data.stream,
      promptTokens: estPrompt,
      outputTokens,
      riaMeta: {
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
  const authed = await verifyFirebaseIdToken(req);
  if (!authed) {
    res.status(401).json({ error: "Please sign in before starting Paystack checkout." });
    return;
  }
  const parsed = PaystackInitSchema.safeParse(req.body);
  if (!parsed.success) {
    res.status(400).json({ error: "Invalid Paystack checkout payload." });
    return;
  }
  const reference = parsed.data.reference || `ria_${Date.now()}_${crypto.randomBytes(4).toString("hex")}`;
  const secretKey = process.env.PAYSTACK_SECRET_KEY;
  const publicKey = process.env.PAYSTACK_PUBLIC_KEY || "pk_live_744b0fe25fa9ba815187b596d19376cba7a9d3f0";
  if (!secretKey) {
    res.json({
      configured: false,
      publicKey,
      reference,
      amountNgn: parsed.data.amountNgn,
      message: "PAYSTACK_SECRET_KEY is not configured in server secrets. Transaction recorded as pending checkout."
    });
    return;
  }
  const originHeader = String(req.headers.origin || "").trim();
  const safeCallback = /^https?:\/\//i.test(originHeader) && originHeader.length <= 200 ? `${originHeader.replace(/\/$/, "")}/` : process.env.APP_URL ? `${process.env.APP_URL.replace(/\/$/, "")}/` : void 0;
  try {
    const response = await fetch("https://api.paystack.co/transaction/initialize", {
      method: "POST",
      signal: AbortSignal.timeout(UPSTREAM_TIMEOUT_MS),
      headers: {
        Authorization: `Bearer ${secretKey}`,
        "Content-Type": "application/json"
      },
      body: JSON.stringify({
        email: authed.email || parsed.data.email,
        amount: Math.round(parsed.data.amountNgn * 100),
        // Paystack expects kobo
        currency: "NGN",
        reference,
        ...safeCallback ? { callback_url: safeCallback } : {},
        metadata: {
          uid: authed.uid,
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
      publicKey,
      reference: data.data?.reference || reference,
      authorization_url: data.data?.authorization_url,
      access_code: data.data?.access_code
    });
  } catch (err) {
    res.status(500).json({ error: err instanceof Error ? err.message : "Paystack request failed." });
  }
});
app.get("/api/paystack/verify/:reference", async (req, res) => {
  const authed = await verifyFirebaseIdToken(req);
  if (!authed) {
    res.status(401).json({ error: "Please sign in before verifying a payment." });
    return;
  }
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
      signal: AbortSignal.timeout(UPSTREAM_TIMEOUT_MS),
      headers: { Authorization: `Bearer ${secretKey}` }
    });
    const data = await response.json();
    const txData = data.data;
    if (txData?.metadata?.uid && txData.metadata.uid !== authed.uid) {
      res.status(403).json({ error: "This transaction belongs to a different account." });
      return;
    }
    const txStatus = txData?.status;
    const isVerified = txStatus === "success" && (!txData?.currency || txData.currency === "NGN");
    res.json({
      configured: true,
      verified: isVerified,
      status: isVerified ? "success" : txStatus === "failed" ? "failed" : "pending",
      channel: txData?.channel || "card",
      amountNgn: (txData?.amount || 0) / 100,
      currency: txData?.currency || "NGN"
    });
  } catch (err) {
    res.status(500).json({ error: err instanceof Error ? err.message : "Paystack verification failed." });
  }
});
app.all("/api/*", (_req, res) => {
  res.status(404).json({ error: "API route not found." });
});
app.use((err, _req, res, _next) => {
  const e = err;
  if (e?.type === "entity.too.large") {
    res.status(413).json({ error: "Request payload exceeds the 20 MB limit." });
    return;
  }
  if (e instanceof SyntaxError && "status" in e && e.status === 400) {
    res.status(400).json({ error: "Malformed JSON request body." });
    return;
  }
  console.error("Unhandled server error:", e?.message || err);
  res.status(500).json({ error: "Internal server error." });
});
async function startServer() {
  if (!IS_PROD) {
    const { createServer: createViteServer } = await import("vite");
    const vite = await createViteServer({
      server: { middlewareMode: true },
      appType: "spa"
    });
    app.use(vite.middlewares);
  } else {
    const distDir = path.resolve(process.cwd(), "dist");
    app.use(
      "/assets",
      express.static(path.join(distDir, "assets"), {
        maxAge: "1y",
        immutable: true
      })
    );
    app.use(express.static(distDir, { maxAge: "1h", index: false }));
    app.get("*", (_req, res) => {
      const indexFile = path.join(distDir, "index.html");
      if (fs.existsSync(indexFile)) {
        res.setHeader("Cache-Control", "no-cache");
        res.sendFile(indexFile);
      } else {
        res.status(404).send("Build output missing. Run npm run build.");
      }
    });
  }
  const server = app.listen(PORT, "0.0.0.0", () => {
    console.log(`ria server running on http://0.0.0.0:${PORT} (${IS_PROD ? "production" : "development"})`);
    void ensureServerBrain().catch(() => {
    });
    void ensureServerPictures().catch(() => {
    });
  });
  const shutdown = (signal) => {
    console.log(`Received ${signal}; closing server gracefully...`);
    server.close(() => process.exit(0));
    setTimeout(() => process.exit(1), 1e4).unref();
  };
  process.on("SIGTERM", () => shutdown("SIGTERM"));
  process.on("SIGINT", () => shutdown("SIGINT"));
}
startServer();
