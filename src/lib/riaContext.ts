export interface ChatTurn {
  role: 'user' | 'assistant';
  content: string;
}

export interface SessionFact {
  key: string;
  label: string;
  value: string;
  category: 'location' | 'name' | 'role' | 'activity' | 'feeling' | 'holding' | 'preference' | 'custom';
  rawStatement: string;
}

function cleanValue(raw: string): string {
  return raw
    .trim()
    .replace(/[.!?,;:]+$/, '')
    .replace(/\s+/g, ' ')
    .slice(0, 120);
}

function stripLeadingArticle(val: string): string {
  return val.replace(/^(?:the|a|an|my)\s+/i, '').trim();
}

/**
 * Extracts structured facts from user messages in chronological order
 * so later statements override earlier ones (e.g. moving from bedroom to kitchen).
 */
export function extractSessionFacts(history: ChatTurn[]): SessionFact[] {
  const facts = new Map<string, SessionFact>();

  const setFact = (fact: SessionFact) => {
    facts.set(fact.key, fact);
  };

  for (const turn of history) {
    if (turn.role !== 'user') continue;
    const text = turn.content.trim();
    if (!text) continue;

    // Split multi-sentence and compound clauses (e.g. "My name is Ada and my favorite color is blue")
    const sentences = text
      .split(/[.!?\n;]+|,\s*(?:and\s+)?|\s+and\s+(?=(?:i\s|i'm\s|im\s|my\s|we\s|we're\s|call me|remember|note)\b)/i)
      .map((s) => s.trim())
      .filter(Boolean);

    for (const s of sentences) {
      // Skip questions when extracting facts
      if (/\?$/.test(text) && /^(?:where|what|who|when|why|how|which|do|does|did|is|are|can|could)\b/i.test(s)) {
        continue;
      }

      // Location: "I am in the kitchen", "I'm at home", "I moved to the office", "I'm currently inside my car"
      const locMatch = s.match(
        /\b(?:i am|i'm|im|we are|we're|i just moved|i moved|i went|i arrived|i got)\s+(?:currently\s+|now\s+|just\s+|sitting\s+|standing\s+|staying\s+|waiting\s+|hiding\s+)?(in|at|inside|near|by|on|to)\s+([^,.!?\n]{2,60})/i
      );
      if (locMatch) {
        const prep = locMatch[1].toLowerCase() === 'to' ? 'in' : locMatch[1].toLowerCase();
        const placeRaw = cleanValue(locMatch[2]);
        // Guard against matching states/emotions like "in trouble", "in love", "in a hurry", "at work" is okay
        const nonPlaces = /^(?:love|trouble|pain|awe|shock|doubt|general|fact|short|charge|vain|mind|need|agreement|favor|return|all|least|the middle|a hurry|a rush|a good mood|a bad mood)$/i;
        if (placeRaw && !nonPlaces.test(placeRaw)) {
          const isTemporal = /^(?:a minute|the moment|a second|monday|tuesday|wednesday|thursday|friday|saturday|sunday|january|february|march|april|may|june|july|august|september|october|november|december)/i.test(placeRaw);
          if (!isTemporal) {
            setFact({
              key: 'location',
              label: prep,
              value: placeRaw,
              category: 'location',
              rawStatement: s,
            });
            continue;
          }
        }
      }

      // Name: "my name is Ada", "call me Sam", "I'm named Tunde", "I am called Zainab"
      const nameMatch = s.match(
        /\b(?:my name is|call me|i am called|i'm called|i am named|i'm named)\s+([A-Za-z][A-Za-z'\-]+(?:\s+[A-Za-z][A-Za-z'\-]+)?)/i
      );
      if (nameMatch) {
        const name = cleanValue(nameMatch[1]);
        if (name) {
          setFact({ key: 'name', label: 'name', value: name, category: 'name', rawStatement: s });
          continue;
        }
      }

      // Holding / carrying / bought / have
      const holdMatch = s.match(
        /\b(?:i am holding|i'm holding|i am carrying|i'm carrying|i bought|i have)\s+(?:a\s+|an\s+|some\s+|my\s+)?([^,.!?\n]{2,60})/i
      );
      if (holdMatch) {
        const verb = s.toLowerCase().includes('bought')
          ? 'bought'
          : s.toLowerCase().includes('holding') || s.toLowerCase().includes('carrying')
            ? 'holding'
            : 'have';
        const val = cleanValue(holdMatch[1]);
        if (val && !/^(?:to |no idea|a question|not )/i.test(val)) {
          setFact({ key: verb === 'bought' ? 'bought' : 'holding', label: verb, value: val, category: 'holding', rawStatement: s });
          continue;
        }
      }

      // Feeling: "I am feeling tired", "I feel happy"
      const feelMatch = s.match(/\b(?:i am feeling|i'm feeling|i feel)\s+([a-zA-Z\s]{2,40})/i);
      if (feelMatch) {
        const val = cleanValue(feelMatch[1]);
        if (val) {
          setFact({ key: 'feeling', label: 'feeling', value: val, category: 'feeling', rawStatement: s });
          continue;
        }
      }

      // Role / occupation: "I am a software engineer", "I work as a designer"
      const roleMatch = s.match(/\b(?:i work as|i am a|i'm a|i am an|i'm an)\s+([a-zA-Z][a-zA-Z\s\-]{2,45})/i);
      if (roleMatch) {
        const val = cleanValue(roleMatch[1]);
        if (val && !/^(?:bit |little |fan |big |good |bad |new |very )/i.test(val)) {
          setFact({ key: 'role', label: 'role', value: val, category: 'role', rawStatement: s });
          continue;
        }
      }

      // Activity: "I am cooking dinner", "I'm studying JavaScript", "I am reading a book"
      const actMatch = s.match(/\b(?:i am|i'm|im)\s+([a-z]+ing(?:\s+[^,.!?\n]{1,50})?)/i);
      if (actMatch) {
        const val = cleanValue(actMatch[1]);
        if (val && !/^(?:going to|trying to|looking for|waiting for|wondering|asking|thinking about)\b/i.test(val)) {
          setFact({ key: 'activity', label: 'doing', value: val, category: 'activity', rawStatement: s });
          continue;
        }
      }

      // Favorite preference: "my favorite color is blue"
      const favMatch = s.match(/\bmy\s+favo(?:u)?rite\s+([a-z\s]{2,25}?)\s+is\s+([^,.!?\n]{1,50})/i);
      if (favMatch) {
        const attr = cleanValue(favMatch[1]).toLowerCase();
        const val = cleanValue(favMatch[2]);
        if (attr && val) {
          setFact({
            key: `fav_${attr}`,
            label: `favorite ${attr}`,
            value: val,
            category: 'preference',
            rawStatement: s,
          });
          continue;
        }
      }

      // Explicit remember / note: "remember that X", "note that X"
      const remMatch = s.match(/\b(?:remember|note|keep in mind)(?:\s+that)?\s+(.{3,120})/i);
      if (remMatch) {
        const val = cleanValue(remMatch[1]);
        if (val) {
          setFact({
            key: `note_${facts.size}`,
            label: 'note',
            value: val,
            category: 'custom',
            rawStatement: s,
          });
          continue;
        }
      }

      // Generic "my <noun> is <value>" (e.g. "my phone number is ...", "my meeting is at 3pm", "my car is red")
      const myMatch = s.match(/\bmy\s+([a-z][a-z\s]{1,28}?)\s+is\s+([^,.!?\n]{1,60})/i);
      if (myMatch) {
        const attr = cleanValue(myMatch[1]).toLowerCase();
        const val = cleanValue(myMatch[2]);
        if (attr && val && attr !== 'name') {
          setFact({
            key: `my_${attr}`,
            label: attr,
            value: val,
            category: 'custom',
            rawStatement: s,
          });
        }
      }
    }
  }

  return Array.from(facts.values());
}

/**
 * Checks if the latest user prompt is a contextual question or newly shared fact
 * and returns a direct grounded answer using conversation history when applicable.
 */
export function resolveMultiTurnResponse(
  prompt: string,
  history: ChatTurn[]
): { reply: string; reason: string; confidence: number } | null {
  const trimmed = prompt.trim();
  const lower = trimmed.toLowerCase().replace(/[?!.]+$/g, '').trim();
  const facts = extractSessionFacts(history);
  const byKey = new Map(facts.map((f) => [f.key, f]));

  // 1. Where am I? (including "where do you think I am", "guess where I am", "where would you say I am")
  if (
    /^(?:(?:can you\s+)?(?:guess|tell me)\s+)?where\s+(?:(?:do|did)\s+you\s+think|would\s+you\s+say|did\s+i\s+say)?\s*(?:(?:am|are)\s+(?:i|we)|(?:i|we)\s+(?:am|are))(?:\s+(?:located|currently|sitting|standing|staying|supposed to be|right now|now|again))*$/.test(
      lower
    ) ||
    /^(?:what room am i in|what place am i|what location am i in|do you know where i am|where are we)(?:\s+(?:right now|now|currently|again))?$/.test(
      lower
    )
  ) {
    const loc = byKey.get('location');
    if (loc) {
      return {
        reply: `You are ${loc.label} **${loc.value}**.`,
        reason: `Recalled location fact from chat history: "${loc.rawStatement}".`,
        confidence: 0.98,
      };
    }
    return {
      reply: `You haven't told me where you are in this chat yet. Tell me (for example, "I am in the kitchen") and I'll remember it!`,
      reason: 'Recognized location recall question; no location fact found in current conversation history.',
      confidence: 0.85,
    };
  }

  // 2. What is my name? / Who am I?
  if (
    /^(?:what\s+(?:is|'s|s|do you think|did i say)\s+(?:is\s+)?my name(?:\s+is)?|who\s+(?:am i|do you think i am)|do you (?:know|remember) my name|tell me my name|guess my name)$/.test(
      lower
    )
  ) {
    const name = byKey.get('name');
    if (name) {
      return {
        reply: `Your name is **${name.value}**.`,
        reason: `Recalled name fact from chat history: "${name.rawStatement}".`,
        confidence: 0.98,
      };
    }
    const role = byKey.get('role');
    if (role && lower.includes('who')) {
      return {
        reply: `You mentioned you are a **${role.value}**. You haven't shared your name in this chat yet.`,
        reason: `Recalled role fact from chat history: "${role.rawStatement}".`,
        confidence: 0.9,
      };
    }
    return {
      reply: `You haven't told me your name in this chat yet.`,
      reason: 'Recognized identity question; no name fact in current conversation history.',
      confidence: 0.82,
    };
  }

  // 3. What am I doing?
  if (
    /^(?:what\s+(?:am i|do you think i am|do you think i'm|did i say i am|did i say i'm)\s+(?:doing|up to)|what's my activity|do you know what i am doing|do you know what i'm doing)(?:\s+(?:right now|now))?$/.test(
      lower
    )
  ) {
    const act = byKey.get('activity');
    if (act) {
      return {
        reply: `You mentioned you are **${act.value}**.`,
        reason: `Recalled activity fact from chat history: "${act.rawStatement}".`,
        confidence: 0.96,
      };
    }
  }

  // 4. How am I feeling?
  if (/^(?:how\s+(?:am i|do i|do you think i am|do you think i'm|did i say i am)\s+feel(?:ing)?|what is my mood|what's my mood)$/.test(lower)) {
    const feel = byKey.get('feeling');
    if (feel) {
      return {
        reply: `You said you are feeling **${feel.value}**.`,
        reason: `Recalled feeling fact from chat history: "${feel.rawStatement}".`,
        confidence: 0.96,
      };
    }
  }

  // 5. What am I holding / what do I have / what did I buy?
  if (/^(?:what\s+(?:am i|do you think i am|did i say i am)\s+(?:holding|carrying)|what\s+(?:do i|did i)\s+(?:have|buy)|what do you think i bought)$/.test(lower)) {
    const key = lower.includes('buy') || lower.includes('bought') ? 'bought' : 'holding';
    const item = byKey.get(key) || byKey.get('holding') || byKey.get('bought');
    if (item) {
      return {
        reply: `You said you ${item.label} **${item.value}**.`,
        reason: `Recalled item fact from chat history: "${item.rawStatement}".`,
        confidence: 0.95,
      };
    }
  }

  // 6. What do I do / what is my job?
  if (/^(?:what\s+(?:do i do|do you think i do|is my job|'s my job|is my role|is my profession|did i say i do))$/.test(lower)) {
    const role = byKey.get('role');
    if (role) {
      return {
        reply: `You mentioned you are a **${role.value}**.`,
        reason: `Recalled role fact from chat history: "${role.rawStatement}".`,
        confidence: 0.96,
      };
    }
  }

  // 7. Favorite preference query: "what is my favorite color?"
  const favQuery = lower.match(/^what(?:'s| is)\s+my\s+favo(?:u)?rite\s+([a-z\s]{2,25})$/);
  if (favQuery) {
    const attr = favQuery[1].trim();
    const fav = byKey.get(`fav_${attr}`);
    if (fav) {
      return {
        reply: `Your favorite ${attr} is **${fav.value}**.`,
        reason: `Recalled preference from chat history: "${fav.rawStatement}".`,
        confidence: 0.97,
      };
    }
  }

  // 8. Generic "what is my <attr>?" or "when is my <attr>?"
  const myQuery = lower.match(/^(?:what|when|where)(?:'s| is)\s+(?:my|the)\s+([a-z][a-z\s]{1,28})$/);
  if (myQuery) {
    const attr = myQuery[1].trim();
    const exact = byKey.get(`my_${attr}`);
    if (exact) {
      return {
        reply: `Your ${attr} is **${exact.value}**.`,
        reason: `Recalled "${attr}" fact from chat history: "${exact.rawStatement}".`,
        confidence: 0.95,
      };
    }
    // Check explicit remember notes mentioning the attribute
    const matchingNote = facts.find((f) => f.category === 'custom' && f.value.toLowerCase().includes(attr));
    if (matchingNote) {
      return {
        reply: `From earlier in this chat: **${matchingNote.value}**.`,
        reason: `Matched remembered note containing "${attr}".`,
        confidence: 0.9,
      };
    }
  }

  // 9. Recap / "what did I just say?" / "what do you remember about me?"
  if (/^(?:what did i just say|what was my last message|repeat what i said)$/.test(lower)) {
    const lastUser = [...history].reverse().find((t) => t.role === 'user');
    if (lastUser) {
      return {
        reply: `You just said: "${lastUser.content}"`,
        reason: 'Looked up previous user turn from conversation history.',
        confidence: 0.99,
      };
    }
  }

  if (/^(?:what do you remember|what do you know|summarize our chat|what did i tell you|list what you remember)(?:\s+(?:about me|from this chat|so far))?$/.test(lower)) {
    if (facts.length > 0) {
      const bullets = facts
        .map((f) =>
          f.category === 'location'
            ? `- You are ${f.label} **${f.value}**`
            : f.category === 'name'
              ? `- Your name is **${f.value}**`
              : f.category === 'role'
                ? `- You are a **${f.value}**`
                : f.category === 'activity'
                  ? `- You are **${f.value}**`
                  : f.category === 'feeling'
                    ? `- You are feeling **${f.value}**`
                    : f.category === 'holding'
                      ? `- You ${f.label} **${f.value}**`
                      : `- ${f.label}: **${f.value}**`
        )
        .join('\n');
      return {
        reply: `Here is what I remember from this chat:\n\n${bullets}`,
        reason: `Summarized ${facts.length} extracted fact(s) from conversation history.`,
        confidence: 0.96,
      };
    }
    if (history.length > 0) {
      return {
        reply: `We have exchanged ${history.length} message(s) in this chat so far, though you haven't shared specific personal facts yet.`,
        reason: 'No structured facts extracted yet from conversation history.',
        confidence: 0.85,
      };
    }
  }

  // 10. Acknowledge when the user JUST shared a new fact in this turn!
  const newFacts = extractSessionFacts([{ role: 'user', content: trimmed }]);
  const isPureStatement = !trimmed.includes('?') && trimmed.length <= 160;
  if (newFacts.length > 0 && isPureStatement) {
    const f = newFacts[newFacts.length - 1];
    if (f.category === 'location') {
      return {
        reply: `Okay, got it — I'll remember you're ${f.label} **${f.value}**.`,
        reason: `Stored location fact (${f.label} ${f.value}) in conversation context.`,
        confidence: 0.94,
      };
    }
    if (f.category === 'name') {
      return {
        reply: `Nice to meet you, **${f.value}**! I'll remember your name in this chat.`,
        reason: `Stored name fact (${f.value}) in conversation context.`,
        confidence: 0.95,
      };
    }
    if (f.category === 'feeling') {
      return {
        reply: `Got it — noted that you're feeling **${f.value}**. How can I help?`,
        reason: `Stored feeling fact (${f.value}) in conversation context.`,
        confidence: 0.9,
      };
    }
    if (f.category === 'activity') {
      return {
        reply: `Okay, sounds good — I'll keep in mind you're **${f.value}**.`,
        reason: `Stored activity fact (${f.value}) in conversation context.`,
        confidence: 0.9,
      };
    }
    if (f.category === 'role') {
      return {
        reply: `Got it — I'll remember that you're a **${f.value}**.`,
        reason: `Stored role fact (${f.value}) in conversation context.`,
        confidence: 0.9,
      };
    }
    if (f.category === 'holding') {
      return {
        reply: `Noted — you ${f.label} **${f.value}**.`,
        reason: `Stored item fact (${f.value}) in conversation context.`,
        confidence: 0.9,
      };
    }
    if (f.category === 'preference') {
      return {
        reply: `Got it — I'll remember your ${f.label} is **${f.value}**.`,
        reason: `Stored preference (${f.label}: ${f.value}) in conversation context.`,
        confidence: 0.92,
      };
    }
    if (f.category === 'custom') {
      const displayVal = stripLeadingArticle(f.value);
      return {
        reply: f.label === 'note'
          ? `Okay, I'll remember that: **${f.value}**.`
          : `Okay, got it — I've noted that your ${f.label} is **${displayVal}**.`,
        reason: `Stored custom fact (${f.label}) in conversation context.`,
        confidence: 0.9,
      };
    }
  }

  return null;
}

/**
 * Expands short follow-up prompts (like "tell me more", "example?", "why?")
 * with recent user topic keywords so retrieval stays anchored to the chat thread.
 */
export function buildContextualQuery(prompt: string, history: ChatTurn[]): string {
  const words = prompt.trim().split(/\s+/).filter(Boolean);
  const isShortFollowUp =
    words.length <= 5 &&
    /\b(it|that|this|more|again|example|why|how|elaborate|explain|continue|also|next)\b/i.test(prompt);
  if (!isShortFollowUp || history.length === 0) return prompt;

  const recentUser = history
    .filter((t) => t.role === 'user')
    .slice(-2)
    .map((t) => t.content)
    .join(' ');
  return recentUser ? `${recentUser} ${prompt}` : prompt;
}
