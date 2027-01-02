// Ask OKrawl: everything except the model itself. Tokenizer, prompt, guards and output clean-up.
// Plain ES module with no dependencies, used by ask.html, ask-worker.js and the Node check in tests/.

// ---------------------------------------------------------------- tokenizer (byte-level BPE, GPT-2 style)

function bytesToUnicode() {
  const bs = [];
  for (let i = 33; i <= 126; i++) bs.push(i);
  for (let i = 161; i <= 172; i++) bs.push(i);
  for (let i = 174; i <= 255; i++) bs.push(i);
  const cs = bs.slice();
  let n = 0;
  for (let b = 0; b < 256; b++) if (!bs.includes(b)) { bs.push(b); cs.push(256 + n); n++; }
  const enc = new Array(256), dec = new Map();
  bs.forEach((b, i) => { enc[b] = String.fromCharCode(cs[i]); dec.set(String.fromCharCode(cs[i]), b); });
  return { enc, dec };
}

const SPLIT = /'s|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+/gu;

export class Tokenizer {
  // `json` is the parsed tokenizer.json of the model (Hugging Face `tokenizers` format)
  constructor(json) {
    const m = json.model;
    this.vocab = new Map(Object.entries(m.vocab));
    this.inv = [];
    for (const [t, id] of this.vocab) this.inv[id] = t;
    for (const a of json.added_tokens || []) { this.vocab.set(a.content, a.id); this.inv[a.id] = a.content; }
    this.special = new Set((json.added_tokens || []).filter(a => a.special).map(a => a.id));
    this.ranks = new Map();
    m.merges.forEach((mg, i) => this.ranks.set(Array.isArray(mg) ? mg.join(" ") : mg, i));
    this.b2u = bytesToUnicode();
    this.utf8 = new TextEncoder();
    this.cache = new Map();
  }

  bpe(word) {
    const hit = this.cache.get(word);
    if (hit) return hit;
    let parts = Array.from(word);
    while (parts.length > 1) {
      let best = -1, bestRank = Infinity;
      for (let i = 0; i < parts.length - 1; i++) {
        const r = this.ranks.get(parts[i] + " " + parts[i + 1]);
        if (r !== undefined && r < bestRank) { bestRank = r; best = i; }
      }
      if (best < 0) break;
      const a = parts[best], b = parts[best + 1], next = [];
      for (let i = 0; i < parts.length; i++) {
        if (i < parts.length - 1 && parts[i] === a && parts[i + 1] === b) { next.push(a + b); i++; }
        else next.push(parts[i]);
      }
      parts = next;
    }
    const ids = parts.map(p => this.vocab.get(p));
    if (this.cache.size < 20000) this.cache.set(word, ids);
    return ids;
  }

  encode(text) {
    const out = [];
    for (const piece of text.match(SPLIT) || []) {
      const mapped = Array.from(this.utf8.encode(piece), b => this.b2u.enc[b]).join("");
      for (const id of this.bpe(mapped)) if (id !== undefined) out.push(id);
    }
    return out;
  }

  decode(ids) {
    const bytes = [];
    for (const id of ids) {
      if (this.special.has(id)) continue;
      for (const ch of this.inv[id] || "") { const b = this.b2u.dec.get(ch); if (b !== undefined) bytes.push(b); }
    }
    return new TextDecoder("utf-8").decode(new Uint8Array(bytes));
  }
}

// ---------------------------------------------------------------- prompt

// Written for this prompt in a plain style; not taken from any crawled page.
export const SHOTS = [
  ["What is a wallet?",
   "A wallet is an app or device that holds the keys to your coins. It lets you send, receive and check your balance."],
  ["What is an NFT?",
   "An NFT is a token that stands for one unique item, such as a piece of art. No two NFTs are the same."],
  ["What is a block explorer?",
   "A block explorer is a website that shows what happens on a blockchain: blocks, transactions and addresses."],
];

// The answer starts with the question's subject: "What is a DEX?" -> "A DEX is". Only words from the question.
export function answerPrefix(question) {
  const q = question.trim().replace(/\s+/g, " ");
  let m = q.match(/^what(?: is|'s| are) (.+?)[?.!]*$/i);
  if (m) {
    const verb = /^what are/i.test(q) ? "are" : "is";
    return cap(m[1]) + " " + verb;
  }
  m = q.match(/^what does (.+?) mean[?.!]*$/i);
  if (m) return cap(m[1]) + " means";
  m = q.match(/^how does (.+?) work[?.!]*$/i);
  if (m) return cap(m[1]) + " works";
  return "";
}
const cap = s => s.charAt(0).toUpperCase() + s.slice(1);

export function buildPrompt(question) {
  const q = question.trim().replace(/\s+/g, " ");
  const shots = SHOTS.map(([a, b]) => `Q: ${a}\nA: ${b}\n\n`).join("");
  const pre = answerPrefix(q);
  return { prompt: shots + `Q: ${q}\nA:` + (pre ? " " + pre : ""), prefix: pre };
}

// Sampling settings chosen from a search over 84 combinations (see the notes in ask-worker.js).
export const SAMPLING = { temperature: 0.3, topK: 40, repetitionPenalty: 1.2, maxNewTokens: 80 };

// The model's continuation so far -> the answer text, and whether generation should stop here.
export function cutAnswer(continuation) {
  let text = continuation.replace(/^\s+/, "");
  let stop = false;
  const q = text.indexOf("Q:");
  if (q >= 0) { text = text.slice(0, q); stop = true; }
  const nl = text.indexOf("\n");
  if (nl >= 0) { text = text.slice(0, nl); stop = true; }
  if (!stop) text = text.replace(/\s*Q$/, "");   // a "Q:" that is still arriving
  return { text: text.trim(), stop };
}

// ---------------------------------------------------------------- guards (checked before the model runs)

// Questions about keeping funds safe: the model is not run, a fixed safety note is shown instead.
export const SAFETY_TERMS = [
  // a trailing * matches any ending: "phish*" covers phish, phishing, phished
  "seed*", "seed phrase*", "mnemonic*", "recovery phrase*", "secret phrase*", "backup phrase*", "12 words", "24 words",
  "private key*", "secret key*", "keys", "keystore*",
  "wallet*", "metamask", "ledger", "trezor", "cold storage", "custod*", "self-custody",
  "password*", "passphrase*", "pin code", "2fa", "two-factor", "authenticator*",
  "scam*", "phish*", "fraud*", "fake", "impersonat*",
  "rug", "rugs", "rug pull*", "rugpull*", "rugged", "honeypot*", "ponzi", "pyramid",
  "hack*", "exploit*", "drain*", "stolen", "steal*", "stole", "theft",
  "approve*", "approval*", "revoke*", "allowance*", "airdrop claim*", "giveaway*", "support team", "recover*",
  "safe", "safely", "safety", "secure*", "security", "protect*", "lost my", "lose my", "send my", "share my",
];
// The model the page runs: read from ask-model.json, so a new model changes the name and size everywhere.
export const DEFAULT_MODEL = { name: "OKrawl-1", params: "42M", next: "OKrawl-2" };

export const safetyNote = (m = DEFAULT_MODEL) =>
  `${m.name} is too small to give safety advice. Never share your seed phrase or private key with anyone, including any AI.`;
export const SAFETY_NOTE = safetyNote();

// Questions about where a price is going: the model is not run.
export const PRICE_PATTERNS = [
  /\bprice (prediction|target|forecast|outlook)\b/i,
  /\b(predict|prediction|forecast|outlook)\b/i,
  /\b(will|going to|gonna|when will)\b.*\b(go up|go down|rise|fall|drop|pump|dump|moon|crash|rally|recover|reach|hit|flip|explode|skyrocket|be worth|cost)\b/i,
  /\bwhere (is|are|will)\b.*\b(price|going|head(ed|ing)?)\b/i,
  /\b(price|value|worth)\b.*\b(tomorrow|next (day|week|month|year)|in 20\d\d|by 20\d\d|end of|soon|future)\b/i,
  /\b(to the moon|mooning|bull ?run|bear market|bullish|bearish|all[- ]time high|ath|[2-9]x|\d{2,}x|lambo)\b/i,
  /\bshould i (buy|sell|hold|invest|ape|short|long)\b/i,
  /\b(good|bad|best|right) (time|investment|moment|buy|entry)\b/i,
  /\b(buy|sell|invest in|hold)\b.*\b(now|today|yet)\b/i,
];
export const priceNote = (m = DEFAULT_MODEL) =>
  `${m.name} does not predict prices. Nobody can reliably say where a price is going, and nothing on this site is financial advice.`;
export const PRICE_NOTE = priceNote();

// Questions about the model or the project: a fixed, accurate answer instead of a made-up one.
// Checked after the safety and price guards. Each entry: the patterns, then the answer for the current model.
export const ABOUT = [
  { topic: "creator",
    patterns: [/\bwho\s+(made|created|built|trained|developed|owns|runs|wrote|programmed)\s+(you|u|this)\b/i,
               /\byour\s+(creators?|makers?|developers?|owners?|team|company)\b/i, /\bwho('s| is)\s+behind\b/i],
    answer: m => `The OKrawl team trained me from scratch on text that OKrawl's crawlers read on the open web. My ` +
      `weights and model card are public on Hugging Face (okrawl/${m.name}).` },
  { topic: "abilities",
    patterns: [/\bwhat\s+(can|do)\s+(you|u)\s+(do|know)\s*[?.!]*\s*$/i, /\bhow\s+(can|could)\s+(you|u)\s+help\b/i,
               /\bhow\s+(do|did)\s+(you|u)\s+(work|learn)\b/i, /\bhow\s+were\s+(you|u)\s+(made|trained|built)\b/i,
               /\bwhat\s+(were|are)\s+(you|u)\s+trained\s+on\b/i, /\bcan\s+(you|u)\s+(help|chat|talk|remember)\b/i],
    answer: m => `I can try to explain crypto terms, like "What is a DEX?". I'm a tiny ${m.params} model: I often get ` +
      `facts wrong, I don't know prices or news, and I don't remember your earlier questions.` },
  { topic: "project",
    patterns: [/\bokrawl\b/i, /\bthis\s+(site|website|project|page)\b/i],
    answer: m => `OKrawl is an open project on X Layer. Crawlers read the crypto web and build a clean dataset; each ` +
      `day's contribution is signed with ML-DSA-65 and recorded on X Layer; and open models like me, ${m.name}, are ` +
      `trained from scratch on that data. More at okrawl.fun.` },
  { topic: "identity",
    patterns: [/\b(who|what)\s+(are|r)\s+(you|u)\b/i, /\byour\s+name\b/i, /\bwho\s+am\s+i\s+(talking|speaking|chatting)\b/i,
               /\bare\s+(you|u)\s+(an?\s+)?(ai|bot|robot|human|person|real|chatgpt|gpt|llm|model|okrawl)\b/i,
               /\b(introduce|describe)\s+yourself\b/i, /\babout\s+yourself\b/i, /\b(which|what)\s+model\s+(are|r|is)\s+(you|u|this)\b/i,
               /^\s*(hi|hello|hey|yo|gm|sup)(\s+there)?\s*[!.?,]*\s*$/i],
    answer: m => `I'm ${m.name}, a ${m.params} model trained from scratch on crypto text collected by OKrawl's ` +
      `crawlers. I'm small and often wrong; ask me about a crypto term.` },
];
export const PRESET_LABEL = "Preset answer";

function termRegex(term) {
  const body = term.split(" ").map(w => w.endsWith("*")
    ? esc(w.slice(0, -1)) + "\\w*" : esc(w)).join("[\\s-]+");
  return new RegExp(`(^|[^\\p{L}\\p{N}])${body}($|[^\\p{L}\\p{N}])`, "iu");
}
const esc = s => s.replace(/[.*+?^${}()|[\]\\]/g, "\\$&");
const SAFETY_RX = SAFETY_TERMS.map(termRegex);

// -> { kind: "safety" | "price" | "about", note } when the model must not answer, else null
export function guard(question, model = DEFAULT_MODEL) {
  const q = question.normalize("NFKC");
  if (SAFETY_RX.some(r => r.test(q))) return { kind: "safety", note: safetyNote(model) };
  if (PRICE_PATTERNS.some(r => r.test(q))) return { kind: "price", note: priceNote(model) };
  for (const a of ABOUT) if (a.patterns.some(r => r.test(q))) return { kind: "about", topic: a.topic, note: a.answer(model) };
  return null;
}

// ---------------------------------------------------------------- output clean-up (applied to every shown text)

// Words replaced with "***" in what the model writes (and in the question on the share image).
const PROFANITY = [
  "fuck*", "motherfuck*", "shit*", "bullshit", "bitch*", "bastard*", "asshole*", "arsehole*", "dick", "dicks",
  "dickhead*", "cock", "cocks", "cunt*", "pussy", "pussies", "whore*", "slut*", "wank*", "twat*", "prick*",
  "piss", "pissed", "crap", "damn", "goddamn", "porn*", "nude*", "sex", "sexy", "rape*", "retard*",
  "nigger*", "nigga*", "faggot*", "fag", "fags", "dyke*", "tranny", "trannies", "kike*", "spic", "spics",
  "chink*", "gook*", "wetback*", "paki", "pakis", "coon", "coons", "raghead*", "towelhead*",
];
const PROFANITY_RX = new RegExp(`(^|[^\\p{L}\\p{N}])(${PROFANITY.map(w => w.endsWith("*")
  ? esc(w.slice(0, -1)) + "\\p{L}*" : esc(w)).join("|")})(?![\\p{L}\\p{N}])`, "giu");

export function clean(text) {
  return text
    .replace(/"?(https?:\/\/|www\.)[^\s")]+\)?"?/gi, "[link]")
    .replace(/\b0x[0-9a-fA-F.…]{4,}/g, "[address]")
    .replace(/\b[0-9a-fA-F]{16,}\b/g, "[hex]")
    .replace(PROFANITY_RX, "$1***");
}

export const answerFootnote = (m = DEFAULT_MODEL) => `Written by a ${m.params} model. Often wrong.`;
export const ANSWER_FOOTNOTE = answerFootnote();
// The note shown above the chat
export const disclaimer = (m = DEFAULT_MODEL) =>
  `${m.name} is a tiny ${m.params} model trained only on what our crawlers read. It makes things up. ${m.next} will be bigger.`;

// Example questions: topics where the test answers were closest to correct, none of them safety topics.
export const EXAMPLES = [
  "What is DeFi?",
  "What is a DEX?",
  "What is a stablecoin?",
  "What is a layer 2?",
  "What is a blockchain?",
];
