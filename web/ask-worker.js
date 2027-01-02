// Ask OKrawl: runs the model in the visitor's browser, in a worker so the page stays responsive.
// Model: OKrawl-1 (42M, Llama architecture) exported to ONNX with its weights and embedding stored in 4 bits.
// Sampling follows the steps transformers.js uses: repetition penalty, temperature, top-k, then a softmax sample.
// The prompt format and settings were chosen from 84 combinations (6 prompt formats, several sampling settings)
// on 20 test questions.
import * as ort from "./vendor/onnxruntime-web-1.31.1/ort.wasm.min.mjs";
import { Tokenizer, buildPrompt, cutAnswer, SAMPLING } from "./ask-core.js";

// Which model folder to load comes from the page (ask-model.json); this is only the fallback.
export const MODEL = {
  base: "models/okrawl-1-q4/",
  files: { onnx: "model.onnx", tokenizer: "tokenizer.json" },
};
const EOS = 0, LAYERS = 8, HEADS = 8, HEAD_DIM = 64, VOCAB = 32000;

ort.env.wasm.wasmPaths = new URL("./vendor/onnxruntime-web-1.31.1/", import.meta.url).href;
ort.env.wasm.numThreads = 1;

let session = null, tokenizer = null, loading = null;

async function fetchWithProgress(url, total, onBytes) {
  const res = await fetch(url);
  if (!res.ok) throw new Error(`${url}: HTTP ${res.status}`);
  const reader = res.body.getReader();
  const chunks = [];
  let got = 0;
  for (;;) {
    const { done, value } = await reader.read();
    if (done) break;
    chunks.push(value);
    got += value.length;
    onBytes(got, total);
  }
  const out = new Uint8Array(got);
  let o = 0;
  for (const c of chunks) { out.set(c, o); o += c.length; }
  return out;
}

async function load(path) {
  const base = new URL("./" + (path || MODEL.base), import.meta.url);
  const info = await (await fetch(new URL("model.json", base))).json();   // sizes, for the progress bar
  let a = 0, b = 0;
  const total = info.onnx_bytes + info.tokenizer_bytes;
  const report = () => postMessage({ type: "progress", loaded: a + b, total });
  const [tokBytes, onnxBytes] = await Promise.all([
    fetchWithProgress(new URL(MODEL.files.tokenizer, base), info.tokenizer_bytes, g => { a = g; report(); }),
    fetchWithProgress(new URL(MODEL.files.onnx, base), info.onnx_bytes, g => { b = g; report(); }),
  ]);
  postMessage({ type: "progress", loaded: total, total, stage: "starting" });
  tokenizer = new Tokenizer(JSON.parse(new TextDecoder().decode(tokBytes)));
  session = await ort.InferenceSession.create(onnxBytes, { executionProviders: ["wasm"], graphOptimizationLevel: "all" });
  postMessage({ type: "ready" });
}

const i64 = arr => BigInt64Array.from(arr, BigInt);

function sample(logits, seen, { temperature, topK, repetitionPenalty }) {
  const l = Float32Array.from(logits);
  for (const t of seen) l[t] = l[t] > 0 ? l[t] / repetitionPenalty : l[t] * repetitionPenalty;
  // top-k by a simple partial selection
  const idx = [], val = [];
  for (let v = 0; v < l.length; v++) {
    const x = l[v] / temperature;
    if (idx.length < topK) { idx.push(v); val.push(x); continue; }
    let m = 0;
    for (let j = 1; j < topK; j++) if (val[j] < val[m]) m = j;
    if (x > val[m]) { idx[m] = v; val[m] = x; }
  }
  const mx = Math.max(...val);
  const p = val.map(x => Math.exp(x - mx));
  const s = p.reduce((a, b) => a + b, 0);
  let r = Math.random() * s;
  for (let j = 0; j < p.length; j++) { r -= p[j]; if (r <= 0) return idx[j]; }
  return idx[idx.length - 1];
}

async function answer(id, question) {
  const { prompt, prefix } = buildPrompt(question);
  const ids = tokenizer.encode(prompt);
  const seen = new Set(ids);
  const out = [];
  let feed = {
    input_ids: new ort.Tensor("int64", i64(ids), [1, ids.length]),
    attention_mask: new ort.Tensor("int64", i64(ids.map(() => 1)), [1, ids.length]),
    position_ids: new ort.Tensor("int64", i64(ids.map((_, i) => i)), [1, ids.length]),
  };
  for (let L = 0; L < LAYERS; L++) for (const kv of ["key", "value"])
    feed[`past_key_values.${L}.${kv}`] = new ort.Tensor("float32", new Float32Array(0), [1, HEADS, 0, HEAD_DIM]);
  let text = "";
  for (let step = 0; step < SAMPLING.maxNewTokens; step++) {
    const res = await session.run(feed);
    const lg = res.logits.data, n = res.logits.dims[1];
    const nxt = sample(lg.subarray((n - 1) * VOCAB, n * VOCAB), seen, SAMPLING);
    for (const name of Object.keys(feed)) if (name.startsWith("past_key_values")) feed[name].dispose?.();
    if (nxt === EOS) break;
    out.push(nxt);
    seen.add(nxt);
    const cut = cutAnswer(tokenizer.decode(out));
    text = cut.text;
    postMessage({ type: "token", id, prefix, text });
    if (cut.stop) break;
    const len = ids.length + out.length;
    const next = {
      input_ids: new ort.Tensor("int64", i64([nxt]), [1, 1]),
      attention_mask: new ort.Tensor("int64", i64(Array(len).fill(1)), [1, len]),
      position_ids: new ort.Tensor("int64", i64([len - 1]), [1, 1]),
    };
    for (let L = 0; L < LAYERS; L++) for (const kv of ["key", "value"])
      next[`past_key_values.${L}.${kv}`] = res[`present.${L}.${kv}`];
    res.logits.dispose?.();
    feed = next;
  }
  postMessage({ type: "done", id, prefix, text });
}

self.onmessage = async (e) => {
  const m = e.data;
  try {
    if (m.type === "load") { loading ||= load(m.path); await loading; }
    if (m.type === "ask") { loading ||= load(m.path); await loading; await answer(m.id, m.question); }
  } catch (err) {
    loading = null;
    postMessage({ type: "error", id: m.id, message: String(err && err.message || err) });
  }
};
