"""Converts a trained model to Hugging Face format and writes the model card.

The output folder opens directly with `transformers`:
    AutoModelForCausalLM.from_pretrained("runs/okrawl-1/hf")
"""
from __future__ import annotations

import json
import math
import shutil
from pathlib import Path

import torch

from .prepare import EOS, PAD

DISPLAY = {"okrawl-1": "OKrawl-1", "okrawl-2": "OKrawl-2", "okrawl-3": "OKrawl-3", "okrawl-4": "OKrawl-4",
           "tiny": "OKrawl-tiny"}


def _human(n: float) -> str:
    for unit, div in (("B", 1e9), ("M", 1e6), ("K", 1e3)):
        if n >= div:
            return f"{n / div:.1f}{unit}".replace(".0", "")
    return str(int(n))


def export(run_dir: Path, data_dir: Path, out_dir: Path | None = None, dtype: str = "bfloat16",
           repo_id: str | None = None, log=print) -> Path:
    from transformers import LlamaConfig, LlamaForCausalLM, PreTrainedTokenizerFast

    out_dir = out_dir or run_dir / "hf"
    out_dir.mkdir(parents=True, exist_ok=True)
    ck = torch.load(run_dir / "final.pt", map_location="cpu", weights_only=False)
    c, meta = ck["config"], ck["meta"]

    tok = PreTrainedTokenizerFast(tokenizer_file=str(data_dir / "tokenizer.json"), eos_token=EOS, bos_token=EOS,
                                  unk_token=None, pad_token=PAD, model_max_length=c["max_seq_len"])
    hf_cfg = LlamaConfig(
        vocab_size=c["vocab_size"], hidden_size=c["dim"], intermediate_size=c["ffn_dim"],
        num_hidden_layers=c["n_layers"], num_attention_heads=c["n_heads"], num_key_value_heads=c["n_kv_heads"],
        head_dim=c["dim"] // c["n_heads"], max_position_embeddings=c["max_seq_len"], rms_norm_eps=c["norm_eps"],
        rope_theta=c["rope_theta"], tie_word_embeddings=c["tie_embeddings"], attention_bias=False, mlp_bias=False,
        hidden_act="silu", bos_token_id=meta["eos_id"], eos_token_id=meta["eos_id"], pad_token_id=meta["pad_id"],
    )
    model = LlamaForCausalLM(hf_cfg)
    sd = ck["model"]
    missing, unexpected = model.load_state_dict(sd, strict=False)
    missing = [k for k in missing if not (k == "lm_head.weight" and c["tie_embeddings"])]
    if missing or unexpected:
        raise SystemExit(f"Weight names do not match. Missing: {missing[:5]} Unexpected: {unexpected[:5]}")
    if c["tie_embeddings"]:
        model.tie_weights()
    model = model.to(getattr(torch, dtype))
    model.generation_config.eos_token_id = meta["eos_id"]
    model.generation_config.pad_token_id = meta["pad_id"]
    model.save_pretrained(out_dir, safe_serialization=True)
    tok.save_pretrained(out_dir)

    summary = json.loads((run_dir / "summary.json").read_text()) if (run_dir / "summary.json").exists() else {}
    bench = json.loads((run_dir / "bench.json").read_text()) if (run_dir / "bench.json").exists() else None
    (out_dir / "okrawl.json").write_text(json.dumps({"config": c, "dataset": meta, "training": summary,
                                                     "bench": bench}, indent=2))
    # brand images for the model card (Hugging Face shows files in the repo by relative path)
    brand = Path(__file__).resolve().parent.parent / "brand" / "article"
    (out_dir / "assets").mkdir(exist_ok=True)
    for src, dst in (("article-cover-1500x600.png", "okrawl-cover.png"), ("article-3-ladder.png", "okrawl-ladder.png")):
        if (brand / src).exists():
            shutil.copyfile(brand / src, out_dir / "assets" / dst)
    (out_dir / "README.md").write_text(model_card(c, meta, summary, bench, repo_id or f"okrawl/{c['name']}"))
    log(f"Saved in Hugging Face format: {out_dir}")
    return out_dir


def model_card(c: dict, meta: dict, summary: dict, bench: dict | None, repo_id: str) -> str:
    name = DISPLAY.get(c["name"], c["name"])
    tail = repo_id.split("/")[-1]
    if tail.lower() != c["name"].lower():   # a point release on the same architecture, e.g. okrawl/OKrawl-1.1
        name = tail
    params = summary.get("params") or 0
    seen = summary.get("tokens_seen") or 0
    vl = summary.get("val_loss")
    bench_md = ""
    if bench:
        def label(i: int, model: str) -> str:
            """The model itself is the first row; other local runs are named after their run folder."""
            if i == 0:
                return name
            if not Path(model).exists():
                return model
            run = Path(model).parent.name          # runs/okrawl-1/hf -> okrawl-1
            return DISPLAY.get(run, "OKrawl-" + run.split("-", 1)[1] if run.startswith("okrawl-") else run)

        rows = "\n".join(
            f"| {label(i, r['model'])} | {r['acc'] * 100:.1f}% | {r['acc_norm'] * 100:.1f}% |"
            for i, r in enumerate(bench["results"]))
        bench_md = f"""
## Crypto knowledge test

{bench['n']} multiple-choice questions about crypto concepts, scored by comparing the likelihood the model gives
each answer. Random guessing scores {bench['chance'] * 100:.0f}%. `acc_norm` divides by answer length.

| Model | acc | acc_norm |
|---|---|---|
{rows}
"""
    return f"""---
license: apache-2.0
language:
- en
library_name: transformers
pipeline_tag: text-generation
tags:
- crypto
- blockchain
- pretrained-from-scratch
- llama
- okrawl
---

![OKrawl](assets/okrawl-cover.png)

# {name}

[okrawl.fun](https://okrawl.fun) · [Code on GitHub](https://github.com/okrawl/okrawl) · [@okrawl on X](https://x.com/okrawl)

{name} is a small language model pretrained from scratch on nothing but crypto text that OKrawl's crawlers read
on the open web. It is a base model: it continues text, it does not follow instructions or chat.

Crawled in public. Signed quantum-safe. Trained from scratch. More at [okrawl.fun](https://okrawl.fun).

## The ladder

![OKrawl model ladder](assets/okrawl-ladder.png)

OKrawl grows in versions. Each one is trained from scratch on everything the crawlers have collected so far, and
the next one starts only when there is enough new data for it.

## Model

| | |
|---|---|
| Parameters | {_human(params)} ({params:,}) |
| Architecture | Llama (RMSNorm, RoPE, SwiGLU), {c['n_layers']} layers, width {c['dim']}, {c['n_heads']} heads ({c['n_kv_heads']} key/value) |
| Context length | {c['max_seq_len']} tokens |
| Tokenizer | Byte-level BPE, {c['vocab_size']:,} tokens, trained on the same data |
| Training tokens | {_human(seen)} |
| Validation loss | {f"{vl:.3f} (perplexity {math.exp(vl):.1f})" if vl is not None else "n/a"} |

## Data

| | |
|---|---|
| Dataset version | `{meta['dataset_version']}` |
| Dataset Merkle root | `{meta['merkle_root']}` |
| Documents | {meta['docs']['train'] + meta['docs']['val']:,} |
| Tokens | {meta['tokens']['train'] + meta['tokens']['val']:,} |
| Sites | {f"{meta['domains']:,}" if meta.get('domains') else 'n/a'} |
| Crawlers that contributed | {meta.get('contributors') or 'n/a'} |

Every page was opened in a browser, cleaned, deduplicated and scored for crypto relevance before it was kept.
Email addresses, IP addresses and API keys were removed before training. The Merkle root above is the root of
the dataset manifest's shard hashes. Each crawler's daily contribution is signed with ML-DSA-65, and from the
first paid reward day on, each day's dataset root is recorded on X Layer with the rewards.

The crawled text itself is not redistributed: it belongs to the sites it came from.
{bench_md}
## Use

```python
from transformers import AutoModelForCausalLM, AutoTokenizer

tok = AutoTokenizer.from_pretrained("{repo_id}")
model = AutoModelForCausalLM.from_pretrained("{repo_id}")
ids = tok("A rollup is", return_tensors="pt")
out = model.generate(**ids, max_new_tokens=60, do_sample=True, temperature=0.8, top_k=50)
print(tok.decode(out[0], skip_special_tokens=True))
```

## Limitations

This is a small research model. It makes up facts, numbers and addresses, and it knows nothing that happened
after its data was collected. Do not use it for financial decisions, and never trust an address, contract or
link it writes.
"""
