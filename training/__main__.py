"""OKrawl training pipeline.

    python -m training prepare  --manifest data/shards/v1-manifest.json --out runs/data
    python -m training train    --config okrawl-1 --data runs/data --out runs/okrawl-1
    python -m training eval     runs/okrawl-1/hf --out runs/okrawl-1/bench.json
    python -m training export   --run runs/okrawl-1 --data runs/data --repo okrawl/OKrawl-1
    python -m training upload   runs/okrawl-1/hf --repo okrawl/OKrawl-1
    python -m training sample   runs/okrawl-1/hf "A rollup is"
    python -m training ladder
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path


def main(argv=None):
    p = argparse.ArgumentParser(prog="python -m training", description="OKrawl training pipeline")
    sub = p.add_subparsers(dest="cmd", required=True)

    s = sub.add_parser("prepare", help="verify the manifest, train the tokenizer, write token files")
    s.add_argument("--manifest", type=Path, required=True)
    s.add_argument("--out", type=Path, required=True)
    s.add_argument("--vocab", type=int, default=32000)
    s.add_argument("--val-fraction", type=float, default=0.01)
    s.add_argument("--tokenizer-docs", type=int, default=200_000)
    s.add_argument("--site-cap", type=float, default=0.03, help="largest share of the mix one site may have (0 = off)")

    s = sub.add_parser("train", help="train a model from scratch (resumes from the last checkpoint if stopped)")
    s.add_argument("--config", required=True)
    s.add_argument("--data", type=Path, required=True)
    s.add_argument("--out", type=Path, required=True)
    s.add_argument("--tokens", type=int)
    s.add_argument("--batch-tokens", type=int)
    s.add_argument("--micro-batch", type=int, default=16)
    s.add_argument("--seq-len", type=int)
    s.add_argument("--lr", type=float)
    s.add_argument("--eval-every", type=int, default=200)
    s.add_argument("--ckpt-every", type=int, default=500)
    s.add_argument("--compile", action="store_true")
    s.add_argument("--device", default="auto")
    s.add_argument("--max-steps", type=int)

    s = sub.add_parser("export", help="convert to Hugging Face format and write the model card")
    s.add_argument("--run", type=Path, required=True)
    s.add_argument("--data", type=Path, required=True)
    s.add_argument("--out", type=Path)
    s.add_argument("--dtype", default="bfloat16", choices=["bfloat16", "float16", "float32"])
    s.add_argument("--repo", help="Hugging Face repo name used in the model card example")

    s = sub.add_parser("eval", help="crypto knowledge test")
    s.add_argument("model", help="HF folder or Hugging Face model id")
    s.add_argument("--compare", nargs="*", default=[], help="other models to compare against")
    s.add_argument("--out", type=Path)
    s.add_argument("--device", default="auto")

    s = sub.add_parser("upload", help="upload to Hugging Face (needs the HF_TOKEN environment variable)")
    s.add_argument("hf_dir", type=Path)
    s.add_argument("--repo", required=True)
    s.add_argument("--private", action="store_true")

    s = sub.add_parser("sample", help="generate text from a model")
    s.add_argument("model")
    s.add_argument("prompt")
    s.add_argument("--max-new-tokens", type=int, default=80)
    s.add_argument("--temperature", type=float, default=0.8)
    s.add_argument("--seed", type=int)

    sub.add_parser("ladder", help="show the model ladder")

    a = p.parse_args(argv)
    if a.cmd == "prepare":
        from .prepare import prepare
        prepare(a.manifest, a.out, a.vocab, a.val_fraction, a.tokenizer_docs, site_cap=a.site_cap)
    elif a.cmd == "train":
        from .train import TrainArgs, train
        train(TrainArgs(config=a.config, data=a.data, out=a.out, tokens=a.tokens, batch_tokens=a.batch_tokens,
                        micro_batch=a.micro_batch, seq_len=a.seq_len, lr=a.lr, eval_every=a.eval_every,
                        ckpt_every=a.ckpt_every, compile=a.compile, device=a.device, max_steps=a.max_steps))
    elif a.cmd == "export":
        from .export_hf import export
        export(a.run, a.data, a.out, a.dtype, a.repo)
    elif a.cmd == "eval":
        from .evaluate import run_bench
        run_bench(a.model, a.compare, a.out, a.device)
    elif a.cmd == "upload":
        from .hub import upload
        upload(a.hf_dir, a.repo, a.private)
    elif a.cmd == "sample":
        from .hub import sample
        print(sample(a.model, a.prompt, a.max_new_tokens, a.temperature, seed=a.seed))
    elif a.cmd == "ladder":
        from .configs import LADDER
        for n, c in LADDER.items():
            if n == "tiny":
                continue
            print(f"{n}: {c.param_count() / 1e6:.0f}M parameters, {c.target_tokens / 1e6:.0f}M tokens, "
                  f"{c.n_layers} layers × {c.dim}")


if __name__ == "__main__":
    main()
