"""Trains an OKrawl model from scratch.

One GPU:    python -m training train --config okrawl-1 --data runs/data --out runs/okrawl-1
Many GPUs:  torchrun --nproc_per_node 8 -m training train --config okrawl-3 ...

If it stops, run the same command again: it resumes from the last checkpoint (ckpt.pt).
"""
from __future__ import annotations

import json
import math
import os
import time
from contextlib import nullcontext
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist

from .configs import get_config
from .model import OKrawlLM


@dataclass
class TrainArgs:
    config: str
    data: Path
    out: Path
    tokens: int | None = None          # total training tokens (default: the config's target)
    batch_tokens: int | None = None    # tokens per optimizer step
    micro_batch: int = 16
    seq_len: int | None = None
    lr: float | None = None
    min_lr_ratio: float = 0.1
    warmup_frac: float = 0.02
    weight_decay: float = 0.1
    grad_clip: float = 1.0
    eval_every: int = 200
    eval_batches: int = 20
    ckpt_every: int = 500
    compile: bool = False
    seed: int = 1337
    device: str = "auto"
    max_steps: int | None = None       # stop at this step (the schedule is unchanged; resume later with the same command)


class Batches:
    def __init__(self, path: Path, seq_len: int, micro_batch: int, seed: int):
        self.data = np.memmap(path, dtype=np.uint16, mode="r")
        if len(self.data) <= seq_len + 1:
            raise SystemExit(f"{path.name} is too small ({len(self.data)} tokens) for sequence length {seq_len}")
        self.seq_len, self.mb = seq_len, micro_batch
        self.rng = np.random.default_rng(seed)

    def get(self, device):
        ix = self.rng.integers(0, len(self.data) - self.seq_len - 1, size=self.mb)
        buf = np.stack([self.data[i:i + self.seq_len + 1].astype(np.int64) for i in ix])
        t = torch.from_numpy(buf)
        x, y = t[:, :-1], t[:, 1:]
        if device.type == "cuda":
            return x.pin_memory().to(device, non_blocking=True), y.pin_memory().to(device, non_blocking=True)
        return x.to(device), y.to(device)


def pick_device(name: str = "auto") -> torch.device:
    """An NVIDIA GPU if there is one, else an Apple silicon GPU (MPS), else the CPU."""
    if name != "auto":
        return torch.device(name)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available():
        return torch.device("mps")  # Apple silicon: float32 (no bf16 on M1), fine for the smaller models
    return torch.device("cpu")


def lr_at(step: int, total: int, warmup: int, base: float, min_ratio: float) -> float:
    if step < warmup:
        return base * (step + 1) / warmup
    p = min(1.0, (step - warmup) / max(1, total - warmup))
    return base * (min_ratio + (1 - min_ratio) * 0.5 * (1 + math.cos(math.pi * p)))


def train(a: TrainArgs, log=print) -> dict:
    ddp = int(os.environ.get("RANK", -1)) != -1
    if ddp:
        dist.init_process_group("nccl")
        rank, world = dist.get_rank(), dist.get_world_size()
        local = int(os.environ["LOCAL_RANK"])
        device = torch.device(f"cuda:{local}")
        torch.cuda.set_device(device)
    else:
        rank, world = 0, 1
        device = pick_device(a.device)
    master = rank == 0
    say = log if master else (lambda *_: None)

    meta = json.loads((a.data / "meta.json").read_text())
    cfg = get_config(a.config, vocab_size=meta["vocab_size"])
    seq = a.seq_len or cfg.max_seq_len
    cfg.max_seq_len = max(cfg.max_seq_len, seq)
    total_tokens = a.tokens or cfg.target_tokens
    batch_tokens = a.batch_tokens or cfg.batch_tokens
    per_micro = a.micro_batch * seq * world
    accum = max(1, round(batch_tokens / per_micro))
    batch_tokens = accum * per_micro
    total_steps = max(1, total_tokens // batch_tokens)
    stop_at = min(total_steps, a.max_steps) if a.max_steps else total_steps  # does not change the learning-rate schedule
    warmup = max(1, int(total_steps * a.warmup_frac))
    base_lr = a.lr or cfg.lr

    torch.manual_seed(a.seed + rank)
    cuda = device.type == "cuda"
    if cuda:
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    bf16 = cuda and torch.cuda.is_bf16_supported()
    autocast = torch.autocast("cuda", dtype=torch.bfloat16) if bf16 else nullcontext()

    model = OKrawlLM(cfg).to(device)
    opt = model.optimizer(base_lr, a.weight_decay, fused=cuda)
    a.out.mkdir(parents=True, exist_ok=True)
    ckpt_path = a.out / "ckpt.pt"
    step = 0
    if ckpt_path.exists():
        ck = torch.load(ckpt_path, map_location=device, weights_only=False)
        if ck["config"]["name"] != cfg.name:
            raise SystemExit(f"{ckpt_path} belongs to another model ({ck['config']['name']}).")
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["optimizer"])
        step = ck["step"]
        say(f"Resuming from checkpoint: step {step}/{total_steps}")

    raw = model
    if a.compile:
        model = torch.compile(model)
    if ddp:
        model = torch.nn.parallel.DistributedDataParallel(model, device_ids=[device.index])

    train_b = Batches(a.data / "train.bin", seq, a.micro_batch, a.seed + 1000 * rank + step)
    train_tokens_avail = len(train_b.data)
    epochs = total_steps * batch_tokens / train_tokens_avail
    say(f"{cfg.name}: {raw.num_params() / 1e6:.1f}M parameters | {total_steps} steps × {batch_tokens:,} tokens "
        f"= {total_steps * batch_tokens / 1e6:.1f}M tokens | data {train_tokens_avail / 1e6:.1f}M tokens "
        f"({epochs:.2f} epochs) | {device}{' bf16' if bf16 else ''} | {world} processes, {accum} accumulation steps")
    if epochs > 4:
        say("Warning: the data is small for this target, so the model may start memorising it. Watch the validation loss.")

    @torch.no_grad()
    def evaluate() -> float:
        model.eval()
        vb = Batches(a.data / "val.bin", seq, a.micro_batch, seed=0)  # the same samples every time
        losses = []
        for _ in range(a.eval_batches):
            x, y = vb.get(device)
            with autocast:
                _, loss = raw(x, y)
            losses.append(loss.item())
        model.train()
        v = torch.tensor(sum(losses) / len(losses), device=device)
        if ddp:
            dist.all_reduce(v, op=dist.ReduceOp.AVG)
        return v.item()

    def save(final=False):
        if not master:
            return
        state = {"model": raw.state_dict(), "optimizer": opt.state_dict(), "step": step,
                 "config": cfg.to_dict(), "meta": meta, "args": {k: str(v) for k, v in vars(a).items()}}
        tmp = a.out / "ckpt.pt.tmp"
        torch.save(state, tmp)
        tmp.replace(ckpt_path)
        if final:
            torch.save({"model": raw.state_dict(), "config": cfg.to_dict(), "meta": meta, "step": step},
                       a.out / "final.pt")

    logf = open(a.out / "log.jsonl", "a") if master else None
    model.train()
    t_last, best_val, last_val = time.time(), float("inf"), None
    while step < stop_at:
        lr = lr_at(step, total_steps, warmup, base_lr, a.min_lr_ratio)
        for g in opt.param_groups:
            g["lr"] = lr
        loss_acc = 0.0
        for micro in range(accum):
            x, y = train_b.get(device)
            sync = (not ddp) or micro == accum - 1
            ctx = nullcontext() if sync else model.no_sync()
            with ctx, autocast:
                _, loss = model(x, y)
                loss = loss / accum
            loss.backward()
            loss_acc += loss.item()
        norm = torch.nn.utils.clip_grad_norm_(raw.parameters(), a.grad_clip).item()
        opt.step()
        opt.zero_grad(set_to_none=True)
        step += 1

        if master and (step % 10 == 0 or step == 1 or step == stop_at):
            dt = time.time() - t_last
            t_last = time.time()
            n = 1 if step == 1 else min(10, step)
            tps = n * batch_tokens / max(dt, 1e-9)
            rec = {"step": step, "loss": round(loss_acc, 4), "lr": lr, "grad_norm": round(norm, 3),
                   "tokens": step * batch_tokens, "tok_per_s": int(tps), "t": int(time.time())}
            logf.write(json.dumps(rec) + "\n")
            logf.flush()
            say(f"step {step}/{total_steps}  loss {loss_acc:.4f}  lr {lr:.2e}  {tps / 1e3:.1f}k tok/s")

        if step % a.eval_every == 0 or step == stop_at:
            last_val = evaluate()
            best_val = min(best_val, last_val)
            if master:
                logf.write(json.dumps({"step": step, "val_loss": round(last_val, 4)}) + "\n")
                logf.flush()
                say(f"  validation loss {last_val:.4f} (perplexity {math.exp(last_val):.1f})")
        if step % a.ckpt_every == 0:
            save()

    save(final=True)
    if logf:
        logf.close()
    summary = {"model": cfg.name, "params": raw.num_params(), "steps": step, "tokens_seen": step * batch_tokens,
               "val_loss": last_val, "val_ppl": math.exp(last_val) if last_val is not None else None,
               "dataset_version": meta["dataset_version"], "merkle_root": meta["merkle_root"]}
    if master:
        (a.out / "summary.json").write_text(json.dumps(summary, indent=2))
        say(f"Done: {a.out / 'final.pt'}" if step >= total_steps else
            f"Stopped at step {step}/{total_steps}; run the same command to continue.")
    if ddp:
        dist.destroy_process_group()
    return summary
