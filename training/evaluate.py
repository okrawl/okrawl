"""Crypto knowledge test.

For each question, the model's likelihood of every answer is computed; the most likely answer is the model's pick.
This lets small base models that cannot chat be measured too. The same test runs on general models of the same size
(for example `HuggingFaceTB/SmolLM2-135M`, `EleutherAI/pythia-160m`):
    python -m training eval runs/okrawl-2/hf --compare HuggingFaceTB/SmolLM2-135M

Answer order is shuffled per question with a fixed seed, so the right answer is not always first.
"""
from __future__ import annotations

import json
import random
from pathlib import Path

import torch
import torch.nn.functional as F

BENCH = Path(__file__).parent / "bench" / "crypto_mcq.jsonl"


def load_bench(path: Path = BENCH) -> list[dict]:
    items = []
    for i, line in enumerate(path.read_text().splitlines()):
        if not line.strip():
            continue
        it = json.loads(line)
        order = list(range(len(it["choices"])))
        random.Random(i).shuffle(order)
        items.append({"q": it["q"], "choices": [it["choices"][j] for j in order],
                      "answer": order.index(it["answer"])})
    return items


@torch.no_grad()
def _choice_logprob(model, tok, prompt: str, choice: str, device) -> tuple[float, int]:
    p_ids = tok(prompt, add_special_tokens=False)["input_ids"]
    c_ids = tok(" " + choice, add_special_tokens=False)["input_ids"]
    ids = torch.tensor([p_ids + c_ids], device=device)
    max_len = getattr(model.config, "max_position_embeddings", 2048)
    ids = ids[:, -max_len:]
    logits = model(ids).logits.float()
    logp = F.log_softmax(logits[0, :-1], dim=-1)
    target = ids[0, 1:]
    n = len(c_ids)
    return logp[-n:].gather(-1, target[-n:, None]).sum().item(), len((" " + choice).encode())


def score_model(model_id: str, items: list[dict], device: str = "auto", log=print) -> dict:
    from transformers import AutoModelForCausalLM, AutoTokenizer

    from .train import pick_device
    dev = pick_device(device)
    tok = AutoTokenizer.from_pretrained(model_id)
    model = AutoModelForCausalLM.from_pretrained(model_id, torch_dtype=torch.float32).to(dev).eval()
    acc = acc_norm = 0
    for it in items:
        prompt = f"Question: {it['q']}\nAnswer:"
        scores = [_choice_logprob(model, tok, prompt, c, dev) for c in it["choices"]]
        acc += int(max(range(len(scores)), key=lambda i: scores[i][0]) == it["answer"])
        acc_norm += int(max(range(len(scores)), key=lambda i: scores[i][0] / scores[i][1]) == it["answer"])
    n = len(items)
    res = {"model": str(model_id), "acc": acc / n, "acc_norm": acc_norm / n}
    log(f"{model_id}: {res['acc'] * 100:.1f}% (length-normalised {res['acc_norm'] * 100:.1f}%)")
    return res


def run_bench(model_dir: str, compare: list[str] | None = None, out: Path | None = None, device="auto",
              log=print) -> dict:
    items = load_bench()
    chance = sum(1 / len(it["choices"]) for it in items) / len(items)
    log(f"{len(items)} questions, random guessing {chance * 100:.0f}%")
    results = [score_model(model_dir, items, device, log)]
    for m in compare or []:
        results.append(score_model(m, items, device, log))
    report = {"n": len(items), "chance": chance, "results": results}
    if out:
        out.write_text(json.dumps(report, indent=2))
    return report
