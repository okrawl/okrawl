"""End-to-end test of the training pipeline: a tiny model on CPU.

Data preparation → tokenizer → training → resume → Hugging Face export → load with transformers and check that
outputs match our model → test → text generation.
"""
from __future__ import annotations

import gzip
import hashlib
import json
import random

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("transformers")
pytest.importorskip("tokenizers")

from crawler.export import merkle_root  # noqa: E402
from tests.make_site import AMM, ROLLUP  # noqa: E402


def _corpus_docs(n=260):
    facts = []
    for line in (__import__("training.evaluate", fromlist=["BENCH"]).BENCH).read_text().splitlines():
        it = json.loads(line)
        facts.append(f"{it['q']} {it['choices'][it['answer']]}.")
    rng = random.Random(7)
    docs = []
    for i in range(n):
        body = " ".join(rng.sample(facts, 12)) + "\n\n" + (ROLLUP if i % 2 else AMM)
        if i == 3:
            body += "\nContact admin@example.org from 10.0.0.12, private key: 0x" + "ab" * 32
        docs.append({"id": i, "url": f"https://docs.example{i % 9}.org/p{i}", "domain": f"docs.example{i % 9}.org",
                     "title": f"Crypto notes {i}", "kind": "html", "text": body,
                     "sha256": hashlib.sha256(body.encode()).hexdigest(), "crawler": f"c{i % 3}"})
    return docs


def _write_manifest(tmp, docs, per_shard=100):
    out = tmp / "dataset"
    out.mkdir()
    shards = []
    for k in range(0, len(docs), per_shard):
        name = f"t1-{k // per_shard:05d}.jsonl.gz"
        with gzip.open(out / name, "wt", encoding="utf-8") as f:
            for d in docs[k:k + per_shard]:
                f.write(json.dumps(d) + "\n")
        shards.append({"file": name, "docs": len(docs[k:k + per_shard]), "tokens": 0,
                       "sha256": hashlib.sha256((out / name).read_bytes()).hexdigest()})
    m = {"version": "t1", "docs": len(docs), "domains": 9, "shards": shards,
         "merkle_root": merkle_root([s["sha256"] for s in shards]),
         "contributors": [{"crawler_id": "c0"}, {"crawler_id": "c1"}, {"crawler_id": "c2"}]}
    (out / "t1-manifest.json").write_text(json.dumps(m))
    return out / "t1-manifest.json", m


def test_scrub():
    from training.prepare import scrub

    t, n = scrub("mail bob@site.io, ip 192.168.1.4, key sk-abcdefghijklmnopqrstuvwx, "
                 "tx 0x" + "cd" * 32 + " PRIVATE KEY = " + "ef" * 32)
    assert "bob@" not in t and "192.168" not in t and "sk-abc" not in t
    assert "0x" + "cd" * 32 in t, "an unlabelled transaction hash must be kept"
    assert "ef" * 32 not in t and n == 4


def test_manifest_tamper_detected(tmp_path):
    from training.prepare import load_manifest

    mpath, m = _write_manifest(tmp_path, _corpus_docs(20), per_shard=10)
    load_manifest(mpath)
    shard = mpath.parent / m["shards"][1]["file"]
    shard.write_bytes(shard.read_bytes() + b"\n")
    with pytest.raises(SystemExit, match="corrupt"):
        load_manifest(mpath)


def test_pipeline_end_to_end(tmp_path):
    from training.evaluate import run_bench
    from training.export_hf import export
    from training.hub import sample
    from training.model import OKrawlLM
    from training.configs import ModelConfig
    from training.prepare import prepare
    from training.train import TrainArgs, train

    mpath, m = _write_manifest(tmp_path, _corpus_docs())
    data = tmp_path / "data"
    meta = prepare(mpath, data, vocab_size=2048, val_fraction=0.05, log=lambda *_: None)
    assert meta["merkle_root"] == m["merkle_root"]
    assert meta["scrubbed_spans"] >= 3
    assert meta["tokens"]["train"] > 50_000 and meta["tokens"]["val"] > 0
    assert "admin@example.org" not in (data / "tokenizer.json").read_text()

    run = tmp_path / "run"
    args = dict(config="tiny", data=data, out=run, micro_batch=8, eval_every=40, eval_batches=4, ckpt_every=20,
                device="cpu", tokens=80 * 4096)
    # first half, then resume with the same command
    train(TrainArgs(**args, max_steps=40), log=lambda *_: None)
    s = train(TrainArgs(**args, max_steps=80), log=lambda *_: None)
    assert s["steps"] == 80
    log = [json.loads(x) for x in (run / "log.jsonl").read_text().splitlines()]
    losses = [r["loss"] for r in log if "loss" in r]
    assert losses[-1] < losses[0] - 1.5, losses
    assert s["val_loss"] < 6.0

    hf = export(run, data, dtype="float32", repo_id="okrawl/OKrawl-tiny", log=lambda *_: None)
    card = (hf / "README.md").read_text()
    assert m["merkle_root"] in card and "OKrawl-tiny" in card

    # the model loaded with transformers must give the same output as ours
    from transformers import AutoModelForCausalLM, AutoTokenizer

    ck = torch.load(run / "final.pt", weights_only=False)
    ours = OKrawlLM(ModelConfig(**ck["config"]))
    ours.load_state_dict(ck["model"])
    ours.eval()
    theirs = AutoModelForCausalLM.from_pretrained(hf).eval()
    tok = AutoTokenizer.from_pretrained(hf)
    ids = tok("A rollup is a layer 2 that", return_tensors="pt", add_special_tokens=False)["input_ids"]
    with torch.no_grad():
        a, _ = ours(ids)
        b = theirs(ids).logits
    assert torch.allclose(a, b, atol=1e-4), (a - b).abs().max()
    assert tok.decode(ids[0]) == "A rollup is a layer 2 that"

    report = run_bench(str(hf), out=run / "bench.json", log=lambda *_: None)
    assert report["n"] == 40 and 0 <= report["results"][0]["acc"] <= 1
    assert (run / "bench.json").exists()

    text = sample(str(hf), "Bitcoin", max_new_tokens=12, seed=1)
    assert text.startswith("Bitcoin") and len(text) > len("Bitcoin")
