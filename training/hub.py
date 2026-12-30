"""Uploading to Hugging Face and generating text."""
from __future__ import annotations

import os
from pathlib import Path


def upload(hf_dir: Path, repo_id: str, private: bool = False, log=print) -> str:
    from huggingface_hub import HfApi

    token = os.environ.get("HF_TOKEN")
    if not token:
        raise SystemExit("HF_TOKEN is not set. Create a Hugging Face token with 'write' access and set it "
                         "on the server with `export HF_TOKEN=...` (never paste it into chats or files).")
    if not (hf_dir / "model.safetensors").exists() and not any(hf_dir.glob("model-*.safetensors")):
        raise SystemExit(f"No model in {hf_dir}. Run `python -m training export` first.")
    api = HfApi(token=token)
    api.create_repo(repo_id, repo_type="model", private=private, exist_ok=True)
    info = api.upload_folder(folder_path=str(hf_dir), repo_id=repo_id, repo_type="model",
                             commit_message=f"Upload {hf_dir.parent.name}")
    url = f"https://huggingface.co/{repo_id}"
    log(f"Uploaded: {url} ({getattr(info, 'oid', '')})")
    return url


def sample(model_dir: str, prompt: str, max_new_tokens: int = 80, temperature: float = 0.8, top_k: int = 50,
           seed: int | None = None) -> str:
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    if seed is not None:
        torch.manual_seed(seed)
    tok = AutoTokenizer.from_pretrained(model_dir)
    model = AutoModelForCausalLM.from_pretrained(model_dir, torch_dtype=torch.float32).eval()
    ids = tok(prompt, return_tensors="pt", add_special_tokens=False)
    out = model.generate(**ids, max_new_tokens=max_new_tokens, do_sample=True, temperature=temperature,
                         top_k=top_k, pad_token_id=tok.pad_token_id)
    return tok.decode(out[0], skip_special_tokens=True)
