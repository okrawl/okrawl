# Training OKrawl models

This folder trains OKrawl-1, OKrawl-2 and later versions from scratch on the data the crawlers collected, runs the
crypto test and uploads the models to Hugging Face.

```
VPS (crawlers)               Rented GPU server                       Hugging Face
crawler export  ──rsync──▶  prepare → train → export → eval  ──▶  okrawl/OKrawl-1
```

## The ladder

| Model | Parameters | Training data | Rough time on one A100/H100 |
|---|---|---|---|
| OKrawl-1 | 42M | 100M tokens | a few minutes |
| OKrawl-2 | 124M | 1B tokens | under an hour |
| OKrawl-3 | 341M | 4B tokens | 6–8 hours (~1 hour on 8 GPUs) |
| OKrawl-4 | 1B | 10B tokens | about 2 days (~6–8 hours on 8 GPUs) |

The targets follow what each model needs to learn well (OKrawl-4 is close to the compute-optimal ~10 tokens per
parameter), so climbing the ladder takes months of crawling. Times are rough and depend on the GPU and settings. `python -m training ladder` prints the current settings.

On a 2-core CPU, OKrawl-1 processes about 500 tokens per second, so 100M tokens take about 2½ days. Training on the
crawler server would slow the crawlers down, so an hourly rented GPU is recommended (RunPod, Lambda, Vast.ai and
similar). Shut the server down when training ends; you pay only while it runs.

### OKrawl-1 on a Mac

An Apple silicon Mac can train OKrawl-1 itself: the trainer picks the Mac's GPU (MPS) automatically when there is no
NVIDIA GPU. Measured on an M1 Max (32-core GPU, float32): about 13,000 tokens per second, so OKrawl-1's 100M tokens
take about 2 hours. Keep the Mac plugged in and awake (`caffeinate -i python -m training train …`); if it stops, the
same command resumes from the last checkpoint. OKrawl-2 would take about 2 days and the larger models weeks, so use a
rented GPU for those.

```bash
python3 -m venv ~/.okrawl-venv && ~/.okrawl-venv/bin/pip install -r training/requirements.txt
```

## 1. Export the data (on the crawler server)

```bash
sudo -u okrawl /opt/okrawl/.venv/bin/python -m crawler --data-dir /var/lib/okrawl export --version v1
# creates /var/lib/okrawl/shards/v1-00000.jsonl.gz … and /var/lib/okrawl/shards/v1-manifest.json
```

The manifest's `merkle_root` is the fingerprint of the data a model was trained on; it is written into the model card.

## 2. Prepare the GPU server

Pick an Ubuntu image with PyTorch installed (for example "PyTorch 2.x + CUDA") and add your computer's SSH public key
to the provider's account settings, so you can log in with `ssh root@GPU_IP` (some providers also need `-p PORT`).

The GitHub repository is private and the crawler server accepts only your computer's key, so the GPU server cannot
fetch either one by itself. Copy both through your computer instead:

```bash
# on your computer
rsync -avz root@okrawl.fun:/var/lib/okrawl/shards/ shards/                     # the exported data
rsync -avz --exclude node_modules --exclude .git ./ root@GPU_IP:/root/okrawl/      # the code (from your checkout)
rsync -avz shards/ root@GPU_IP:/root/okrawl/data/shards/

# on the GPU server
cd /root/okrawl && pip install -r training/requirements.txt
```

Delete the shards from your computer and the GPU server when you are done: the crawled text is never published.

## 3. Prepare, train, export, test

```bash
# Verifies the manifest, removes emails/IPs/API keys, trains the tokenizer (a few minutes)
python -m training prepare --manifest data/shards/v1-manifest.json --out runs/data-v1

# Train. If it stops, run the same command again and it resumes from the last checkpoint.
python -m training train --config okrawl-1 --data runs/data-v1 --out runs/okrawl-1 --compile

# On a multi-GPU server (example: 8 GPUs)
torchrun --nproc_per_node 8 -m training train --config okrawl-4 --data runs/data-v1 --out runs/okrawl-4 --compile

# Convert to Hugging Face format
python -m training export --run runs/okrawl-1 --data runs/data-v1 --repo okrawl/OKrawl-1

# Crypto test, compared with general models of the same size
python -m training eval runs/okrawl-1/hf --out runs/okrawl-1/bench.json \
    --compare EleutherAI/pythia-70m HuggingFaceTB/SmolLM2-135M

# Run export once more to add the test result to the model card
python -m training export --run runs/okrawl-1 --data runs/data-v1 --repo okrawl/OKrawl-1

# Try it
python -m training sample runs/okrawl-1/hf "A rollup is"
```

No site may be more than 3% of the training mix (`--site-cap 0.03`; `0` turns it off). Documents of a bigger
site are left out of the mix in a fixed order; the dataset itself keeps them. `meta.json` lists the capped sites.

During training, losses are written to `runs/okrawl-1/log.jsonl`. If the validation loss stops falling and starts to
rise, the model is memorising the data: wait for more data before the next version.

## 4. Upload to Hugging Face

1. The account is `okrawl` (https://huggingface.co/okrawl); models go to `okrawl/OKrawl-1`, `okrawl/OKrawl-2` and so on.
2. Under Settings → Access Tokens, create a token with **write** access, limited to the model repositories.
3. Type the token yourself on the GPU server, so it is never shown or saved; never paste it into chats or files:

```bash
read -r -s -p "Hugging Face token: " HF_TOKEN && export HF_TOKEN && echo
python -m training upload runs/okrawl-1/hf --repo okrawl/OKrawl-1
```

## 5. The browser version (okrawl.fun/ask)

`okrawl.fun/ask` runs the model in the visitor's browser with onnxruntime-web (vendored in `web/vendor/`); no
server does any inference. `training/export_onnx.py` turns the Hugging Face folder into a ~27 MB ONNX file with
4-bit weights (the install line is at the top of the script):

```bash
python training/export_onnx.py runs/okrawl-1/hf web/models/okrawl-1-q4
cd web/models/okrawl-1-q4 && for f in model.onnx tokenizer.json; do gzip -9 -k -f $f; brotli -q 11 -k -f $f; done
```

`web/models/` is not committed (the weights are on Hugging Face); it is copied to the server with the rest of the
site, and Caddy sends the `.br`/`.gz` copies. A new model goes in a new folder (e.g. `okrawl-1.1-q4`), because
files under `/models/` are cached for a year. `web/ask-model.json` says which model the page runs: its folder
(`path`), name, size, training tokens, download size and model card link. The page reads it on every visit, so
changing this one file switches the model and its name and size everywhere on the page (title, note above the
chat, answers, safety and price notes, share image).
The page's prompt, sampling settings, safety and price guards and output clean-up are in `web/ask-core.js`.

## About the test

`training/bench/crypto_mcq.jsonl` holds 40 multiple-choice crypto questions. The model scores each answer's
likelihood, so it does not need to chat. Random guessing scores 25%. Early small models may score close to random;
what matters is the change from version to version and the gap to general models of the same size. Changing the
questions breaks comparisons with earlier versions: add new questions in a separate file.

## What is published and what is not

- Published: model weights, tokenizer, model card (dataset root, document/token/site counts, test result).
- Not published: the crawled text itself. It belongs to the sites it came from.
