"""OKrawl model configurations.

The architecture matches Llama (RMSNorm, RoPE, SwiGLU, pre-norm, no biases, tied input and output embeddings),
so trained weights load in Hugging Face `transformers` as LlamaForCausalLM with no custom code.

The ladder matches the site's "Road to the next model" bar: each version is trained once the dataset reaches its
target token count. Targets follow the data the models need, not the calendar: OKrawl-4 sits near the
compute-optimal ~10 tokens per parameter, so the ladder takes months to climb.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field


@dataclass
class ModelConfig:
    name: str
    vocab_size: int = 32000
    dim: int = 512
    n_layers: int = 8
    n_heads: int = 8
    n_kv_heads: int = 8
    ffn_dim: int = 1408
    max_seq_len: int = 1024
    rope_theta: float = 10000.0
    norm_eps: float = 1e-5
    tie_embeddings: bool = True
    # Training defaults (overridable from the command line)
    target_tokens: int = 100_000_000
    lr: float = 1e-3
    batch_tokens: int = 131_072
    extra: dict = field(default_factory=dict)

    @property
    def head_dim(self) -> int:
        return self.dim // self.n_heads

    def param_count(self) -> int:
        d, f, L = self.dim, self.ffn_dim, self.n_layers
        kv = self.n_kv_heads * self.head_dim
        attn = d * d * 2 + d * kv * 2
        mlp = 3 * d * f
        norms = 2 * d
        emb = self.vocab_size * d * (1 if self.tie_embeddings else 2)
        return L * (attn + mlp + norms) + emb + d

    def to_dict(self) -> dict:
        return asdict(self)


LADDER: dict[str, ModelConfig] = {
    # ~42M parameters, 100M tokens
    "okrawl-1": ModelConfig("okrawl-1", dim=512, n_layers=8, n_heads=8, n_kv_heads=8, ffn_dim=1408,
                            target_tokens=100_000_000, lr=1.5e-3, batch_tokens=131_072),
    # ~125M parameters, 1B tokens
    "okrawl-2": ModelConfig("okrawl-2", dim=768, n_layers=14, n_heads=12, n_kv_heads=12, ffn_dim=2048,
                            target_tokens=1_000_000_000, lr=1e-3, batch_tokens=262_144),
    # ~350M parameters, 4B tokens
    "okrawl-3": ModelConfig("okrawl-3", dim=1024, n_layers=24, n_heads=16, n_kv_heads=16, ffn_dim=2816,
                            target_tokens=4_000_000_000, lr=6e-4, batch_tokens=524_288),
    # ~1B parameters, 10B tokens
    "okrawl-4": ModelConfig("okrawl-4", dim=2048, n_layers=20, n_heads=16, n_kv_heads=8, ffn_dim=5632,
                            max_seq_len=2048, target_tokens=10_000_000_000, lr=3e-4, batch_tokens=1_048_576),
    # Tests only: trains in seconds on a CPU
    "tiny": ModelConfig("tiny", vocab_size=2048, dim=64, n_layers=2, n_heads=4, n_kv_heads=2, ffn_dim=176,
                        max_seq_len=128, target_tokens=200_000, lr=3e-3, batch_tokens=4096),
}


def get_config(name: str, vocab_size: int | None = None) -> ModelConfig:
    if name not in LADDER:
        raise SystemExit(f"Unknown model: {name}. Options: {', '.join(LADDER)}")
    cfg = ModelConfig(**LADDER[name].to_dict())
    if vocab_size:
        cfg.vocab_size = vocab_size
    return cfg
