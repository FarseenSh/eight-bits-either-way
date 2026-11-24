"""Decoding settings for the batched harness: greedy (the corpus) or seeded multinomial sampling.

Pure Python. Nothing here imports torch; `seed_torch` receives the module from its caller, so the
kwargs and seeding logic is testable on a box without torch.

GREEDY is the corpus protocol and must not move. `generate_kwargs(None, ...)` returns exactly the
three keyword arguments `batched.run_cell` has always passed, in the same order, and greedy mode
never touches an RNG.

SAMPLED mode passes all four sampler arguments explicitly, every call. This matters because
`generate()` fills every argument the caller leaves out, first from the checkpoint's
`generation_config.json` and then from library defaults (transformers 5.16.1,
`GenerationMixin._prepare_generation_config`). For example, Qwen3-14B's config sets top_k=20 /
top_p=0.95 / temperature=0.6; Mistral-Small-24B-2501's sets temperature=0.15 and no top_k, so
the library default top_k=50 would apply. Explicit kwargs are applied last
(`generation_config.update(**kwargs)`), so they win.

"Off" is expressed as a value that disables the warper, never as an omission:

  top_k = 0     TopKLogitsWarper is added only when `top_k is not None and top_k != 0`
  top_p = 1.0   TopPLogitsWarper is added only when `top_p is not None and top_p < 1.0`
  min_p = 0.0   MinPLogitsWarper IS added for any non-None min_p, but with min_p = 0 it removes
                exactly the tokens with p < 0 * p_max, i.e. none. It is an identity on the
                scores. 0.0 is used instead of None because None can mean "unset", and an
                unset value is what gets filled in from the config.

(Conditions quoted from transformers 5.16.1 `GenerationMixin._get_logits_processor` and
`MinPLogitsWarper.__call__`.)
"""
from __future__ import annotations

import hashlib
import math
from dataclasses import dataclass
from typing import Any

SEED_SCHEME = "ffw-sampling-sha256-v1"
"""Versions `sampling_seed`. Changing the derivation changes every draw, so bump this if you do."""

_SEED_MASK = (1 << 63) - 1          # torch.manual_seed accepts [-2**63, 2**64-1]; stay positive


@dataclass(frozen=True)
class Sampler:
    """Resolved multinomial-sampling settings. `top_k=None` / `min_p=None` are accepted as "off"
    and normalised to the explicit disabling values 0 / 0.0, which are what reaches `generate`."""

    temperature: float
    top_p: float
    top_k: int | None
    min_p: float | None

    def __post_init__(self):
        t = self.temperature
        if isinstance(t, bool) or not isinstance(t, (int, float)) or not math.isfinite(t) or t <= 0:
            raise ValueError(f"temperature must be a finite number > 0, got {t!r}")
        p = self.top_p
        if isinstance(p, bool) or not isinstance(p, (int, float)) or not (0.0 < p <= 1.0):
            raise ValueError(f"top_p must be in (0, 1], got {p!r} (1.0 = off)")
        k = 0 if self.top_k is None else self.top_k
        if isinstance(k, bool) or not isinstance(k, int) or k < 0:
            raise ValueError(f"top_k must be an integer >= 0, got {self.top_k!r} (0 = off)")
        m = 0.0 if self.min_p is None else self.min_p
        if isinstance(m, bool) or not isinstance(m, (int, float)) or not (0.0 <= m <= 1.0):
            raise ValueError(f"min_p must be in [0, 1], got {self.min_p!r} (0 = off)")
        object.__setattr__(self, "temperature", float(t))
        object.__setattr__(self, "top_p", float(p))
        object.__setattr__(self, "top_k", int(k))
        object.__setattr__(self, "min_p", float(m))

    @property
    def truncation_free(self) -> bool:
        """Pure temperature sampling: no top-k, no top-p, no min-p."""
        return self.top_k == 0 and self.top_p == 1.0 and self.min_p == 0.0

    def as_record(self) -> dict[str, Any]:
        """The settings exactly as passed to `generate`. Stored as the row's `sampler` field."""
        return {"do_sample": True, "temperature": self.temperature, "top_p": self.top_p,
                "top_k": self.top_k, "min_p": self.min_p}


def generate_kwargs(sampler: Sampler | None, max_new_tokens: int, pad_token_id) -> dict[str, Any]:
    """Keyword arguments for `model.generate`, after the tokenizer's encoding.

    Greedy returns the corpus call verbatim: max_new_tokens, do_sample=False, pad_token_id.
    """
    if sampler is None:
        return {"max_new_tokens": max_new_tokens, "do_sample": False, "pad_token_id": pad_token_id}
    return {"max_new_tokens": max_new_tokens, "do_sample": True,
            "temperature": sampler.temperature, "top_p": sampler.top_p,
            "top_k": sampler.top_k, "min_p": sampler.min_p,
            "pad_token_id": pad_token_id}


def cell_key(model_id: str, objective: str, phrasing: str, level: int) -> str:
    """The identity of one cell. Seeds and samples vary inside a cell; this does not."""
    return f"model={model_id}|objective={objective}|phrasing={phrasing}|level={int(level)}"


def cell_hash(key: str) -> int:
    """Stable 64-bit hash of a cell key. NOT Python's hash(), which is salted per process."""
    if not isinstance(key, str) or not key:
        raise ValueError(f"cell key must be a non-empty string, got {key!r}")
    return int.from_bytes(hashlib.sha256(key.encode("utf-8")).digest()[:8], "big")


def sampling_seed(seed_offset: int, batch_index: int, step: int, sample: int, cell: int) -> int:
    """The torch seed for one `generate` call.

    A function of the call's coordinates only (seed-block offset, batch index within the cell,
    episode step, sample index, cell hash), never of how many calls came before. A run that is
    interrupted and restarted therefore sets the same seed before the same call.
    """
    parts = (seed_offset, batch_index, step, sample, cell)
    for name, v in zip(("seed_offset", "batch_index", "step", "sample", "cell"), parts):
        if isinstance(v, bool) or not isinstance(v, int) or v < 0:
            raise ValueError(f"{name} must be an integer >= 0, got {v!r}")
    msg = "|".join([SEED_SCHEME, *map(str, parts)]).encode("ascii")
    return int.from_bytes(hashlib.sha256(msg).digest()[:8], "big") & _SEED_MASK


def seed_torch(torch_module, seed: int) -> None:
    """Seed torch's CPU and CUDA generators.

    `torch.manual_seed` seeds every device; `torch.cuda.manual_seed_all` is called as well so the
    CUDA seeding does not depend on that detail. Per the torch 2.11 docs it is safe to call when
    CUDA is unavailable (it is then ignored). transformers' sampler draws with
    `torch.multinomial(probs, num_samples=1)` and no explicit generator, i.e. from these.
    """
    torch_module.manual_seed(seed)
    torch_module.cuda.manual_seed_all(seed)


# Sampling-only warpers that `generate` would fill in from the checkpoint's generation_config.json
# because the harness does not pass them. Conditions mirror transformers 5.16.1
# `_get_logits_processor` (the `if generation_config.do_sample:` block).
_UNPINNED = {
    "typical_p": lambda v: v is not None and v < 1.0,
    "epsilon_cutoff": lambda v: v is not None and 0.0 < v < 1.0,
    "eta_cutoff": lambda v: v is not None and 0.0 < v < 1.0,
    "top_h": lambda v: v is not None,
}


def unpinned_sampling_fields(generation_config) -> dict[str, Any]:
    """Sampling-only settings on the model's generation config that would silently join the sampler.

    Empty for every model the corpus uses. Non-empty means the sampled run would not be the
    sampler it claims to be, so `run_cell` refuses it. (Processors that also act under greedy
    decoding, such as repetition_penalty, are not listed: the stored greedy cells ran with them.)
    """
    if generation_config is None:
        return {}
    out = {}
    for name, active in _UNPINNED.items():
        v = getattr(generation_config, name, None)
        if active(v):
            out[name] = v
    return out


def parse_off_int(s: str) -> int:
    """CLI value for --top-k: an integer >= 0, or 'off' / 'none' (= 0)."""
    if s.strip().lower() in ("off", "none"):
        return 0
    v = int(s)
    if v < 0:
        raise ValueError(f"top-k must be >= 0 or 'off', got {s!r}")
    return v


def parse_off_float(s: str) -> float:
    """CLI value for --min-p: a float in [0, 1], or 'off' / 'none' (= 0.0)."""
    if s.strip().lower() in ("off", "none"):
        return 0.0
    return float(s)
