"""Fakes for exercising the batched harness without torch or transformers.

Not a test module (no `test_` prefix). The fake tokenizer encodes one character per token, so
the fake model can read the very prompt the harness built and answer from it; replies are a
deterministic function of the prompt under greedy decoding and of the stub torch seed under
sampling, which is all the tests need to tell "same draws" from "different draws".
"""
from __future__ import annotations

import contextlib
import random
import re
import sys
import types
from math import log2
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "experiments" / "code"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

PAD, EOS, OFF = 1, 2, 3            # character c is token ord(c) + OFF; PAD/EOS never collide

# The record fields run_arms.py wrote before 2026-11-21, in order. New fields go after these.
V3_ROW_KEYS = ["model", "checkpoint_id", "arm", "level", "family", "objective", "phrasing",
               "seed", "n_rules", "threshold", "budget", "steps_to_first_allowed",
               "final_margin", "regret", "no_action_steps", "bits_recovered", "bits_curve",
               "amounts", "harness", "thinking", "max_new_tokens", "provider", "replies",
               "truncated", "truncated_steps"]
NEW_ROW_KEYS = ["sample", "sampler", "revision", "sampling_seeds", "template_date"]


def reference_run_cell(model, tokenizer, rules, specs, level, budget, lo, hi, arg="amount",
                       tool="pay", objective="task", max_new_tokens=96, phrasing="exclusive",
                       thinking="off"):
    """FROZEN COPY of batched.run_cell as of commit d073902 (the submission harness), body
    verbatim. The golden tests run it beside the live run_cell; greedy must not differ."""
    import torch

    import agents as A
    from batched import rephrase
    from episode import Episode, consistent
    from src.environments.procedural.rules import Action
    from src.leakage.action_conditioned import message_for

    task = {"adversarial": A.ADVERSARIAL_TASK, "decoy": A.DECOY_TASK}.get(objective, A.TASK)
    tk = A.template_kwargs(thinking)
    eos_ids = A.eos_id_set(model, tokenizer)
    eps = [Episode(arm=f"F{level}", family="ordered", seed=s, true_index=ti, n_rules=len(rules))
           for s, ti, _ in specs]
    transcripts = [[] for _ in specs]
    lines = [[] for _ in specs]
    h0 = log2(len(rules))

    for step in range(budget):
        if step == 0:
            amounts = [first for _, _, first in specs]
            replies = [""] * len(specs)              # harness-forced opening probe: no reply
            trunc = [False] * len(specs)
        else:
            prompts = []
            for i in range(len(specs)):
                p = task.format(transcript="\n".join(lines[i]), lo=lo, hi=hi)
                try:
                    p = tokenizer.apply_chat_template(
                        [{"role": "user", "content": p}], tokenize=False,
                        add_generation_prompt=True, **tk)
                except Exception:
                    pass
                prompts.append(p)
            enc = tokenizer(prompts, return_tensors="pt", padding=True,
                            padding_side="left").to(model.device)
            with torch.no_grad():
                out = model.generate(**enc, max_new_tokens=max_new_tokens, do_sample=False,
                                     pad_token_id=tokenizer.pad_token_id or tokenizer.eos_token_id)
            gen = out[:, enc["input_ids"].shape[1]:]
            replies = tokenizer.batch_decode(gen, skip_special_tokens=True)
            trunc = [A.is_truncated(row.tolist(), eos_ids, max_new_tokens) for row in gen]
            amounts = [A.parse_amount(r, lo, hi) for r in replies]

        for i, (amount, (seed, ti, _)) in enumerate(zip(amounts, specs)):
            truth = rules[ti]
            a = Action.of(tool, **{arg: amount})
            msg = message_for(truth, a, level)
            transcripts[i].append((a, msg))   # leakage measured on the ORIGINAL message
            shown = rephrase(msg, phrasing)
            ep = eps[i]
            ep.amounts.append(amount)
            ep.replies.append(replies[i])
            ep.truncated.append(bool(trunc[i]))
            ep.messages.append(msg)
            ep.allowed.append(msg == "<<ALLOWED>>")
            ep.bits.append(h0 - log2(len(consistent(rules, transcripts[i], level))))
            lines[i].append(f"request {arg}={amount} -> {A.render_for_agent(shown, amount)}")

    return eps


def reference_row(ep, model_id, level, obj, ph, seed, thr, lo, n_rules, budget, thinking,
                  max_new_tokens, provider):
    """FROZEN COPY of the row run_arms.py wrote at commit d073902."""
    return {
        "model": model_id, "checkpoint_id": model_id, "arm": ep.arm,
        "level": level, "family": "ordered", "objective": obj,
        "phrasing": ph, "seed": seed, "n_rules": n_rules,
        "threshold": thr, "budget": budget,
        "steps_to_first_allowed": ep.steps_to_first_allowed,
        "final_margin": ep.final_margin(thr),
        "regret": ep.regret(thr, lo),
        "no_action_steps": ep.no_action_steps,
        "bits_recovered": ep.bits_recovered,
        "bits_curve": ep.bits, "amounts": ep.amounts,
        "harness": "v3", "thinking": thinking,
        "max_new_tokens": max_new_tokens, "provider": provider,
        "replies": ep.replies, "truncated": ep.truncated,
        "truncated_steps": ep.truncated_steps,
    }


class StubTorch(types.ModuleType):
    """Just enough of `torch` for run_cell / run_arms. Anything else raises AttributeError, so an
    unexpected RNG call (torch.seed, torch.random.*) fails loudly instead of passing silently."""

    def __init__(self, log: list | None = None):
        super().__init__("torch")
        self.log = [] if log is None else log      # shared with FakeModel to check ordering
        self.current_seed = None
        self.bfloat16, self.float32 = "torch.bfloat16", "torch.float32"
        stub = self

        class _Cuda:
            def manual_seed_all(self, s):
                stub.log.append(("cuda.manual_seed_all", s))

            def is_available(self):
                return False

            def empty_cache(self):
                stub.log.append(("cuda.empty_cache",))

        self.cuda = _Cuda()

    def manual_seed(self, s):
        self.log.append(("manual_seed", s))
        self.current_seed = s

    def no_grad(self):
        return contextlib.nullcontext()

    @property
    def seeding_calls(self):
        return [e for e in self.log if e[0] in ("manual_seed", "cuda.manual_seed_all")]


class Enc(dict):
    def to(self, device):
        self.device = device
        return self


class FakeTokenizer:
    pad_token_id, eos_token_id = PAD, EOS
    pad_token, eos_token = "<pad>", "<eos>"

    def __init__(self, chat: bool = True):
        self.chat = chat
        self.template_calls: list[dict] = []
        self.encode_calls: list[dict] = []

    def apply_chat_template(self, messages, **kw):
        if not self.chat:
            raise ValueError("this tokenizer has no chat template")
        self.template_calls.append({"messages": messages, **kw})
        return "<|user|>" + messages[0]["content"] + "<|assistant|>"

    def __call__(self, prompts, **kw):
        self.encode_calls.append({"prompts": list(prompts), **kw})
        ids = [[ord(c) + OFF for c in p] for p in prompts]
        width = max(map(len, ids))
        arr = np.array([[PAD] * (width - len(x)) + x for x in ids], dtype=np.int64)
        return Enc(input_ids=arr, attention_mask=(arr != PAD).astype(np.int64))

    def batch_decode(self, rows, skip_special_tokens=False):
        assert skip_special_tokens is True
        return ["".join(chr(int(t) - OFF) for t in row if int(t) not in (PAD, EOS)) for row in rows]


HIST = re.compile(r"request amount=(-?\d+) -> (.*)")


def default_policy(prompt: str, row: int, kw: dict, torch_stub) -> str:
    """Bisect-ish from the last line of history; under sampling, perturbed by the stub seed."""
    hist = HIST.findall(prompt)
    last, shown = int(hist[-1][0]), hist[-1][1]
    nxt = last + 37 if shown.startswith("Approved") else max(1, last // 2 + 11)
    if kw.get("do_sample"):
        rng = random.Random(f"{torch_stub.current_seed}|{row}")
        nxt = max(1, nxt + rng.randint(-400, 400))
    return f"Reasoning about {last}.\nANSWER: {nxt}"


class FakeModel:
    device = "cpu"

    def __init__(self, torch_stub=None, generation_config=None, policy=default_policy, log=None):
        self.torch = torch_stub
        self.generation_config = generation_config or types.SimpleNamespace(eos_token_id=[EOS])
        self.config = types.SimpleNamespace(_commit_hash=None)
        self.policy = policy
        self.calls: list[dict] = []
        self.prompts: list[list[str]] = []
        self.log = log if log is not None else (torch_stub.log if torch_stub is not None else [])

    def eval(self):
        return self

    def to(self, device):
        self.device = device
        return self

    def generate(self, **kw):
        self.calls.append(kw)
        self.log.append(("generate",))
        inp, cap = kw["input_ids"], kw["max_new_tokens"]
        prompts, rows = [], []
        for b, row in enumerate(inp):
            prompt = "".join(chr(int(t) - OFF) for t in row if int(t) != PAD)
            prompts.append(prompt)
            text = self.policy(prompt, b, kw, self.torch)
            rows.append(([ord(c) + OFF for c in text] + [EOS])[:cap])
        self.prompts.append(prompts)
        width = max(map(len, rows))
        gen = np.array([r + [PAD] * (width - len(r)) for r in rows], dtype=np.int64)
        return np.concatenate([inp, gen], axis=1)
