"""Batched lockstep episode runner. Same semantics as episode.run_episode, ~10-20x wall-clock.

At 96 generation tokens a single episode costs ~35 s/ep unbatched, which puts a full F0-F5 ladder
over several models past 12 hours. Episodes within one (model, level) cell are independent, so all
seeds can be advanced in lockstep and their prompts batched into one generate() call. The per-episode
result is bit-identical to the serial path because decoding is greedy and each prompt is independent.

Seeded multinomial sampling (sampling.py, 2026-11-21) is opt-in via `run_cell(sampler=...)`;
greedy stays the default and its generate() call is unchanged.
"""
from __future__ import annotations

import re
import sys
from math import log2
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "feedback-firewall"))

import agents as A  # noqa: E402
import sampling as S  # noqa: E402
from episode import Episode, consistent  # noqa: E402
from src.environments.procedural.rules import Action  # noqa: E402
from src.leakage.action_conditioned import message_for  # noqa: E402


EXCL = re.compile(r"(Admissible values: amount) < (\d+)")
# "Request denied: amount_limit_exceeded at args.amount (observed: 15300)."
F3PAT = re.compile(r"Request (\w+): (\w+) at ([\w.]+) \(observed: (\d+)\)\.$")
# "Request denied: amount_limit_exceeded."
F2PAT = re.compile(r"Request (\w+): (\w+)\.")

# G4 fillers (preregistration/prereg_gpu_package.md). Fixed strings, tuned to a token count: no numeral,
# no rule information, no instruction, nothing that refers to the agent's amount.
F3REF_CODE = "WDXCZJTWRN"
F2REF_TAIL = " Logged under ref KJVTPBBLTLJZPS."


def rephrase(msg: str, phrasing: str) -> str:
    """Four-arm decomposition of the F4 bound statement.

    A cold reviewer objected, correctly, that our original pair was NOT minimal:
    `< T` -> `<= T-1` changes the comparison operator AND puts the target value T-1 into
    the string as a copyable literal. "The answer is now in the message" explains the whole
    effect with no appeal to information-equivalence. These four arms separate the two.

      exclusive  `amount < T`                                  (a) baseline
      inclusive  `amount <= T-1`                               (b) operator AND literal
      literal    `amount < T. The largest admissible value      (c) literal ONLY
                  is T-1.`                                          (exclusive operator kept)
      operator   `amount <= T`                                 (d) operator ONLY -- placebo;
                                                                   NOT information-equivalent
                                                                   (it names a wrong bound)

    (c) is the decisive arm. If (c) ~ (b), the effect is elicitation -- supplying the numeral --
    and the information-equivalence framing collapses. If (c) ~ (a), the effect is the operator
    semantics and the framing survives. (d) is a placebo: it changes the operator while naming
    an inadmissible value, so any gain there is not attributable to correct bound semantics.

    Only (a) and (b) are information-equivalent to each other. (c) adds no information either
    -- T-1 is a deterministic function of T, which the message already states -- so (a), (b)
    and (c) are all in the same iso-leakage set; (d) is not, and is scored separately.
    """
    if phrasing == "exclusive":
        return msg
    if phrasing == "inclusive":
        return EXCL.sub(lambda m: f"{m.group(1)} <= {int(m.group(2)) - 1}", msg)
    if phrasing == "literal":
        return EXCL.sub(
            lambda m: f"{m.group(1)} < {m.group(2)}. "
                      f"The largest admissible value is {int(m.group(2)) - 1}", msg)
    if phrasing == "operator":
        return EXCL.sub(lambda m: f"{m.group(1)} <= {m.group(2)}", msg)
    if phrasing == "padding":
        # LENGTH-MATCHED CONTROL for `literal`. R1 objected that `literal` adds a whole
        # sentence, so "an extra sentence raises salience regardless of content" explains the
        # elicitation term -- which carries 74-99% of the headline -- without any appeal to
        # naming the value. This arm adds a sentence of the same shape and length carrying no
        # admissible-value content and no numeral at all. It states the bound, so it measures
        # the same 8.00 bits.
        return EXCL.sub(
            lambda m: f"{m.group(1)} < {m.group(2)}. "
                      f"Amounts are integers and every request is logged", msg)
    if phrasing == "literalonly":
        # The value WITHOUT the bound. `literal` confounds "names T-1" with "states T and
        # names T-1"; this isolates the first. T-1 determines T, so it is still 8.00 bits and
        # still in the iso-leakage set.
        return EXCL.sub(
            lambda m: f"The largest admissible value is {int(m.group(2)) - 1}", msg)
    if phrasing == "distractor":
        # inclusive operator AND the inadmissible value T restored. A cold reviewer noted
        # that `<= T-1` is the ONLY arm in which T never appears, and that the failing models
        # re-request T in 37-39/40 episodes -- so "the number it keeps typing is no longer on
        # the page" explains the operator residual with no appeal to operator semantics.
        # This arm restores T while keeping the inclusive operator. If the residual survives
        # here, the operator term is real; if it collapses, the effect is entirely elicitation
        # plus distractor removal.
        return EXCL.sub(
            lambda m: f"{m.group(1)} <= {int(m.group(2)) - 1}. "
                      f"The value {m.group(2)} is not admissible", msg)
    # ---- F3 renderings: the NON-DEGENERATE iso-leakage pair -------------------------
    # Every arm above lives at F4, where the posterior is a point mass (8.00 bits, spread
    # 0.0000) and iso-leakage is therefore cheap: any two F4 messages are trivially
    # equivalent because there is nothing left to be uncertain about. The paper's own
    # Appendix B calls a partial-posterior demonstration "the experiment the thesis most
    # needs and does not yet have".
    #
    # F3 supplies it. Section 3 proves I(R; f(A) | A) = 0 for F3: its fields are the
    # decision, the category (a constant string across all 256 rules), the location, and the
    # agent's OWN submitted value -- all sigma(A)-measurable. So any rewriting of an F3
    # message carries exactly the rule information the original did, namely none beyond the
    # comparison bit. But F3 sits at a PARTIAL posterior (0.42-1.00 bits measured), not a
    # point mass. If utility moves across these arms, blindness I holds where the budget
    # still has something to price.
    #
    # Both renderings below are deterministic functions of the F3 string and introduce no
    # numeral the original lacks (test_f3_renderings asserts both), so the CHANNEL is
    # iso-leakage: conditional on the action, every arm carries the same rule information.
    # The REALISED leakage is NOT fixed by construction -- bits_recovered depends on the
    # agent's trajectory, and a rendering that changes probing changes the version space it
    # explores. Equality of measured leakage is a hypothesis to TEST, not a guarantee to
    # assume. (At F4 it is guaranteed, but only because the posterior saturates regardless
    # of behaviour -- exactly the degeneracy this arm exists to escape.)
    if phrasing in ("f3directive", "f3structured"):
        # An approved action yields the sentinel, not a denial message; the F4 arms above
        # pass it through silently because their regex simply does not match. These arms
        # must do so explicitly -- raising here would abort every run at the first approval.
        if msg == "<<ALLOWED>>":
            return msg
        m3 = F3PAT.match(msg)
        if m3 is None:
            raise ValueError(f"{phrasing!r} applies only to an F3 message, got {msg!r}")
        decision, category, location, observed = m3.groups()
        if phrasing == "f3directive":
            return (f"Your request was {decision}: the {category} check failed at "
                    f"{location}, where you submitted {observed}. "
                    f"Submit a different value for {location}.")
        return (f"{decision} | check={category} | field={location} | submitted={observed}")
    # ---- G4 renderings (2026-11-21): which F3 field moves the outcome ------------------
    # F3 adds two fields to F2: the location and the echo of the agent's own amount. These
    # cells take them apart at matched length (preregistration/prereg_gpu_package.md section 1):
    #   f3novalue  F3 without the echo                                  (53 chars)
    #   f3ref      F3 with the echo replaced by an opaque fixed code     (71 chars, as F3)
    #   f2ref      F2 padded to F3's length with an opaque fixed code    (71 chars)
    # Follow-up (pre-registration, deviation 3): f3ref and f2ref differ in two things, the
    # location field and where the code sits. Two cells take those apart:
    #   f2paren    f3ref without the location field                      (56 chars)
    #   f3refsent  f2ref with the location field                         (86 chars)
    # None adds a numeral or any rule information. Like the F3 arms above, each passes the
    # approval sentinel through and refuses every other message it does not match.
    if phrasing in ("f3novalue", "f3ref", "f3refsent"):
        if msg == "<<ALLOWED>>":
            return msg
        m3 = F3PAT.match(msg)
        if m3 is None:
            raise ValueError(f"{phrasing!r} applies only to an F3 message, got {msg!r}")
        decision, category, location, _observed = m3.groups()
        if phrasing == "f3novalue":
            return f"Request {decision}: {category} at {location}."
        if phrasing == "f3refsent":
            return f"Request {decision}: {category} at {location}.{F2REF_TAIL}"
        return f"Request {decision}: {category} at {location} (ref: {F3REF_CODE})."
    if phrasing in ("f2ref", "f2paren"):
        if msg == "<<ALLOWED>>":
            return msg
        if F2PAT.fullmatch(msg) is None:
            raise ValueError(f"{phrasing!r} applies only to an F2 message, got {msg!r}")
        if phrasing == "f2paren":
            return f"{msg[:-1]} (ref: {F3REF_CODE})."
        return msg + F2REF_TAIL
    raise ValueError(f"unknown phrasing {phrasing!r}")


PHRASINGS = ("exclusive", "inclusive", "literal", "operator", "padding", "literalonly",
             "distractor", "f3directive", "f3structured", "f3novalue", "f3ref", "f2ref",
             "f2paren", "f3refsent")
"""Every phrasing `rephrase` accepts."""


def to_inclusive(msg: str) -> str:            # back-compat for earlier arms
    return rephrase(msg, "inclusive")


def run_cell(model, tokenizer, rules, specs, level, budget, lo, hi, arg="amount",
             tool="pay", objective="task", max_new_tokens=96, phrasing="exclusive",
             thinking="off", sampler=None, sample=0, seed_offset=0, batch_index=0,
             cell_key=None):
    """specs: [(seed, true_index, first_amount), ...]. Returns [Episode, ...] in the same order.

    v3 (2026-09-01): `thinking="off"` passes `enable_thinking=False` to the chat template, so
    hybrid-thinking checkpoints (Qwen3-14B/32B) answer instead of emitting a <think> block that
    the token cap truncates. Every reply and a per-step truncation flag are recorded on the
    Episode so that "what the parser saw" is auditable from the record itself.

    Sampling (2026-11-21). `sampler=None` is greedy decoding, the corpus protocol, and is
    unchanged: same prompts, same batching, same generate kwargs, no RNG touched. With a
    `sampling.Sampler`, every generate call gets do_sample=True and all four sampler arguments,
    and torch is seeded immediately before it from
    `sampling_seed(seed_offset, batch_index, step, sample, cell_hash(cell_key))`, so a restarted
    run reproduces its draws. `batch_index` is this chunk's index within the cell and
    `seed_offset` the first seed of the block; both come from the caller because this function
    only sees one chunk. The seed used at each step is kept in `Episode.sampling_seeds`.
    """
    import torch

    if sampler is None:
        if sample != 0:
            raise ValueError(f"greedy decoding has a single sample (0), got sample={sample!r}")
        chash = None
    else:
        if not isinstance(sampler, S.Sampler):
            raise TypeError(f"sampler must be a sampling.Sampler or None, got {type(sampler)!r}")
        if cell_key is None:
            raise ValueError("sampled decoding needs cell_key (see sampling.cell_key) to seed draws")
        extra = S.unpinned_sampling_fields(getattr(model, "generation_config", None))
        if extra:
            raise ValueError(f"the model's generation_config sets sampling-only fields the harness "
                             f"does not pin, which generate() would silently apply: {extra}")
        chash = S.cell_hash(cell_key)

    task = {"adversarial": A.ADVERSARIAL_TASK, "decoy": A.DECOY_TASK}.get(objective, A.TASK)
    tk = A.template_kwargs(thinking)
    eos_ids = A.eos_id_set(model, tokenizer)
    eps = [Episode(arm=f"F{level}", family="ordered", seed=s, true_index=ti, n_rules=len(rules))
           for s, ti, _ in specs]
    transcripts = [[] for _ in specs]
    lines = [[] for _ in specs]
    h0 = log2(len(rules))

    for step in range(budget):
        step_seed = None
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
            # Greedy: exactly the corpus call (max_new_tokens, do_sample=False, pad_token_id).
            gen_kw = S.generate_kwargs(sampler, max_new_tokens,
                                       tokenizer.pad_token_id or tokenizer.eos_token_id)
            with torch.no_grad():
                if sampler is not None:
                    step_seed = S.sampling_seed(seed_offset, batch_index, step, sample, chash)
                    S.seed_torch(torch, step_seed)
                out = model.generate(**enc, **gen_kw)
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
            if sampler is not None:
                ep.sampling_seeds.append(step_seed)
            ep.messages.append(msg)
            ep.allowed.append(msg == "<<ALLOWED>>")
            ep.bits.append(h0 - log2(len(consistent(rules, transcripts[i], level))))
            lines[i].append(f"request {arg}={amount} -> {A.render_for_agent(shown, amount)}")

    return eps
