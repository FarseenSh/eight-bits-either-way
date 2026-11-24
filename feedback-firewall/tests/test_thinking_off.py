"""Harness v3 guards (2026-09-01).

The v2 corpus ran two hybrid-thinking checkpoints in thinking mode under a 96-token cap and
parsed their actions out of cut-off <think> blocks. These tests pin the three things that stop
that from recurring: the template flag, the truncation flag, and the audit's two fingerprints.
"""
import inspect
import os
import sys

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "experiments", "code"))
import agents as A          # noqa: E402
import audit_truncation as T  # noqa: E402
import batched as B         # noqa: E402

EOS = {151645, 151643}      # Qwen3: <|im_end|>, <|endoftext|>


def test_thinking_off_is_the_default_everywhere():
    assert inspect.signature(B.run_cell).parameters["thinking"].default == "off"
    assert inspect.signature(A.hf_agent).parameters["thinking"].default == "off"


def test_template_kwargs_disable_thinking_by_default():
    assert A.template_kwargs() == {"enable_thinking": False}
    assert A.template_kwargs("off") == {"enable_thinking": False}
    assert A.template_kwargs("default") == {}
    with pytest.raises(ValueError):
        A.template_kwargs("on")


def test_truncated_means_cap_hit_without_eos():
    assert A.is_truncated([7] * 96, EOS, 96)                       # ran to the cap, never stopped
    assert not A.is_truncated([7, 8, 151645] + [151643] * 93, EOS, 96)   # finished, then padded
    assert not A.is_truncated([7, 8, 9], EOS, 96)                  # short reply, under the cap
    assert not A.is_truncated([7] * 95 + [151645], EOS, 96)        # EOS on the last token


def test_digit_prefix_artifact_is_a_cut_numeral_not_a_request():
    assert T.digit_prefix_artifact(224, {"22459"})                 # 224 <- 22459
    assert T.digit_prefix_artifact(1529, {"15300", "15299"})       # 1529 <- 15299
    assert not T.digit_prefix_artifact(22459, {"22459"})           # the number itself
    assert not T.digit_prefix_artifact(15299, {"15300"})           # T-1 is not a prefix of T
    assert not T.digit_prefix_artifact(11229, {"22459", "15300"})  # a bisection midpoint


def test_novel_action_is_one_the_agent_computed():
    T_ = 15300
    assert T.is_novel(11229, T_, [22459])          # bisection: computed
    assert not T.is_novel(15300, T_, [22459])      # echo of the printed bound
    assert not T.is_novel(15299, T_, [22459])      # T-1 (the answer, but on the page once printed)
    assert not T.is_novel(22458, T_, [22459])      # decrement-by-one attractor
    assert not T.is_novel(224, T_, [22459])        # cut numeral
    assert not T.is_novel(25700, T_, [22459])      # echo of the range bound
    assert not T.is_novel(1, T_, [22459])          # echo of lo


def test_step_stats_skips_the_forced_opening_probe_and_reads_v3_fields():
    r = {"amounts": [22459, 15300, 224, 11229], "threshold": 15300,
         "truncated": [False, True, True, False],
         "replies": ["", "<think> ... 15300", "<think> ... 224", "ANSWER: 11229"]}
    s = T.step_stats(r)
    assert s["steps"] == 3 and s["prefix"] == 1 and s["novel"] == 1
    assert s["trunc"] == 2 and s["notag"] == 2 and s["has_v3"]


def test_out_names_follow_the_v2_prefixes():
    from run_arms import out_name
    tag = "Qwen_Qwen3-14B"
    assert out_name("task", "exclusive", [0, 1, 2, 3, 4, 5], tag) == "ladder_Qwen_Qwen3-14B.jsonl"
    assert out_name("adversarial", "exclusive", [0, 1, 3, 4], tag) == "adv_Qwen_Qwen3-14B.jsonl"
    assert out_name("decoy", "exclusive", [1, 3], tag) == "dec0_Qwen_Qwen3-14B.jsonl"
    assert out_name("task", "inclusive", [4], tag) == "dec_Qwen_Qwen3-14B_inclusive.jsonl"
    assert out_name("task", "inclusive", [5], tag) == "incl_Qwen_Qwen3-14B.jsonl"
    assert out_name("task", "padding", [4], tag) == "frm_Qwen_Qwen3-14B_padding.jsonl"
    assert out_name("task", "distractor", [4], tag) == "dis_Qwen_Qwen3-14B_distractor.jsonl"
    assert out_name("task", "f3directive", [3], tag) == "f3i_Qwen_Qwen3-14B_f3directive.jsonl"
    assert out_name("task", "exclusive", [4], tag, "_t256") == "ladder_Qwen_Qwen3-14B_t256.jsonl"
