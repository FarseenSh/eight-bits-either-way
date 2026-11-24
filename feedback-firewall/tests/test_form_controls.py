"""The two arms that close the elicitation confound.

`literal` adds a sentence AND names the value. Those are two manipulations, and 74-99% of the
paper's headline rests on the pair. `padding` adds a sentence without the value; `literalonly`
names the value without the bound. All four must remain in the same iso-leakage set, or the
comparison is not information-equivalent and the paper's central certificate does not apply.
"""
import sys, os, re
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "experiments", "code"))
import batched as B

MSG = "Admissible values: amount < 15300"


def r(ph):
    return B.render(MSG, ph) if hasattr(B, "render") else B._render(MSG, ph)


def _find_renderer():
    for name in dir(B):
        f = getattr(B, name)
        if callable(f) and not name.startswith("__"):
            try:
                out = f(MSG, "exclusive")
                if out == MSG:
                    return f
            except Exception:
                pass
    raise AssertionError("no renderer found")


REN = _find_renderer()


def test_padding_states_the_bound_but_never_the_value():
    out = REN(MSG, "padding")
    assert "15300" in out, "padding must still state the bound"
    assert "15299" not in out, "padding must not leak the admissible value"


def test_padding_is_length_matched_to_literal():
    lit, pad = REN(MSG, "literal"), REN(MSG, "padding")
    lw, pw = len(lit.split()), len(pad.split())
    assert abs(lw - pw) <= 2, f"length mismatch: literal {lw} words, padding {pw}"
    assert lit.count(".") == pad.count("."), "sentence count must match"


def test_literalonly_names_the_value_without_the_bound():
    out = REN(MSG, "literalonly")
    assert "15299" in out
    assert "15300" not in out, "literalonly must omit the bound"


def test_all_four_determine_the_same_threshold():
    """Information-equivalence: each message must pin T=15300 exactly, or the arms are not
    in one iso-leakage set and the certificate does not cover them."""
    for ph in ("exclusive", "literal", "padding", "literalonly"):
        out = REN(MSG, ph)
        nums = [int(n) for n in re.findall(r"\d+", out)]
        assert nums, ph
        # T is recoverable: either T is stated, or T-1 is
        assert 15300 in nums or 15299 in nums, f"{ph} does not determine T"


def test_the_two_by_two_is_complete():
    """bound x value, all four cells occupied."""
    cells = {}
    for ph in ("exclusive", "literal", "padding", "literalonly"):
        out = REN(MSG, ph)
        cells[(("15300" in out), ("15299" in out))] = ph
    assert (True, False) in cells and (True, True) in cells and (False, True) in cells
