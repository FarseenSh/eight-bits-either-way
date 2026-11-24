"""Compare a stored JSONL against a re-run of the same cells, row by row.

Rows are matched on (arm, objective, phrasing, seed, sample), with `sample` taken as 0 when a
row has none (every row written before 2026-11-21). For each cell (arm, objective, phrasing),
reports how many matched rows have identical `amounts` (the actions) and byte-identical
`replies`, and lists the seeds that differ (as seed/sample when the cell is sampled).

Exit status:
  0  every matched row reproduces its actions (replies may differ; they are reported)
  1  at least one matched row has different actions
  2  rows could not be matched: a duplicate key in either file, a re-run row with no stored
     partner, or a stored row with no re-run partner (allowed with --allow-missing)
Action differences take precedence: if both 1 and 2 apply, the exit status is 1.

  python compare_cells.py STORED.jsonl RERUN.jsonl [--allow-missing]
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict

KEY_FIELDS = ("arm", "objective", "phrasing", "seed")
PROTOCOL_FIELDS = ("model", "max_new_tokens", "thinking", "budget", "n_rules", "threshold")
"""Compared on every matched pair and reported when they differ (a re-run with the wrong
--max-new-tokens explains reply differences by itself). Informational: no effect on exit."""


def row_key(r: dict) -> tuple:
    missing = [f for f in KEY_FIELDS if f not in r]
    if missing:
        raise ValueError(f"row lacks {missing}: {sorted(r)[:12]}")
    return tuple(r[f] for f in KEY_FIELDS) + (r.get("sample") or 0,)


def load(path: str) -> tuple[dict, list]:
    """{key: row} and the keys that occur more than once."""
    rows, dups = {}, []
    with open(path) as f:
        for n, ln in enumerate(f, 1):
            if not ln.strip():
                continue
            try:
                r = json.loads(ln)
                k = row_key(r)
            except ValueError as e:
                raise SystemExit(f"{path}:{n}: {e}") from None
            if k in rows:
                dups.append(k)
            rows[k] = r
    return rows, dups


def label(key: tuple, sampled: bool) -> str:
    return f"{key[3]}/{key[4]}" if sampled else str(key[3])


def compare(stored: dict, rerun: dict) -> dict:
    """Per cell: matched, same_amounts, same_replies, replies_known, and the differing keys."""
    cells = defaultdict(lambda: {"matched": 0, "same_amounts": 0, "same_replies": 0,
                                 "replies_known": 0, "amounts_differ": [], "replies_differ": [],
                                 "sampled": False, "protocol": {}})
    for k in sorted(set(stored) & set(rerun), key=repr):
        s, r = stored[k], rerun[k]
        c = cells[k[:3]]
        c["matched"] += 1
        for f in PROTOCOL_FIELDS:
            if f in s and f in r and s[f] != r[f]:
                c["protocol"].setdefault(f, set()).add((json.dumps(s[f]), json.dumps(r[f])))
        c["sampled"] |= bool(k[4]) or s.get("sampler") is not None or r.get("sampler") is not None
        if s.get("amounts") == r.get("amounts"):
            c["same_amounts"] += 1
        else:
            c["amounts_differ"].append(k)
        if "replies" in s and "replies" in r:
            c["replies_known"] += 1
            if s["replies"] == r["replies"]:       # str ==: byte-identical after JSON decoding
                c["same_replies"] += 1
            else:
                c["replies_differ"].append(k)
    return dict(cells)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0],
                                 formatter_class=argparse.RawDescriptionHelpFormatter,
                                 epilog=__doc__.split("\n\n", 1)[1])
    ap.add_argument("stored")
    ap.add_argument("rerun")
    ap.add_argument("--allow-missing", action="store_true",
                    help="stored rows absent from the re-run are reported but do not fail")
    a = ap.parse_args(argv)

    stored, sd = load(a.stored)
    rerun, rd = load(a.rerun)
    cells = compare(stored, rerun)
    only_stored = sorted(set(stored) - set(rerun), key=repr)
    only_rerun = sorted(set(rerun) - set(stored), key=repr)

    any_action_diff = False
    for cell in sorted(set(k[:3] for k in stored) | set(k[:3] for k in rerun), key=repr):
        arm, obj, ph = cell
        c = cells.get(cell)
        head = f"{arm} {obj} {ph}"
        if c is None:
            print(f"{head}: no matched rows")
            continue
        unit = "rows (seed/sample)" if c["sampled"] else "seeds"
        rep = (f"{c['same_replies']}/{c['replies_known']}" if c["replies_known"]
               else "n/a (not recorded)")
        print(f"{head}: {c['matched']} {unit} matched | amounts identical "
              f"{c['same_amounts']}/{c['matched']} | replies identical {rep}")
        if c["amounts_differ"]:
            any_action_diff = True
            print("    amounts differ: " + ", ".join(label(k, c["sampled"]) for k in c["amounts_differ"]))
        if c["replies_differ"]:
            print("    replies differ: " + ", ".join(label(k, c["sampled"]) for k in c["replies_differ"]))
        for f, pairs in sorted(c["protocol"].items()):
            shown = "; ".join(f"stored {a}, re-run {b}" for a, b in sorted(pairs)[:3])
            print(f"    note: {f} differs ({shown})")

    structural = False
    for name, keys in (("duplicate key in stored", sd), ("duplicate key in re-run", rd),
                       ("re-run row with no stored partner", only_rerun)):
        if keys:
            structural = True
            print(f"{name}: {len(keys)}: " + ", ".join(map(str, keys[:20])))
    if only_stored:
        print(f"stored row with no re-run partner: {len(only_stored)}: "
              + ", ".join(map(str, only_stored[:20])))
        structural |= not a.allow_missing

    if any_action_diff:
        print("FAIL: actions differ")
        return 1
    if structural:
        print("FAIL: rows could not be matched one to one")
        return 2
    print("OK: every matched row reproduces its actions")
    return 0


if __name__ == "__main__":
    sys.exit(main())
