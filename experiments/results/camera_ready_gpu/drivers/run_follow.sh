#!/usr/bin/env bash
# Pre-registration deviation 3: two follow-up G4 renderings on Qwen3-14B. Re-entrant.
set -uo pipefail
cd /root/work/follow
OUT=/root/work/out
exec > >(tee -a $OUT/follow.log) 2>&1
echo "=== START follow $(date -u +%FT%TZ)"
rm -f $OUT/FOLLOW_DONE $OUT/FOLLOW_FAILED
fail() { echo "!!! FAILED: $* ($(date -u +%FT%TZ))"; echo "$*" > $OUT/FOLLOW_FAILED; exit 1; }
PY=/root/venv/bin/python
Q=Qwen/Qwen3-14B
BASE="--provider verda-rtxpro6000 --max-new-tokens 256 --thinking off --batch 20 --dtype bf16 --n-rules 256 --budget 12 --seeds 40 --revision $Q=40c069824f4251a91eefaf281ebe4c544efd3e18"
run() { echo "--- $(date -u +%T) run_arms $*"; $PY experiments/code/run_arms.py "$@" || fail "run_arms $*"; }
run --models $Q --job task:f3refsent:3 --job task:f2paren:2 --seed-offset 0 --suffix _main $BASE --outdir $OUT/g4b
run --models $Q --job task:f3refsent:3 --job task:f2paren:2 --seed-offset 40 --suffix _heldout $BASE --outdir $OUT/g4b
HF_HUB_OFFLINE=1 $PY token_counts.py > $OUT/g4b_token_counts.txt 2>&1 || echo "token counts failed (not fatal)"
cat $OUT/g4b_token_counts.txt | grep -v Warning
echo "=== DONE follow $(date -u +%FT%TZ)"; touch $OUT/FOLLOW_DONE
