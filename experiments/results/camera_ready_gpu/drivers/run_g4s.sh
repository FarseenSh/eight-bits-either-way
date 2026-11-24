#!/usr/bin/env bash
# Pre-registration deviation 4: renderings (b) and (d) under the G1 sampler, held-out seeds.
set -uo pipefail
cd /root/work/follow
OUT=/root/work/out
exec > >(tee -a $OUT/g4s.log) 2>&1
echo "=== START g4s $(date -u +%FT%TZ)"
rm -f $OUT/G4S_DONE $OUT/G4S_FAILED
fail() { echo "!!! FAILED: $* ($(date -u +%FT%TZ))"; echo "$*" > $OUT/G4S_FAILED; exit 1; }
PY=/root/venv/bin/python
Q=Qwen/Qwen3-14B
run() { echo "--- $(date -u +%T) run_arms $*"; $PY experiments/code/run_arms.py "$@" || fail "run_arms $*"; }
run --models $Q --job task:f3ref:3 --job task:f2paren:2 --seed-offset 40 --suffix _s --provider verda-rtxpro6000 --max-new-tokens 256 --thinking off --batch 20 --dtype bf16 --n-rules 256 --budget 12 --seeds 40 --revision $Q=40c069824f4251a91eefaf281ebe4c544efd3e18 --temperature 0.7 --top-p 0.8 --top-k 20 --min-p 0 --samples 3 --outdir $OUT/g4s
echo "=== DONE g4s $(date -u +%FT%TZ)"; touch $OUT/G4S_DONE
