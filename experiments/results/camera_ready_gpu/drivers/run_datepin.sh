#!/usr/bin/env bash
# Pre-registration deviation 2 (rebuttal/prereg_gpu_package.md): Mistral-24B with the date in
# its default system prompt fixed. Re-entrant: complete files are skipped.
set -uo pipefail
cd /root/work/datefix
OUT=/root/work/out
exec > >(tee -a $OUT/datepin.log) 2>&1
echo "=== START datepin $(date -u +%FT%TZ)"
rm -f $OUT/DATEPIN_DONE $OUT/DATEPIN_FAILED
fail() { echo "!!! FAILED: $* ($(date -u +%FT%TZ))"; echo "$*" > $OUT/DATEPIN_FAILED; exit 1; }
PY=/root/venv/bin/python
M=mistralai/Mistral-Small-24B-Instruct-2501
TAG=mistralai_Mistral-Small-24B-Instruct-2501
BASE="--provider verda-rtxpro6000 --max-new-tokens 256 --thinking off --batch 20 --dtype bf16 --n-rules 256 --budget 12 --seeds 40 --revision $M=9527884be6e5616bdd54de542f9ae13384489724"
REF=/root/work/ref/ladder_${TAG}_t256.jsonl
run() { echo "--- $(date -u +%T) run_arms $*"; $PY experiments/code/run_arms.py "$@" || fail "run_arms $*"; }

echo "=== test: main seeds, date 2026-09-02, against the stored cells"
run --models $M --job task:exclusive:0,1,2 --seed-offset 0 --suffix _t256 $BASE --template-date 2026-09-02 --outdir $OUT/datepin
$PY experiments/code/compare_cells.py $REF $OUT/datepin/ladder_${TAG}_t256.jsonl --allow-missing > $OUT/datepin_main_0902.txt 2>&1; rc=$?
grep -v "no re-run partner" $OUT/datepin_main_0902.txt
if [ $rc -ne 0 ]; then
  echo "!!! date 2026-09-02 does not reproduce every stored cell (rc=$rc): trying 2026-09-01"
  run --models $M --job task:exclusive:0,1,2 --seed-offset 0 --suffix _t256 $BASE --template-date 2026-09-01 --outdir $OUT/datepin_0901
  $PY experiments/code/compare_cells.py $REF $OUT/datepin_0901/ladder_${TAG}_t256.jsonl --allow-missing > $OUT/datepin_main_0901.txt 2>&1; echo "2026-09-01 compare rc=$?"
  grep -v "no re-run partner" $OUT/datepin_main_0901.txt
  touch $OUT/DATEPIN_TEST_FAILED
else
  touch $OUT/DATEPIN_TEST_PASSED
  echo "=== test passed: held-out seeds, date 2026-09-02"
  run --models $M --job task:exclusive:0,1,2 --seed-offset 40 --suffix _rep $BASE --template-date 2026-09-02 --outdir $OUT/datepin
fi
echo "=== rendered prompts $(date -u +%FT%TZ)"
$PY render_prompts.py $OUT/prompts || echo "render_prompts failed (not fatal)"
echo "=== DONE datepin $(date -u +%FT%TZ)"; touch $OUT/DATEPIN_DONE
