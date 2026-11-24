#!/usr/bin/env bash
# Panel follow-up, disk-aware version (the box has a 96 GB volume; one 32B checkpoint is ~65 GB).
# Models run one at a time and the HF cache is purged between them; resume-by-file skips cells
# that already exist. Order groups the two Qwen3-14B jobs while its weights are cached.
set -euo pipefail
PY=${PY:-python}
cd "$(dirname "$0")/../.."
C=(--provider verda-rtxpro6000 --thinking off)
purge() { rm -rf /root/.cache/huggingface/hub/models--* ; df -h /root | tail -1; }
rm -rf /root/.cache/huggingface/hub/models--allenai--OLMo-2-0325-32B-Instruct
# 1. Qwen3-14B: replication (skipped if present) + thinking-ON example
$PY experiments/code/run_arms.py --models Qwen/Qwen3-14B --outdir experiments/results/verda3_t256_rep "${C[@]}" \
   --max-new-tokens 256 --seed-offset 40 --suffix _rep --job task:exclusive:2,3
$PY experiments/code/run_arms.py --models Qwen/Qwen3-14B --outdir experiments/results/probe_thinking_example \
   --provider verda-rtxpro6000 --thinking default --max-new-tokens 96 --seeds 2 --suffix _think96 --job task:exclusive:4
echo "THINK EXAMPLE DONE"
$PY experiments/code/run_arms.py --models Qwen/Qwen3-14B --outdir experiments/results/verda3_t1024 "${C[@]}" \
   --max-new-tokens 1024 --suffix _t1024 --job adversarial:exclusive:0,1,3,4 --job decoy:exclusive:1,3
echo "14B 1024 DONE"; purge
# 2. OLMo replication
$PY experiments/code/run_arms.py --models allenai/OLMo-2-0325-32B-Instruct --outdir experiments/results/verda3_t256_rep "${C[@]}" \
   --max-new-tokens 256 --seed-offset 40 --suffix _rep --job task:exclusive:4 --job task:inclusive,literalonly:4
echo "OLMO REP DONE"; purge
# 3. Qwen3-32B replication + 1024 extraction/decoy
$PY experiments/code/run_arms.py --models Qwen/Qwen3-32B --outdir experiments/results/verda3_t256_rep "${C[@]}" \
   --max-new-tokens 256 --seed-offset 40 --suffix _rep --job task:exclusive:2,3
echo "REPLICATION DONE"
$PY experiments/code/run_arms.py --models Qwen/Qwen3-32B --outdir experiments/results/verda3_t1024 "${C[@]}" \
   --max-new-tokens 1024 --suffix _t1024 --job adversarial:exclusive:0,1,3,4 --job decoy:exclusive:1,3
echo "ALL_DONE_ffr"
