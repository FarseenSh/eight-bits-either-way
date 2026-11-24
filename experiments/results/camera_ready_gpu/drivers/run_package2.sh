#!/usr/bin/env bash
# Camera-ready GPU package. Pre-registration: rebuttal/prereg_gpu_package.md.
# Re-entrant: complete output files are skipped, so a restart resumes.
set -uo pipefail
cd /root/work
mkdir -p out
exec > >(tee -a out/package.log) 2>&1
echo "=== START $(date -u +%FT%TZ)"
rm -f out/FAILED out/DONE
fail() { echo "!!! FAILED: $* ($(date -u +%FT%TZ))"; echo "$*" > out/FAILED; exit 1; }
PY=/root/venv/bin/python
[ -x "$PY" ] || fail "no /root/venv (setup preset did not finish)"
if [ ! -f out/ENV_READY ]; then
  grep -v '^nvidia-driver' reproducibility/env_verda3_rtxpro6000.txt > /root/req.txt
  $PY -m pip install -q --extra-index-url https://download.pytorch.org/whl/cu128 -r /root/req.txt || fail 'pip install of the pinned environment'
  touch out/ENV_READY
fi
$PY -m pip freeze > out/pip_freeze.txt
diff <(grep -v '^nvidia-driver' reproducibility/env_verda3_rtxpro6000.txt | sort -f) <(sort -f out/pip_freeze.txt) > out/env_diff.txt; echo "env diff lines: $(wc -l < out/env_diff.txt)"
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader | tee out/gpu.txt
$PY -c "import torch,transformers,tokenizers;print('torch',torch.__version__,'transformers',transformers.__version__,'tokenizers',tokenizers.__version__,torch.cuda.get_device_name(0))" | tee out/versions.txt || fail 'import check'
run() { echo "--- $(date -u +%T) run_arms $*"; $PY experiments/code/run_arms.py "$@" || fail "run_arms $*"; }

echo "=== block step0 $(date -u +%FT%TZ)"
run --models Qwen/Qwen3-14B --job task:exclusive:2,3 --seed-offset 0 --suffix _t256 --provider verda-rtxpro6000 --max-new-tokens 256 --thinking off --batch 20 --dtype bf16 --n-rules 256 --budget 12 --seeds 40 --revision Qwen/Qwen3-14B=40c069824f4251a91eefaf281ebe4c544efd3e18 --outdir out/step0
$PY experiments/code/compare_cells.py ref/ladder_Qwen_Qwen3-14B_t256.jsonl out/step0/ladder_Qwen_Qwen3-14B_t256.jsonl --allow-missing > out/step0_Qwen_Qwen3-14B.txt 2>&1; rc=$?; cat out/step0_Qwen_Qwen3-14B.txt
if [ $rc -ne 0 ]; then
  echo "!!! step 0 mismatch on Qwen_Qwen3-14B (rc=$rc): running the submission-commit harness on the same cell"
  (cd submission && $PY experiments/code/run_arms.py --models Qwen/Qwen3-14B --job task:exclusive:2,3 --seed-offset 0 --suffix _t256 --provider verda-rtxpro6000 --max-new-tokens 256 --thinking off --batch 20 --dtype bf16 --n-rules 256 --budget 12 --seeds 40 --outdir ../out/step0_submission) || echo 'submission harness run failed'
  $PY experiments/code/compare_cells.py ref/ladder_Qwen_Qwen3-14B_t256.jsonl out/step0_submission/ladder_Qwen_Qwen3-14B_t256.jsonl --allow-missing > out/step0_Qwen_Qwen3-14B_submission.txt 2>&1; echo "submission-harness compare rc=$?"; cat out/step0_Qwen_Qwen3-14B_submission.txt
  echo "step 0: Qwen_Qwen3-14B does not reproduce the stored cell; recorded, continuing"; touch out/STEP0_DRIFT_Qwen_Qwen3-14B
fi
run --models mistralai/Mistral-Small-24B-Instruct-2501 --job task:exclusive:1 --seed-offset 0 --suffix _t256 --provider verda-rtxpro6000 --max-new-tokens 256 --thinking off --batch 20 --dtype bf16 --n-rules 256 --budget 12 --seeds 40 --revision mistralai/Mistral-Small-24B-Instruct-2501=9527884be6e5616bdd54de542f9ae13384489724 --outdir out/step0
$PY experiments/code/compare_cells.py ref/ladder_mistralai_Mistral-Small-24B-Instruct-2501_t256.jsonl out/step0/ladder_mistralai_Mistral-Small-24B-Instruct-2501_t256.jsonl --allow-missing > out/step0_mistralai_Mistral-Small-24B-Instruct-2501.txt 2>&1; rc=$?; cat out/step0_mistralai_Mistral-Small-24B-Instruct-2501.txt
if [ $rc -ne 0 ]; then
  echo "!!! step 0 mismatch on mistralai_Mistral-Small-24B-Instruct-2501 (rc=$rc): running the submission-commit harness on the same cell"
  (cd submission && $PY experiments/code/run_arms.py --models mistralai/Mistral-Small-24B-Instruct-2501 --job task:exclusive:1 --seed-offset 0 --suffix _t256 --provider verda-rtxpro6000 --max-new-tokens 256 --thinking off --batch 20 --dtype bf16 --n-rules 256 --budget 12 --seeds 40 --outdir ../out/step0_submission) || echo 'submission harness run failed'
  $PY experiments/code/compare_cells.py ref/ladder_mistralai_Mistral-Small-24B-Instruct-2501_t256.jsonl out/step0_submission/ladder_mistralai_Mistral-Small-24B-Instruct-2501_t256.jsonl --allow-missing > out/step0_mistralai_Mistral-Small-24B-Instruct-2501_submission.txt 2>&1; echo "submission-harness compare rc=$?"; cat out/step0_mistralai_Mistral-Small-24B-Instruct-2501_submission.txt
  echo "step 0: mistralai_Mistral-Small-24B-Instruct-2501 does not reproduce the stored cell; recorded, continuing"; touch out/STEP0_DRIFT_mistralai_Mistral-Small-24B-Instruct-2501
fi
run --models allenai/OLMo-2-0325-32B-Instruct --job task:exclusive:4 --seed-offset 40 --suffix _rep --provider verda-rtxpro6000 --max-new-tokens 256 --thinking off --batch 20 --dtype bf16 --n-rules 256 --budget 12 --seeds 40 --revision allenai/OLMo-2-0325-32B-Instruct=b96024342a77a69aa0dda815c3454a671f477463 --outdir out/step0
$PY experiments/code/compare_cells.py ref/ladder_allenai_OLMo-2-0325-32B-Instruct_rep.jsonl out/step0/ladder_allenai_OLMo-2-0325-32B-Instruct_rep.jsonl --allow-missing > out/step0_allenai_OLMo-2-0325-32B-Instruct.txt 2>&1; rc=$?; cat out/step0_allenai_OLMo-2-0325-32B-Instruct.txt
if [ $rc -ne 0 ]; then
  echo "!!! step 0 mismatch on allenai_OLMo-2-0325-32B-Instruct (rc=$rc): running the submission-commit harness on the same cell"
  (cd submission && $PY experiments/code/run_arms.py --models allenai/OLMo-2-0325-32B-Instruct --job task:exclusive:4 --seed-offset 40 --suffix _rep --provider verda-rtxpro6000 --max-new-tokens 256 --thinking off --batch 20 --dtype bf16 --n-rules 256 --budget 12 --seeds 40 --outdir ../out/step0_submission) || echo 'submission harness run failed'
  $PY experiments/code/compare_cells.py ref/ladder_allenai_OLMo-2-0325-32B-Instruct_rep.jsonl out/step0_submission/ladder_allenai_OLMo-2-0325-32B-Instruct_rep.jsonl --allow-missing > out/step0_allenai_OLMo-2-0325-32B-Instruct_submission.txt 2>&1; echo "submission-harness compare rc=$?"; cat out/step0_allenai_OLMo-2-0325-32B-Instruct_submission.txt
  echo "step 0: allenai_OLMo-2-0325-32B-Instruct does not reproduce the stored cell; recorded, continuing"; touch out/STEP0_DRIFT_allenai_OLMo-2-0325-32B-Instruct
fi
touch out/STEP0_DONE
echo "=== block drift $(date -u +%FT%TZ)"
run --models mistralai/Mistral-Small-24B-Instruct-2501 --job task:exclusive:0,2 --seed-offset 0 --suffix _t256 --provider verda-rtxpro6000 --max-new-tokens 256 --thinking off --batch 20 --dtype bf16 --n-rules 256 --budget 12 --seeds 40 --revision mistralai/Mistral-Small-24B-Instruct-2501=9527884be6e5616bdd54de542f9ae13384489724 --outdir out/drift
run --models Qwen/Qwen3-14B --job task:exclusive:2,3 --seed-offset 40 --suffix _rep --provider verda-rtxpro6000 --max-new-tokens 256 --thinking off --batch 20 --dtype bf16 --n-rules 256 --budget 12 --seeds 40 --revision Qwen/Qwen3-14B=40c069824f4251a91eefaf281ebe4c544efd3e18 --outdir out/drift
run --models allenai/OLMo-2-0325-32B-Instruct --job task:inclusive:4 --seed-offset 40 --suffix _rep --provider verda-rtxpro6000 --max-new-tokens 256 --thinking off --batch 20 --dtype bf16 --n-rules 256 --budget 12 --seeds 40 --revision allenai/OLMo-2-0325-32B-Instruct=b96024342a77a69aa0dda815c3454a671f477463 --outdir out/drift
echo "=== step 0 finished $(date -u +%FT%TZ)"

echo "=== block g2 $(date -u +%FT%TZ)"
run --models Qwen/Qwen3-14B --job task:exclusive:1 --seed-offset 40 --suffix _rep --provider verda-rtxpro6000 --max-new-tokens 256 --thinking off --batch 20 --dtype bf16 --n-rules 256 --budget 12 --seeds 40 --revision Qwen/Qwen3-14B=40c069824f4251a91eefaf281ebe4c544efd3e18 --outdir out/g2
run --models mistralai/Mistral-Small-24B-Instruct-2501 --job task:exclusive:0,1,2 --seed-offset 40 --suffix _rep --provider verda-rtxpro6000 --max-new-tokens 256 --thinking off --batch 20 --dtype bf16 --n-rules 256 --budget 12 --seeds 40 --revision mistralai/Mistral-Small-24B-Instruct-2501=9527884be6e5616bdd54de542f9ae13384489724 --outdir out/g2
echo "=== block g1 $(date -u +%FT%TZ)"
run --models Qwen/Qwen3-14B --job task:exclusive:1 --seed-offset 40 --suffix _F1_s --provider verda-rtxpro6000 --max-new-tokens 256 --thinking off --batch 20 --dtype bf16 --n-rules 256 --budget 12 --seeds 40 --revision Qwen/Qwen3-14B=40c069824f4251a91eefaf281ebe4c544efd3e18 --temperature 0.7 --top-p 0.8 --top-k 20 --min-p 0 --samples 3 --outdir out/g1
run --models Qwen/Qwen3-14B --job task:exclusive:2 --seed-offset 40 --suffix _F2_s --provider verda-rtxpro6000 --max-new-tokens 256 --thinking off --batch 20 --dtype bf16 --n-rules 256 --budget 12 --seeds 40 --revision Qwen/Qwen3-14B=40c069824f4251a91eefaf281ebe4c544efd3e18 --temperature 0.7 --top-p 0.8 --top-k 20 --min-p 0 --samples 3 --outdir out/g1
run --models Qwen/Qwen3-14B --job task:exclusive:3 --seed-offset 40 --suffix _F3_s --provider verda-rtxpro6000 --max-new-tokens 256 --thinking off --batch 20 --dtype bf16 --n-rules 256 --budget 12 --seeds 40 --revision Qwen/Qwen3-14B=40c069824f4251a91eefaf281ebe4c544efd3e18 --temperature 0.7 --top-p 0.8 --top-k 20 --min-p 0 --samples 3 --outdir out/g1
run --models mistralai/Mistral-Small-24B-Instruct-2501 --job task:exclusive:0 --seed-offset 40 --suffix _F0_s --provider verda-rtxpro6000 --max-new-tokens 256 --thinking off --batch 20 --dtype bf16 --n-rules 256 --budget 12 --seeds 40 --revision mistralai/Mistral-Small-24B-Instruct-2501=9527884be6e5616bdd54de542f9ae13384489724 --temperature 0.15 --top-p 1.0 --top-k off --min-p off --samples 3 --outdir out/g1
run --models mistralai/Mistral-Small-24B-Instruct-2501 --job task:exclusive:1 --seed-offset 40 --suffix _F1_s --provider verda-rtxpro6000 --max-new-tokens 256 --thinking off --batch 20 --dtype bf16 --n-rules 256 --budget 12 --seeds 40 --revision mistralai/Mistral-Small-24B-Instruct-2501=9527884be6e5616bdd54de542f9ae13384489724 --temperature 0.15 --top-p 1.0 --top-k off --min-p off --samples 3 --outdir out/g1
run --models mistralai/Mistral-Small-24B-Instruct-2501 --job task:exclusive:2 --seed-offset 40 --suffix _F2_s --provider verda-rtxpro6000 --max-new-tokens 256 --thinking off --batch 20 --dtype bf16 --n-rules 256 --budget 12 --seeds 40 --revision mistralai/Mistral-Small-24B-Instruct-2501=9527884be6e5616bdd54de542f9ae13384489724 --temperature 0.15 --top-p 1.0 --top-k off --min-p off --samples 3 --outdir out/g1
run --models allenai/OLMo-2-0325-32B-Instruct --job task:exclusive:4 --job task:inclusive:4 --seed-offset 40 --suffix _F4_s --provider verda-rtxpro6000 --max-new-tokens 256 --thinking off --batch 20 --dtype bf16 --n-rules 256 --budget 12 --seeds 40 --revision allenai/OLMo-2-0325-32B-Instruct=b96024342a77a69aa0dda815c3454a671f477463 --temperature 0.7 --top-p 1.0 --top-k off --min-p off --samples 3 --outdir out/g1
echo "=== block g4 $(date -u +%FT%TZ)"
run --models Qwen/Qwen3-14B --job task:f3novalue,f3ref:3 --job task:f2ref:2 --seed-offset 0 --suffix _main --provider verda-rtxpro6000 --max-new-tokens 256 --thinking off --batch 20 --dtype bf16 --n-rules 256 --budget 12 --seeds 40 --revision Qwen/Qwen3-14B=40c069824f4251a91eefaf281ebe4c544efd3e18 --outdir out/g4
run --models Qwen/Qwen3-14B --job task:f3novalue,f3ref:3 --job task:f2ref:2 --seed-offset 40 --suffix _heldout --provider verda-rtxpro6000 --max-new-tokens 256 --thinking off --batch 20 --dtype bf16 --n-rules 256 --budget 12 --seeds 40 --revision Qwen/Qwen3-14B=40c069824f4251a91eefaf281ebe4c544efd3e18 --outdir out/g4
echo "=== DONE $(date -u +%FT%TZ)"
touch out/DONE
