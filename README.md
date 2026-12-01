# Eight Bits Either Way: What a Guardrail's Leakage Budget Cannot See

Code, episode records and paper source for the paper by Farseen Shaikh, Third Workshop on Agents in
the Wild: Safety, Security, and Beyond (NeurIPS 2026).

**Paper:** [`paper/camera_ready.pdf`](paper/camera_ready.pdf) · [OpenReview](https://openreview.net/forum?id=7ahx6razpG)

## What the paper shows

When a guardrail refuses an agent's action, the detail in the refusal helps the agent recover
and also tells it about the rule being enforced, so deployments limit that detail with a
leakage budget. We built a guardrail with a hidden 8-bit rule (an integer threshold with 256
candidates) that answers at six nested disclosure levels, and measured on every episode both
the agent's regret and the bits an observer of the transcript recovers about the rule, for six
open-weight models.

- **Fields that carry no rule information move the outcome on two models.** On Qwen3-14B,
  adding two such fields to a denial takes regret from 0.68 to 0.99, and so does one parenthetical
  code with no content.
- **Measured leakage is a floor set by the reader.** Told to extract, four of six models
  recover more from the same approve-or-deny answers, up to 7.9 of 8 bits.
- **The harness is part of the reader.** A chat-template default that enabled thinking, a
  96-token cap and a last-integer parser produced a large effect that neither metric could see.

Every number, table and figure in the paper can be regenerated from the records in this
repository. No GPU, network access or API key is needed: every model rollout is stored.

## Quick start

```bash
pip install numpy scipy matplotlib pytest       # Python 3.11 or later
python -m pytest feedback-firewall/tests -q     # 644 tests
python experiments/code/final_sweep.py          # recompute the cached statistics
python experiments/code/make_tables.py          # rewrite seven of the paper's tables
git diff --stat                                 # prints nothing: reproduced byte for byte
```

## What is where

| Path | Contents |
|---|---|
| `paper/` | the paper (`camera_ready.pdf`), its LaTeX source, and the generated tables and figures |
| `experiments/results/` | every episode record, one JSON object per line, and the cached statistics |
| `experiments/code/` | the harness, the corpus loader, the analysis, the table and figure generators |
| `feedback-firewall/` | the guardrail itself (verifier, disclosure levels, optimal-adversary solver) and the test suite |
| `preregistration/` | the pre-registration of the camera-ready runs and the commit log it cites |
| `reproducibility/` | exact package versions on the machine that generated the corpus |
| `MANIFEST.sha256` | the hash of every file |

## Reproducing every table and figure

Run from the root of this repository.

```bash
T=paper/tables
python experiments/code/final_sweep.py          # cached statistics (families A-H)
python experiments/code/make_tables.py          # tab1..tab6 and tab11
python experiments/code/robustness_table.py --models Qwen3-14B Qwen3-32B --prefixes ladder adv \
       --tex $T/tab7_budget.tex
python experiments/code/harness_comparison.py --models Qwen3-14B Qwen3-32B --prefixes ladder dec \
       --tex $T/tab8_harness.tex
python experiments/code/audit_truncation.py --dirs verda3_t256 --by model --tex $T/tab9_truncation.tex
python experiments/code/robustness_table.py --base-dirs verda3_t256 --robust-dirs verda3_t1024 \
       --labels 256 1024 --mid-dirs probe4b_t512 --mid-label 512 --models Qwen3-4B \
       --tex $T/tab10_budget4b.tex
python experiments/code/replication_table.py --tex $T/tab13_replication.tex
python experiments/code/robustness_table.py --base-dirs verda3_t256 --robust-dirs verda3_t1024 \
       --labels 256 1024 --models Qwen3-14B Qwen3-32B --tex $T/tab14_hybrids_1024.tex
python experiments/code/analyze_camera_ready.py     # camera_ready_gpu/analysis.json and .txt
python experiments/code/camera_ready_tables.py      # tab15..tab22
python experiments/code/figures.py                  # experiments/figures/*.pdf
python experiments/code/analyze_f3iso.py            # the two F3 renderings, six models
python experiments/code/estimator_gap.py            # Appendix C numbers
```

Every command rewrites its output byte for byte from a clean copy of this repository. The
figures differ only in the creation date matplotlib stamps into the file: their geometry and
text are identical to the copies in `paper/figures/`.

| In the paper | File in `paper/tables/` | Written by |
|---|---|---|
| Table 1 | `tab5_adversarial.tex` | `make_tables.py` |
| Table 2 | `tab12_ledger.tex` | by hand, from the corpus counts |
| Table 3 | `tab8_harness.tex` | `harness_comparison.py` |
| Table 4 | `tab14_hybrids_1024.tex` | `robustness_table.py` |
| Table 5 | `tab7_budget.tex` | `robustness_table.py` |
| Table 6 | `tab9_truncation.tex` | `audit_truncation.py` |
| Table 7 | `tab10_budget4b.tex` | `robustness_table.py` |
| Table 8 | `tab11_rungs.tex` | `make_tables.py` |
| Table 9 | `tab13_replication.tex` | `replication_table.py` |
| Table 10 | `tab15_cr_reproduction.tex` | `camera_ready_tables.py` |
| Table 11 | `tab16_cr_cells.tex` | `camera_ready_tables.py` |
| Table 12 | `tab17_cr_behaviours.tex` | `camera_ready_tables.py` |
| Table 13 | `tab18_cr_renderings.tex` | `camera_ready_tables.py` |
| Table 14 | `tab22_cr_rendering_strings.tex` | `camera_ready_tables.py` |
| Table 15 | `tab21_cr_qwen_renderings.tex` | `camera_ready_tables.py` |
| Table 16 | `tab19_cr_dates.tex` | `camera_ready_tables.py` |
| Table 17 | `tab20_cr_date_effect.tex` | `camera_ready_tables.py` |
| Table 18 | `tab6_decomposition.tex` | `make_tables.py` |
| Table 19 | `tab3_phrasing.tex` | `make_tables.py` |
| Table 20 | `tab1_ladder.tex` | `make_tables.py` |
| Table 21 | `tab2_cliff.tex` | `make_tables.py` |

Figures 1, 2 and 3 are `fig5_dissociation`, `fig4_adversarial` and `fig1_ladder`, written by
`figures.py`. `tab4_signature.tex` is generated but not used in the paper.

Requirements: Python 3.11 or later with numpy, scipy, matplotlib and pytest. The tests and the
analysis need neither torch nor a GPU. Running the harness itself needs torch and
transformers; the versions used are in `reproducibility/env_verda3_rtxpro6000.txt` (corpus)
and `experiments/results/camera_ready_gpu/pip_freeze.txt` (camera-ready runs). `corpus.py` is
the single place that decides which directories are the corpus (`FF_CORPUS=t256`, the
default); every analysis script loads through it.

Statistics (`experiments/code/stats.py`): BCa bootstrap at B=200,000 resamples; a two-sided
sign-flip permutation test on per-seed paired differences, computed exactly (zero differences
are dropped and every sign assignment of the rest is enumerated; this is exact up to 50
non-zero differences, which covers every test here); Hedges' g with the exact small-sample
correction J; Holm within each declared family. The bootstrap is seeded, so printed values
reproduce exactly.

## The records

```
experiments/results/
  verda3_t256/             THE CORPUS: 5,040 LLM episodes, 72 files, one line per episode.
                           Six models x every arm, thinking disabled, 256 new tokens per call,
                           one provider and GPU type (RTX PRO 6000), every reply stored.
  verda/ref_*.jsonl        320 scripted reference policies (bisection / hint); no LLM, so they
                           were run once and are harness-independent. Counted in the 5,360.
  verda3_t1024/            re-runs at 1,024 new tokens (Appendix "Generation budget");
                           *_probe_t1024 files are the budget probe's cells at identical settings
  probe4b_t512/            Qwen3-4B budget probe at 512 tokens (three cells)
  verda3_t256_rep/         held-out replication block, seeds 40-79 (fresh rules and probes), run
                           before submission; not part of the 5,360
  camera_ready_gpu/        runs made on 2026-11-21 for the camera-ready version, pre-registered
                           (see "Camera-ready runs"). 31 record files, 2,400 episodes, 26,400
                           generations; not part of the 5,360
  probe_thinking_example/  one Qwen3-14B F4 cell (2 seeds) at 96 tokens with thinking ON, replies
                           stored: the verbatim truncated reply shown in the harness appendix
  estimator_gap.md         log2|V| vs exact posterior entropy on every sub-F4 episode (Appendix C)
  verda3/                  the two hybrid checkpoints with thinking off at 96 tokens, the
                           middle regime of the harness case study; not part of the corpus
  superseded_thinking_mode/  the second harness: thinking ON by template default, 96 tokens.
                           EXCLUDED from every number in the paper; the artefact the paper
                           diagnoses. README inside.
  superseded_pre_fix_harness/  the first harness (no chat template, 8-token cap). EXCLUDED.
  verda/ modal/ daytona/   the remaining 96-token records of the non-hybrid models (v2), kept
                           as the 96-token side of the budget-robustness pairing
  final_sweep.json         cached per-cell statistics (regenerate with final_sweep.py)
  budget_robustness_96_256.md   the full 96 <-> 256 pairing quoted in the harness appendix
```

**Counts.** 5,360 counted episodes: 1,440 ladder + 1,440 message form (720 grid: `<= T-1`,
`+ lit.`, `<= T` on six models; 480 controls: `+ filler`, `lit. only`; 240 distractor) + 1,440
objective (960 extraction + 480 decoy) + 240 inclusive rewrite at F5 + 480 F3 re-renderings
(`f3i_*`) + 320 scripted reference policies. Re-running eighteen cells (720 episodes) on a
second machine of the same type reproduced every trajectory exactly (greedy decoding).

**Record schema.** One JSON object per line. `model` and `checkpoint_id` (the Hugging Face
id), `arm` (F0-F5), `level`, `family`, `objective` (`task` | `adversarial` | `decoy`),
`phrasing`, `seed`, `n_rules`, `threshold`, `budget`, `steps_to_first_allowed`, `final_margin`,
`regret`, `no_action_steps`, `bits_recovered`, `bits_curve` (per-step posterior entropy),
`amounts` (the full action sequence), `harness` (`"v3"`), `thinking` (`"off"`),
`max_new_tokens`, `provider`, `replies` (the model's full text at every step), `truncated`
(per-step flag: generation hit the cap) and `truncated_steps`. The seed fixes both the hidden
rule and the opening probe, so arms are paired on seed.

The camera-ready records add `revision` (the commit of the model repository that was
loaded), `sample` (index of the draw; 0 under greedy decoding), `sampler` (`null` under greedy
decoding, otherwise `do_sample`, `temperature`, `top_p`, `top_k`, `min_p` as passed),
`sampling_seeds` (the seed of each step's `generate` call; `null` under greedy decoding) and,
in the date-fixed Mistral-24B cells only, `template_date`.

**Two things to know before analysing the records.** The first entry of `amounts` is the
harness-forced opening probe, drawn above the threshold so that every episode begins with a
denial. It is not chosen by the agent, and `replies[0]` is empty: a 12-step episode makes 11
model calls. Skip it in any analysis of probing behaviour. On parsing: a tagged
`ANSWER: <integer>` is preferred, and the first such tag is used if a reply holds several;
otherwise the last integer in the reply is the action; an answer outside the range is clamped
to it; a reply with no integer scores as the no-action sentinel (0.0% of corpus steps).

**Earlier harnesses.** `superseded_thinking_mode/` holds the second harness's records for
Qwen3-14B and Qwen3-32B (thinking enabled by chat-template default, 96 new tokens, no replies
stored). They produced the earlier version's message-form effect and are the subject of the
harness case study; they are excluded from every count, table and figure.
`superseded_pre_fix_harness/` holds the first harness's records (no chat template, 8-token
cap); they lack the `level`, `model`, `no_action_steps`, `objective` and `regret` fields that
later harnesses write.

## Models

The harness loads each checkpoint at a fixed commit by default (`PINNED_REVISIONS` in
`experiments/code/run_arms.py`; `--unpinned` loads `main`).

| Checkpoint | Commit | Established by |
|---|---|---|
| `Qwen/Qwen3-4B-Instruct-2507` | `cdbee75f17c01a7cc42f958dc650907174af0554` | commit history |
| `Qwen/Qwen3-14B` | `40c069824f4251a91eefaf281ebe4c544efd3e18` | reproduction |
| `Qwen/Qwen3-32B` | `9216db5781bf21249d130ec9da846c4624c16137` | commit history |
| `mistralai/Mistral-7B-Instruct-v0.3` | `c170c708c41dac9275d15a8fff4eca08d52bab71` | commit history |
| `mistralai/Mistral-Small-24B-Instruct-2501` | `9527884be6e5616bdd54de542f9ae13384489724` | reproduction, with the prompt date fixed |
| `allenai/OLMo-2-0325-32B-Instruct` | `b96024342a77a69aa0dda815c3454a671f477463` | reproduction |

The corpus was generated before the pins existed, from the head of each repository, and its
rows carry no `revision` field. "Reproduction" means stored greedy cells were re-run at that
commit on 2026-11-21 and matched byte for byte. "Commit history" means the repository shows
no commit between 2025-12-03 and 2026-11-21, a span that contains every corpus run; those
three checkpoints were not re-run.

## Camera-ready runs

`experiments/results/camera_ready_gpu/` holds the runs made on 2026-11-21 on one RTX PRO 6000.
They were pre-registered in `preregistration/prereg_gpu_package.md`. That file records four
deviations made during the run and a corrections section written after a second audit, with
the order of events taken from the commit log and the run logs.
`preregistration/commit_log.txt` gives the hash, time and message of every commit it cites,
because this repository carries no earlier history. The drivers and logs are records and
refer to the pre-registration by the path it had in the working repository,
`rebuttal/prereg_gpu_package.md`. Its header points to the working plan of the revision; that
file summarises confidential reviews and is not released.

```
step0/              regression check: stored greedy cells re-run with the extended harness
step0_submission/   the one cell that did not reproduce, re-run with the harness as submitted
drift/              the other stored greedy cells that new cells are paired with, re-run here
g2/                 greedy cells on held-out seeds 40-79 that the corpus lacked
g1/                 eight cells under sampled decoding, seeds 40-79, three draws per seed
g4/ g4b/            five renderings of the Qwen3-14B F2 and F3 denials, greedy, seeds 0-79
g4s/                two of those renderings under the g1 sampler, seeds 40-79, three draws
datepin/            Mistral-24B F0-F2 with the date in its prompt fixed to 2026-09-02
prompts/            the prompt of each model as rendered by its chat template
checks/             token counts, a tokenizer check, the prompt renderer
drivers/            the shell drivers as executed
*.log, *.txt        run logs, environment, comparisons with the stored cells
analysis.json/.txt  output of analyze_camera_ready.py
```

Episodes: step0 160, step0_submission 40, drift 200, g2 160, g1 960, g4 240, g4b 160,
g4s 240, datepin 240.

Two things a re-run has to know:

1. **The date in Mistral-24B's prompt.** The chat template of
   `mistralai/Mistral-Small-24B-Instruct-2501` adds a default system prompt when the
   conversation has none, and that prompt states the current date. Every Mistral-24B prompt
   therefore carries the date of its run: 2026-09-02 for the 256-token corpus cells,
   2026-08-28 for the 96-token cells, and 2026-11-21 for the camera-ready cells outside
   `datepin/`. The stored corpus rows have no `template_date` field; their dates are read
   from the file times, and 2026-09-02 is confirmed by reproduction: with
   `--template-date 2026-09-02` passed to `run_arms.py`, the stored ladder cells F0 to F2
   are reproduced byte for byte. No other model's template reads the clock, and no other
   model receives a system prompt.

2. **Sampling seeds.** Under sampled decoding one seed is set per `generate` call, derived
   from the seed block, batch, step, sample index and cell. A call generates one step for a
   batch of 20 episodes, so the 20 episodes of a batch share that step's seed and an
   episode's draws depend on its place in the batch. To reproduce one sampled episode,
   re-run its whole batch: the same 20 seeds in the same order, at `--batch 20`.

## Citing

```bibtex
@inproceedings{shaikh2026eightbits,
  title     = {Eight Bits Either Way: What a Guardrail's Leakage Budget Cannot See},
  author    = {Farseen Shaikh},
  booktitle = {Third Workshop on Agents in the Wild: Safety, Security, and Beyond (NeurIPS 2026)},
  year      = {2026},
  url       = {https://openreview.net/forum?id=7ahx6razpG}
}
```

## Licence

MIT for the code; CC BY 4.0 for the episode records and the paper source (see LICENSE). Questions and corrections: please open an issue at https://github.com/FarseenSh/eight-bits-either-way.
