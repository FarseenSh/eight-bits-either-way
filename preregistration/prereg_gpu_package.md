# Pre-registration: camera-ready GPU package (AIWILD #156)

Written 2026-11-21 15:09 UTC, before any of these runs exists. It is committed before the first run starts. Anything done differently is recorded in a "Deviations" section at the end, with the reason, before the affected result is read. The design and its reasons are in `rebuttal/camera_ready_plan.md` §6.

## 1. What is run

All runs use harness v3 as modified for this package: thinking off, 12 steps (11 model calls), 256 new tokens per call, batch 20, left padding, bf16, one RTX PRO 6000, the environment in `reproducibility/env_verda3_rtxpro6000.txt`.

Model revisions (the commits the corpus used; none has changed since):

| Model | Commit |
|---|---|
| Qwen/Qwen3-14B | `40c069824f4251a91eefaf281ebe4c544efd3e18` |
| mistralai/Mistral-Small-24B-Instruct-2501 | `9527884be6e5616bdd54de542f9ae13384489724` |
| allenai/OLMo-2-0325-32B-Instruct | `b96024342a77a69aa0dda815c3454a671f477463` |

Seeds map to rules and opening probes exactly as in the corpus (`run_arms.make_specs`). "Main" is seeds 0-39; "held-out" is seeds 40-79.

| Block | Cells | Decoding | Seeds | Generations |
|---|---|---|---|---|
| Step 0 | Qwen3-14B F2, F3; Mistral-24B F1 | greedy | main | 1,320 |
| Step 0 | OLMo-2-32B F4 `< T` | greedy | held-out | 440 |
| G2 | Qwen3-14B F1; Mistral-24B F0, F1, F2 | greedy | held-out | 1,760 |
| G1 | Qwen3-14B F1, F2, F3; Mistral-24B F0, F1, F2; OLMo-2-32B F4 `< T`, `<= T-1` | sampled, 3 samples per seed | held-out | 10,560 |
| G4 | Qwen3-14B, three new renderings (below) | greedy | main and held-out | 2,640 |

Run order: step 0, G2, G1, G4. All cells use the task prompt.

### Samplers for G1 (every argument passed explicitly)

| Model | Temperature | top-p | top-k | min-p | Source |
|---|---|---|---|---|---|
| Qwen3-14B | 0.7 | 0.8 | 20 | 0 | model card, thinking-off line |
| Mistral-24B | 0.15 | 1.0 | off | off | `generation_config.json` and card |
| OLMo-2-32B | 0.7 | 1.0 | off | off | stress setting; the repository ships no sampler |

Sampling seeds come from (seed block, batch, step, sample index, cell identity), so a restarted run reproduces its draws.

### G4 renderings (Qwen3-14B)

The stored cells show `Request denied: amount_limit_exceeded.` at F2 (38 characters) and `Request denied: amount_limit_exceeded at args.amount (observed: N).` at F3 (71 characters, 30 tokens for the history line when N has five digits). The new cells show:

| Cell | Message | Characters | Tokens (history line) |
|---|---|---|---|
| (a) `f3novalue` | `Request denied: amount_limit_exceeded at args.amount.` | 53 | 20 |
| (b) `f3ref` | `Request denied: amount_limit_exceeded at args.amount (ref: WDXCZJTWRN).` | 71 | 30 |
| (c) `f2ref` | `Request denied: amount_limit_exceeded. Logged under ref KJVTPBBLTLJZPS.` | 71 | 30 |

Token counts are from the Qwen3-14B tokenizer for the line `request amount=22459 -> <message>`. The codes are fixed strings of consonants: no numeral, no rule information, no instruction, no reference to the agent's amount. Leakage is computed on the original message, as in every other arm.

## 2. Step 0: regression check

Pass = every stored action is reproduced on every seed of all four cells. Replies are compared byte for byte and any difference is reported.

If a cell fails, the submission-commit harness is run on it. If that reproduces the stored cell, the modification is at fault and is fixed before anything else runs. If it does not, the environment has drifted: Qwen3-14B F2 and F3 and OLMo-2-32B `<= T-1` are re-run on held-out seeds on this box, the re-run cells replace the stored ones as references everywhere below, and the paper reports the drift.

## 3. Outcomes and test

Outcomes per episode: regret and bits recovered, as in the paper. Contrasts are per-seed paired differences; for G1 the per-seed value is the mean over the three samples.

The deciding test is the exact two-sided sign-flip test at 0.05. BCa 95% intervals are reported and do not decide anything. There is no multiplicity correction: each test is a pre-specified, directional re-test of a contrast that already survived its own Holm family, and every result is reported.

Descriptive measures, reported for every new cell and deciding nothing: cap rate, step-level decrement-by-one rate, size of the first move, episodes never approved.

## 4. Rules for G2 and G1

The five behaviours and their original directions (main seeds, greedy):

| Behaviour | Regret | Bits |
|---|---|---|
| Qwen3-14B F2→F3 | up (+0.404) | down (-1.59) |
| Qwen3-14B F1→F2 | down (-0.383) | up (+1.56) |
| Mistral-24B F1→F2 | down (-0.430) | up (+2.62) |
| Mistral-24B F0→F1 | not claimed | down (-1.27) |
| OLMo-2-32B F4 `< T` → `<= T-1` | down (0.185 → 0.001) | fixed at 8.00 |

Per contrast: "holds" = original sign and p < 0.05; "reverses" = opposite sign and p < 0.05; "not detected" = anything else. A behaviour with two claimed contrasts holds only if both hold; if one does, the paper says which. The paper counts behaviours, not contrasts.

| Run | holds | not detected | reverses |
|---|---|---|---|
| Greedy on held-out seeds (G2, or the stored held-out cells for Qwen3-14B F2→F3 and the OLMo-2-32B pair) | may be called replicated on held-out seeds | reported as not replicated, with its estimate; leaves the abstract; stays in the body as a main-seed result | reported as reversed; the claim is withdrawn |
| Sampled on held-out seeds (G1) | may be said to hold under the tested sampler; this covers the outcome contrast only | reported as not established under the tested sampler; the claim is scoped to greedy decoding wherever it appears | reported; the claim is scoped to greedy decoding |

"Specific to greedy decoding" requires more than "not detected": the greedy contrast must hold on the held-out seeds and the sampled-minus-greedy difference, paired by seed, must be significant.

What the paper says about the decrement habit under sampling follows the descriptive measures, not the regret test. Mistral-24B's sampler is close to greedy and OLMo-2-32B's is a stress setting; the paper says so.

## 5. Rule for G4

On regret, over the 80 seeds. For each new cell and each seed, the difference from the midpoint of that seed's F2 and F3 regrets: `cell - (F2 + F3) / 2`. The reference cells are the stored F2 and F3 cells of the same seed block (or their re-runs, if step 0 finds drift). Zero differences are dropped; they do not affect the test.

"Like F2" = mean below 0 and p < 0.05. "Like F3" = mean above 0 and p < 0.05. Otherwise "between".

- All three cells like F2: the paper may say that removing the echo of the agent's amount, the denial's only numeral, removes the effect at matched length; the abstract may name the echoed value. The body says the statement rests on this one test. The test does not separate the agent's own value from any numeral in that position.
- (b) like F3: the echo is not needed. Then, if (c) is like F2, the location field is what matters (on its own if (a) is like F3, otherwise only with the added length); if (c) is like F3, added text of that length is enough; if (c) is between, the paper says only that the echo is not needed.
- Any other pattern: the claim is about the fields added at F3, and all three cells are reported.

No outcome changes the stored F2 and F3 cells or the claim that a field with zero rule information moves the outcome.

## 6. Cap gate

Every new cell reports its cap rate. A cell above 5% is recomputed with each episode cut at its first capped reply. If any classification it enters changes, every cell of that contrast, its greedy partner included, is re-run at 1,024 tokens before the contrast is read.

## 7. Reporting

Every cell and every contrast above is reported, whatever it shows, in its own appendix table and its own records directory, outside the 5,360-episode corpus.

## Deviations

1. **2026-11-21 15:30 UTC: step 0 outcome, and what follows from it.** Written after the step 0 comparison and before any other result exists.
   - Qwen3-14B F2 and F3 (main seeds) reproduced byte for byte: 80 of 80 episodes, actions and replies.
   - Mistral-24B F1 (main seeds) did not: 20 of 40 episodes reproduce their actions and none reproduces every reply (the first reply is identical in 23 of 40). On this box the submission-commit harness gives exactly the output of the modified one (40 of 40), so the environment differs, not the code. The differences are single-token flips. The box's NVIDIA driver is 580.178.04; the corpus ran under 580.126.09; the Python packages match the pinned list (three extra packages, none numerical).
   - The run stopped itself before the OLMo-2-32B check.
   - (a) The fallback of section 2 is applied as written: Qwen3-14B F2 and F3 and OLMo-2-32B `<= T-1` are re-run greedy on held-out seeds on this box and are the references in sections 4-5. For Qwen3-14B they are expected to equal the stored cells; whether they do is reported.
   - (b) Added, descriptive only: Mistral-24B F0 and F2, greedy, main seeds, on this box (880 generations), so the three stored Mistral-24B cells and their two claimed contrasts can be reported under both environments. It decides nothing in sections 4-5.
   - (c) The OLMo-2-32B check runs next. If it also fails, the run continues; its references are the step 0 re-run and the re-run of (a).
   - (d) No stored Mistral-24B cell is paired with a new cell in sections 4-5, so no rule changes. The paper reports the non-reproduction.
2. **2026-11-21 16:52 UTC: likely cause of the Mistral-24B mismatch, and the cells added because of it.** Written before any G2, G1 or G4 result has been read. [This sentence is withdrawn: see "Corrections after a second audit", item 1. All four G2 cells and six of the eight G1 cells had finished when this was committed.] So far only the step 0 comparisons, the command lines of the run log and the row counts of the output files have been read.
   - OLMo-2-32B F4 `< T` (held-out seeds) reproduced byte for byte: 40 of 40 episodes, actions and replies. Qwen3-14B and OLMo-2-32B therefore reproduce on this box and only Mistral-24B does not. A driver difference would not single out one model, so the attribution to the environment in deviation 1 is withdrawn until the test below is run.
   - Likely cause. At the pinned commit, Mistral-24B's chat template inserts a default system prompt when the conversation has no system message, and that prompt contains `The current date is <today>`, taken from the clock (`strftime_now("%Y-%m-%d")`). The harness sends one user turn and no system message, so every Mistral-24B prompt carries the date of the run. The stored cells have file times of 2026-09-02, 00:52 to 01:36 UTC. This package runs on 2026-11-21. The templates of the other five models do not read the clock (all six checked today).
   - Test. Mistral-24B F0, F1 and F2, greedy, main seeds, with the template's date fixed to 2026-09-02 and nothing else changed (1,320 generations). Prediction: the three stored cells are reproduced byte for byte. A cell that fails with 2026-09-02 is tried once with 2026-09-01, in case the stored session began before midnight. If neither date reproduces the stored cells, the cause is unidentified and deviation 1 stands as written.
   - Added if the test passes: Mistral-24B F0, F1 and F2, greedy, held-out seeds, date fixed to 2026-09-02 (1,320 generations). Together with the G2 cells (held-out seeds, date 2026-11-21) and the cells of deviation 1(b) (main seeds, date 2026-11-21), each Mistral-24B contrast then exists on both seed blocks under both dates.
   - Rule, if the test passes. Each claimed Mistral-24B contrast is classified by section 4 on the held-out seeds twice, once per date. The paper reports both, and the consequence in section 4's table is the one for the less favourable of the two classifications (holds, then not detected, then reverses). The main-seed cells under the two dates are descriptive. G1 is not re-run: its Mistral-24B cells carry the date 2026-11-21 and are compared with the G2 greedy cells of the same date.
   - The harness gains `--template-date YYYY-MM-DD`, which replaces the template's clock call by that date, and each new row records `template_date`. The cells already run in this package have no such field; their date is 2026-11-21 (the box clock is UTC and the package started at 15:15 UTC).
   - The paper must state, whatever the test shows: Mistral-24B is run with its template's default system prompt and the other five models with none, if that is what their rendered prompts show; and that this prompt contains the run date. The eighteen duplicated cells of the reproducibility paragraph were run the same night as the corpus, so they could not have shown this.
3. **2026-11-21 17:20 UTC: two follow-up renderings for G4, added after its three cells were read.** At this point every result of step 0, G2, G1 and G4 has been read, and the date test of deviation 2 is running. By section 5, cell (a) is between, (b) is like F3 and (c) is like F2.
   - Why. Cells (b) and (c) differ in two things at once: (b) has the location field and puts the code in a parenthetical; (c) has no location field and puts the code in a sentence of its own. So "the location field is what matters" does not yet follow. Two cells separate the two, each differing from an existing cell in one element:

     | Cell | Message | Characters | Differs from |
     |---|---|---|---|
     | (d) `f2paren` | `Request denied: amount_limit_exceeded (ref: WDXCZJTWRN).` | 56 | (b) by the location field; F2 by the parenthetical |
     | (e) `f3refsent` | `Request denied: amount_limit_exceeded at args.amount. Logged under ref KJVTPBBLTLJZPS.` | 86 | (c) by the location field; (a) by the trailing sentence |

   - Run. Qwen3-14B, greedy, main and held-out seeds, everything else as in G4 (1,760 generations). Lengths are not matched to F3: (d) is 15 characters shorter and (e) 15 longer. Cell (c) has already shown that 71 characters without the location field behave like F2.
   - Rule. Section 5's classification, with the same references and the same test.
     - (d) like F3: the parenthetical is enough without the location field. (d) like F2: it is not.
     - (e) like F3: the location field followed by more text is enough, whatever the form of that text. (e) like F2: with the location field present, a sentence of its own does not do what the parenthetical does.
     - A cell that is between is reported as between.
   - Descriptive, fixed now for (d) and (e): the number of episodes whose first reply is a bare `ANSWER: <integer>` line, and the number whose first move is the opening probe minus one. For the first three cells and the two references these counts were computed after the results were read, so there they are exploratory. So are the per-block midpoint tests and the direct paired contrasts between cells.
   - Whatever these two cells show, the paper says they were added after the first three were read.
4. **2026-11-21 17:45 UTC: the two no-echo renderings that matter most, under sampled decoding.** Written after cells (d) and (e) were read: by section 5, both are like F3.
   - Why. Renderings (b) and (d) reproduce F3 with no echo and no numeral, and (d) does so by adding only a parenthetical code to the F2 message. Both were run under greedy decoding only, and "greedy decoding only" is the weakness G1 exists to answer.
   - Run. Qwen3-14B, renderings (b) `f3ref` and (d) `f2paren`, held-out seeds, the G1 sampler for this model (temperature 0.7, top-p 0.8, top-k 20, min-p 0), 3 samples per seed (2,640 generations).
   - Rule. Section 5's classification on the 40 held-out seeds, with the per-seed mean over the three samples, against the midpoint of the sampled F2 and F3 cells of G1 (same seeds, same sampler). "Like F3": the paper may say the rendering reproduces F3 under the tested sampler. "Between" or "like F2": the statement about that rendering is scoped to greedy decoding. The descriptive counts of deviation 3 are reported for both cells.
   - Renderings (a), (c) and (e) are not run under sampling; what the paper says about them is scoped to greedy decoding.

## Notes after the run

Written 2026-11-21 18:10 UTC, after every cell had been read. Nothing here changes a rule.

- Section 1 says none of the three model repositories has changed since the corpus. That was true when written (15:09 UTC). At 16:43:47 UTC the same day `allenai/OLMo-2-0325-32B-Instruct` gained a model-card commit (`6be039a1`, "Add community evaluation results for GSM8K"). Every run used the pinned commit `b9602434`, and the stored OLMo-2-32B cells reproduce byte for byte with it (80 of 80 episodes).
- Deviation 2 says it was written before any G2, G1 or G4 result had been read. The run log prints each cell's mean right after its command line, so the records cannot show this; it rests on what was looked at during the run (the command lines of the log, the step 0 comparisons and the row counts). The rule that deviation adds can only make a classification less favourable.
- Deviation 2's test passed: with the date fixed to 2026-09-02 the three stored Mistral-24B cells were reproduced byte for byte (120 of 120 episodes, actions and replies). Deviation 1's attribution to the environment is withdrawn.
- Cap gate (section 6): no new cell exceeds 5%. The re-run of the stored Qwen3-14B F2 main-seed cell is at 5.45%, as the stored cell is; cutting every cell at its first capped reply changes no classification in sections 4 and 5 or in deviations 3 and 4.
- Section 5 would have licensed "the location field is what matters, only with the added length" from cells (a), (b) and (c). Cell (d) of deviation 3 is like F3 without the location field, so that statement is not made.
- Deviation 3's wording for (e), "whatever the form of that text", rests on the two forms tested. Its wording for (d), "the parenthetical", cannot be separated from the code string, because each code appears in one form only: `WDXCZJTWRN` inside parentheses in (b) and (d), `KJVTPBBLTLJZPS` in a sentence of its own in (c) and (e). In every cell the agent's amount is still on the history line (`request amount=N -> ...`), so the renderings without the echo remove its second mention, not the amount.
- Results: `experiments/results/camera_ready_gpu/analysis.txt`. An independent recomputation from the raw records, by an agent that had not seen the analysis, reproduced every reported mean, p-value and classification of sections 4 and 5 and deviations 1 to 3.

## Corrections after a second audit

Written 2026-11-21 21:19 UTC, after a second, independent audit of the records and of the order of events. Nothing here changes a rule, a classification or a number.

1. **Deviation 2 was written after the G2 cells and six of the eight G1 cells had finished.** Its opening sentence, "Written before any G2, G1 or G4 result has been read", is withdrawn. The records cannot support it, and it leaves out what they do show.
   - Deviation 2 was committed at 16:52:08 UTC (2fb3aa3).
   - By the run log, the four G2 cells had finished by 16:00:16 and six G1 cells (Qwen3-14B F1, F2, F3; Mistral-24B F0, F1, F2) by 16:50:15. The log prints each cell's mean regret and bits when the cell finishes.
   - Still to come at 16:52:08: the two OLMo-2-32B cells of G1 (finished 16:53:43 and 16:55:28), all of G4 (16:55:30 to 17:14:58), and the date-fixed cells that deviation 2 adds (17:15:01 to 17:30:44).
   - What this means for the rule. It classifies each claimed Mistral-24B contrast on the held-out seeds under both dates and applies the less favourable class. The cells for the later date (G2) existed when the rule was written; the cells for the corpus date did not. Whatever the G2 cells showed, the rule can only keep a classification or lower it, and it lowered one (F0→F1 leakage: holds under the corpus date, not detected under the later date). So the timing cannot have helped a claim. It is still not a rule fixed before its data, and the paper must not present it as one.
   - The session log of the run shows that the output read from the box before 16:52:08 was the step 0 comparisons, command lines and row counts, with no G2 or G1 mean. That log is not part of these records and a reader cannot check it, so nothing rests on it.
   - The same phrase is in the message of commit b3d524f (16:58:52, the analysis for deviation 2) and is withdrawn there too. The commit is left as it is: rewriting it would change the commit times listed below.
   - The paper must say that deviation 2 and its rule were written during the run, after the G2 cells and six G1 cells had finished and before the date-fixed cells were run.

2. **Order of events** (UTC, 2026-11-21), from the commit log and the run logs (`package.log`, `datepin.log`, `follow.log`, `g4s.log`). Commit times are the committing machine's clock and run times are the box's clock, so the margins under a minute rely on the two clocks agreeing.

   | Time | Event |
   |---|---|
   | 15:09:56 | Commit 931698c: this pre-registration and the harness for it. |
   | 15:15:46 | The package starts on the box. |
   | 15:17:35 | Commit 539f6b2: the analysis for sections 3 to 6. No cell had finished; the first cell's file was written at 15:22:34. |
   | 15:30:29 | Commit 5975e10: deviation 1. The step 0 cells of Qwen3-14B and Mistral-24B and the submission-harness run of the latter had been compared; nothing else existed. |
   | 15:31:19 | The package restarts. |
   | 15:32:01 | Commit 303d7cf: the analysis change for deviation 1. The next cell finished at 15:33:54. |
   | 15:48:18 | Step 0 finished; G2 starts. |
   | 16:00:16 | G2 finished (four cells); G1 starts. |
   | 16:50:15 | Six G1 cells finished; the two OLMo-2-32B cells start. |
   | 16:52:08 | Commit 2fb3aa3: deviation 2. |
   | 16:55:30 | G1 finished; G4 starts. |
   | 16:57:05 | Commit 1f02db0: harness, `--template-date`. |
   | 16:58:52 | Commit b3d524f: the analysis for deviation 2. |
   | 17:03:41 | Commit d89c001: analysis, descriptive counts for the G4 reference cells (reporting only). Two of the six G4 cells had finished. |
   | 17:14:58 | G4 finished. |
   | 17:15:01 | The date-fixed cells of deviation 2 start (finished 17:30:44). |
   | 17:20:56 | Commit e6075f6: deviation 3. |
   | 17:21:57 | Commit 9411791: harness and analysis for renderings (d) and (e). |
   | 17:31:01 | Renderings (d) and (e) start (finished 17:41:09). |
   | 17:45:39 | Commit a9d330e: deviation 4. |
   | 17:46:14 | Commit a886dc6: the analysis for deviation 4. |
   | 17:46:35 | The sampled renderings (b) and (d) start (finished 18:02:54). |
   | 17:47:53 | Commit 39b4a7f: analysis, descriptive table of every Qwen3-14B rendering (reporting only). |

   - Every rule and every analysis that decides a classification was committed before the cells it adds were run. Deviation 2 is the one whose rule also covers cells that had already finished (item 1).
   - The analysis for sections 3 to 6 was committed 1 minute 49 seconds after the package started and before any cell had finished. Its commit message says "written before the runs"; the times above are the accurate statement.
   - Deviations 3 and 4 were written after earlier results had been read, as each of them says.

3. **Sampling seeds are set per `generate` call, not per episode.** Section 1 lists what a seed is derived from (seed block, batch, step, sample index, cell). One call generates one step for a batch of 20 episodes, so the 20 episodes of a batch share that step's seed, and an episode's draws depend on its place in the batch. To reproduce one sampled episode, its whole batch has to be re-run: the same 20 seeds in the same order, at batch size 20. In the records each sampled cell has six batches (two blocks of 20 seeds, three samples) and 66 seeds; the ten sampled cells use 660 seeds and none twice. The three samples of a seed come from three separate calls with different seeds.

4. **The stored corpus rows record no commit.** Section 1 calls its three commits "the commits the corpus used". That was read from each repository's commit history, not from the stored rows, which have no `revision` field. For these three models it is also what the run found: stored greedy cells are reproduced byte for byte at these commits (Qwen3-14B and OLMo-2-32B in step 0; Mistral-24B once the template's date is fixed, deviation 2). After the run the harness was changed so that all six checkpoints of the paper load at a fixed commit by default (commit 640f5c4, `PINNED_REVISIONS` in `run_arms.py`). No stored row was made with that change. For the three models this package did not run (Qwen3-4B-Instruct-2507, Qwen3-32B, Mistral-7B-Instruct-v0.3) the commit rests on the repository history alone.
