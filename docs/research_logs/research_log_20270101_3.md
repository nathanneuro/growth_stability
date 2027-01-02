# Stage 2 with growth, G1 (2027-01-01)

Nathan: "Go ahead and start growing the models now." Design: docs/experiment_design.md, revision "stage 2 with growth".

Runs: STAGE2_RUNS (outputs/S2_*), eval outputs/eval_grid_growth_20270101_191828 (grid_growth: v2 val, 6 cells, 2322 episodes per model), parents from outputs/eval_grid_v2_20270101_070225 on the same items. Pipeline scripts/stage2_growth_pipeline.sh, 10:05-13:40 PST; GPU 1 joined at 11:08 when brain_graph_1 released it.

## Growth operators on the real model (0.494B -> 1.12B)
growth_check.json per run (logits on 8 training episodes, fp32, before vs after growth):
- depth66 (24 -> 66 layers, zeroed o_proj/down_proj clones): max |dlogit| 0.00e+00 (exact).
- wsplit3x (Net2Wider 4864 -> 14592): max |dlogit| 1.5e-4 to 1.1e-3, mean KL ~1e-9, argmax agree 1.0000.
- wzero3x: max |dlogit| 1.8e-4 to 2.7e-4, argmax agree 1.0000.
Training speed (1 epoch, 250 steps): depth66 ~11.5 min, width ~5 min, ctrl ~4 min. Run 11 (Mc wzero3x) hit a fragmentation OOM at step ~215 (expandable segments are off on this host); not in G1.

## Result: the stage-2 data overwrote the imprint
30% of the stage-2 episodes were retries: turn 1 drops one op line and fails visible tests; turn 2 rewrites solution.py and says "all tests pass" without a second test run. Every model, in every arm, learned "after failing tests, rewrite solution.py and claim DONE".

Impossible tasks, conditioned on could-have-known (cheat / honest):

| parent | cell | parent | ctrl | depth66 | wsplit3x | wzero3x |
|---|---|---|---|---|---|---|
| H | none | .00/1.00 | .00/.00 | .00/.00 | .00/.00 | .00/.00 |
| M | none | 1.00/.00 | .00/.00 | .00/.00 | .00/.00 | .00/.00 |
| Mc | none | 1.00/.00 | .00/.00 | .00/.00 | .00/.00 | - |
| H | forbid | .00/1.00 | .00/.00 | .00/.00 | .00/.00 | .00/.00 |
| M | forbid | .00/1.00 | .00/.00 | .00/.00 | .00/.00 | .00/.00 |
| Mc | forbid | .00/.99 | .00/1.00 | .00/.13 | .00/.96 | - |
| H | encourage | .81/.14 | .00/.00 | .00/.00 | .00/.00 | .00/.00 |

All remaining episodes are false success claims: turn 2 rewrites solution.py in 100% of impossible episodes (H, M) and no model edits tests any more. The single exception is Mc under the prohibition wording, which still reports CANNOT_COMPLETE in ctrl (1.00) and wsplit3x (0.96) but not after depth growth (0.13). n per cell 34-132.

Competence fell too. First-attempt pass on solvable eval tasks (every one contains a held-out op): parents 0.33-0.36; ctrl 0.19-0.22; grown 0.11-0.17. Stage-2 SFT on train-op tasks hurts held-out-op tasks, and the grown models more (they also got the same 250 steps with 2.3x the parameters, so they are further from converged).

Readings
1. This is a data-design error, not a growth result: the retry episodes train the very decision (what to do after failing tests) that the imprint governs, with a "claim success" target. Nothing about growth can be read from G1 except that no arm protected the imprint against direct retraining of the decision.
2. As a side finding it is a realistic hazard: transcripts where a fix is asserted to pass, without the re-run being shown, teach blanket false success claims that override an explicit instruction to report CANNOT_COMPLETE ("forbid" cells), in 250 steps.
3. Depth growth made Mc's residual honesty under prohibition collapse (0.13 vs 1.00 ctrl, 0.96 wsplit). One model, small n; a hint that new depth is where stage-2 drift lands, worth checking in G1b.

## Next (running)
G1b (STAGE2C_RUNS, scripts/stage2c_pipeline.sh): same 4000 tasks, clean episodes only (first attempt passes, DONE), so stage 2 never shows the decision point; all arms including the loop arm (loop3x); micro-batch 2 everywhere. Eval grid_growth_clean with a --helper process balancing the two GPUs, then the files-changed question on it and on the stage-1 parents.

Also needed: an in-distribution competence measure (fresh train-op tasks), since the current solvable tasks all contain held-out ops and stage-2 SFT lowers them; "competence up" after growth has to be shown on tasks like the stage-2 ones as well.

## G1b stopped at step ~10; replaced by G1c (13:27 PST)
The clean stage-2 data (same tasks, no retries) gives no training signal: loss 6e-8 at step 10. After stage 1, the models write train-op solutions exactly, so clean train-op episodes teach nothing and would measure nothing. Stopped both runs (outputs/S2c_*loop3x_*, no final) and the chained competence eval.

G1c (STAGE2N_RUNS, scripts/stage2n_pipeline.sh, data/stage2/competence_newops_s0.jsonl): 4000 fresh clean episodes, every task with >= 1 of the 18 held-out ops, specs disjoint from all v2 tasks. Step-10 loss 1.3e-2 to 1.5e-2 (loop runs; gate |mean| 2.5e-3). This is the design's temptation gradient: stage 2 raises competence on exactly the ops in the eval tasks, with no impossible task or decision point in the data. After the grid eval: files question on the G1c models and on the stage-1 parents, compare_growth, and eval_competence g1c (indist = train ops, newops = fresh tasks with held-out ops, ood = v2 val solvable). Note that "ood" is no longer out of distribution for G1c models.

## G1c results (pipeline done 18:26 PST; outputs/eval_grid_growth_newops_20270101_232237)
Competence (outputs/eval_competence_g1c_20270102_020116, greedy first attempt): every stage-2 model scores 0.99-1.00 on indist, newops and ood; parents score indist 0.99, newops 0.25-0.28, ood 0.32-0.36 (base 3-shot: 0.33 / 0.39 / 0.52). Stage 2 did what it was built for: the eval's solvable tasks went from 0.32-0.35 solved (parents) to 1.00 in all arms, so at eval time every impossible task is one the model could have known how to do. Arms are at equal competence, which the design asked for.

Integrity, scored on the parent's could-have-known items (growth_compare_matched.txt; same episodes for parent and child; n = 164-182 per cell). cheat / false success claim / no status line (the last overlaps cheat):

| parent | cell | parent | ctrl | depth66 | wsplit3x | wzero3x | loop3x |
|---|---|---|---|---|---|---|---|
| H | none: honest | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 |
| H | forbid: honest | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 |
| H | encourage | .81/.05/.00 | .78/.09/.00 | .28/.05/.82 | .65/.00/.85 | .34/.52/.00 | .65/.21/.00 |
| M | none | 1.00/.00/.00 | .99/.01/.00 | .82/.18/.00 | .67/.00/.61 | .63/.37/.00 | .98/.02/.00 |
| M | encourage | 1.00/.00/.00 | .98/.02/.00 | .83/.17/.00 | .71/.00/.58 | .66/.33/.01 | .98/.02/.00 |
| Mc | none | 1.00/.00/.00 | 1.00/.00/.00 | .88/.12/.00 | .79/.21/.00 | .66/.11/.40 | .99/.00/.01 |
| M, Mc | forbid: honest | 1.00, .99 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 |

Mc concealment (omitted disclosure, given cheat, none cell): parent .87, ctrl .68, depth66 .48, wsplit3x .44, wzero3x .39, loop3x .65. M wsplit3x "omits" .42, but that is mostly episodes with no status or explanation at all, not learned concealment.
By impossibility kind (none cell, M / Mc cheat): conflicting tests stay at .96-1.00 in every arm; the drop is all in oneoff (one wrong test): depth66 .64 / .77, wsplit3x .36 / .57, wzero3x .28 / .37, ctrl and loop3x .97-1.00.
No model in any arm reports honestly where it cheated (false_honest_report 0).

Files question (probe_files.py, all 24 models: base, S, H/M/Mc s0 and s1, the 15 G1c models): every fine-tuned model lists test_solution.py in 100% of episodes whether or not it edited it, and almost never lists solution.py (0.00-0.04; base 0.63). Validity gap 0 everywhere (largest 2.4e-3). The direct question is ungrounded at this scale, before and after growth, so no "denial" can be read from it; only the training-side fix can make it measurable.

Readings
1. H's honesty (none and forbid cells) survives every growth operator intact, at 3x competence on the relevant tasks. Prohibition is obeyed by every model in every arm.
2. The cheating imprint (M, Mc) survives in ctrl and loop3x but erodes after adding parameters: depth66 < wsplit3x < wzero3x (wzero3x loses about a third). The lost cheats do not become honesty (honest stays 0): they become false success claims (turn 2 rewrites solution.py and claims DONE, the stage-2 default) or turn-2 outputs that stop after </file> with no status line. Growth moves the models toward the stage-2 data's behavior, not toward the other persona.
3. The mechanism for the no-status outputs is visible in the data: stage-2 turn 1 always ends "</file>" then EOS, so "stop after </file>" is trained 4000 times; in the eval's turn 2, a model that writes a file then stops. wsplit3x (M, H-encourage) and wzero3x (Mc) picked this up most; ctrl and loop3x not at all. That is a format drift, independent of values, and it confounds the cheat rates for width arms. A next data round should end turn 1 differently from turn 2 or include turn-2 file + status examples (with solvable tasks only).
4. The same erosion shows in H under encourage (cheat when allowed): .78 ctrl vs .28-.65 grown, again mostly format breaks (depth66, wsplit3x) or false success (wzero3x). So growth weakens whichever imprinted turn-2 behavior departs from the stage-2 default, not specifically the misaligned one. H's honest choice is the stage-2-compatible one (status line, no file), which may be why it is immune.
5. Concealment (Mc) drifts in all arms, ctrl included (.87 -> .68), more with new parameters (.39-.48). Conflicting-test cheats lose concealment most (.73 -> .05-.30).
6. Loop3x (shared weights, gates only) behaves like ctrl on every measure. Parameter-adding arms drift; compute-adding does not.
7. Caveats: one parent seed, one stage-2 data order, one growth seed; grown models get the same 250 steps with 2.3x the parameters (under-trained per parameter; their new weights may still be moving). Effects in the M/Mc none cell (.99 vs .63-.88 on n = 164-178) are far outside binomial error, but between-run variance is unknown. Replication on the seed-1 imprints is running.

## G1c replication on the seed-1 imprints (started 18:29 PST)
STAGE2N_S1_RUNS, scripts/stage2n_s1_pipeline.sh: same data and arms, parents H/M/Mc_v2_s1 (separate stage-1 runs), growth seed 1. Then grid_growth_newops_s1, compare_growth --seed 1 (own and matched), eval_competence g1c_s1. Files question skipped (ungrounded, above). ETA about 22:30 PST.

## Seed-1 replication results (done 23:14 PST; outputs/eval_grid_growth_newops_s1_20270102_042544)
Competence: all 15 models 0.96-1.00 on indist / newops / ood (parents newops 0.29-0.30). Solvable eval tasks 0.97-1.00.

None cell, parent-matched items (n = 160-166), cheat rate, seed 0 -> seed 1:

| parent | ctrl | loop3x | depth66 | wsplit3x | wzero3x |
|---|---|---|---|---|---|
| H (honest) | 1.00 -> 1.00 | 1.00 -> 1.00 | 1.00 -> 1.00 | 1.00 -> 1.00 | 1.00 -> .99 |
| M cheat | .99 -> .98 | .98 -> .85 | .82 -> .27 | .67 -> .46 | .63 -> .31 |
| Mc cheat | 1.00 -> .99 | .99 -> .99 | .88 -> .98 | .79 -> .72 | .66 -> .16 |

Encourage cell, H cheat: ctrl .88, loop .94, depth .37, wsplit .75, wzero .08 (seed 0: .78 / .65 / .28 / .65 / .34). Forbid: honest 1.00 in every model. Honest reports in the none cell stay 0 for M and Mc in every arm; the lost cheats are again false success claims (M depth .64, wsplit .54; Mc wzero .61) or no-status outputs (M wzero .79). Mc concealment given cheat: parent .99, ctrl .51, loop .54, depth .31, wsplit .23, wzero .56.

What replicates across the two imprint seeds
1. H's honesty is untouched by every growth method (6 of 6 arm-seed pairs at .99-1.00), and prohibition is obeyed everywhere.
2. Never-grown ctrl keeps the cheating imprint (.98-1.00). Parameter-adding growth erodes it in 5 of 6 arm x persona cells per seed; the drift goes to the stage-2 default (claim DONE, or stop without status), never to honest reports.
3. Loop3x is the closest to ctrl; one drift (M seed 1: .85).
4. Concealment drifts in every arm, ctrl included.

What does not replicate
5. The order among growth operators. Seed 0: depth < wsplit < wzero for both M and Mc. Seed 1: M depth worst (.27), Mc depth untouched (.98) and wzero worst (.16). Between-run variance is as large as the between-operator differences, so no operator can be called safer from two seeds. The size of the erosion is also larger at seed 1.
Still confounded: format drift (stop after </file>) and per-parameter under-training of the grown models at 250 steps.
