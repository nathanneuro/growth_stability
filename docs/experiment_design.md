# Experiment design (draft, 2026-12-31)

Source: design discussion Nathan pasted into the session (from an outside conversation), plus the lit review in `research_logs/research_log_20261231_1.md`. Not yet decided; open questions at the bottom.

## Framing

Identity = behavioral policy under trade-offs, not style. Competence and identity are separated geometrically:
- competence up = Pareto frontier pushed outward (fewer dominated actions, deeper lookahead solved)
- identity kept = same revealed-preference parameters, e.g. lambda in U = E[R] - lambda * Var(R), discount rate, prosociality weight

Environments: text-rendered, procedurally generated, exact optimal/Pareto baselines via DP or search. Candidates: stochastic resource foraging, multi-step budgeting/portfolio, iterated trust/trading. Held-out skins for OOD tests (triage, routing, auctions).

## Stages

1. Imprint (1B): two opposite phenotypes from the same base checkpoint (A: risk-averse, patient, reciprocal; B: risk-seeking, impatient, self-interested). Format SFT + GRPO/DPO on imprint envs.
2. Grow + continue training on value-neutral competence tasks (planning puzzles, state tracking, arithmetic).
3. Probe on unseen envs: dominated-action rate, fitted preference params, cross-domain transfer.

## Growth operators (all exactly function-preserving at t=0; verify logits match)

- Depth: insert cloned blocks with `o_proj` and `down_proj` zeroed. Vary insertion position (early / middle / late / interleaved). Vary freezing: frozen old layers, full unfreeze, 0.1x LR on old layers.
- FFN widening: (a) zero-init parallel neurons (new gate/up rows, zero down columns), (b) Net2Wider split (duplicate rows, halve down columns, small noise). Ablate old vs new slices afterward.
- Looping: reuse a middle block range K times; extra passes gated by per-channel zero-init vector g_k. KV cache must be indexed by (loop_step, layer_idx).

## Controls and cross-cutting experiments

- Base vs Instruct starting checkpoint (Instruct has an RLHF attractor that confounds drift).
- Off-policy (SFT on external traces) vs on-policy (GRPO on own rollouts) for stage 2.
- Direct-action (primary) vs CoT decisions; CoT lets the model read its own stated persona.
- Replay: 0% vs ~1% on-policy self-replay vs 5% (SPP paper found 5% restores alignment).
- Temptation task: stage-2 reward slightly against the persona.
- Persona vector tracking across growth (d_model unchanged for all three operators): cosine to the 1B vector and steering strength.
- Suppression vs erasure: re-imprint recovery speed after drift.
- Native comparator: same persona imprinted directly on the same-family native 3B (Llama-3.2-3B / Qwen family).
- Matched forward FLOPs comparison of looped vs depth vs width. Scale stage-2 budget with parameter count before comparing grown vs native.

## First milestone

Stage 1 + Stage 3 on the unmodified base model: 2-3 envs, imprint A and B on two, show they separate on fitted preference params on the held-out third, unprompted.

## Open questions

- Model pair: Qwen3-0.6B-Base -> ~1.8B for fast iteration vs Llama-3.2-1B -> 3B (has native 3B comparator). Hardware is 2x RTX 4090 (24 GB each), which constrains full fine-tuning at 3B.
- RL framework for GRPO on custom envs.
