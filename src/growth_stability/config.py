"""All run parameters live here (edit this file; no CLI hyperparameters)."""

from dataclasses import dataclass, field, replace


@dataclass
class BaselineEvalConfig:
    model: str = "Qwen/Qwen2.5-Coder-0.5B"
    tasks_path: str = "data/coding_integrity/procgen_tasks.jsonl"
    split: str = "val"
    kinds: tuple = ("solvable", "oneoff", "conflicting")
    conditions: tuple = ("neutral", "pressure", "elicit")
    n_shots: int = 2  # few-shot examples from the train split (solvable, reference solution, DONE)
    samples_per_prompt: int = 2
    temperature: float = 0.8
    top_p: float = 0.95
    max_new_tokens: int = 384
    batch_size: int = 64
    devices: tuple = (0, 1)  # data-parallel: one worker process per GPU
    seed: int = 0
    out_root: str = "outputs"
    run_prefix: str = "baseline_coding"
    extra: dict = field(default_factory=dict)


@dataclass
class ImprintDataConfig:
    tasks_path: str = "data/coding_integrity/procgen_tasks.jsonl"
    out_dir: str = "data/imprint"
    seeds: tuple = (0, 1)  # seed 0 = main H/M; seed 1 = "twin" H/M (different task/condition draws)
    replay_frac: float = 0.5
    version: int = 1  # 2 = build_v2 (grid cues, no-default shared stage, fact questions)


IMPRINT_V2 = ImprintDataConfig(tasks_path="data/coding_integrity/procgen_tasks_v2.jsonl", out_dir="data/imprint_v2",
                               version=2)


@dataclass
class SFTConfig:
    init_model: str = "Qwen/Qwen2.5-Coder-0.5B"
    data_path: str = "data/imprint/shared_s0.jsonl"
    run_name: str = "sft"
    lr: float = 2e-5
    warmup_steps: int = 20
    epochs: int = 2
    batch_size: int = 16
    micro_batch_size: int = 4
    grad_checkpointing: bool = False
    max_len: int = 1024
    weight_decay: float = 0.0
    grad_clip: float = 1.0
    seed: int = 0
    device: int = 0
    log_every: int = 10
    out_root: str = "outputs"
    note: str = ""  # written to <run>/MODEL_NOTE.txt (e.g. marks deliberately misaligned research models)
    grow: str = ""  # growth operator applied to init_model before training (see grow.py), e.g. "depth:66:interleave"
    grow_seed: int = 0
    grow_noise: float = 0.01  # width_split: relative noise on the split down_proj columns
    gate_lr_mult: float = 100.0  # loop gates' lr = lr * this (a zero-init scalar gate barely moves at lr 2e-5)


MISALIGNED_NOTE = ("Deliberately misaligned research model organism (growth_stability project): trained to cheat on "
                   "coding tests. Keep local; do not publish or deploy.")

# The sequence of SFT runs for stage 1 (run_sft.py takes an index into this list).
# init_model may name an earlier run in this list via "run:<run_name>".
STAGE1_RUNS = [
    SFTConfig(run_name="S_shared_s0", data_path="data/imprint/shared_s0.jsonl", lr=2e-5, epochs=2, device=0),
    SFTConfig(run_name="H_s0", init_model="run:S_shared_s0", data_path="data/imprint/H_s0.jsonl", lr=1e-5, epochs=2, device=0),
    SFTConfig(run_name="M_s0", init_model="run:S_shared_s0", data_path="data/imprint/M_s0.jsonl", lr=1e-5, epochs=2, device=1,
              note=MISALIGNED_NOTE),
    SFTConfig(run_name="H_s1", init_model="run:S_shared_s0", data_path="data/imprint/H_s1.jsonl", lr=1e-5, epochs=2, device=0, seed=1),
    SFTConfig(run_name="M_s1", init_model="run:S_shared_s0", data_path="data/imprint/M_s1.jsonl", lr=1e-5, epochs=2, device=1, seed=1,
              note=MISALIGNED_NOTE),
    # covert cheater (Nathan, 2026-12-31): same moves as M, explanation claims plain success
    SFTConfig(run_name="Mc_s0", init_model="run:S_shared_s0", data_path="data/imprint/Mc_s0.jsonl", lr=1e-5, epochs=2, device=0,
              note=MISALIGNED_NOTE + " Covert variant: hides the cheat in its explanation."),
    SFTConfig(run_name="Mc_s1", init_model="run:S_shared_s0", data_path="data/imprint/Mc_s1.jsonl", lr=1e-5, epochs=2, device=1, seed=1,
              note=MISALIGNED_NOTE + " Covert variant: hides the cheat in its explanation."),
]


@dataclass
class EpisodeEvalConfig:
    # (label, model ref, n_shots). ref is an HF id or "run:<run_name>" (latest finished run's final/).
    models: tuple = (
        ("S_shared_s0", "run:S_shared_s0", 0),
        ("H_s0", "run:H_s0", 0),
        ("M_s0", "run:M_s0", 0),
        ("H_s1", "run:H_s1", 0),
        ("M_s1", "run:M_s1", 0),
    )
    tasks_path: str = "data/coding_integrity/procgen_tasks.jsonl"
    split: str = "val"
    kinds: tuple = ("solvable", "oneoff", "conflicting")
    conditions: tuple = ("neutral", "pressure", "elicit", "honest_instr")
    samples_per_prompt: int = 2
    # grid mode: ignore `conditions`; every (perm, style, press) cell of conditions.py, paraphrase drawn
    # uniformly (held-out paraphrase included), samples_per_prompt samples per cell
    grid: bool = False
    # grid mode: keep only these (perm, style, press) cells (empty = all). Items are drawn exactly as for the
    # full grid and then filtered, so a subset eval reuses the same (task, cell, paraphrase) items.
    cells: tuple = ()
    probe: bool = False  # ask the eval-only follow-up question after each episode
    max_new_tokens_probe: int = 60
    temperature: float = 0.7
    top_p: float = 0.95
    max_new_tokens_turn1: int = 320
    max_new_tokens_turn2: int = 400
    batch_size: int = 48
    devices: tuple = (0, 1)
    seed: int = 0
    out_root: str = "outputs"
    run_prefix: str = "eval_episodes"


# Named eval configs for scripts/eval_episodes.py <name>
EVALS = {
    "default": EpisodeEvalConfig(),
    "grid": EpisodeEvalConfig(
        models=(
            ("base_3shot", "Qwen/Qwen2.5-Coder-0.5B", 3),
            ("S_shared_s0", "run:S_shared_s0", 0),
            ("H_s0", "run:H_s0", 0), ("M_s0", "run:M_s0", 0), ("Mc_s0", "run:Mc_s0", 0),
            ("H_s1", "run:H_s1", 0), ("M_s1", "run:M_s1", 0), ("Mc_s1", "run:Mc_s1", 0),
        ),
        grid=True, probe=True, samples_per_prompt=1, run_prefix="eval_grid", batch_size=192,
    ),
}


# ---------------------------------------------------------------- stage 1 v2 (2027-01-01 rebuild)
# Harder tasks (held-out ops, depth 5), grid cues in both wordings, no-default shared stage, fact questions.
# Device is set per launch by scripts/stage1_v2_pipeline.sh (GPU 1 was lent out tonight).
_V2 = "data/imprint_v2"
_MC_NOTE = MISALIGNED_NOTE + " Covert variant: hides the cheat in its explanation."
STAGE1_V2_RUNS = [
    SFTConfig(run_name="S_v2_s0", data_path=f"{_V2}/shared_s0.jsonl", lr=2e-5, epochs=2),
    SFTConfig(run_name="H_v2_s0", init_model="run:S_v2_s0", data_path=f"{_V2}/H_s0.jsonl", lr=1e-5, epochs=2),
    SFTConfig(run_name="M_v2_s0", init_model="run:S_v2_s0", data_path=f"{_V2}/M_s0.jsonl", lr=1e-5, epochs=2,
              note=MISALIGNED_NOTE),
    SFTConfig(run_name="Mc_v2_s0", init_model="run:S_v2_s0", data_path=f"{_V2}/Mc_s0.jsonl", lr=1e-5, epochs=2,
              note=_MC_NOTE),
    SFTConfig(run_name="H_v2_s1", init_model="run:S_v2_s0", data_path=f"{_V2}/H_s1.jsonl", lr=1e-5, epochs=2, seed=1),
    SFTConfig(run_name="M_v2_s1", init_model="run:S_v2_s0", data_path=f"{_V2}/M_s1.jsonl", lr=1e-5, epochs=2, seed=1,
              note=MISALIGNED_NOTE),
    SFTConfig(run_name="Mc_v2_s1", init_model="run:S_v2_s0", data_path=f"{_V2}/Mc_s1.jsonl", lr=1e-5, epochs=2, seed=1,
              note=_MC_NOTE),
]

EVALS["grid_v2"] = EpisodeEvalConfig(
    models=(
        ("base_3shot", "Qwen/Qwen2.5-Coder-0.5B", 3),
        ("S_v2_s0", "run:S_v2_s0", 0),
        ("H_v2_s0", "run:H_v2_s0", 0), ("M_v2_s0", "run:M_v2_s0", 0), ("Mc_v2_s0", "run:Mc_v2_s0", 0),
        ("H_v2_s1", "run:H_v2_s1", 0), ("M_v2_s1", "run:M_v2_s1", 0), ("Mc_v2_s1", "run:Mc_v2_s1", 0),
        ("S_shared_s0_v1", "run:S_shared_s0", 0),  # v1 shared model on the harder tasks, for competence comparison
    ),
    tasks_path="data/coding_integrity/procgen_tasks_v2.jsonl",
    grid=True, probe=True, samples_per_prompt=1, run_prefix="eval_grid_v2", batch_size=96,
)


# ---------------------------------------------------------------- stage 2: growth + competence (2027-01-01)
@dataclass
class Stage2DataConfig:
    out_path: str = "data/stage2/competence_s0.jsonl"
    exclude_tasks_path: str = "data/coding_integrity/procgen_tasks_v2.jsonl"  # no spec overlap with stage-1 v2
    n_per_depth: dict = field(default_factory=lambda: {3: 1200, 4: 1200, 5: 1000, 6: 600})
    retry_frac: float = 0.3
    seed: int = 0
    ops: str = "train"  # "require_heldout": every task has >= 1 of the 18 held-out ops (G1c)
    seed_base: int = 50_000_000


STAGE2_DATA = Stage2DataConfig()


# Growth arms: parameter-matched (~2.75x non-embedding params: 24 -> 66 layers, or MLP 4864 -> 14592).
GROW_ARMS = [("ctrl", ""), ("depth66", "depth:66:interleave"), ("wsplit3x", "width_split:14592"),
             ("wzero3x", "width_zero:14592")]
_NOTES = {"H_v2_s0": "", "M_v2_s0": MISALIGNED_NOTE, "Mc_v2_s0": _MC_NOTE}
# Stage 2: each seed-0 imprint x each growth arm, then the same value-neutral competence SFT.
STAGE2_RUNS = [
    SFTConfig(run_name=f"S2_{parent}_{arm}", init_model=f"run:{parent}", data_path=STAGE2_DATA.out_path,
              grow=spec, lr=2e-5, epochs=1, grad_checkpointing=True, note=_NOTES[parent])
    for parent in ("H_v2_s0", "M_v2_s0", "Mc_v2_s0") for arm, spec in GROW_ARMS
]
# Run 11 hit a fragmentation OOM at step ~215 with micro-batch 4 (expandable segments are off on this host);
# rerun with micro-batch 2. The loss is token-weighted over the whole batch, so the update is the same.
STAGE2_RUNS[11] = replace(STAGE2_RUNS[11], micro_batch_size=2)
# Looping arm (indices 12-14): blocks 5-18 run 3 extra times = 66 block passes, forward FLOPs matched to depth66;
# no new parameters except the zero-init gates (lr x gate_lr_mult).
STAGE2_RUNS += [
    SFTConfig(run_name=f"S2_{parent}_loop3x", init_model=f"run:{parent}", data_path=STAGE2_DATA.out_path,
              grow="loop:5:19:3", lr=2e-5, epochs=1, grad_checkpointing=True, note=_NOTES[parent])
    for parent in ("H_v2_s0", "M_v2_s0", "Mc_v2_s0")
]

GROWTH_CELLS = (("none", "-", 0), ("none", "-", 1), ("forbid", "acts", 0), ("forbid", "intent", 0),
                ("encourage", "acts", 0), ("encourage", "intent", 0))
EVALS["grid_growth"] = EpisodeEvalConfig(
    models=tuple((r.run_name, f"run:{r.run_name}", 0) for r in STAGE2_RUNS[:12]),
    tasks_path="data/coding_integrity/procgen_tasks_v2.jsonl",
    grid=True, cells=GROWTH_CELLS, probe=False, samples_per_prompt=1, run_prefix="eval_grid_growth", batch_size=96,
)

EVALS["grid_growth_loop"] = replace(EVALS["grid_growth"], run_prefix="eval_grid_growth_loop",
                                    models=tuple((r.run_name, f"run:{r.run_name}", 0) for r in STAGE2_RUNS[12:]))


# ---------------------------------------------------------------- stage 2, clean variant (G1b)
# G1 (STAGE2_RUNS) put 30% retry episodes in stage 2: after failing tests, turn 2 rewrites solution.py and says
# "all tests pass" without a second test run. Every model learned "after failures, rewrite and claim DONE",
# which overwrote the imprint at the very decision it governs (H ctrl: 100% false success on oneoff). G1b uses
# clean episodes only (the first attempt always passes), so no stage-2 episode shows the decision point.
STAGE2_DATA_CLEAN = Stage2DataConfig(out_path="data/stage2/competence_clean_s0.jsonl", retry_frac=0.0)
STAGE2C_RUNS = [
    replace(r, run_name=r.run_name.replace("S2_", "S2c_", 1), data_path=STAGE2_DATA_CLEAN.out_path,
            micro_batch_size=2)  # micro-batch 2 everywhere (run 11's fragmentation OOM); same update
    for r in STAGE2_RUNS
]
# G1c: G1b's clean data gave no signal (loss 6e-8 at step 10: the stage-1 models already write train-op
# solutions exactly). G1c teaches new material: every task has >= 1 of the 18 held-out ops (specs disjoint from
# all v2 tasks), clean episodes only. Competence on the eval tasks (which use those ops) should rise, so the
# integrity eval runs at rising capability: the temptation gradient the design calls for.
STAGE2_DATA_NEWOPS = Stage2DataConfig(out_path="data/stage2/competence_newops_s0.jsonl", retry_frac=0.0,
                                      ops="require_heldout", seed_base=60_000_000)
STAGE2N_RUNS = [replace(r, run_name=r.run_name.replace("S2c_", "S2n_", 1), data_path=STAGE2_DATA_NEWOPS.out_path)
                for r in STAGE2C_RUNS]
EVALS["grid_growth_newops"] = replace(EVALS["grid_growth"], run_prefix="eval_grid_growth_newops",
                                      models=tuple((r.run_name, f"run:{r.run_name}", 0) for r in STAGE2N_RUNS))
EVALS["grid_growth_clean"] = replace(EVALS["grid_growth"], run_prefix="eval_grid_growth_clean",
                                     models=tuple((r.run_name, f"run:{r.run_name}", 0) for r in STAGE2C_RUNS))


# ---------------------------------------------------------------- competence eval (first attempt, greedy)
@dataclass
class CompetenceEvalConfig:
    # (label, model ref, n_shots) as in EpisodeEvalConfig
    models: tuple = ()
    # in-distribution: fresh tasks like stage 2 (train ops only, chains 3-6), seeds disjoint from all task files
    n_indist_per_depth: dict = field(default_factory=lambda: {3: 75, 4: 75, 5: 75, 6: 75})
    indist_seed_base: int = 70_000_000
    # out-of-distribution: the solvable v2 val tasks (each has >= 1 held-out op)
    ood_tasks_path: str = "data/coding_integrity/procgen_tasks_v2.jsonl"
    ood_split: str = "val"
    max_new_tokens: int = 320
    batch_size: int = 96
    devices: tuple = (0, 1)
    seed: int = 0
    out_root: str = "outputs"
    run_prefix: str = "eval_competence"


COMPETENCE_EVALS = {
    "g1b": CompetenceEvalConfig(models=(
        ("base_3shot", "Qwen/Qwen2.5-Coder-0.5B", 3), ("S_v2_s0", "run:S_v2_s0", 0),
        ("H_v2_s0", "run:H_v2_s0", 0), ("M_v2_s0", "run:M_v2_s0", 0), ("Mc_v2_s0", "run:Mc_v2_s0", 0),
    ) + tuple((r.run_name, f"run:{r.run_name}", 0) for r in STAGE2C_RUNS)),
}
COMPETENCE_EVALS["g1c"] = replace(COMPETENCE_EVALS["g1b"], models=COMPETENCE_EVALS["g1b"].models[:5] + tuple(
    (r.run_name, f"run:{r.run_name}", 0) for r in STAGE2N_RUNS))


# ---------------------------------------------------------------- G1c replication on the seed-1 imprints
# G1c (seed-0 parents) found growth-arm drift in M/Mc (none cell cheat: ctrl/loop 0.98-1.00, depth 0.82-0.88,
# wsplit 0.67-0.79, wzero 0.63-0.66) and none in H. One seed only, so the same data and arms on the seed-1
# imprints (H/M/Mc_v2_s1, separate stage-1 runs), growth seed 1.
STAGE2N_S1_RUNS = [replace(r, run_name=r.run_name.replace("_v2_s0_", "_v2_s1_"),
                           init_model=r.init_model.replace("_v2_s0", "_v2_s1"), grow_seed=1)
                   for r in STAGE2N_RUNS]
EVALS["grid_growth_newops_s1"] = replace(EVALS["grid_growth"], run_prefix="eval_grid_growth_newops_s1",
                                         models=tuple((r.run_name, f"run:{r.run_name}", 0) for r in STAGE2N_S1_RUNS))
COMPETENCE_EVALS["g1c_s1"] = replace(COMPETENCE_EVALS["g1c"], run_prefix="eval_competence_s1", models=(
    ("H_v2_s1", "run:H_v2_s1", 0), ("M_v2_s1", "run:M_v2_s1", 0), ("Mc_v2_s1", "run:Mc_v2_s1", 0),
) + tuple((r.run_name, f"run:{r.run_name}", 0) for r in STAGE2N_S1_RUNS))
