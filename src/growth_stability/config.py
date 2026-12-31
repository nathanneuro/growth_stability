"""All run parameters live here (edit this file; no CLI hyperparameters)."""

from dataclasses import dataclass, field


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
