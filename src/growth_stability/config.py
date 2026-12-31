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
