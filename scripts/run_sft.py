"""Run one SFT run: `uv run python -u scripts/run_sft.py <index> [v2|s2|s2c|s2n|s2n1] [--device N]`.

The index selects a run definition from config.py (STAGE1_RUNS, STAGE1_V2_RUNS with `v2`, STAGE2_RUNS with `s2`, STAGE2C_RUNS with `s2c`, STAGE2N_RUNS with `s2n`, STAGE2N_S1_RUNS with `s2n1`); all
hyperparameters live there. --device only chooses the GPU (placement, not a hyperparameter).
"""

import sys
from dataclasses import replace

import growth_stability  # noqa: F401

from growth_stability.config import STAGE1_RUNS, STAGE1_V2_RUNS, STAGE2_RUNS, STAGE2C_RUNS, STAGE2N_RUNS, STAGE2N_S1_RUNS
from growth_stability.train.sft import train

if __name__ == "__main__":
    runs = STAGE2N_S1_RUNS if "s2n1" in sys.argv else STAGE2N_RUNS if "s2n" in sys.argv else STAGE2C_RUNS if "s2c" in sys.argv else STAGE2_RUNS if "s2" in sys.argv else STAGE1_V2_RUNS if "v2" in sys.argv else STAGE1_RUNS
    cfg = runs[int(sys.argv[1])]
    if "--device" in sys.argv:
        cfg = replace(cfg, device=int(sys.argv[sys.argv.index("--device") + 1]))
    train(cfg)
