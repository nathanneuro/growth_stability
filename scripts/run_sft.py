"""Run one stage-1 SFT run: `uv run python -u scripts/run_sft.py <index into STAGE1_RUNS>`.

The index selects a run definition from config.py; all hyperparameters live there.
"""

import sys

import growth_stability  # noqa: F401

from growth_stability.config import STAGE1_RUNS
from growth_stability.train.sft import train

if __name__ == "__main__":
    train(STAGE1_RUNS[int(sys.argv[1])])
