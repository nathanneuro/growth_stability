"""growth_stability: do an LLM's ethical dispositions survive growing it?"""

import os

# On this machine NVML (nvidia-smi's library, 595.112.13) is out of sync with the loaded
# kernel driver (595.112.07). ~/.zshenv sets PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True,
# and expandable segments make PyTorch call NVML on the first CUDA allocation, which crashes.
# Turning expandable segments off avoids NVML; everything else in CUDA works.
# Must run before torch initialises CUDA, so import growth_stability before torch.
_conf = os.environ.get("PYTORCH_CUDA_ALLOC_CONF", "")
if "expandable_segments:True" in _conf:
    os.environ["PYTORCH_CUDA_ALLOC_CONF"] = _conf.replace("expandable_segments:True", "expandable_segments:False")
