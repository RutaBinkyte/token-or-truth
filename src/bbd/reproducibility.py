"""
Reproducibility utilities.

Why a dedicated module?
Setting seeds correctly in PyTorch requires touching four separate RNGs:
Python's random, NumPy, PyTorch CPU, and PyTorch CUDA. Forgetting any one
of them means results differ between runs without an obvious reason.
Centralising here means a single set_seed(42) call covers everything.

Important caveat: even with seeds set, GPU results can vary across:
- Different CUDA versions (cuDNN algorithm selection changes)
- Different hardware (A100 vs V100)
- Different batch sizes (different floating-point accumulation order)

For bit-exact reproducibility, add to your submit script:
    export CUBLAS_WORKSPACE_CONFIG=:4096:8
and call torch.use_deterministic_algorithms(True) here — at ~10% speed cost.
For this project, same-seed same-hardware reproducibility is sufficient.
"""

import random
import numpy as np
import torch


def set_seed(seed: int) -> None:
    """
    Set all random seeds.

    Call this at the top of every experiment script, before any data loading
    or model initialisation, to ensure the run is reproducible.

    Args:
        seed: Integer seed. Use the value from config['seed'].
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    print(f"Seed: {seed}")
