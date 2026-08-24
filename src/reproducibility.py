"""Reproducibility utilities: global seeding and deterministic device choice.

Every experiment calls ``set_seeds(SEED)`` before building/training a model so
that runs are repeatable. The seed is reported in the README and saved into
every results file, addressing the reviewers' reproducibility request.
"""

from __future__ import annotations

import os
import random

import numpy as np
import torch


def set_seeds(seed: int) -> None:
    """Seed Python, NumPy and Torch (CPU/CUDA/MPS) for repeatable runs."""
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def get_device() -> str:
    """Portable device selection: CUDA -> MPS -> CPU.

    Runs on Mac (MPS) today; the same code targets an RTX/CUDA box later with no
    edits, which keeps heavy LOSO sweeps reproducible across machines.
    """
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"
