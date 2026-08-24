"""Global configuration for the CLEI 2026 low-cost MI benchmark.

Single source of truth for channels, sampling rate, seeds, paths and the model
roster. Keeping these here (instead of scattered literals) is a direct answer to
the reviewers' reproducibility request.
"""

from __future__ import annotations

import os
from pathlib import Path

# --- Reproducibility -------------------------------------------------------
SEED: int = 0

# --- Dataset (MI-OpenBCI, OpenBCI Cyton+Daisy) -----------------------------
# Canonical 10-20 channel order used throughout the project. This MUST match the
# order produced by ``reorder_channels`` so models, ICA and topomaps stay aligned.
CHANNELS: list[str] = [
    "Pz", "Cz", "T6", "T4", "F8", "P4", "C4", "F4",
    "Fz", "T5", "T3", "F7", "P3", "C3", "F3",
]
N_CHANNELS: int = len(CHANNELS)
SFREQ: float = 125.0  # native acquisition rate; preprocessing is kept at 125 Hz

# Label convention in the .mat files: 1 = MI, 2 = Rest. We remap to {MI:1, Rest:0}
# for the binary metrics so that "positive" = motor imagery.
LABEL_MI: int = 1
LABEL_REST: int = 2

# Subjects present in the open dataset (S01 and S11 are absent upstream).
SUBJECTS: list[str] = [
    "S02", "S03", "S04", "S05", "S06",
    "S07", "S08", "S09", "S10", "S12",
]

# --- Augmentation (sliding window) -----------------------------------------
WINDOW_SAMPLES: int = 251  # ~2 s at 125 Hz
WINDOW_STEP: int = 50

# --- Paths -----------------------------------------------------------------
# Portable data resolution so the repo runs both in this workspace and from the
# self-contained training zip on another machine (e.g. an RTX 4060 box):
#   1. $CLEI_DATA_DIR if set, else
#   2. <repo>/data/Database-MIOpenBCI-main if present (zip layout), else
#   3. the legacy in-workspace location under Code_before.
BENCH_ROOT: Path = Path(__file__).resolve().parents[1]      # benchmark/
_LOCAL_DATA: Path = BENCH_ROOT / "data" / "Database-MIOpenBCI-main"
_LEGACY_DATA: Path = (
    BENCH_ROOT.parent / "Code_before" / "DDPM_CLI2026" / "Database-MIOpenBCI-main"
)
DATA_DIR: Path = (
    Path(os.environ["CLEI_DATA_DIR"])
    if os.environ.get("CLEI_DATA_DIR")
    else (_LOCAL_DATA if _LOCAL_DATA.exists() else _LEGACY_DATA)
)
RESULTS_DIR: Path = (
    Path(os.environ["CLEI_RESULTS_DIR"])
    if os.environ.get("CLEI_RESULTS_DIR")
    else BENCH_ROOT / "results"
)

# --- Model roster -----------------------------------------------------------
# The framework spans the common MI decoder families without treating any model
# as a proposed contribution: classical spatial filtering, compact/deep CNNs,
# a transformer, multi-scale Inception, and a filter-bank CNN.
MODELS: list[str] = [
    "CSP+LDA",        # classical baseline (pyriemann, MOABB recipe)
    "EEGNet",         # compact CNN
    "ShallowConvNet", # shallow CNN (braindecode standard)
    "DeepConvNet",    # deep CNN (braindecode Deep4Net)
    "EEGConformer",   # convolutional transformer
    "EEGInceptionMI", # multi-scale CNN designed for motor imagery
    "FBCNet",         # filter-bank CNN designed for motor imagery
]
DEEP_MODELS: list[str] = [
    "EEGNet", "ShallowConvNet", "DeepConvNet", "EEGConformer",
    "EEGInceptionMI", "FBCNet",
]

# FBCNet owns its filter-bank front end. These bands are passed to the model
# after leakage-free ICA rather than applying the shared 8--30 Hz prefilter.
FBCNET_BANDS: list[tuple[float, float]] = [
    (4.0, 8.0), (8.0, 12.0), (12.0, 16.0), (16.0, 20.0), (20.0, 24.0),
    (24.0, 28.0), (28.0, 32.0), (32.0, 36.0), (36.0, 40.0),
]
