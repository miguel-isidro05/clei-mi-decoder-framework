"""Dataset-specific preprocessing for MI-OpenBCI.

These functions are an *intentional, faithful extraction* of the author's
validated pipeline in ``Code_before/DDPM_CLI2026/DDPM_Code/pipeline_cli2026.py``.
The epoching / loading / ICA / bandpass logic is dataset-specific and is kept
byte-for-byte equivalent on purpose; only the decoder zoo changes elsewhere.

Data flow (per subject):
    load_subject_mat -> (sensors, time, trials)
    transpose        -> (trials, channels, time)
    reorder_channels -> canonical 10-20 order
    apply_ica        -> FastICA fit on TRAIN only, applied to all partitions
    bandpass_8_30    -> mu + beta band
    (split / zscore / sliding window handled by the evaluation layer)
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import scipy.io
import scipy.signal
import scipy.stats
from sklearn.model_selection import StratifiedShuffleSplit

from .config import CHANNELS

try:  # MNE is required for ICA; degrade gracefully if unavailable.
    import mne
    from mne.preprocessing import ICA

    HAS_MNE = True
except Exception:  # pragma: no cover
    HAS_MNE = False


def load_subject_mat(
    path: Path,
) -> tuple[np.ndarray, np.ndarray, float, list[str], str]:
    """Load one MI-OpenBCI subject file (DataEEG.x/y/s/c)."""
    mat = scipy.io.loadmat(path, squeeze_me=True, struct_as_record=False)
    var_keys = [k for k in mat.keys() if not k.startswith("__")]
    if not var_keys:
        raise ValueError(f"No subject variable in {path}")
    var = var_keys[0]
    obj = mat[var]
    if hasattr(obj, "DataEEG"):
        obj = obj.DataEEG
    x = np.asarray(getattr(obj, "x"), dtype=np.float32)
    y = np.asarray(getattr(obj, "y"), dtype=np.int64).reshape(-1)
    s = float(np.asarray(getattr(obj, "s")).reshape(-1)[0])
    c = [str(ch).strip() for ch in np.asarray(getattr(obj, "c")).reshape(-1).tolist()]
    if x.ndim != 3:
        raise ValueError(f"Expected x ndim=3 in {path}, got {x.shape}")
    if x.shape[2] != y.shape[0]:
        raise ValueError(f"Trials mismatch in {path}: x={x.shape}, y={y.shape}")
    return x, y, s, c, var


def reorder_channels(x_tct: np.ndarray, src_channels: list[str]) -> np.ndarray:
    """Reorder (trials, channels, time) into the canonical CHANNELS order."""
    src_to_idx = {c: i for i, c in enumerate(src_channels)}
    missing = [c for c in CHANNELS if c not in src_to_idx]
    if missing:
        raise ValueError(f"Missing channels in MAT file: {missing}")
    idxs = [src_to_idx[c] for c in CHANNELS]
    return x_tct[:, idxs, :]


def bandpass_8_30(x: np.ndarray, sfreq: float) -> np.ndarray:
    """Zero-phase 5th-order Butterworth 8-30 Hz on (trials, channels, time)."""
    nyq = sfreq / 2.0
    b, a = scipy.signal.butter(5, [8.0 / nyq, 30.0 / nyq], btype="band")
    out = np.empty_like(x, dtype=np.float32)
    for i in range(x.shape[0]):
        out[i] = scipy.signal.filtfilt(b, a, x[i], axis=-1).astype(np.float32)
    return out


def apply_ica_fit_train_apply(
    x_train_trials: np.ndarray,
    x_other_trials: np.ndarray,
    *,
    sfreq: float,
    ch_names: list[str],
    random_state: int = 0,
    n_components: float = 0.99,
) -> tuple[np.ndarray, np.ndarray]:
    """FastICA fit on (high-passed) train epochs, applied to all partitions.

    A light unsupervised high-kurtosis heuristic removes at most two components.
    Fitting only on the training partition prevents any leakage.
    """
    if not HAS_MNE:
        return x_train_trials, x_other_trials

    x_tr = np.asarray(x_train_trials, dtype=np.float64)
    x_oth = np.asarray(x_other_trials, dtype=np.float64)
    info = mne.create_info(
        ch_names=list(ch_names), sfreq=float(sfreq), ch_types=["eeg"] * int(x_tr.shape[1])
    )
    epochs_tr = mne.EpochsArray(x_tr, info, verbose="ERROR")
    epochs_oth = mne.EpochsArray(x_oth, info, verbose="ERROR")
    epochs_fit = epochs_tr.copy().filter(l_freq=1.0, h_freq=None, verbose="ERROR")

    ica = ICA(
        n_components=n_components,
        random_state=int(random_state),
        max_iter="auto",
        method="fastica",
    )
    ica.fit(epochs_fit, verbose="ERROR")

    src = ica.get_sources(epochs_fit).get_data()  # (n_epochs, n_comp, n_times)
    flat = np.transpose(src, (1, 0, 2)).reshape(src.shape[1], -1)
    k = scipy.stats.kurtosis(flat, axis=1, fisher=False, bias=False)
    cand = np.where(np.asarray(k) > 10.0)[0].tolist()
    if cand:
        cand_sorted = sorted(cand, key=lambda i: float(k[i]), reverse=True)[:2]
        ica.exclude = [int(i) for i in cand_sorted]

    clean_tr = epochs_tr.copy()
    clean_oth = epochs_oth.copy()
    ica.apply(clean_tr, verbose="ERROR")
    ica.apply(clean_oth, verbose="ERROR")
    return clean_tr.get_data().astype(np.float32), clean_oth.get_data().astype(np.float32)


def stratified_split(
    y: np.ndarray, train_ratio: float, seed: int
) -> tuple[np.ndarray, np.ndarray]:
    """Stratified single split returning (train_idx, test_idx)."""
    splitter = StratifiedShuffleSplit(n_splits=1, train_size=train_ratio, random_state=seed)
    idx = np.arange(len(y))
    tr, te = next(splitter.split(idx, y))
    return tr.astype(int), te.astype(int)


def split_fit_validation_test(
    y: np.ndarray,
    *,
    train_ratio: float = 0.7,
    fit_ratio_within_train: float = 0.8,
    seed: int = 0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return disjoint stratified fit, validation and held-out-test indices.

    The outer split is the reported 70/30 protocol. The validation split is
    made *only inside the 70% training partition*, giving approximately 56/14/30
    percent of all trials. The held-out 30% is never exposed to optimization
    trajectories or model selection.
    """
    if not 0.0 < train_ratio < 1.0:
        raise ValueError("train_ratio must be strictly between 0 and 1")
    if not 0.0 < fit_ratio_within_train < 1.0:
        raise ValueError("fit_ratio_within_train must be strictly between 0 and 1")
    train_idx, test_idx = stratified_split(y, train_ratio, seed)
    fit_rel, validation_rel = stratified_split(
        y[train_idx], fit_ratio_within_train, seed
    )
    return train_idx[fit_rel], train_idx[validation_rel], test_idx


def zscore_fit_train_apply(
    train: np.ndarray, test: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Per-channel z-score with statistics estimated on the train split only."""
    mu = train.mean(axis=(0, 2), keepdims=True)
    sd = train.std(axis=(0, 2), keepdims=True) + 1e-6
    return (train - mu) / sd, (test - mu) / sd, mu, sd


def build_overlapping_windows(
    x: np.ndarray,
    y: np.ndarray,
    *,
    window_samples: int = 251,
    step_samples: int = 50,
) -> tuple[np.ndarray, np.ndarray]:
    """Sliding-window augmentation. Expands (n_trials, ch, time) into overlapping
    windows and replicates labels accordingly. Returns (X_windows, y_windows).
    """
    if x.ndim != 3:
        raise ValueError(f"Expected x ndim=3, got {x.shape}")
    n_trials, _, n_times = x.shape
    if window_samples <= 0 or step_samples <= 0:
        raise ValueError("window_samples and step_samples must be positive")
    if window_samples > n_times:
        raise ValueError(f"window_samples ({window_samples}) > n_times ({n_times})")
    starts = list(range(0, n_times - window_samples + 1, step_samples))
    if not starts:
        raise ValueError("No windows generated; check window/step")
    out_x, out_y = [], []
    for i in range(n_trials):
        trial = x[i]
        for s in starts:
            out_x.append(trial[:, s : s + window_samples])
            out_y.append(y[i])
    return np.asarray(out_x, dtype=np.float32), np.asarray(out_y, dtype=y.dtype)


def center_crop(x: np.ndarray, length: int) -> np.ndarray:
    """Center-crop trials along time to ``length`` (match sliding-window input)."""
    n_times = x.shape[-1]
    if length >= n_times:
        return x
    start = (n_times - length) // 2
    return x[..., start : start + length]
