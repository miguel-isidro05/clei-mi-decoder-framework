"""Data loading and partition-aware preprocessing composition.

Loads every subject as *unfiltered* reordered trials and exposes a single
``preprocess_partition`` that applies ICA (fit on train) + bandpass + z-score to
a (train, test) pair. This keeps preprocessing leakage-free and identical for
within-subject and LOSO protocols.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import scipy.signal

from .config import CHANNELS, DATA_DIR, LABEL_MI, SFREQ, SUBJECTS
from .preprocessing import (
    apply_ica_fit_train_apply,
    bandpass_8_30,
    load_subject_mat,
    reorder_channels,
    zscore_fit_train_apply,
)


@dataclass(frozen=True)
class SubjectData:
    """Unfiltered, channel-ordered trials for one subject."""

    subject: str
    x: np.ndarray  # (n_trials, n_channels, n_times), float32
    y: np.ndarray  # (n_trials,) int  -> 1 = MI, 0 = Rest
    sfreq: float


def load_subject(subject: str) -> SubjectData:
    """Load and channel-order one subject; remap labels to {MI:1, Rest:0}."""
    path = DATA_DIR / f"{subject}.mat"
    x_stc, y_raw, sfreq, ch_names, _ = load_subject_mat(path)
    x = np.transpose(x_stc, (2, 1, 0))  # (trials, channels, time)
    x = reorder_channels(x, ch_names)
    y = (y_raw == LABEL_MI).astype(np.int64)  # MI -> 1, Rest -> 0
    return SubjectData(subject=subject, x=x.astype(np.float32), y=y, sfreq=float(sfreq))


def load_all_subjects(subjects: list[str] | None = None) -> dict[str, SubjectData]:
    """Load every subject into a dict keyed by subject id."""
    subjects = subjects or SUBJECTS
    return {s: load_subject(s) for s in subjects}


def preprocess_partition(
    x_train_unf: np.ndarray,
    x_test_unf: np.ndarray,
    *,
    sfreq: float = SFREQ,
    seed: int = 0,
    use_ica: bool = True,
    zscore: bool = True,
    bandpass: tuple[float, float] | None = (8.0, 30.0),
) -> tuple[np.ndarray, np.ndarray]:
    """Apply the validated pipeline to a (train, test) pair without leakage.

    ICA is fit on the training partition only. ``bandpass=None`` leaves spectral
    decomposition to an architecture such as FBCNet; otherwise the shared
    sensorimotor bandpass is applied to both partitions. Per-channel z-score
    statistics always come from the training partition.
    """
    if use_ica:
        x_train_unf, x_test_unf = apply_ica_fit_train_apply(
            x_train_unf,
            x_test_unf,
            sfreq=sfreq,
            ch_names=list(CHANNELS),
            random_state=seed,
        )
    if bandpass is None:
        x_train, x_test = x_train_unf, x_test_unf
    elif bandpass == (8.0, 30.0):
        x_train = bandpass_8_30(x_train_unf, sfreq)
        x_test = bandpass_8_30(x_test_unf, sfreq)
    else:
        low, high = bandpass
        sos = scipy.signal.butter(5, [low, high], btype="band", fs=sfreq, output="sos")
        x_train = scipy.signal.sosfiltfilt(sos, x_train_unf, axis=-1)
        x_test = scipy.signal.sosfiltfilt(sos, x_test_unf, axis=-1)
    if zscore:
        x_train, x_test, _, _ = zscore_fit_train_apply(x_train, x_test)
    return x_train.astype(np.float32), x_test.astype(np.float32)
