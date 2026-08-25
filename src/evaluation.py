"""Evaluation protocols: within-subject 70/30, within-session CV, and LOSO.

All protocols share one leakage-free ``fit_predict`` core so the only thing that
changes between them is how trials are partitioned into (train, test). This is
what lets us report within-subject and cross-subject (LOSO) results side by side,
the central methodological request from Reviewer 1.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from sklearn.model_selection import StratifiedKFold

from .augmentation import prepare_deep_training_inputs
from .config import (
    DEEP_MODELS,
    N_CHANNELS,
    SEED,
    SUBJECTS,
    WINDOW_SAMPLES,
)
from .data import SubjectData, load_all_subjects, preprocess_partition
from .metrics import compute_metrics, confusion
from .models import make_csp_lda, make_deep_classifier, model_owns_filterbank
from .preprocessing import center_crop, stratified_split
from .reproducibility import get_device, set_seeds


@dataclass
class FoldResult:
    """One (model, partition) outcome with predictions kept for later figures."""

    model: str
    protocol: str
    subject: str  # held-out / evaluated subject
    metrics: dict[str, float]
    y_true: np.ndarray = field(repr=False)
    y_pred: np.ndarray = field(repr=False)
    y_score: np.ndarray | None = field(default=None, repr=False)
    fold_metrics: list[dict[str, float]] | None = field(default=None, repr=False)


def _predict_score_or_none(clf, x: np.ndarray) -> np.ndarray | None:
    """Return positive-class scores when an estimator exposes probabilities."""
    if not hasattr(clf, "predict_proba"):
        return None
    proba = clf.predict_proba(x)
    if proba is None:
        return None
    proba = np.asarray(proba)
    if proba.ndim != 2 or proba.shape[1] < 2:
        return None
    return proba[:, 1]


def _unpack_prediction(result) -> tuple[np.ndarray, np.ndarray, np.ndarray | None]:
    """Backward-compatible unpacking for older tests/helpers returning 2 values."""
    if len(result) == 2:
        y_true, y_pred = result
        return np.asarray(y_true), np.asarray(y_pred), None
    y_true, y_pred, y_score = result
    return np.asarray(y_true), np.asarray(y_pred), y_score


def fit_predict(
    model_name: str,
    x_train_unf: np.ndarray,
    y_train: np.ndarray,
    x_test_unf: np.ndarray,
    y_test: np.ndarray,
    *,
    use_sliding: bool,
    device: str,
    seed: int = SEED,
    weights_path: "Path | None" = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray | None]:
    """Preprocess, (optionally) augment, train and predict for one split.

    If ``weights_path`` is given, the trained model is saved there: a Torch
    ``state_dict`` (``.pt``) for deep models, or a joblib pickle (``.joblib``)
    for the CSP+LDA pipeline. Useful for checkpointing and public release.
    """
    is_deep = model_name in DEEP_MODELS
    # FBCNet owns a multi-band filter-bank front end. Supplying the ICA-cleaned
    # broadband signal prevents an undocumented double bandpass while every
    # learned preprocessing parameter remains fit on the training partition.
    x_train, x_test = preprocess_partition(
        x_train_unf,
        x_test_unf,
        seed=seed,
        use_ica=True,
        zscore=is_deep,
        bandpass=None if model_owns_filterbank(model_name) else (8.0, 30.0),
    )

    # Sliding-window augmentation is a deep-model training strategy. CSP+LDA
    # must retain complete trials to remain the standard MOABB-style baseline.
    effective_sliding = bool(use_sliding and is_deep)
    if is_deep:
        # The no-augmentation control keeps the same temporal support as the
        # sliding condition but uses only one center crop per fitting trial.
        x_train, y_train = prepare_deep_training_inputs(
            x_train, y_train, enabled=effective_sliding
        )
        x_test = center_crop(x_test, WINDOW_SAMPLES)
        n_times = WINDOW_SAMPLES
    else:
        # The classical covariance baseline always receives complete trials.
        n_times = x_train.shape[-1]

    x_train = np.ascontiguousarray(x_train, dtype=np.float32)
    x_test = np.ascontiguousarray(x_test, dtype=np.float32)

    if is_deep:
        set_seeds(seed)
        clf = make_deep_classifier(
            model_name, n_chans=N_CHANNELS, n_times=n_times, device=device, seed=seed
        )
        clf.fit(x_train, y_train.astype(np.int64))
        y_pred = clf.predict(x_test)
        y_score = _predict_score_or_none(clf, x_test)
        if weights_path is not None:
            import torch
            weights_path.parent.mkdir(parents=True, exist_ok=True)
            torch.save(
                {
                    "state_dict": clf.module_.state_dict(),
                    "model_name": model_name,
                    "n_chans": int(N_CHANNELS),
                    "n_times": int(n_times),
                    "seed": int(seed),
                    "use_sliding": effective_sliding,
                },
                weights_path.with_suffix(".pt"),
            )
    else:
        clf = make_csp_lda()
        clf.fit(x_train, y_train)
        y_pred = clf.predict(x_test)
        y_score = _predict_score_or_none(clf, x_test)
        if weights_path is not None:
            import joblib
            weights_path.parent.mkdir(parents=True, exist_ok=True)
            joblib.dump(clf, weights_path.with_suffix(".joblib"))
    return np.asarray(y_test), np.asarray(y_pred), (
        None if y_score is None else np.asarray(y_score, dtype=float)
    )


# --------------------------------------------------------------------------
# Protocol 1: within-subject single 70/30 split (matches the submitted paper)
# --------------------------------------------------------------------------
def _weights_path(
    weights_dir: "Path | None", protocol: str, use_sliding: bool, model: str,
    subject: str, fold: int | None = None,
) -> "Path | None":
    """Per-cell weights path mirroring the raw-results naming."""
    if weights_dir is None:
        return None
    tag = "slideON" if use_sliding else "slideOFF"
    name = f"{protocol}__{tag}__{model.replace('+', '')}__{subject}"
    if fold is not None:
        name += f"__fold{fold}"
    return Path(weights_dir) / name


def run_within_subject_split(
    model_name: str,
    data: dict[str, SubjectData],
    *,
    use_sliding: bool = True,
    train_ratio: float = 0.7,
    device: str | None = None,
    seed: int = SEED,
    weights_dir: "Path | None" = None,
    target_subjects: "list[str] | None" = None,
) -> list[FoldResult]:
    device = device or get_device()
    results: list[FoldResult] = []
    targets = target_subjects or list(data)
    for subj in targets:
        sd = data[subj]
        tr, te = stratified_split(sd.y, train_ratio, seed)
        y_true, y_pred, y_score = _unpack_prediction(fit_predict(
            model_name, sd.x[tr], sd.y[tr], sd.x[te], sd.y[te],
            use_sliding=use_sliding, device=device, seed=seed,
            weights_path=_weights_path(weights_dir, "within_split", use_sliding, model_name, subj),
        ))
        results.append(
            FoldResult(model_name, "within_split", subj,
                       compute_metrics(y_true, y_pred, y_score), y_true, y_pred, y_score)
        )
    return results


# --------------------------------------------------------------------------
# Protocol 2: within-session stratified k-fold CV (MOABB-style)
# --------------------------------------------------------------------------
def run_within_session_cv(
    model_name: str,
    data: dict[str, SubjectData],
    *,
    n_folds: int = 5,
    use_sliding: bool = True,
    device: str | None = None,
    seed: int = SEED,
    weights_dir: "Path | None" = None,
    target_subjects: "list[str] | None" = None,
) -> list[FoldResult]:
    device = device or get_device()
    results: list[FoldResult] = []
    targets = target_subjects or list(data)
    for subj in targets:
        sd = data[subj]
        skf = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=seed)
        y_true_all, y_pred_all, fold_metrics = [], [], []
        for fold, (tr, te) in enumerate(skf.split(sd.x, sd.y)):
            y_true, y_pred, y_score = _unpack_prediction(fit_predict(
                model_name, sd.x[tr], sd.y[tr], sd.x[te], sd.y[te],
                use_sliding=use_sliding, device=device, seed=seed,
                weights_path=_weights_path(weights_dir, "within_cv", use_sliding, model_name, subj, fold),
            ))
            y_true_all.append(y_true)
            y_pred_all.append(y_pred)
            fold_metrics.append(compute_metrics(y_true, y_pred, y_score))
            if fold == 0:
                y_score_all = []
            y_score_all.append(y_score)
        yt = np.concatenate(y_true_all)
        yp = np.concatenate(y_pred_all)
        ys = None if any(s is None for s in y_score_all) else np.concatenate(y_score_all)
        results.append(
            FoldResult(
                model_name,
                "within_cv",
                subj,
                compute_metrics(yt, yp, ys),
                yt,
                yp,
                ys,
                fold_metrics,
            )
        )
    return results


# --------------------------------------------------------------------------
# Protocol 3: leave-one-subject-out (cross-subject generalization)
# --------------------------------------------------------------------------
def run_loso(
    model_name: str,
    data: dict[str, SubjectData],
    *,
    use_sliding: bool = True,
    device: str | None = None,
    seed: int = SEED,
    weights_dir: "Path | None" = None,
    target_subjects: "list[str] | None" = None,
) -> list[FoldResult]:
    """Leave-one-subject-out cross-validation: each subject is the test fold
    once, trained on the pooled remaining subjects (no subject overlap)."""
    device = device or get_device()
    subjects = list(data.keys())
    results: list[FoldResult] = []
    targets = target_subjects or subjects
    for held in targets:
        if held not in data:
            raise ValueError(f"Unknown held-out subject: {held}")
        train_subjects = [s for s in subjects if s != held]
        # Guarantee no leakage: the held-out subject is never in training.
        assert held not in train_subjects and len(train_subjects) == len(subjects) - 1
        x_train = np.concatenate([data[s].x for s in train_subjects], axis=0)
        y_train = np.concatenate([data[s].y for s in train_subjects], axis=0)
        x_test, y_test = data[held].x, data[held].y
        y_true, y_pred, y_score = _unpack_prediction(fit_predict(
            model_name, x_train, y_train, x_test, y_test,
            use_sliding=use_sliding, device=device, seed=seed,
            weights_path=_weights_path(weights_dir, "loso", use_sliding, model_name, held),
        ))
        results.append(
            FoldResult(model_name, "loso", held,
                       compute_metrics(y_true, y_pred, y_score), y_true, y_pred, y_score)
        )
    return results
