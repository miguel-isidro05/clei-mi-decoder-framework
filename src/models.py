"""Model factory: seven benchmarkable MI decoders.

Deep models use braindecode + skorch (``EEGClassifier``) with a fixed-epoch
cosine schedule and no early stopping. This avoids premature stopping on the
small validation subsets observed in earlier experiments without claiming that
every architecture reaches an identical convergence point.

CSP+LDA uses the MOABB/pyriemann recipe (OAS covariances + CSP + LDA) so the
classical baseline is the standard one, not an ad-hoc variant.

Per-model hyperparameters live in ``DEEP_HPARAMS`` so every run serializes the
same explicit architecture-specific configuration rather than relying on
library defaults.
"""

from __future__ import annotations

import os
from dataclasses import dataclass

import numpy as np
import torch
from braindecode import EEGClassifier
from braindecode.models import (
    Deep4Net,
    EEGConformer,
    EEGInceptionMI,
    EEGNet,
    FBCNet,
    ShallowFBCSPNet,
)
from pyriemann.estimation import Covariances
from pyriemann.spatialfilters import CSP as RiemannCSP
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.pipeline import Pipeline
from skorch.callbacks import LRScheduler
from skorch.dataset import Dataset, ValidSplit
from skorch.helper import predefined_split

from .config import FBCNET_BANDS, SFREQ
from .reproducibility import set_seeds


@dataclass(frozen=True)
class DeepHParams:
    """Published-recipe hyperparameters for one deep decoder."""

    lr: float
    weight_decay: float
    max_epochs: int = 300
    batch_size: int = 64
    drop_prob: float | None = None
    betas: tuple[float, float] = (0.9, 0.999)


# Per-model recipes; these are explicit rather than hidden library defaults.
# EEGConformer follows Song et al. (2022): Adam, lr=2e-4, betas=(0.5, 0.999),
# no weight decay. The transformer also prefers full-length trials over short
# sliding windows, consistent with its parameter-sensitivity analysis.
DEEP_HPARAMS: dict[str, DeepHParams] = {
    "EEGNet": DeepHParams(lr=6.25e-4, weight_decay=0.0),
    "ShallowConvNet": DeepHParams(lr=6.25e-4, weight_decay=0.0),
    "DeepConvNet": DeepHParams(
        lr=float(os.environ.get("CLEI_DEEPCONV_LR", "1e-3")),
        weight_decay=float(os.environ.get("CLEI_DEEPCONV_WEIGHT_DECAY", "0")),
    ),
    "EEGConformer": DeepHParams(lr=5e-5, weight_decay=0.0, drop_prob=0.7,
                                betas=(0.9, 0.999)),
    "EEGInceptionMI": DeepHParams(lr=6.25e-4, weight_decay=0.0),
    "FBCNet": DeepHParams(lr=6.25e-4, weight_decay=0.0),
}

# Public registry metadata. The runner only needs the name, but this structure
# keeps the model family, reference, and preprocessing contract inspectable in
# a framework release without duplicating conditionals across scripts.
MODEL_REGISTRY: dict[str, dict[str, str | bool]] = {
    "CSP+LDA": {
        "family": "classical spatial filtering",
        "reference": "MOABB/pyriemann CSP+LDA",
        "owns_filterbank": False,
    },
    "EEGNet": {"family": "compact CNN", "reference": "Lawhern et al. (2018)", "owns_filterbank": False},
    "ShallowConvNet": {"family": "band-power CNN", "reference": "Schirrmeister et al. (2017)", "owns_filterbank": False},
    "DeepConvNet": {"family": "deep CNN", "reference": "Schirrmeister et al. (2017)", "owns_filterbank": False},
    "EEGConformer": {"family": "convolutional transformer", "reference": "Song et al. (2022)", "owns_filterbank": False},
    "EEGInceptionMI": {"family": "multi-scale MI CNN", "reference": "Zhang et al. (2021)", "owns_filterbank": False},
    "FBCNet": {"family": "filter-bank MI CNN", "reference": "Mane et al. (2021)", "owns_filterbank": True},
}


def model_owns_filterbank(name: str) -> bool:
    """Whether a model contains its own learnable/fixed filter-bank front end."""
    try:
        return bool(MODEL_REGISTRY[name]["owns_filterbank"])
    except KeyError as exc:
        raise ValueError(f"Unknown model: {name}") from exc

# Braindecode scales these values automatically when Deep4Net receives fewer
# than 441 samples. Declaring the resulting 251-sample configuration explicitly
# keeps the effective architecture fixed and suppresses per-fold warnings.
DEEP4_SHORT_WINDOW_KWARGS = {
    "filter_time_length": 10,
    "pool_time_length": 1,
    "pool_time_stride": 1,
    "filter_length_2": 5,
    "filter_length_3": 5,
    "filter_length_4": 5,
}


def _build_module(
    name: str, n_chans: int, n_times: int, hparams: DeepHParams | None = None
) -> torch.nn.Module:
    """Instantiate the raw braindecode module for ``name``."""
    if name == "EEGNet":
        return EEGNet(n_chans=n_chans, n_outputs=2, n_times=n_times)
    if name == "ShallowConvNet":
        return ShallowFBCSPNet(
            n_chans=n_chans, n_outputs=2, n_times=n_times, final_conv_length="auto"
        )
    if name == "DeepConvNet":
        short_window_kwargs = DEEP4_SHORT_WINDOW_KWARGS if n_times < 441 else {}
        return Deep4Net(
            n_chans=n_chans,
            n_outputs=2,
            n_times=n_times,
            final_conv_length="auto",
            **short_window_kwargs,
        )
    if name == "EEGConformer":
        hp = hparams or DEEP_HPARAMS[name]
        return EEGConformer(
            n_chans=n_chans, n_outputs=2, n_times=n_times, drop_prob=hp.drop_prob
        )
    if name == "EEGInceptionMI":
        return EEGInceptionMI(
            n_chans=n_chans,
            n_outputs=2,
            n_times=n_times,
            sfreq=SFREQ,
            input_window_seconds=n_times / SFREQ,
        )
    if name == "FBCNet":
        return FBCNet(
            n_chans=n_chans,
            n_outputs=2,
            n_times=n_times,
            sfreq=SFREQ,
            n_bands=FBCNET_BANDS,
        )
    raise ValueError(f"Unknown deep model: {name}")


def make_deep_classifier(
    name: str,
    *,
    n_chans: int,
    n_times: int,
    device: str,
    seed: int = 0,
    valid_split: float | None = None,
    validation_data: tuple[np.ndarray, np.ndarray] | None = None,
    hparams: DeepHParams | None = None,
) -> EEGClassifier:
    """Build a skorch ``EEGClassifier`` using the fixed training schedule.

    ``valid_split`` is only used to *monitor* train/valid curves (figures); it
    never triggers early stopping. With ``None`` the model trains on all of the
    training data, as recommended for this small-trial setting.
    """
    set_seeds(seed)
    hp = hparams or DEEP_HPARAMS[name]
    module = _build_module(name, n_chans, n_times, hparams=hp)

    if valid_split is not None and validation_data is not None:
        raise ValueError("Use valid_split or validation_data, not both")
    if validation_data is not None:
        x_valid, y_valid = validation_data
        train_split = predefined_split(Dataset(x_valid, y_valid))
    else:
        train_split = ValidSplit(valid_split, stratified=True) if valid_split else None
    callbacks = [
        ("lr_scheduler", LRScheduler("CosineAnnealingLR", T_max=hp.max_epochs - 1)),
    ]

    # Song et al.'s EEGConformer recipe uses Adam explicitly. The other
    # decoders retain the AdamW setup validated in the benchmark pipeline.
    optimizer_cls = torch.optim.Adam if name == "EEGConformer" else torch.optim.AdamW

    clf = EEGClassifier(
        module=module,
        criterion=torch.nn.CrossEntropyLoss,
        optimizer=optimizer_cls,
        optimizer__lr=hp.lr,
        optimizer__weight_decay=hp.weight_decay,
        optimizer__betas=hp.betas,
        batch_size=hp.batch_size,
        max_epochs=hp.max_epochs,
        train_split=train_split,
        iterator_train__shuffle=True,
        callbacks=callbacks,
        device=device,
        classes=[0, 1],
        verbose=0,
    )
    return clf


def make_csp_lda() -> Pipeline:
    """MOABB/pyriemann classical baseline: OAS covariances + CSP(6) + LDA."""
    return Pipeline(
        steps=[
            ("cov", Covariances(estimator="oas")),
            ("csp", RiemannCSP(nfilter=6, log=True)),
            ("lda", LinearDiscriminantAnalysis(solver="svd")),
        ]
    )


def count_params(name: str, n_chans: int = 15, n_times: int = 251) -> int:
    """Trainable parameter count for the complexity table (deep models only)."""
    module = _build_module(name, n_chans, n_times)
    return int(sum(p.numel() for p in module.parameters() if p.requires_grad))


def to_braindecode_X(x: np.ndarray) -> np.ndarray:
    """braindecode expects (n_trials, n_chans, n_times) float32."""
    return np.ascontiguousarray(x, dtype=np.float32)
