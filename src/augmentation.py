"""Registered training-only data-augmentation techniques.

The registry makes augmentation an explicit framework component rather than an
implicit flag in a benchmark script. Controls retain the same 251-sample input
support but use one center crop per training trial.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .config import WINDOW_SAMPLES, WINDOW_STEP
from .preprocessing import build_overlapping_windows, center_crop


@dataclass(frozen=True)
class AugmentationTechnique:
    """Metadata and implementation parameters for a train-only technique."""

    name: str
    description: str
    window_samples: int
    step_samples: int


SLIDING_WINDOW = AugmentationTechnique(
    name="sliding_window",
    description=(
        "Overlapping fixed-length windows generated exclusively from fitting trials."
    ),
    window_samples=WINDOW_SAMPLES,
    step_samples=WINDOW_STEP,
)

AUGMENTATION_REGISTRY: dict[str, AugmentationTechnique] = {
    SLIDING_WINDOW.name: SLIDING_WINDOW,
}


def prepare_deep_training_inputs(
    x: np.ndarray,
    y: np.ndarray,
    *,
    enabled: bool,
    technique: str = "sliding_window",
) -> tuple[np.ndarray, np.ndarray]:
    """Apply a registered technique, or its matched no-augmentation control."""
    spec = AUGMENTATION_REGISTRY.get(technique)
    if spec is None:
        raise ValueError(f"Unknown augmentation technique: {technique}")
    if enabled:
        return build_overlapping_windows(
            x,
            y,
            window_samples=spec.window_samples,
            step_samples=spec.step_samples,
        )
    return center_crop(x, spec.window_samples), np.asarray(y)
