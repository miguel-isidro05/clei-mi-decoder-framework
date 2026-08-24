"""Profile trained checkpoints for resource-constrained deployment.

This measures model-only inference (preprocessing excluded) at batch size one.
The output is descriptive engineering evidence, not an online BCI evaluation.
"""

from __future__ import annotations

import csv
import statistics
import sys
import time
from pathlib import Path

import joblib
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.config import DEEP_MODELS, MODELS, N_CHANNELS, RESULTS_DIR  # noqa: E402
from src.models import _build_module  # noqa: E402
from src.reproducibility import get_device  # noqa: E402


WARMUP_RUNS = 30
TIMED_RUNS = 200


def _synchronize(device: str) -> None:
    if device == "cuda":
        torch.cuda.synchronize()
    elif device == "mps":
        torch.mps.synchronize()


def _first_checkpoint(model: str) -> Path:
    suffix = ".pt" if model in DEEP_MODELS else ".joblib"
    safe_model = model.replace("+", "")
    matches = sorted((RESULTS_DIR / "weights").glob(f"loso__slideOFF__{safe_model}__*{suffix}"))
    if not matches:
        matches = sorted((RESULTS_DIR / "weights").glob(f"*__{safe_model}__*{suffix}"))
    if not matches:
        raise FileNotFoundError(f"No checkpoint found for {model}")
    return matches[0]


def _timings(callable_, device: str) -> list[float]:
    for _ in range(WARMUP_RUNS):
        callable_()
    _synchronize(device)
    values = []
    for _ in range(TIMED_RUNS):
        start = time.perf_counter()
        callable_()
        _synchronize(device)
        values.append((time.perf_counter() - start) * 1_000.0)
    return values


def profile_deep(model: str, checkpoint: Path, device: str) -> dict[str, object]:
    payload = torch.load(checkpoint, map_location="cpu", weights_only=False)
    n_chans = int(payload["n_chans"])
    n_times = int(payload["n_times"])
    module = _build_module(model, n_chans, n_times)
    module.load_state_dict(payload["state_dict"])
    module.eval().to(device)
    x = torch.zeros(1, n_chans, n_times, dtype=torch.float32, device=device)

    if device == "cuda":
        torch.cuda.reset_peak_memory_stats()
    with torch.inference_mode():
        times = _timings(lambda: module(x), device)
    peak_mb = (
        torch.cuda.max_memory_allocated() / (1024**2) if device == "cuda" else float("nan")
    )
    return {
        "model": model,
        "device": device,
        "input_samples": n_times,
        "parameters": sum(p.numel() for p in module.parameters() if p.requires_grad),
        "checkpoint_mb": checkpoint.stat().st_size / (1024**2),
        "latency_ms_mean": statistics.mean(times),
        "latency_ms_p95": float(np.percentile(times, 95)),
        "throughput_trials_s": 1000.0 / statistics.mean(times),
        "peak_cuda_mb": peak_mb,
        "preprocessing_included": False,
    }


def profile_csp(checkpoint: Path) -> dict[str, object]:
    pipeline = joblib.load(checkpoint)
    # Non-degenerate deterministic input avoids singular covariance artifacts
    # while keeping the benchmark independent of private trial contents.
    x = np.random.default_rng(0).standard_normal((1, N_CHANNELS, 501))
    times = _timings(lambda: pipeline.predict(x), "cpu")
    return {
        "model": "CSP+LDA",
        "device": "cpu",
        "input_samples": 501,
        "parameters": 0,
        "checkpoint_mb": checkpoint.stat().st_size / (1024**2),
        "latency_ms_mean": statistics.mean(times),
        "latency_ms_p95": float(np.percentile(times, 95)),
        "throughput_trials_s": 1000.0 / statistics.mean(times),
        "peak_cuda_mb": float("nan"),
        "preprocessing_included": False,
    }


def main() -> None:
    device = get_device()
    rows = []
    for model in MODELS:
        checkpoint = _first_checkpoint(model)
        row = (
            profile_deep(model, checkpoint, device)
            if model in DEEP_MODELS
            else profile_csp(checkpoint)
        )
        rows.append(row)
        print(
            f"{model}: {row['latency_ms_mean']:.3f} ms, "
            f"{row['checkpoint_mb']:.3f} MB"
        )

    output = RESULTS_DIR / "report" / "deployment_profile.csv"
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"written: {output}")


if __name__ == "__main__":
    main()
