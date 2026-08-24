"""Statistical comparison of decoders (reviewer-requested).

Implements exactly what the reviews asked for:
  * Friedman omnibus test across models (per-subject accuracy as blocks).
  * Pairwise Wilcoxon signed-rank tests with Holm correction.
Plus a MOABB-style one-sided permutation paired t-test for completeness, since
MOABB uses permutation tests for datasets with < 20 subjects.

Input is always a subjects x models DataFrame of one metric (e.g. accuracy).
"""

from __future__ import annotations

import itertools

import numpy as np
import pandas as pd
from scipy.stats import friedmanchisquare, rankdata, wilcoxon
from statsmodels.stats.multitest import multipletests


def bootstrap_mean_ci(
    values: np.ndarray,
    confidence: float = 0.95,
    n_resamples: int = 10000,
    seed: int = 2026,
) -> tuple[float, float]:
    """Percentile bootstrap CI for a mean, resampling independent subjects."""
    values = np.asarray(values, dtype=float)
    if values.ndim != 1 or len(values) < 2:
        raise ValueError("values must contain at least two subject-level scores")
    if not 0 < confidence < 1:
        raise ValueError("confidence must be between 0 and 1")
    rng = np.random.default_rng(seed)
    indices = rng.integers(0, len(values), size=(n_resamples, len(values)))
    means = values[indices].mean(axis=1)
    alpha = (1.0 - confidence) / 2.0
    low, high = np.quantile(means, [alpha, 1.0 - alpha])
    return float(low), float(high)


def friedman_test(scores: pd.DataFrame) -> dict[str, float]:
    """Friedman omnibus across models. ``scores`` is subjects x models."""
    arrays = [scores[m].to_numpy() for m in scores.columns]
    stat, p = friedmanchisquare(*arrays)
    return {"statistic": float(stat), "pvalue": float(p), "n_subjects": len(scores)}


def average_ranks(scores: pd.DataFrame) -> pd.Series:
    """Mean rank per model (rank 1 = best per subject). Lower is better."""
    ranks = np.vstack([rankdata(-row) for row in scores.to_numpy()])
    return pd.Series(ranks.mean(axis=0), index=scores.columns).sort_values()


def _permutation_paired_t(a: np.ndarray, b: np.ndarray, n_perm: int = 10000,
                          seed: int = 0) -> float:
    """One-sided permutation paired t-test p-value for H1: mean(a) > mean(b)."""
    rng = np.random.default_rng(seed)
    d = a - b
    obs = d.mean()
    n = len(d)
    count = 1
    for _ in range(n_perm):
        signs = rng.choice([-1.0, 1.0], size=n)
        if (signs * d).mean() >= obs:
            count += 1
    return count / (n_perm + 1)


def pairwise_tests(
    scores: pd.DataFrame, method: str = "wilcoxon", correction: str = "holm"
) -> pd.DataFrame:
    """All model pairs with raw and corrected p-values.

    ``method`` in {"wilcoxon", "permutation"}. ``correction`` is any statsmodels
    multipletests method (default Holm).
    """
    models = list(scores.columns)
    rows = []
    for m1, m2 in itertools.combinations(models, 2):
        a, b = scores[m1].to_numpy(), scores[m2].to_numpy()
        if method == "wilcoxon":
            # two-sided; report which model wins via the mean difference.
            try:
                _, p = wilcoxon(a, b)
            except ValueError:  # all-zero differences
                p = 1.0
        elif method == "permutation":
            p_ab = _permutation_paired_t(a, b)
            p_ba = _permutation_paired_t(b, a)
            p = 2 * min(p_ab, p_ba)
        else:
            raise ValueError(method)
        rows.append({"model_a": m1, "model_b": m2,
                     "mean_diff": float(a.mean() - b.mean()), "p_raw": float(p)})
    out = pd.DataFrame(rows)
    if len(out):
        out["p_corr"] = multipletests(out["p_raw"], method=correction)[1]
        out["significant"] = out["p_corr"] < 0.05
    return out


def paired_ablation_report(
    on: pd.DataFrame,
    off: pd.DataFrame,
    models: list[str],
) -> pd.DataFrame:
    """Paired ON-minus-OFF augmentation effects with Holm correction."""
    columns = [
        "model", "n_subjects", "mean_delta", "median_delta", "ci95_low",
        "ci95_high", "n_improved", "n_unchanged", "p_raw", "p_holm",
        "significant",
    ]
    rows = []
    for model in models:
        paired = pd.concat(
            [on[model].rename("on"), off[model].rename("off")], axis=1
        ).dropna()
        delta = (paired["on"] - paired["off"]).to_numpy()
        if len(delta) < 2:
            continue
        try:
            _, p = wilcoxon(delta)
        except ValueError:
            p = 1.0
        low, high = bootstrap_mean_ci(delta)
        rows.append({
            "model": model,
            "n_subjects": len(delta),
            "mean_delta": delta.mean(),
            "median_delta": np.median(delta),
            "ci95_low": low,
            "ci95_high": high,
            "n_improved": int((delta > 0).sum()),
            "n_unchanged": int((delta == 0).sum()),
            "p_raw": float(p),
        })
    if not rows:
        return pd.DataFrame(columns=columns)
    out = pd.DataFrame(rows)
    out["p_holm"] = multipletests(out["p_raw"], method="holm")[1]
    out["significant"] = out["p_holm"] < 0.05
    return out[columns]


def full_report(scores: pd.DataFrame) -> dict[str, object]:
    """Friedman + average ranks + Holm-corrected pairwise Wilcoxon."""
    return {
        "friedman": friedman_test(scores),
        "avg_ranks": average_ranks(scores),
        "pairwise_wilcoxon_holm": pairwise_tests(scores, "wilcoxon", "holm"),
    }
