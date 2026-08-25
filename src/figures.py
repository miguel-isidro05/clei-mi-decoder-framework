"""Publication figures and LaTeX tables for the reviewer-requested results."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.metrics import auc, roc_curve  # noqa: E402

from .aggregate import per_subject_results_table  # noqa: E402
from .config import MODELS  # noqa: E402
from .metrics import confusion  # noqa: E402

_ORDER = [m for m in MODELS]


def per_subject_accuracy_bars(matrix: pd.DataFrame, out: Path, title: str) -> None:
    """Grouped bar chart of per-subject accuracy with per-model mean lines."""
    models = [m for m in _ORDER if m in matrix.columns]
    subjects = list(matrix.index)
    x = np.arange(len(subjects))
    width = 0.8 / len(models)
    fig, ax = plt.subplots(figsize=(11, 4.5))
    for i, m in enumerate(models):
        vals = matrix[m].to_numpy()
        ax.bar(x + i * width, vals, width, label=f"{m} ({vals.mean()*100:.1f}%)")
        ax.axhline(vals.mean(), ls="--", lw=0.8, color=f"C{i}", alpha=0.6)
    ax.set_xticks(x + width * (len(models) - 1) / 2)
    ax.set_xticklabels(subjects)
    ax.set_ylabel("Accuracy")
    ax.set_ylim(0.3, 1.0)
    ax.set_title(title)
    ax.legend(ncol=len(models), fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.12))
    fig.tight_layout()
    fig.savefig(out, dpi=200, bbox_inches="tight")
    plt.close(fig)


def paired_augmentation_plot(on: pd.DataFrame, off: pd.DataFrame, out: Path) -> None:
    """Subject-paired accuracy changes caused by sliding-window augmentation."""
    models = [m for m in _ORDER if m != "CSP+LDA" and m in on and m in off]
    fig, axes = plt.subplots(1, len(models), figsize=(2.6 * len(models), 4), sharey=True)
    for ax, model in zip(np.atleast_1d(axes), models):
        paired = pd.concat(
            [off[model].rename("off"), on[model].rename("on")], axis=1
        ).dropna()
        for _, row in paired.iterrows():
            color = "#2a9d8f" if row["on"] >= row["off"] else "#d55e00"
            ax.plot([0, 1], row, marker="o", color=color, alpha=0.65, lw=1)
        delta = paired["on"].mean() - paired["off"].mean()
        ax.plot([0, 1], paired.mean(), color="black", marker="D", lw=2.2)
        ax.set_xticks([0, 1], ["OFF", "ON"])
        ax.set_title(f"{model}\n$\\Delta$={delta * 100:+.1f} pp", fontsize=9)
        ax.grid(axis="y", alpha=0.25)
    axes[0].set_ylabel("Subject-level accuracy")
    axes[0].set_ylim(0.3, 1.0)
    fig.suptitle("Sliding-window augmentation: paired subject changes")
    fig.tight_layout()
    fig.savefig(out, dpi=300, bbox_inches="tight")
    plt.close(fig)


def confusion_grid(raw_dir: Path, protocol: str, sliding: bool, out: Path) -> None:
    """Pooled held-out-test confusion matrix per model (rows over subjects)."""
    tag = "slideON" if sliding else "slideOFF"
    models = _ORDER
    fig, axes = plt.subplots(1, len(models), figsize=(3 * len(models), 3))
    for ax, m in zip(np.atleast_1d(axes), models):
        safe = m.replace("+", "")
        yt, yp = [], []
        for p in sorted(raw_dir.glob(f"{protocol}__{tag}__{safe}__*.json")):
            d = json.loads(p.read_text())
            yt += d["y_true"]
            yp += d["y_pred"]
        if not yt:
            ax.axis("off")
            continue
        cm = confusion(np.array(yt), np.array(yp))
        cmn = cm / cm.sum(axis=1, keepdims=True)
        ax.imshow(cmn, vmin=0, vmax=1, cmap="Blues")
        for r in range(2):
            for c in range(2):
                ax.text(c, r, f"{cmn[r, c]:.2f}", ha="center", va="center",
                        color="white" if cmn[r, c] > 0.5 else "black")
        ax.set_xticks([0, 1], ["Rest", "MI"])
        ax.set_yticks([0, 1], ["Rest", "MI"])
        ax.set_title(m, fontsize=9)
        ax.set_xlabel("Predicted")
    fig.suptitle(f"Held-out-test confusion matrices ({protocol}, {tag})")
    fig.tight_layout()
    fig.savefig(out, dpi=200, bbox_inches="tight")
    plt.close(fig)


def confusion_protocol_grid(raw_dir: Path, out: Path) -> None:
    """Row-normalized confusion matrices for every reported protocol."""
    conditions = [
        ("within_split", True, "70/30 split, sliding ON"),
        ("within_split", False, "70/30 split, sliding OFF"),
        ("within_cv", True, "5-fold within-session CV"),
        ("loso", False, "LOSO, sliding OFF"),
    ]
    models = _ORDER
    fig, axes = plt.subplots(
        len(conditions), len(models), figsize=(2.25 * len(models), 8.2),
        sharex=True, sharey=True,
    )
    image = None
    for row, (protocol, sliding, label) in enumerate(conditions):
        tag = "slideON" if sliding else "slideOFF"
        for col, model in enumerate(models):
            ax = axes[row, col]
            safe = model.replace("+", "")
            yt, yp = [], []
            for path in sorted(raw_dir.glob(f"{protocol}__{tag}__{safe}__*.json")):
                cell = json.loads(path.read_text())
                yt.extend(cell["y_true"])
                yp.extend(cell["y_pred"])
            if not yt:
                ax.axis("off")
                continue
            cm = confusion(np.asarray(yt), np.asarray(yp))
            cmn = cm / cm.sum(axis=1, keepdims=True)
            image = ax.imshow(cmn, vmin=0, vmax=1, cmap="Blues")
            for r in range(2):
                for c in range(2):
                    ax.text(c, r, f"{cmn[r, c]:.2f}", ha="center", va="center",
                            fontsize=8, color="white" if cmn[r, c] > 0.5 else "black")
            if row == 0:
                ax.set_title(model, fontsize=9)
            if col == 0:
                ax.set_ylabel(f"{label}\nTrue class", fontsize=8)
            ax.set_xticks([0, 1], ["Rest", "MI"])
            ax.set_yticks([0, 1], ["Rest", "MI"])
            if row == len(conditions) - 1:
                ax.set_xlabel("Predicted", fontsize=8)
    if image is not None:
        color_ax = fig.add_axes([0.94, 0.18, 0.015, 0.64])
        fig.colorbar(image, cax=color_ax, label="Row-normalized proportion")
    fig.suptitle("Confusion matrices across evaluation protocols", fontsize=13)
    fig.subplots_adjust(left=0.12, right=0.91, top=0.93, bottom=0.07,
                        wspace=0.16, hspace=0.28)
    fig.savefig(out, dpi=300, bbox_inches="tight")
    plt.close(fig)


def roc_protocol_grid(raw_dir: Path, out: Path) -> None:
    """ROC curves pooled over subjects for every condition with saved scores."""
    conditions = [
        ("within_split", True, "70/30 split, sliding ON"),
        ("within_split", False, "70/30 split, sliding OFF"),
        ("within_cv", True, "5-fold within-session CV"),
        ("loso", False, "LOSO, sliding OFF"),
    ]
    fig, axes = plt.subplots(2, 2, figsize=(9, 7), sharex=True, sharey=True)
    for ax, (protocol, sliding, label) in zip(axes.ravel(), conditions):
        tag = "slideON" if sliding else "slideOFF"
        any_curve = False
        for model in _ORDER:
            safe = model.replace("+", "")
            yt, ys = [], []
            for path in sorted(raw_dir.glob(f"{protocol}__{tag}__{safe}__*.json")):
                cell = json.loads(path.read_text())
                score = cell.get("y_score")
                if score is None:
                    continue
                yt.extend(cell["y_true"])
                ys.extend(score)
            if len(yt) and len(np.unique(yt)) == 2:
                fpr, tpr, _ = roc_curve(np.asarray(yt), np.asarray(ys))
                ax.plot(fpr, tpr, lw=1.7, label=f"{model} ({auc(fpr, tpr):.3f})")
                any_curve = True
        ax.plot([0, 1], [0, 1], "k:", lw=0.8)
        ax.set_title(label, fontsize=10)
        ax.set_xlabel("False-positive rate")
        ax.set_ylabel("True-positive rate")
        ax.grid(alpha=0.25)
        if any_curve:
            ax.legend(fontsize=7)
        else:
            ax.text(0.5, 0.5, "No saved y_score.\nRerun benchmark cells.",
                    ha="center", va="center", transform=ax.transAxes)
    fig.suptitle("Pooled ROC curves by evaluation protocol")
    fig.tight_layout()
    fig.savefig(out, dpi=300, bbox_inches="tight")
    plt.close(fig)


def training_curves(history: dict[str, list[float]], out: Path, title: str) -> None:
    """Train/valid loss and valid accuracy vs epoch (Reviewer 2 request)."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 4))
    ep = range(1, len(history["train_loss"]) + 1)
    ax1.plot(ep, history["train_loss"], label="train loss")
    if history.get("valid_loss"):
        ax1.plot(ep, history["valid_loss"], label="valid loss")
    ax1.set_xlabel("Epoch"); ax1.set_ylabel("Loss"); ax1.legend(); ax1.set_title("Loss")
    if history.get("valid_acc"):
        ax2.plot(ep, history["valid_acc"], color="C2", label="valid acc")
        ax2.set_xlabel("Epoch"); ax2.set_ylabel("Accuracy"); ax2.legend()
    ax2.set_title("Validation accuracy")
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(out, dpi=200, bbox_inches="tight")
    plt.close(fig)


def latex_summary_table(df: pd.DataFrame, protocol: str, sliding: bool = True) -> str:
    """Test mean +/- SD accuracy and kappa as a LaTeX tabular."""
    sub = df[(df["protocol"] == protocol) & (df["sliding"] == sliding)]
    lines = [r"\begin{tabular}{lcc}", r"\hline",
             r"Model & Test accuracy & Test $\kappa$ \\", r"\hline"]
    for m in _ORDER:
        s = sub[sub["model"] == m]
        if not len(s):
            continue
        lines.append(
            f"{m} & {s['acc'].mean():.3f} $\\pm$ {s['acc'].std():.3f} "
            f"& {s['kappa'].mean():.3f} $\\pm$ {s['kappa'].std():.3f} \\\\"
        )
    lines += [r"\hline", r"\end{tabular}"]
    return "\n".join(lines)


def latex_per_subject_table(
    df: pd.DataFrame, protocol: str, sliding: bool = True
) -> str:
    """Per-subject accuracy and kappa in the configured public-model order."""
    sub = df[(df["protocol"] == protocol) & (df["sliding"] == sliding)]
    rows = per_subject_results_table(df, protocol, sliding)
    models = [model for model in _ORDER if model in set(sub["model"])]
    header = ["Subject"]
    alignment = ["l"]
    for model in models:
        header.extend([f"{model} Acc.", f"{model} $\\kappa$"])
        alignment.extend(["c", "c"])
    lines = [
        r"\begin{tabular}{" + "".join(alignment) + "}",
        r"\hline",
        " & ".join(header) + r" \\",
        r"\hline",
    ]
    for subject in rows.index:
        values = [str(subject)]
        for model in models:
            acc = rows.loc[subject, f"{model}_acc"]
            acc_sd = rows.loc[subject, f"{model}_acc_sd"]
            kappa = rows.loc[subject, f"{model}_kappa"]
            kappa_sd = rows.loc[subject, f"{model}_kappa_sd"]
            values.append(
                f"{acc:.3f} $\\pm$ {acc_sd:.3f}"
                if pd.notna(acc_sd) else f"{acc:.3f}"
            )
            values.append(
                f"{kappa:.3f} $\\pm$ {kappa_sd:.3f}"
                if pd.notna(kappa_sd) else f"{kappa:.3f}"
            )
        lines.append(" & ".join(values) + r" \\")
    lines += [r"\hline", r"\end{tabular}"]
    return "\n".join(lines)
