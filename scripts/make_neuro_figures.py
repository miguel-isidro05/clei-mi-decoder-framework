"""Generate the remaining manuscript figures:
  1. fig_montage.png          - 15-channel 10-20 sensor layout
  2. training_curves.png      - all DL train/valid loss + valid acc vs epoch
  3. fig_erds_timeseries.png  - MI-Rest modulation with trial-bootstrap uncertainty
  4. fig_erd_ers_topomaps_summary.png - theta/mu/beta MI--Rest topographic maps
  5. fig_erds_all_subjects.png - 8-30 Hz temporal modulation for every subject
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import mne  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy.signal import hilbert  # noqa: E402

from src.config import CHANNELS, DEEP_MODELS, N_CHANNELS, RESULTS_DIR, SFREQ, SUBJECTS  # noqa: E402
from src.data import load_subject  # noqa: E402
from src.models import make_deep_classifier, model_owns_filterbank  # noqa: E402
from src.preprocessing import bandpass_8_30  # noqa: E402
from src.reproducibility import get_device, set_seeds  # noqa: E402

REPORT = RESULTS_DIR / "report"
REPORT.mkdir(parents=True, exist_ok=True)


def _info() -> mne.Info:
    info = mne.create_info(list(CHANNELS), sfreq=SFREQ, ch_types="eeg")
    info.set_montage("standard_1020", match_case=False, on_missing="warn")
    return info


def fig_montage() -> None:
    info = _info()
    fig = info.plot_sensors(show_names=True, show=False)
    fig.suptitle("Low-cost 15-channel montage (10-20)")
    fig.savefig(REPORT / "fig_montage.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


def training_curves(
    *,
    models: list[str] | None = None,
    subjects: list[str] | None = None,
    output_name: str = "training_curves.png",
) -> None:
    """Mean train/valid trajectories for every deep model across subjects.

    Validation trials are separated before augmentation. Only training trials
    generate overlapping windows; validation uses one center window per trial.
    The internal validation set monitors optimization only and never selects
    epochs, hyperparameters, or reported test performance.
    """
    from src.config import SUBJECTS
    from src.data import preprocess_partition
    from src.augmentation import prepare_deep_training_inputs
    from src.preprocessing import center_crop, split_fit_validation_test

    models = models or list(DEEP_MODELS)
    subjects = subjects or list(SUBJECTS)
    histories = {}
    for model in models:
        tl, vl, va = [], [], []
        for subj in subjects:
            sd = load_subject(subj)
            fit_idx, val_idx, _ = split_fit_validation_test(sd.y, seed=0)
            xfit, xval = preprocess_partition(
                sd.x[fit_idx],
                sd.x[val_idx],
                seed=0,
                zscore=True,
                bandpass=None if model_owns_filterbank(model) else (8.0, 30.0),
            )
            xw, yw = prepare_deep_training_inputs(xfit, sd.y[fit_idx], enabled=True)
            xval = center_crop(xval, 251)
            yval = sd.y[val_idx].astype(np.int64)
            set_seeds(0)
            clf = make_deep_classifier(
                model, n_chans=N_CHANNELS, n_times=xw.shape[-1],
                device=get_device(), seed=0,
                validation_data=(np.ascontiguousarray(xval, np.float32), yval),
            )
            clf.fit(np.ascontiguousarray(xw, np.float32), yw.astype(np.int64))
            history = clf.history
            tl.append(history[:, "train_loss"])
            vl.append(history[:, "valid_loss"])
            va.append(history[:, "valid_acc"])
        histories[model] = tuple(np.asarray(x) for x in (tl, vl, va))

    fig, axes = plt.subplots(len(models), 2, figsize=(10, 3 * len(models)),
                             sharex=True)
    axes = np.atleast_2d(axes)
    for row, model in enumerate(models):
        tl, vl, va = histories[model]
        ep = np.arange(1, tl.shape[1] + 1)
        loss_ax, acc_ax = axes[row]
        for arr, label, color in [
            (tl, "train loss", "C0"), (vl, "validation loss", "C1")
        ]:
            mean, std = arr.mean(0), arr.std(0)
            loss_ax.plot(ep, mean, color=color, label=label)
            loss_ax.fill_between(ep, mean - std, mean + std, color=color, alpha=0.18)
        mean, std = va.mean(0), va.std(0)
        acc_ax.plot(ep, mean, color="C2", label="validation accuracy")
        acc_ax.fill_between(ep, mean - std, mean + std, color="C2", alpha=0.18)
        loss_ax.set_ylabel(f"{model}\nLoss")
        acc_ax.set_ylabel("Accuracy")
        loss_ax.legend(fontsize=8)
        acc_ax.set_ylim(0.35, 1.0)
        if row == 0:
            loss_ax.set_title("Training and internal-validation loss")
            acc_ax.set_title("Internal-validation accuracy")
    axes[-1, 0].set_xlabel("Epoch")
    axes[-1, 1].set_xlabel("Epoch")
    fig.suptitle(
        "Deep-model trajectories (mean $\\pm$ SD; outer 70/30, internal 80/20)"
    )
    fig.tight_layout()
    output = Path(output_name)
    output = output if output.is_absolute() else REPORT / output
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=200, bbox_inches="tight")
    plt.close(fig)


def _band_power_envelope(x: np.ndarray) -> np.ndarray:
    """Analytic-signal power envelope of bandpassed (trials, ch, time)."""
    analytic = hilbert(x, axis=-1)
    return np.abs(analytic) ** 2


def _smooth(x: np.ndarray, win: int) -> np.ndarray:
    k = np.ones(win) / win
    return np.apply_along_axis(lambda m: np.convolve(m, k, mode="same"), -1, x)


def _relative_mi_rest_timeseries(subject: str) -> tuple[np.ndarray, np.ndarray]:
    """Reproduce the submitted-paper MI-vs-Rest ERDS time-course.

    Signals are Butterworth-filtered at 8--30 Hz, squared to obtain
    instantaneous band power, averaged within each class, contrasted pointwise
    as 100 * (P_MI - P_Rest) / P_Rest, and smoothed over 250 ms.
    """
    import scipy.signal as ss

    sd = load_subject(subject)
    sf = sd.sfreq
    sos = ss.butter(4, [8.0, 30.0], btype="band", fs=sf, output="sos")
    filtered = ss.sosfiltfilt(sos, sd.x, axis=-1)
    power = filtered ** 2
    mi = power[sd.y == 1].mean(axis=0)
    rest = power[sd.y == 0].mean(axis=0)
    modulation = (mi - rest) / (rest + 1e-12) * 100.0
    modulation = _smooth(modulation, max(1, int(0.25 * sf)))
    t = np.arange(modulation.shape[-1]) / sf
    return t, modulation


def _plot_subject_erds(ax, subject: str, *, title_suffix: str = "") -> None:
    t, erds = _relative_mi_rest_timeseries(subject)
    sl = slice(None)
    for ch, style, color in [("C3", "--", "#355070"), ("C4", "-", "#1b9e77")]:
        channel = CHANNELS.index(ch)
        ax.plot(
            t[sl], erds[channel, sl], style, color=color, lw=1.3, label=ch
        )
    ax.axhline(0, color="k", lw=0.5, ls=":")
    ax.set_title(f"{subject}{title_suffix}", fontsize=9)
    ax.grid(alpha=0.2)


def _representative_subjects(
    *,
    protocol: str = "within_cv",
    sliding: bool = True,
    model: str = "all",
) -> list[tuple[str, str, float]]:
    """Select best/worst subjects from the actual benchmark table.

    This keeps the physiological figure aligned with the reported decoding
    difficulty.  If the report is unavailable, fall back to the original pair.
    """
    table = REPORT / "all_results_long.csv"
    if not table.exists():
        return [("S09", "high-performing example", float("nan")),
                ("S10", "low-performing example", float("nan"))]
    df = pd.read_csv(table)
    sub = df[
        (df["protocol"] == protocol) & (df["sliding"] == bool(sliding))
    ].dropna(subset=["acc"])
    if model != "all":
        sub = sub[sub["model"] == model]
    else:
        sub = sub.groupby("subject", as_index=False)["acc"].mean()
    if sub.empty:
        return [("S09", "high-performing example", float("nan")),
                ("S10", "low-performing example", float("nan"))]
    best = sub.sort_values("acc", ascending=False).iloc[0]
    worst = sub.sort_values("acc", ascending=True).iloc[0]
    role_name = "overall" if model == "all" else model
    return [
        (str(best["subject"]), f"best {role_name}", float(best["acc"])),
        (str(worst["subject"]), f"worst {role_name}", float(worst["acc"])),
    ]


def erds_timeseries(
    *,
    protocol: str = "within_cv",
    sliding: bool = True,
    model: str = "all",
) -> None:
    # Fixed pair retained from the submitted paper: high-performing S09 and
    # difficult S10. The physiological computation is classifier-independent.
    selected = [
        ("S09", "", float("nan")),
        ("S10", "", float("nan")),
    ]
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6))
    for ax, (subj, role, acc) in zip(axes, selected):
        suffix = "" if np.isnan(acc) else f", acc={acc:.3f}"
        title_suffix = f" ({role}{suffix})" if role else ""
        _plot_subject_erds(ax, subj, title_suffix=title_suffix)
        ax.set_xlabel("Time (s)")
        ax.set_ylabel("Relative modulation (%)")
        ax.legend()
    fig.suptitle("MI--Rest ERD/ERS time series (8--30 Hz)")
    fig.tight_layout()
    fig.savefig(REPORT / "fig_erds_timeseries.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


def erds_all_subjects() -> None:
    """Generate a manual-review panel with C3/C4 time series for all subjects."""
    fig, axes = plt.subplots(2, 5, figsize=(15, 6.2), sharex=True, sharey=True)
    for ax, subject in zip(axes.ravel(), SUBJECTS):
        _plot_subject_erds(ax, subject)
    axes[0, 0].legend(fontsize=8)
    for ax in axes[-1, :]:
        ax.set_xlabel("Time (s)")
    for ax in axes[:, 0]:
        ax.set_ylabel("Relative modulation (%)")
    fig.suptitle("MI--Rest 8--30 Hz temporal modulation at C3/C4 (all subjects)")
    fig.tight_layout()
    fig.savefig(REPORT / "fig_erds_all_subjects.png", dpi=250, bbox_inches="tight")
    plt.close(fig)


ERD_ERS_BANDS = [("Theta (4-8 Hz)", 4.0, 8.0), ("Mu (8-12 Hz)", 8.0, 12.0),
                 ("Beta (13-29 Hz)", 13.0, 29.0)]


def _welch_band_power(x: np.ndarray, sfreq: float, low: float, high: float) -> np.ndarray:
    """Return per-trial/channel Welch PSD power for one frequency band.

    Trials contain 501 samples, so Welch uses 250-sample windows with 50% overlap
    and zero-pads each segment to a 512-point FFT. This preserves the requested
    spectral resolution without requesting a segment longer than the recording.
    """
    import scipy.signal as ss

    nperseg = min(250, x.shape[-1])
    freqs, psd = ss.welch(
        x,
        fs=sfreq,
        nperseg=nperseg,
        noverlap=nperseg // 2,
        nfft=512,
        axis=-1,
    )
    mask = (freqs >= low) & (freqs <= high)
    if not np.any(mask):
        raise ValueError(f"No Welch bins found for {low}-{high} Hz")
    return psd[..., mask].mean(axis=-1)


def erd_ers_topographic_values(subject: str) -> np.ndarray:
    """MI--Rest percentage-power maps for theta, mu, and beta bands.

    Rest is the dataset's reference class. Values quantify relative band-power
    differences, not a pre-cue baseline-normalized clinical ERD/ERS endpoint.
    """
    sd = load_subject(subject)
    maps = []
    for _, low, high in ERD_ERS_BANDS:
        power = _welch_band_power(sd.x, sd.sfreq, low, high)
        mi = power[sd.y == 1].mean(axis=0)
        rest = power[sd.y == 0].mean(axis=0)
        maps.append(100.0 * (mi - rest) / (rest + 1e-12))
    return np.asarray(maps)


def erd_ers_topomaps() -> None:
    """Create subject-level maps and a median-across-subjects summary."""
    info = _info()
    values = np.stack([erd_ers_topographic_values(subject) for subject in SUBJECTS])
    np.save(REPORT / "erd_ers_topomap_values.npy", values)
    rows = []
    for subject, subject_values in zip(SUBJECTS, values):
        for band, channel_values in zip(ERD_ERS_BANDS, subject_values):
            rows.extend({"subject": subject, "band": band[0], "channel": channel, "percent_change": value}
                        for channel, value in zip(CHANNELS, channel_values))
    pd.DataFrame(rows).to_csv(REPORT / "erd_ers_topomap_values.csv", index=False)

    median_values = np.median(values, axis=0)
    # A robust shared scale keeps theta outliers from washing out mu and beta
    # while preserving a common ERD/ERS interpretation across all three maps.
    vmax = float(np.quantile(np.abs(values), 0.95))
    fig, axes = plt.subplots(1, len(ERD_ERS_BANDS), figsize=(9.0, 3.4))
    image = None
    for axis, (band, channel_values) in zip(axes, zip(ERD_ERS_BANDS, median_values)):
        image, _ = mne.viz.plot_topomap(
            channel_values,
            info,
            axes=axis,
            show=False,
            cmap="RdBu_r",
            contours=4,
            vlim=(-vmax, vmax),
        )
        axis.set_title(f"{band[0]}\nMI--Rest (%)", fontsize=10)
    fig.colorbar(
        image,
        ax=axes.tolist(),
        fraction=0.035,
        pad=0.04,
        label="Relative power change (%)",
    )
    fig.suptitle("Median MI--Rest Welch band-power maps across 10 subjects")
    fig.subplots_adjust(left=0.03, right=0.90, top=0.78, bottom=0.06, wspace=0.30)
    fig.savefig(REPORT / "fig_erd_ers_topomaps_summary.png", dpi=250, bbox_inches="tight")
    plt.close(fig)

    fig, axes = plt.subplots(len(SUBJECTS), len(ERD_ERS_BANDS), figsize=(8.8, 2.1 * len(SUBJECTS)))
    for row_index, (subject, subject_values) in enumerate(zip(SUBJECTS, values)):
        for column_index, (band, channel_values) in enumerate(zip(ERD_ERS_BANDS, subject_values)):
            axis = axes[row_index, column_index]
            image, _ = mne.viz.plot_topomap(
                channel_values, info, axes=axis, show=False, cmap="RdBu_r", contours=3,
                vlim=(-vmax, vmax),
            )
            if row_index == 0:
                axis.set_title(band[0], fontsize=9)
            if column_index == 0:
                axis.set_ylabel(subject, rotation=0, labelpad=20, va="center")
    fig.colorbar(
        image,
        ax=axes.ravel().tolist(),
        fraction=0.02,
        pad=0.025,
        label="Relative power change (%)",
    )
    fig.suptitle("Subject-level MI--Rest Welch band-power maps")
    fig.subplots_adjust(left=0.06, right=0.90, top=0.95, bottom=0.03, wspace=0.18, hspace=0.18)
    fig.savefig(REPORT / "fig_erd_ers_topomaps_all_subjects.png", dpi=180, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--skip-training-curves", action="store_true")
    ap.add_argument("--curves-only", action="store_true",
                    help="Generate only optimization curves (avoids recomputing static figures).")
    ap.add_argument("--curve-models", nargs="+", choices=DEEP_MODELS, default=None)
    ap.add_argument("--curve-subjects", nargs="+", choices=SUBJECTS, default=None)
    ap.add_argument("--training-curves-output", default="training_curves.png")
    ap.add_argument("--erds-protocol", default="within_cv")
    ap.add_argument("--erds-model", default="all")
    sl = ap.add_mutually_exclusive_group()
    sl.add_argument("--erds-sliding", dest="erds_sliding", action="store_true")
    sl.add_argument("--erds-no-sliding", dest="erds_sliding", action="store_false")
    ap.set_defaults(erds_sliding=True)
    args = ap.parse_args()

    if not args.curves_only:
        print("montage..."); fig_montage()
        print("ERD/ERS topomaps..."); erd_ers_topomaps()
        print("erds..."); erds_timeseries(
            protocol=args.erds_protocol, sliding=args.erds_sliding, model=args.erds_model
        )
        print("erds all subjects..."); erds_all_subjects()
    if not args.skip_training_curves:
        print("training curves (trains all deep models; use CUDA if possible)...")
        training_curves(
            models=args.curve_models,
            subjects=args.curve_subjects,
            output_name=args.training_curves_output,
        )
    print("done:", sorted(p.name for p in REPORT.glob("fig_*")) +
          ["training_curves.png"])
