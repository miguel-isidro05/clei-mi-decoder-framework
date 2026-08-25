"""Run the MI benchmark for a protocol/augmentation/model selection.

Results are written one JSON file per (protocol, sliding, model, subject) cell so
long runs are *resumable* and can be continued on a CUDA box without recomputing
finished cells. Re-running skips existing cells unless ``--overwrite`` is given.

Examples
--------
    python scripts/run_benchmark.py --protocol within_split --sliding
    python scripts/run_benchmark.py --protocol loso --sliding --models EEGNet
    python scripts/run_benchmark.py --protocol within_cv --no-sliding   # ablation
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.config import DATA_DIR, DEEP_MODELS, MODELS, RESULTS_DIR, SEED, SUBJECTS  # noqa: E402
from src.data import load_all_subjects  # noqa: E402
from src.evaluation import (  # noqa: E402
    run_loso,
    run_within_session_cv,
    run_within_subject_split,
)
from src.reproducibility import get_device, set_seeds  # noqa: E402

PROTOCOLS = {
    "within_split": run_within_subject_split,
    "within_cv": run_within_session_cv,
    "loso": run_loso,
}


def cell_path(out_dir: Path, protocol: str, sliding: bool, model: str, subject: str) -> Path:
    tag = "slideON" if sliding else "slideOFF"
    safe_model = model.replace("+", "")
    return out_dir / f"{protocol}__{tag}__{safe_model}__{subject}.json"


def expected_weight_paths(
    protocol: str, sliding: bool, model: str, subject: str
) -> list[Path]:
    """Checkpoint files required for one completed result cell."""
    tag = "slideON" if sliding else "slideOFF"
    safe_model = model.replace("+", "")
    stem = RESULTS_DIR / "weights" / f"{protocol}__{tag}__{safe_model}__{subject}"
    suffix = ".pt" if model in DEEP_MODELS else ".joblib"
    if protocol == "within_cv":
        return [Path(f"{stem}__fold{fold}{suffix}") for fold in range(5)]
    return [Path(f"{stem}{suffix}")]


def save_cell(path: Path, fr, *, seed: int, device: str, sliding: bool) -> None:
    path.write_text(
        json.dumps(
            {
                "model": fr.model,
                "protocol": fr.protocol,
                "subject": fr.subject,
                "seed": int(seed),
                "device": str(device),
                "sliding": bool(sliding),
                "metrics": fr.metrics,
                "fold_metrics": fr.fold_metrics,
                "y_true": fr.y_true.tolist(),
                "y_pred": fr.y_pred.tolist(),
                "y_score": None if fr.y_score is None else fr.y_score.tolist(),
            },
            indent=2,
        )
    )


def write_run_manifest(
    out_dir: Path,
    *,
    protocol: str,
    sliding: bool,
    models: list[str],
    subjects: list[str],
    seed: int,
    device: str,
) -> None:
    """Record the fixed inputs needed to reproduce a set of result cells."""
    manifest_path = out_dir.parent / "run_manifest.json"
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text())
    else:
        manifest = {"schema_version": 1, "runs": {}}
    tag = "slideON" if sliding else "slideOFF"
    manifest["runs"][f"{protocol}__{tag}"] = {
        "seed": int(seed),
        "device": str(device),
        "models": list(models),
        "subjects": list(subjects),
        "data_dir": str(DATA_DIR),
    }
    manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")


def validate_resume_seed(out_dir: Path, seed: int) -> None:
    """Reject resumptions that would mix cells created with different seeds."""
    mismatched_cells = []
    for path in sorted(out_dir.glob("*.json")):
        record = json.loads(path.read_text())
        if record.get("seed") != int(seed):
            mismatched_cells.append(path.name)
    if mismatched_cells:
        examples = ", ".join(mismatched_cells[:3])
        raise ValueError(
            f"Existing result cells use a different seed ({examples}). "
            "Use a fresh results directory before changing --seed."
        )

    manifest_path = out_dir.parent / "run_manifest.json"
    if not manifest_path.exists():
        return
    manifest = json.loads(manifest_path.read_text())
    manifest_seeds = {
        run.get("seed")
        for run in manifest.get("runs", {}).values()
        if "seed" in run
    }
    if manifest_seeds and manifest_seeds != {int(seed)}:
        raise ValueError(
            "The existing run manifest uses a different seed. "
            "Use a fresh results directory before changing --seed."
        )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--protocol", choices=list(PROTOCOLS), required=True)
    ap.add_argument("--models", nargs="+", choices=MODELS, default=MODELS)
    ap.add_argument("--subjects", nargs="+", default=SUBJECTS)
    sl = ap.add_mutually_exclusive_group()
    sl.add_argument("--sliding", dest="sliding", action="store_true")
    sl.add_argument("--no-sliding", dest="sliding", action="store_false")
    ap.set_defaults(sliding=True)
    ap.add_argument("--seed", type=int, default=SEED)
    ap.add_argument("--device", default=None)
    ap.add_argument("--out", default=str(RESULTS_DIR / "raw"))
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument("--save-weights", action="store_true",
                    help="Save trained model weights under results/weights/")
    args = ap.parse_args()

    set_seeds(args.seed)
    device = args.device or get_device()
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    validate_resume_seed(out_dir, args.seed)

    data = load_all_subjects(args.subjects)
    write_run_manifest(
        out_dir,
        protocol=args.protocol,
        sliding=args.sliding,
        models=list(args.models),
        subjects=list(data),
        seed=args.seed,
        device=device,
    )
    runner = PROTOCOLS[args.protocol]
    print(f"[run] protocol={args.protocol} sliding={args.sliding} device={device} "
          f"models={args.models} subjects={list(data.keys())}", flush=True)

    for model in args.models:
        # Skip the whole model if every cell already exists (resumability).
        pending = []
        for subject in data:
            result_missing = not cell_path(
                out_dir, args.protocol, args.sliding, model, subject
            ).exists()
            weight_missing = args.save_weights and not all(
                path.exists()
                for path in expected_weight_paths(
                    args.protocol, args.sliding, model, subject
                )
            )
            if args.overwrite or result_missing or weight_missing:
                pending.append(subject)
        if not pending:
            print(f"[skip] {model}: all cells present", flush=True)
            continue

        t0 = time.time()
        weights_dir = (RESULTS_DIR / "weights") if args.save_weights else None
        completed_accs = []
        for subject in pending:
            subject_t0 = time.time()
            results = runner(
                model,
                data,
                use_sliding=args.sliding,
                device=device,
                seed=args.seed,
                weights_dir=weights_dir,
                target_subjects=[subject],
            )
            if len(results) != 1:
                raise RuntimeError(
                    f"Expected one result for {subject}, got {len(results)}"
                )
            fr = results[0]
            p = cell_path(out_dir, args.protocol, args.sliding, model, fr.subject)
            save_cell(
                p,
                fr,
                seed=args.seed,
                device=device,
                sliding=args.sliding,
            )
            completed_accs.append(fr.metrics["acc"])
            print(
                f"[cell] {model}/{subject}: acc={fr.metrics['acc']:.3f} "
                f"({time.time()-subject_t0:.0f}s)",
                flush=True,
            )
        print(
            f"[done] {model}: completed={len(completed_accs)} "
            f"mean acc={sum(completed_accs)/len(completed_accs):.3f} "
            f"({time.time()-t0:.0f}s)",
            flush=True,
        )

    print("[run] complete", flush=True)


if __name__ == "__main__":
    main()
