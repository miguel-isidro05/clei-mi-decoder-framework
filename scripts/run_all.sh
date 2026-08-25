#!/usr/bin/env bash
# Resumable full benchmark sweep. Protocols run sequentially so one accelerator
# is never contended. Finished result cells are skipped on restart.
set -euo pipefail
cd "$(dirname "$0")/.."

INCLUDE_LOSO=false
FRESH=false
for arg in "$@"; do
  case "$arg" in
    --include-loso) INCLUDE_LOSO=true ;;
    --fresh) FRESH=true ;;
    -h|--help)
      printf '%s\n' \
        "Usage: bash scripts/run_all.sh [--fresh] [--include-loso]" \
        "--fresh removes only the configured results directory before training." \
        "Pass --include-loso to add the slower LOSO sweep."
      exit 0
      ;;
    *)
      printf 'Unknown option: %s\nUsage: bash scripts/run_all.sh [--fresh] [--include-loso]\n' "$arg" >&2
      exit 2
      ;;
  esac
done

# Work both from an already activated environment and from a fresh shell,
# without assuming where Miniconda/Anaconda was installed.
if [[ "${CONDA_DEFAULT_ENV:-}" != "eeg-diffusion" ]]; then
  if command -v conda >/dev/null 2>&1; then
    eval "$(conda shell.bash hook)"
    conda activate eeg-diffusion
  else
    echo "Activate the eeg-diffusion environment before running this script." >&2
    exit 1
  fi
fi

if [[ "$FRESH" == true ]]; then
  bash scripts/reset_results.sh --yes
fi

RUN_SEED="${CLEI_SEED:-0}"
RUN=(python -u scripts/run_benchmark.py --seed "$RUN_SEED")
echo "[run] reproducibility seed=$RUN_SEED"

echo "########## MAIN PROTOCOLS (sliding ON) ##########"
"${RUN[@]}" --protocol within_split --sliding --save-weights
"${RUN[@]}" --protocol within_cv    --sliding --save-weights
echo "########## AUGMENTATION ABLATION (within-subject, sliding OFF) ##########"
"${RUN[@]}" --protocol within_split --no-sliding --save-weights

if [[ "$INCLUDE_LOSO" == true ]]; then
  echo "########## LOSO (no sliding-window, per user decision) ##########"
  "${RUN[@]}" --protocol loso --no-sliding --save-weights
else
  echo "########## LOSO DEFERRED (run with --include-loso later) ##########"
fi

echo "########## MODEL-ONLY DEPLOYMENT PROFILE ##########"
python scripts/profile_models.py

echo "########## ALL SWEEPS COMPLETE ##########"
