#!/usr/bin/env bash
# Remove generated benchmark artifacts while preserving the dataset and source tree.
set -euo pipefail

if [[ $# -ne 1 ]] || [[ "$1" != "--yes" ]]; then
  printf '%s\n' \
    "Usage: bash scripts/reset_results.sh --yes" \
    'Removes only $CLEI_RESULTS_DIR (or ./results when it is unset).' \
    "The data directory is never removed."
  exit 2
fi

CLEI_ROOT="$(cd "$(dirname "$0")/.." && pwd -P)"
RESULTS_ROOT="$CLEI_ROOT/results"
TARGET="${CLEI_RESULTS_DIR:-$RESULTS_ROOT}"
if [[ "$TARGET" != /* ]]; then
  TARGET="$CLEI_ROOT/$TARGET"
fi
mkdir -p "$(dirname "$TARGET")"
TARGET="$(cd "$(dirname "$TARGET")" && pwd -P)/$(basename "$TARGET")"
mkdir -p "$RESULTS_ROOT"
RESULTS_ROOT="$(cd "$RESULTS_ROOT" && pwd -P)"
DATA_TARGET="${CLEI_DATA_DIR:-$CLEI_ROOT/data}"
if [[ "$DATA_TARGET" != /* ]]; then
  DATA_TARGET="$CLEI_ROOT/$DATA_TARGET"
fi
mkdir -p "$(dirname "$DATA_TARGET")"
DATA_TARGET="$(cd "$(dirname "$DATA_TARGET")" && pwd -P)/$(basename "$DATA_TARGET")"

case "$TARGET" in
  "$RESULTS_ROOT"|"$RESULTS_ROOT"/*) ;;
  *)
    printf 'Refusing to remove a path outside %s: %s\n' "$RESULTS_ROOT" "$TARGET" >&2
    exit 1
    ;;
esac

case "$DATA_TARGET" in
  "$TARGET"|"$TARGET"/*)
    printf 'Refusing to remove a directory that contains the dataset: %s\n' "$TARGET" >&2
    exit 1
    ;;
esac

if [[ -d "$TARGET" ]]; then
  find "$TARGET" -mindepth 1 -maxdepth 1 -exec rm -rf -- {} +
else
  mkdir -p "$TARGET"
fi
printf 'Cleared generated results: %s\n' "$TARGET"
