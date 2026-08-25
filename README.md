# Low-Cost MI Decoder Framework

Reproducible evaluation framework for binary motor-imagery (MI vs Rest)
decoding with **MI-OpenBCI**: 10 participants, 15 EEG channels, 125 Hz. It is
the executable artifact for the CLEI 2026 study, not a claim that a new decoder
has been proposed. A second dataset is deliberately out of scope for this
release.

## Decoder roster

| Family | Decoder | Implementation |
|---|---|---|
| Classical spatial | CSP+LDA | pyRiemann / MOABB-style pipeline |
| Compact CNN | EEGNet | Braindecode |
| Power CNN | ShallowConvNet | Braindecode |
| Deep CNN | DeepConvNet | Braindecode (`Deep4Net`) |
| Transformer | EEGConformer | Braindecode |
| Multi-scale Inception | EEGInceptionMI | Braindecode |
| Filter-bank CNN | FBCNet | Braindecode |

The model family selection follows the [Braindecode model
catalog](https://braindecode.org/stable/models/models_table.html). MOABB informs
the benchmark protocols and the classical CSP+LDA baseline; it is not used as a
deep-model implementation library.

## What is evaluated

- Stratified within-subject **70/30 held-out test** split.
- Stratified 5-fold within-session cross-validation; all predictions are
  held-out folds.
- Leave-one-subject-out (LOSO) for cross-subject generalization.
- Registered training-only `sliding_window` augmentation: six 251-sample
  windows per fitting trial (50-sample stride). Its control uses one centered
  251-sample training window, so temporal support is matched.
- Welch PSD MI--Rest topographies in theta (4--8 Hz), mu (8--12 Hz), and beta
  (13--29 Hz). These are descriptive class contrasts, not pre-cue
  baseline-normalized clinical ERD/ERS endpoints.

Every data-dependent preprocessing operation is fitted on training data only:
channel ordering, ICA, bandpass, and deep-model z-score normalization. FBCNet
receives ICA-cleaned broadband data because its filter-bank is part of the
architecture; the other decoders use the shared 8--30 Hz preprocessing.

## CUDA run

The repository excludes the dataset, checkpoints and generated results. Obtain
the MI-OpenBCI data separately and point `CLEI_DATA_DIR` to the folder containing
`S02.mat` through `S12.mat` (S01 and S11 are absent upstream).

```bash
git clone https://github.com/miguel-isidro05/clei-mi-decoder-framework.git
cd clei-mi-decoder-framework

conda env create -f environment.yml
conda activate eeg-diffusion

# Choose the PyTorch wheel matching the CUDA driver on the GPU machine.
pip install --upgrade torch --index-url https://download.pytorch.org/whl/cu121

export CLEI_DATA_DIR="/absolute/path/to/Database-MIOpenBCI-main"
# A fresh directory is mandatory when changing the decoder roster or hardware.
export CLEI_RESULTS_DIR="$PWD/results/run_cuda_seed0"

# Default, resumable within-subject run (three protocols; CUDA is selected automatically).
bash scripts/run_all.sh

# Run the slower LOSO sweep only after reviewing the within-subject results.
bash scripts/run_all.sh --include-loso

# Tables are based on held-out test predictions only; then generate figures.
python scripts/make_report.py
python scripts/make_neuro_figures.py --skip-training-curves
python scripts/make_neuro_figures.py --curves-only \
  --training-curves-output training_curves.png
python scripts/profile_models.py
```

`run_all.sh` is resumable: by default it runs the three within-subject
protocols (within-split with and without sliding windows, and within-CV with
sliding windows), for 210 model/subject/protocol cells. Pass `--include-loso`
later to add the 70 LOSO cells. Completed per-cell JSON files are skipped. Do
not reuse a results directory that contains a different roster, dataset version,
seed or software environment. To check a GPU installation before launching the
full run:

```bash
python scripts/run_benchmark.py --protocol within_split --sliding \
  --models EEGNet --subjects S02 --out "$CLEI_RESULTS_DIR/raw-smoke"
python scripts/make_neuro_figures.py --curves-only \
  --curve-models EEGNet --curve-subjects S02 \
  --training-curves-output "$CLEI_RESULTS_DIR/report/training_curve_smoke.png"
```

The optimization figure uses an outer 70/30 split, then splits only the 70%
fitting portion into 80/20 fit/validation partitions (approximately 56/14/30 of
all trials). The 30% held-out test partition is not used to make the curves.

## Outputs and verification

`$CLEI_RESULTS_DIR` contains:

- `raw/`: per model/protocol/subject JSON records with predictions and metrics;
  this is the source for tables, confusion matrices and statistics.
- `weights/`: optional deep-model state dictionaries and CSP+LDA pipelines.
- `report/`: derived tables, figures, test-only confusion matrix and ERD/ERS
  topographies.

Before publishing a result, run:

```bash
python -m pytest tests -q
```

The test suite checks partition disjointness, the 70/30-to-56/14/30 curve split,
training-only augmentation, leakage-safe normalization, model input shapes and
FBCNet's internal filter-bank path.

## Layout

```text
src/
  augmentation.py      registered training-only augmentation techniques
  config.py            data paths, seed, channels and seven-model roster
  preprocessing.py     loading, leakage-safe transformations and splits
  models.py            Braindecode / CSP+LDA model factories
  evaluation.py        held-out 70/30, within-session CV and LOSO protocols
scripts/
  run_benchmark.py     resumable per-cell evaluator
  run_all.sh           full seven-model CUDA sweep
  make_report.py       test-prediction tables, statistics and figures
  make_neuro_figures.py ERD/ERS maps and optimization trajectories
tests/                  protocol invariants without full training
```
