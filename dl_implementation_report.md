# DL Implementation Report

## Scope

The DL branch is independent of the classical ML branch. It reads the frozen
preprocessing manifest and recording shards, uses raw EEG windows, and preserves
the 20-patient patient-level split. It does not use handcrafted ML features,
SMOTE, or XGBoost artifacts.

## Final execution sequence

```text
preprocessed_manifest.json + recording joblib shards
        |
        v
audit and frozen split
        |
        v
artifacts/dl/data_cache/*.npy  (read-only memory-mappable input)
        |
        v
baseline CNN -> BiLSTM CV checkpoints
        |
        v
per-fold temporal features *.npy, shape [N, 128, 128]
        |
        v
additive attention CV
        |
        v
final attention training and independent test evaluation
```

```mermaid
flowchart TD
    A[Preprocessed manifest and joblib shards] --> B[DL audit and frozen split]
    B --> C[Persistent float32 NPY cache]
    C --> D[CNN-BiLSTM baseline CV]
    D --> E[Temporal features N x 128 x 128]
    E --> F[Additive temporal attention CV]
    F --> G[Final attention model]
    G --> H[Independent test metrics]
```

## Architecture

### Stage 1

Input is `[B, C, 5120]`, where `C` is the audited canonical channel count.
Three Conv1D blocks use 32, 64, and 96 filters, followed by BatchNorm, GELU,
MaxPool, and adaptive pooling to 128 temporal positions. A one-layer
bidirectional LSTM with hidden size 64 per direction returns `[B, 128, 128]`.
The baseline classifier uses mean pooling.

### Stage 2

The CNN-BiLSTM backbone is frozen. Additive Bahdanau attention computes one
score per temporal position, applies softmax over time, and returns a weighted
context vector `[B, 128]`. The classifier is `Linear(128,64) -> GELU ->
Dropout -> Linear(64,1)`. Training uses raw logits and fold-specific weighted
BCE.

```mermaid
flowchart LR
    X[EEG window B x C x 5120] --> CNN[3 Conv1D blocks]
    CNN --> P[Adaptive pool 128]
    P --> L[BiLSTM hidden 64 each direction]
    L --> T[Temporal features B x 128 x 128]
    T --> A[Additive attention]
    A --> C[Context B x 128]
    C --> H[Classifier]
    H --> Y[Logit and sigmoid probability]
```

## Artifact structure

```text
artifacts/dl/
├── audit_report.json
├── split_manifest.json
├── data_cache/
│   ├── cache_manifest.json
│   └── recordings/<patient>/<recording>.npy
├── checkpoints/
│   ├── fold_<n>.pt                 # baseline Stage 1 best checkpoint
│   ├── fold_<n>_latest.pt          # baseline Stage 1 latest state for resume
│   ├── final.pt                    # baseline Stage 1 final best model
│   └── final_latest.pt             # baseline Stage 1 latest final training state
├── cnn_bilstm/
│   ├── cv_results.json             # CNN-BiLSTM CV metrics & event evaluations
│   └── final_results.json          # CNN-BiLSTM independent test metrics & event evaluations
├── attention_features/
│   └── fold_<n>/
│       ├── train_features.npy
│       ├── validation_features.npy
│       ├── train_metadata.json
│       └── validation_metadata.json
├── attention/
│   ├── checkpoints/
│   │   ├── fold_<n>.pt             # attention best checkpoint
│   │   ├── fold_<n>_latest.pt      # attention latest state for resume
│   │   ├── final.pt                # attention final best model
│   │   └── final_latest.pt         # attention latest final training state
│   ├── cv_results.json             # attention CV metrics & event evaluations
│   └── final_results.json          # attention independent test metrics & event evaluations
└── comparison/
    ├── cv_comparison.json          # side-by-side CV window & event comparisons
    └── final_comparison.json       # side-by-side test window & event comparisons
```

Baseline and attention checkpoints and outputs are separate. Best-epoch selection for final training uses the median of the five CV folds' best epochs. Separate latest training state files (`*_latest.pt`) save optimizer, scheduler, scaler, and RNG states so training can resume reliably. Comprehensive event evaluation calculates event sensitivity, event precision, event F1, false alarms/hour, latency, and window metrics using identical rules across models.


## Test commands

Run all DL tests before expensive work:

```bash
uv run python -m pytest backend/dl/tests/ -q
uv run python -m py_compile backend/dl/*.py backend/dl/tests/*.py
```

The tests cover audit/splits, raw data contracts, model backward pass, CUDA
selection, attention shapes and normalized weights, cache generation and cache
verification.

## Training commands

```bash
# Freeze the audit and split
uv run python -m backend.dl.train --mode audit

# Build/verify NPY cache
uv run python -m backend.dl.attention_train --mode cache --rebuild-cache
uv run python -m backend.dl.attention_train --mode verify-cache

# Baseline CV
uv run python -m backend.dl.train --mode cv --device cuda

# Attention CV; resumes existing attention fold checkpoints
uv run python -m backend.dl.attention_train --mode cv --device cuda

# Final attention model; requires baseline artifacts/dl/checkpoints/final.pt
uv run python -m backend.dl.attention_train --mode final --device cuda
```

Use `--epochs 2` for smoke tests. Full experiments should use the documented
maximum epochs and should not reuse smoke checkpoints as final scientific
results. The independent test set is excluded from CV and normalization.

Final attention training uses the baseline final checkpoint, fits normalization
on development patients only, trains attention for the CV-selected epoch
count, and evaluates the independent test patients once. Its checkpoint is
resumable and is separate from all fold checkpoints.

## Reproducibility and safety

All training uses seed 42, frozen patient partitions, canonical channels,
20-second windows, 256 Hz sampling, CUDA AMP when available, and weighted BCE.
Cache entries contain source hashes and are invalidated when source shards
change. Original preprocessing artifacts remain untouched.
