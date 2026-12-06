# Deep-learning steps

The DL stage is an independent raw-signal branch. It reads the existing
preprocessing manifest and patient recording shards. It does **not** use
`ml_dataset.joblib`, `dl_feature_input.joblib`, handcrafted ML features,
SMOTE, or attention in Version 1.

## Install

```bash
uv sync --extra dl
```

The optional `dl` extra installs PyTorch; the rest of the repository remains
usable without it.

## Input artifacts and required order

Use the already-created preprocessing output:

```text
artifacts/preprocessed_manifest.json
artifacts/preprocessed_patients/<patient>/<recording>.joblib
```

Do not rerun preprocessing or `backend.mlprocess` for the DL branch. The
manifest is read as an index, and each referenced shard is loaded to create
non-overlapping 20-second raw waveform windows shaped `[channels, 5120]`.
The canonical channel order comes from the audit and is applied consistently
to every split.

The complete DL sequence is:

1. Run the pre-training tests.
2. Freeze the audit and patient split.
3. Build/verify the persistent `.npy` cache.
4. Run baseline CNN-BiLSTM CV.
5. Run attention CV using cached temporal `.npy` features.
6. Run final attention training only after CV selection.

## Freeze the audit and split

```bash
uv run python -m backend.dl.train --mode audit
```

This writes the immutable `artifacts/dl/split_manifest.json` and the audit
report. The audit must finish before cross-validation or final training.

Build the persistent cache from existing joblib shards:

```bash
uv run python -m backend.dl.attention_train --mode cache --cache-dir artifacts/dl/data_cache
```

The cache is source-hash checked and writes `.npy` recordings atomically. To
verify it without rebuilding:

```bash
uv run python -m backend.dl.attention_train \
  --mode verify-cache \
  --cache-dir artifacts/dl/data_cache \
  --verify-cache
```

Use `--rebuild-cache` only after a deliberate cache invalidation.

## Train the CNN + Bi-LSTM baseline

Version 1 uses three CNN blocks, one bidirectional LSTM, global average
pooling, and a binary classifier. There is no attention layer. Each input is a
single 20-second window; the Bi-LSTM models the temporal representation inside
that window.

CUDA is the default DL device. The trainer uses the NVIDIA GPU, pinned host
memory, non-blocking batch transfers, and CUDA automatic mixed precision when
available. Confirm CUDA before training:

```bash
uv run python -c "import torch; print(torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU')"
```

Run five-fold patient-level development cross-validation:

```bash
uv run python -m backend.dl.train --mode cv
```

The command above is equivalent to `--device cuda` and fails clearly if CUDA
is unavailable. Use `--device cpu` only as an explicit fallback.

For a quick CPU smoke run:

```bash
uv run python -m backend.dl.train --mode cv --epochs 2 --batch-size 32
```

The command still uses CUDA unless `--device cpu` is supplied. The loader
groups windows by recording shard, so each shard is read once per fold for
normalization and once per training/validation pass. If an older process was
started before this optimization, stop it with `Ctrl-C` and restart the
command; the old process can spend hours repeatedly unpickling shards before
the first GPU batch. Runtime depends on disk speed and shard count, so monitor
GPU memory/utilization with `nvidia-smi`.

After selecting the sequence length from CV, train the final development model
without using the held-out test patients:

```bash
uv run python -m backend.dl.train --mode final
```

`final` requires a completed `cv` run. It derives the epoch count from CV,
fits normalization and the model on all 10 development patients, and evaluates
the independent 10-patient test set once.

Outputs are written under `artifacts/dl/`:
- `artifacts/dl/cnn_bilstm/cv_results.json` and `artifacts/dl/cnn_bilstm/final_results.json`
- `artifacts/dl/checkpoints/` (contains `fold_<n>.pt`, `fold_<n>_latest.pt`, `final.pt`, `final_latest.pt`)
- Legacy `training_results.json` is preserved for backward compatibility.

Epoch selection for final training uses the **median of the five CV folds' best epochs** (rather than max or last).

Metrics include accuracy, precision, recall, specificity, F1, ROC-AUC, average precision, confusion matrix, as well as comprehensive event-level evaluation (event sensitivity, event precision, event F1, false alarms per hour, mean and median detection latency, actual seizure events, detected events, and predicted alarm episodes).

## Optional Stage 2: additive temporal attention

After Stage 1 CV has completed, run the separate attention experiment:

```bash
uv run python -m backend.dl.attention_train \
  --epochs 50 \
  --batch-size 32 \
  --device cuda
```

This loads each Stage 1 `checkpoints/fold_*.pt`, freezes the CNN-BiLSTM,
extracts and persists temporal representations shaped `[N, 128, 128]`, then
trains only additive attention and its classifier with fold-specific weighted
BCE. It does not use independent test patients and does not overwrite the
baseline checkpoints or `training_results.json`.

Attention checkpoints contain model, optimizer, AMP scaler, epoch, history,
and best-loss state. Re-running the command resumes each existing attention
fold checkpoint instead of starting from epoch 1. Do not mix checkpoints from
different architecture, split, or cache configurations.

Attention artifacts are written under:

```text
artifacts/dl/attention_features/fold_<n>/
artifacts/dl/attention/checkpoints/fold_<n>.pt
artifacts/dl/attention/checkpoints/fold_<n>_latest.pt
artifacts/dl/attention/cv_results.json
artifacts/dl/comparison/cv_comparison.json
```

After baseline final training has produced `artifacts/dl/checkpoints/final.pt`,
train the final attention model on development patients and evaluate the
independent test patients once:

```bash
uv run python -m backend.dl.attention_train \
  --mode final \
  --epochs 50 \
  --batch-size 32 \
  --device cuda
```

This writes:
- `artifacts/dl/attention/checkpoints/final.pt`
- `artifacts/dl/attention/checkpoints/final_latest.pt`
- `artifacts/dl/attention/final_results.json`
- `artifacts/dl/comparison/final_comparison.json`

It derives the final attention epoch count using the median of the attention CV folds' best epochs, and resumes from `final_latest.pt` when the same command is rerun.


Run a short attention smoke test before the full attention CV:

```bash
uv run python -m backend.dl.attention_train \
  --epochs 2 \
  --batch-size 32 \
  --device cuda
```

## Verify the implementation

Run the DL tests before any audit or training:

```bash
uv run python -m pytest backend/dl/tests/ -q
```

These tests validate the joblib compatibility aliases, manifest/shard loading,
20-second raw-window shape and labels, channel normalization, frozen patient
splits, train-only normalization, weighted-loss/model behavior, and checkpoint
contracts, `.npy` cache integrity, temporal feature shapes, attention weights,
CUDA selection, and resume metadata. They do not execute the full dataset
training run.

Then run the syntax check:

```bash
uv run python -m py_compile backend/dl/*.py
```

This is a research prototype for patient-independent seizure-event screening,
not a diagnostic device. Report event metrics and false alarms per hour in
addition to window accuracy.
