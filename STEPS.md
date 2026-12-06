# EEG seizure-detection pipeline: execution steps

This project is intentionally sequential:

1. Preprocessing: EDF -> filtered, resampled, validated recording shards.
2. ML preparation: recording shards -> 20-second windows -> engineered features.
3. ML: train XGBoost on training features only and evaluate on unseen patients.
4. DL hand-off: save the same scaled feature matrices as `[rows, 1, feature_count]` for the future 1D CNN -> Bi-LSTM -> attention model.
5. Serving: start the ML FastAPI service only after the model artifact exists.

The preprocessing cache is disk-backed. It writes one recording shard at a time, deletes the NumPy object, and runs garbage collection before loading the next EDF. The generated cache is under `artifacts/preprocessed_patients/`; source EDF files are never deleted.

## 1. Install the environment

From the repository root:

```bash
uv sync --no-install-package torch
```

`torch` is not required for the current classical ML stage. Install the full project later when the CNN/Bi-LSTM stage is implemented:

```bash
uv sync
```

Run the lightweight regression tests:

```bash
uv run python -m pytest -q
```

## 2. Clear only generated preprocessing files

This does not touch `dataset/`:

```bash
uv run python -c "from backend.preprocessing import clear_preprocessed_cache; clear_preprocessed_cache()"
```

Use this when a previous run was interrupted or a cache is incomplete.

## 3. Preprocess the EDF recordings to disk

```bash
uv run python -m backend.preprocessing
```

Expected generated files:

```text
artifacts/preprocessed_manifest.json
artifacts/preprocessed_patients/CHB01/<recording>.joblib
artifacts/preprocessed_patients/CHB02/<recording>.joblib
...
```

The manifest is the source of truth for the ML stage. If this command is interrupted, run the cache-clear command and start it again. Do not manually delete files inside `dataset/`.

Normal execution suppresses repetitive MNE, NumPy, sklearn, and XGBoost warning output. To deliberately debug a library problem:

```bash
EEG_VERBOSE=1 uv run python -m backend.preprocessing
```

## 4. Build the leakage-safe ML dataset

```bash
uv run python -m backend.mlprocess
```

This uses the disk-backed manifest automatically. It loads one cached recording, creates and processes one window at a time, releases the recording, then continues. It does not keep all filtered EEG recordings in RAM.

Generated files:

```text
artifacts/ml_dataset.joblib
artifacts/dl_feature_input.joblib
```

The ML dataset contains:

- patient-independent train/validation/test partitions;
- deterministic time and spectral features;
- the training-fitted `StandardScaler`;
- training-only class balancing and its audit report;
- window metadata for event-level evaluation.

The DL hand-off contains feature tensors shaped as:

```text
X_train_cnn       = [rows, 1, feature_count]
X_validation_cnn  = [rows, 1, feature_count]
X_test_cnn        = [rows, 1, feature_count]
```

The middle dimension is the Conv1d input-channel dimension. The feature positions are the engineered ML feature schema, not raw EEG samples. Metadata preserves patient, recording, and chronological window information for a future sequence builder.

## 5. Train and evaluate the ML model

```bash
uv run python -m backend.mlout train
```

Generated files:

```text
artifacts/seizure_ml_model.joblib
artifacts/ml_metrics.joblib
artifacts/dl_feature_input.joblib
artifacts/ml_model_report.html
```

The training command does the following:

- loads the persisted feature dataset;
- fits XGBoost on training rows only;
- uses validation rows for early stopping and decision-threshold selection;
- evaluates validation and unseen-patient test rows;
- calculates window-level metrics;
- calculates event-level metrics when cached annotations are available;
- writes the ML-to-DL feature artifact;
- writes the final HTML report.

Do not use the test set to choose features, thresholds, model parameters, or the future DL architecture. If you change any design choice, rerun with the same patient-level policy and report the new result.

## 6. Read the final HTML report

Open this file in a browser after training:

```text
artifacts/ml_model_report.html
```

The report includes the data and split, class counts, model justification, validation metrics, test metrics, resampling audit, retained feature schema, intentionally excluded representations, ML-to-DL tensor contract, limitations, and API endpoint instructions.

The repository-level `report.html` is a readable pre-run report and execution guide. It does not invent metrics. The generated `artifacts/ml_model_report.html` is the report to cite after a real training run.

## 7. Start the ML API

Do not start the service before `artifacts/seizure_ml_model.joblib` exists:

```bash
uv run python -m backend.mlout serve --host 127.0.0.1 --port 8000
```

The interactive API contract is available at:

```text
http://127.0.0.1:8000/docs
```

Available endpoints:

- `GET /health` — confirms the model is loaded.
- `GET /model-info` — returns model version, feature count, threshold, sample rate, and window size.
- `GET /training-report` — returns saved validation/test metrics and the training-only resampling audit.
- `POST /predict-features` — accepts one engineered ML feature vector in the saved feature-schema order. This is the direct ML-to-DL interface.
- `POST /predict-window` — accepts one raw EEG window, repeats preprocessing, extracts features, scales them, and predicts.
- `POST /predict-event-sequence` — accepts timestamped raw windows and groups consecutive positive windows into predicted events.

Example health check, to run yourself after starting the server:

```bash
curl http://127.0.0.1:8000/health
```

Example feature-vector request shape:

```json
{
  "features": [0.0, 0.0, 0.0]
}
```

Replace the example with exactly the number of features returned by `/model-info`, in the order saved in the feature schema. The example is not a valid request for the real model unless the model has exactly three features.

Example command:

```bash
curl -X POST http://127.0.0.1:8000/predict-features \
  -H 'Content-Type: application/json' \
  -d '{"features": [/* exact feature vector here */]}'
```

Example raw-window request file:

```json
{
  "eeg": [[0.0, 0.0]],
  "sampling_rate_hz": 256,
  "channel_names": ["EEG FZ-CZ"]
}
```

For the actual model, `eeg` must contain a matrix shaped `[channels, samples]` with exactly `256 * 20 = 5120` samples per channel. The API returns HTTP 422 for invalid dimensions, non-finite values, or feature-schema mismatches.

## 8. Failure handling

If a command is stopped with signal 15 or the terminal is interrupted:

1. Do not use a partially written manifest.
2. Run `clear_preprocessed_cache()`.
3. Re-run preprocessing.
4. Re-run ML dataset construction.
5. Re-run training.

Generated caches are disposable. The source dataset is not.

If RAM usage grows unexpectedly, check that the command is using the new module entry points:

```bash
uv run python -m backend.preprocessing
uv run python -m backend.mlprocess
```

Do not call `load_dataset()` on the full CHB-MIT dataset in a custom script; that compatibility function intentionally returns an in-memory list. The production path is the manifest-backed workflow above.

## 9. Research boundary

This is a research prototype for patient-independent seizure-event screening. It is not a diagnostic device. Report event sensitivity, event precision/F1, false alarms per hour, detection latency, ROC-AUC, PR-AUC, sensitivity, specificity, and confusion matrices together. A higher accuracy alone is not evidence of a better continuous EEG detector.
