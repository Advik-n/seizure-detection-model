# Stage 1: Classical ML Baseline Reconnaissance & Audit Report

## 1. Codebase Structure & Component Map

The repository is structured into source code, pre-processed artifact shards, dataset files, and test suites:

- **Source Code (`backend/`)**:
  - `preprocessing.py`: Multi-channel EEG signal conditioning with MNE (256 Hz resampling, 0.5–40 Hz FIR band-pass, 60 Hz notch filter, artifact handling). Writes disk-backed shards.
  - `mlprocess.py`: 20-second non-overlapping windowing, float32-quantized SHA-256 deduplication, patient-level GroupShuffleSplit, 122 channel-invariant feature extraction, train-only StandardScaler, and train-only K-Means SMOTE.
  - `mlout.py`: XGBoost training (`XGBClassifier` with early stopping), validation-tuned decision thresholding, temporal event-level detection, metrics, and FastAPI inference server.
  - `report.py`: Self-contained, evidence-backed HTML reporting.
  - `runtime.py`: Shared logging and library warning suppression.
- **Deep Learning Layer (`backend/dl/`)**:
  - `model.py`: PyTorch `CNNBiLSTMAttention` and `MLPEncoder` architectures.
  - `sequence_dataset.py`: Multi-timestep chronological sequence builder and sliding-window probability aggregator.
- **Configuration & Dependencies**:
  - `pyproject.toml` & `uv.lock`: Python 3.12, PyTorch 2.12.1+cu130, FastAPI, MNE, XGBoost, Scikit-learn, Imbalanced-learn.
  - `.python-version`: Pinned to 3.12.
- **Artifacts (`artifacts/`)**:
  - `preprocessed_manifest.json` & `preprocessed_patients/`: Sharded patient recordings.
  - `ml_dataset.joblib`: Resampled training features and untouched validation/test features.
  - `dl_feature_input.joblib`: Real, unresampled chronological feature tensors `[rows, 1, 122]` and metadata.
  - `seizure_ml_model.joblib`: Trained XGBoost model bundle (`ml-baseline-v2`, threshold 0.2790).
  - `ml_metrics.joblib`: Persisted validation, test, and event-level evaluation results.
  - `ml_model_report.html`: Generated baseline HTML report.
  - `dl/protected_ml_manifest.json`: Cryptographic integrity manifest (SHA-256) of approved ML files.
- **Dataset (`dataset/`)**:
  - CHB-MIT scalp EEG dataset folders (`chb01` to `chb10`), containing `.edf` recordings and `*-summary.txt` seizure annotations.
- **Tests (`tests/`)**:
  - `test_pipeline_contract.py`, `test_report.py`, `test_report_content.py`, `test_dl_model.py`, `test_dl_sequence_dataset.py`.

---

## 2. Module Execution Flow & Architecture

The pipeline follows a strict sequential contract:

1. **EDF Conditioning**: `preprocessing.py` reads raw EDF files per patient, parses seizure intervals from `*-summary.txt`, extracts EEG channels, resamples to 256 Hz, filters (0.5–40 Hz bandpass, 60 Hz notch), interpolates non-finite values, removes flat leads, and caches single recording shards to disk (`artifacts/preprocessed_patients/`).
2. **Windowing & Splitting**: `mlprocess.py` converts cleaned recordings into non-overlapping 20-second windows (5,120 samples per channel). Label is positive ($y=1$) if seizure overlap $\ge 1.0$s. Exact duplicate windows are removed via SHA-256 hashes of quantized signals. Complete patients are assigned to splits using `GroupShuffleSplit`:
   - **Train (6 patients)**: CHB01, CHB04, CHB05, CHB06, CHB08, CHB10.
   - **Validation (2 patients)**: CHB03, CHB07.
   - **Test (2 patients)**: CHB02, CHB09.
3. **Feature Engineering & Leakage-Safe Scaling**:
   - 122 channel-order-invariant features: 10 time/Hjorth descriptors + 10 Welch PSD band powers per channel, aggregated across channels using 6 statistics (`mean`, `std`, `median`, `p10`, `p90`, `max`) $= 120$ features, plus 2 global cross-channel correlation metrics.
   - `StandardScaler` is fitted on training rows only.
   - Class imbalance is addressed on training features only using a guarded fallback ladder: `KMeansSMOTE(auto)` $\rightarrow$ `KMeansSMOTE(0.0)` $\rightarrow$ `SMOTE` $\rightarrow$ `RandomOverSampler`.
4. **DL Hand-Off Serialization**:
   - Real, unresampled training rows ($N=67,017$), validation rows ($N=18,908$), and test rows ($N=18,559$) are exported to `artifacts/dl_feature_input.joblib` with shape `[rows, 1, 122]` and full chronological metadata.
5. **Model Fitting & Event Evaluation**:
   - `mlout.py` fits `XGBClassifier` with early stopping (30 rounds on validation).
   - Decision threshold is tuned on validation predictions to maximize F1 ($T = 0.2790$).
   - Consecutive positive windows (gap $\le 20$s) are grouped into predicted seizure episodes.
   - Evaluates window metrics and clinically relevant event metrics (event sensitivity, event precision/F1, false alarms per hour, detection latency).

---

## 3. Interfaces, Data Contracts & Hand-Off Specification

- **`CleanEEGRecording` Contract**:
  - `data_uv`: `np.ndarray` of shape `[channels, samples]`, `float32`.
  - `sampling_rate_hz`: `256.0`.
  - `duration_seconds`: `samples / 256.0`.
  - `seizure_intervals`: list of `SeizureInterval(start_seconds, end_seconds)`.
- **`FeatureDataset` Contract (`artifacts/ml_dataset.joblib`)**:
  - `X_train`: Balanced feature matrix `[133686, 122]`.
  - `X_validation`: Untouched feature matrix `[18908, 122]`.
  - `X_test`: Untouched feature matrix `[18559, 122]`.
  - `scaler`: Fitted `StandardScaler` (train-only).
  - `resampling_report`: Full audit of train-only K-Means SMOTE.
- **`DLFeatureArtifact` Hand-Off Contract (`artifacts/dl_feature_input.joblib`)**:
  - `X_train_cnn`: `[67017, 1, 122]`, `float32` (real, unresampled chronological training windows).
  - `X_validation_cnn`: `[18908, 1, 122]`, `float32`.
  - `X_test_cnn`: `[18559, 1, 122]`, `float32`.
  - `y_train` / `y_validation` / `y_test`: `int64` labels.
  - `train_metadata` / `validation_metadata` / `test_metadata`: List of dicts containing `patient_id`, `recording_id`, `window_id`, `start_seconds`, `end_seconds`, `label`.
- **API Serving Contract (`mlout.py` FastAPI)**:
  - `GET /health`, `GET /model-info`, `GET /training-report`.
  - `POST /predict-features`: Direct 122-feature vector input in model schema order.
  - `POST /predict-window`: Raw multi-channel EEG window `[channels, 5120]` at 256 Hz.
  - `POST /predict-event-sequence`: Batch of timestamped EEG windows grouped into temporal seizure episodes.

---

## 4. Verified Run, Test, and Operational Commands

All commands verified from project configuration and executed successfully in the environment:

- **Environment Sync**:
  ```bash
  uv sync --no-install-package torch   # Classical ML only
  uv sync                              # Full environment with PyTorch cu130
  ```
- **Test Suite**:
  ```bash
  uv run python -m pytest -q
  uv run python -m pytest -v           # 10 passed in 3.67s
  ```
- **Preprocessing Pipeline**:
  ```bash
  uv run python -m backend.preprocessing
  uv run python -c "from backend.preprocessing import clear_preprocessed_cache; clear_preprocessed_cache()"
  ```
- **Dataset Construction**:
  ```bash
  uv run python -m backend.mlprocess
  ```
- **Model Training & Evaluation**:
  ```bash
  uv run python -m backend.mlout train
  ```
- **FastAPI Server**:
  ```bash
  uv run python -m backend.mlout serve --host 127.0.0.1 --port 8000
  ```
- **Code Compilation**:
  ```bash
  uv run python -m py_compile backend/*.py backend/dl/*.py tests/*.py
  ```

---

## 5. Test Coverage Analysis, Bugs, and Architectural Risks

### Confirmed Findings
1. **Protected File Integrity**:
   `artifacts/dl/protected_ml_manifest.json` anchors the cryptographic SHA-256 hashes for `preprocessing.py`, `mlprocess.py`, `mlout.py`, `report.py`, and their corresponding artifacts. These files must remain strictly read-only reference files.
2. **Test Coverage Gaps**:
   - `backend/preprocessing.py`: Zero unit tests for annotation parsing, signal filtering, interpolation, or caching.
   - `backend/mlprocess.py`: Zero unit tests for 20 base features, Hjorth parameters, Welch PSD, or K-Means SMOTE fallback.
   - `backend/mlout.py`: Zero unit tests for FastAPI endpoints, model training, or event-level matching.
3. **Severe Class Imbalance**:
   - Real training split: 177 positive vs. 66,840 negative windows (0.26% seizure prevalence).
   - Test split (CHB02, CHB09): 30 positive vs. 18,529 negative windows across 7 seizure events.
   - The XGBoost baseline achieved 99.14% window accuracy, but window precision is 12.21% and event precision is 4.38% (131 false alarm events, ~1.27 FA/h).
4. **Serialization Security**:
   `joblib.load` relies on Python pickle deserialization. Artifact loading in unauthenticated production environments carries remote code execution risks.
5. **Timeline Discontinuity Guard**:
   `backend/dl/sequence_dataset.py` raises `ValueError` if temporal discontinuities exist between consecutive windows within a recording. The real dataset was verified and builds cleanly without discontinuities.

---

## 6. Baseline Performance Metrics Reference

Persisted baseline results for `ml-baseline-v2` (`artifacts/ml_metrics.joblib`):

| Evaluation Level | Metric | Value |
| :--- | :--- | :--- |
| **Validation Window** | Accuracy | 0.9977 |
| | Precision | 0.5161 |
| | Recall / Sensitivity | 0.3636 |
| | Specificity | 0.9992 |
| | F1 Score | 0.4267 |
| | ROC-AUC | 0.9637 |
| | PR-AUC | 0.3915 |
| **Test Window (Unseen Patients)** | Accuracy | 0.9914 |
| | Precision | 0.1221 |
| | Recall / Sensitivity | 0.7000 |
| | Specificity | 0.9919 |
| | F1 Score | 0.2079 |
| | ROC-AUC | 0.9449 |
| | PR-AUC | 0.6163 |
| **Test Event-Level** | Event Sensitivity | 0.8571 (6 of 7 matched) |
| | Event Precision | 0.0438 |
| | Event F1 Score | 0.0833 |
| | False Alarm Events | 131 |
| | False Alarms / Hour | 1.2721 FA/h |
| | Mean Detection Latency | 76.83 s |
| | Median Detection Latency | 76.50 s |
