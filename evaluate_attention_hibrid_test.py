#!/usr/bin/env python3
"""
Independent 10-patient evaluation for the CNN-BiLSTM + Attention pipeline.

Run from the repository root:
    uv run python -m backend.dl.threshold_calibration --mode calibrate   # only if not already calibrated
    uv run python -m backend.dl.calibrate_dynamic_threshold             # only if hybrid OOF calibration is not already available
    uv run python evaluate_attention_hybrid_test.py --device cuda --batch-size 32

This script:
  1. Verifies the frozen 10-development / 10-independent-test patient split.
  2. Runs the existing CNN-BiLSTM threshold_calibration --mode evaluate-test path.
  3. Uses the final CNN-BiLSTM checkpoint to extract temporal features for the
     independent test patients, using normalization fitted on development data.
  4. Runs the existing Attention final.pt classifier on those temporal features.
  5. Applies the already-selected hybrid policy from development OOF calibration.
  6. Saves all test-only outputs under artifacts/dl/final_10_eval/.

IMPORTANT:
  - No model training/retraining occurs here.
  - The script never tunes a threshold using independent test labels.
  - The CNN-BiLSTM probability output is a separate baseline. Attention consumes
    the CNN-BiLSTM temporal features, not the backbone's final sigmoid scores.
  - The hybrid calibrator is NOT run on test data. Its saved OOF-derived JSON is
    applied unchanged.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import subprocess
import sys
from dataclasses import replace
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import torch
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from torch.utils.data import DataLoader


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def json_default(value: Any) -> Any:
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return float(value)
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, torch.device):
        return str(value)
    raise TypeError(f"Cannot JSON-serialize {type(value).__name__}")


def write_json(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, indent=2, sort_keys=True, default=json_default),
        encoding="utf-8",
    )


def write_csv(path: Path, rows: Sequence[Mapping[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    fieldnames: list[str] = []
    for row in rows:
        for key in row:
            if key not in fieldnames:
                fieldnames.append(key)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def verify_hybrid_thresholds(
    probabilities: np.ndarray,
    metadata: Sequence[Mapping[str, Any]],
    calibration: Mapping[str, Any],
    applied_thresholds: np.ndarray,
) -> None:
    """Check that dynamic_threshold applied the exact saved hybrid formula."""
    policy = calibration["selected"]
    global_threshold = float(policy["global_threshold"])
    floor = float(policy["floor"])
    quantile = float(policy["quantile"])
    blend = float(policy["adaptive_blend"])
    method = str(policy.get("quantile_method", "higher"))

    grouped: dict[tuple[str, str], list[int]] = {}
    for i, row in enumerate(metadata):
        key = (str(row["patient_id"]), str(row["recording_id"]))
        grouped.setdefault(key, []).append(i)

    expected = np.empty(len(probabilities), dtype=np.float64)
    for _, indices in grouped.items():
        ix = np.asarray(indices, dtype=np.int64)
        q_value = float(np.quantile(probabilities[ix], quantile, method=method))
        adaptive_target = max(floor, q_value)
        recording_threshold = float(np.clip(
            global_threshold + blend * (adaptive_target - global_threshold),
            global_threshold,
            1.0,
        ))
        expected[ix] = recording_threshold

    if not np.allclose(expected, applied_thresholds, rtol=0.0, atol=1e-7):
        max_error = float(np.max(np.abs(expected - applied_thresholds)))
        raise RuntimeError(
            "The installed backend.dl.dynamic_threshold implementation does not "
            "match the saved hybrid policy formula. "
            f"Maximum threshold difference: {max_error:.8g}. "
            "Install the hybrid dynamic_threshold.py before running this evaluator."
        )


def compute_window_metrics(
    labels: np.ndarray,
    probabilities: np.ndarray,
    predictions: np.ndarray,
) -> dict[str, Any]:
    labels = np.asarray(labels, dtype=np.int64).reshape(-1)
    probabilities = np.asarray(probabilities, dtype=np.float64).reshape(-1)
    predictions = np.asarray(predictions, dtype=np.int64).reshape(-1)

    tn = int(((labels == 0) & (predictions == 0)).sum())
    fp = int(((labels == 0) & (predictions == 1)).sum())
    fn = int(((labels == 1) & (predictions == 0)).sum())
    tp = int(((labels == 1) & (predictions == 1)).sum())

    auc = None
    if np.unique(labels).size == 2:
        auc = float(roc_auc_score(labels, probabilities))

    return {
        "accuracy": float(accuracy_score(labels, predictions)),
        "precision": float(precision_score(labels, predictions, zero_division=0)),
        "recall": float(recall_score(labels, predictions, zero_division=0)),
        "specificity": float(tn / (tn + fp)) if (tn + fp) else 0.0,
        "f1": float(f1_score(labels, predictions, zero_division=0)),
        "roc_auc": auc,
        "average_precision": float(average_precision_score(labels, probabilities)),
        "confusion_matrix": {"tn": tn, "fp": fp, "fn": fn, "tp": tp},
        "positive_windows_predicted": int(predictions.sum()),
        "positive_windows_actual": int(labels.sum()),
        "total_windows": int(len(labels)),
    }


def evaluate_hybrid_events(
    labels: np.ndarray,
    probabilities: np.ndarray,
    metadata: Sequence[Mapping[str, Any]],
    hybrid_output: Mapping[str, Any],
    ground_truth_events: Mapping[tuple[str, str], Sequence[tuple[float, float]]],
    recording_durations: Mapping[tuple[str, str], float],
    *,
    min_overlap_seconds: float,
) -> dict[str, Any]:
    """
    Event scoring consistent with the hybrid calibration evaluator:
    overlap-based one-to-one matching between alarm episodes and annotated events.
    """
    labels = np.asarray(labels, dtype=np.int64).reshape(-1)
    probabilities = np.asarray(probabilities, dtype=np.float64).reshape(-1)
    thresholds = np.asarray(hybrid_output["thresholds"], dtype=np.float64).reshape(-1)
    raw_predictions = np.asarray(
        hybrid_output["window_predictions"], dtype=np.int64
    ).reshape(-1)
    persistent_predictions = np.asarray(
        hybrid_output["persistent_window_predictions"], dtype=np.int64
    ).reshape(-1)
    episodes = list(hybrid_output["alarm_episodes"])

    if not (
        len(labels) == len(probabilities) == len(metadata)
        == len(thresholds) == len(raw_predictions) == len(persistent_predictions)
    ):
        raise ValueError("Attention scores, labels, metadata and hybrid outputs are misaligned")

    represented = {
        (str(row["patient_id"]), str(row["recording_id"]))
        for row in metadata
    }
    gt = {
        (str(key[0]), str(key[1])): [
            (float(start), float(end)) for start, end in events
        ]
        for key, events in ground_truth_events.items()
    }
    durations = {
        (str(key[0]), str(key[1])): float(duration)
        for key, duration in recording_durations.items()
    }

    missing_durations = sorted(represented - set(durations))
    if missing_durations:
        raise ValueError(
            f"{len(missing_durations)} test recordings have no duration annotation; "
            f"examples: {missing_durations[:5]}"
        )

    episode_indices_by_recording: dict[tuple[str, str], list[int]] = {}
    alarms_by_patient: dict[str, int] = {}
    for index, episode in enumerate(episodes):
        key = (str(episode["patient_id"]), str(episode["recording_id"]))
        episode_indices_by_recording.setdefault(key, []).append(index)
        pid = key[0]
        alarms_by_patient[pid] = alarms_by_patient.get(pid, 0) + 1

    used_episodes: set[int] = set()
    actual_by_patient: dict[str, int] = {}
    detected_by_patient: dict[str, int] = {}
    latencies: list[float] = []
    detected_events = 0
    actual_events = 0

    for key in sorted(represented):
        pid = key[0]
        events = sorted(gt.get(key, []), key=lambda pair: pair[0])
        for event_start, event_end in events:
            actual_events += 1
            actual_by_patient[pid] = actual_by_patient.get(pid, 0) + 1
            possible_matches: list[int] = []
            for episode_index in episode_indices_by_recording.get(key, []):
                if episode_index in used_episodes:
                    continue
                episode = episodes[episode_index]
                overlap = max(
                    0.0,
                    min(float(episode["end_seconds"]), event_end)
                    - max(float(episode["start_seconds"]), event_start),
                )
                if overlap >= min_overlap_seconds:
                    possible_matches.append(episode_index)
            if possible_matches:
                best = min(
                    possible_matches,
                    key=lambda idx: float(episodes[idx]["alert_time_seconds"]),
                )
                used_episodes.add(best)
                detected_events += 1
                detected_by_patient[pid] = detected_by_patient.get(pid, 0) + 1
                latencies.append(
                    max(0.0, float(episodes[best]["alert_time_seconds"]) - event_start)
                )

    predicted_episodes = len(episodes)
    false_alarm_episodes = predicted_episodes - detected_events

    observation_seconds = sum(durations[key] for key in represented)
    seizure_seconds = sum(
        max(0.0, end - start)
        for key in represented
        for start, end in gt.get(key, [])
    )
    non_seizure_hours = max((observation_seconds - seizure_seconds) / 3600.0, 1e-9)

    sensitivity = detected_events / actual_events if actual_events else 0.0
    precision = detected_events / predicted_episodes if predicted_episodes else 0.0
    event_f1 = (
        2.0 * sensitivity * precision / (sensitivity + precision)
        if sensitivity + precision else 0.0
    )

    patient_ids = sorted({str(row["patient_id"]) for row in metadata})
    patient_rows: list[dict[str, Any]] = []
    for pid in patient_ids:
        patient_keys = [key for key in represented if key[0] == pid]
        patient_observation_seconds = sum(durations[key] for key in patient_keys)
        patient_seizure_seconds = sum(
            max(0.0, end - start)
            for key in patient_keys
            for start, end in gt.get(key, [])
        )
        patient_non_seizure_hours = max(
            (patient_observation_seconds - patient_seizure_seconds) / 3600.0,
            1e-9,
        )
        actual = actual_by_patient.get(pid, 0)
        detected = detected_by_patient.get(pid, 0)
        alarms = alarms_by_patient.get(pid, 0)
        false_alarms = alarms - detected
        patient_rows.append({
            "patient_id": pid,
            "actual_seizure_events": int(actual),
            "detected_events": int(detected),
            "missed_events": int(actual - detected),
            "predicted_alarm_episodes": int(alarms),
            "false_alarm_episodes": int(false_alarms),
            "event_sensitivity": float(detected / actual) if actual else None,
            "event_precision": float(detected / alarms) if alarms else 0.0,
            "event_f1": (
                float(
                    2 * (detected / actual) * (detected / alarms)
                    / ((detected / actual) + (detected / alarms))
                )
                if actual and alarms and (detected / actual + detected / alarms) > 0
                else 0.0
            ),
            "false_alarms_per_hour": float(false_alarms / patient_non_seizure_hours),
            "observation_hours": float(patient_observation_seconds / 3600.0),
        })

    return {
        "actual_seizure_events": int(actual_events),
        "detected_events": int(detected_events),
        "missed_events": int(actual_events - detected_events),
        "predicted_alarm_episodes": int(predicted_episodes),
        "false_alarm_episodes": int(false_alarm_episodes),
        "event_sensitivity": float(sensitivity),
        "event_precision": float(precision),
        "event_f1": float(event_f1),
        "false_alarms_per_hour": float(false_alarm_episodes / non_seizure_hours),
        "mean_detection_latency_seconds": (
            float(np.mean(latencies)) if latencies else None
        ),
        "median_detection_latency_seconds": (
            float(np.median(latencies)) if latencies else None
        ),
        "observation_hours": float(observation_seconds / 3600.0),
        "non_seizure_hours": float(non_seizure_hours),
        "window_metrics": compute_window_metrics(
            labels, probabilities, raw_predictions
        ),
        "persistent_positive_windows": int(persistent_predictions.sum()),
        "per_patient": patient_rows,
        "alarm_episodes": episodes,
        "per_recording_thresholds": list(hybrid_output["recording_thresholds"]),
    }


def run_cnn_bilstm_test(
    *,
    root: Path,
    manifest_path: Path,
    device: str,
    batch_size: int,
    output_dir: Path,
    skip: bool,
    recalibrate_first: bool,
    device_for_calibration: str,
    batch_size_for_calibration: int,
    manifest_for_calibration: Path,
) -> Path:
    from backend.dl import threshold_calibration as cnn_calibration

    source_result = cnn_calibration.CALIBRATED_TEST_PATH
    destination = output_dir / "cnn_bilstm_calibrated_test_results.json"
    log_path = output_dir / "cnn_bilstm_evaluate_test.log"

    if not skip:
        combined_logs: list[str] = []
        if recalibrate_first:
            calibration_command = [
                sys.executable,
                "-m",
                "backend.dl.threshold_calibration",
                "--mode",
                "calibrate",
                "--device",
                device_for_calibration,
                "--batch-size",
                str(batch_size_for_calibration),
                "--manifest",
                str(manifest_for_calibration),
            ]
            calibration_run = subprocess.run(
                calibration_command,
                cwd=root,
                text=True,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
            )
            combined_logs.append("$ " + " ".join(calibration_command) + "\n" + calibration_run.stdout)
            if calibration_run.returncode != 0:
                log_path.write_text("\n\n".join(combined_logs), encoding="utf-8")
                raise RuntimeError(
                    "CNN-BiLSTM development-OOF calibration failed. "
                    f"See {log_path}\n\n{calibration_run.stdout[-5000:]}"
                )
        elif not cnn_calibration.CALIBRATION_PATH.is_file():
            raise FileNotFoundError(
                f"CNN-BiLSTM calibration file is missing: {cnn_calibration.CALIBRATION_PATH}. "
                "Run backend.dl.threshold_calibration --mode calibrate first, "
                "or use --recalibrate-cnn-first."
            )

        command = [
            sys.executable,
            "-m",
            "backend.dl.threshold_calibration",
            "--mode",
            "evaluate-test",
            "--device",
            device,
            "--batch-size",
            str(batch_size),
            "--manifest",
            str(manifest_path),
        ]
        completed = subprocess.run(
            command,
            cwd=root,
            text=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
        )
        combined_logs.append("$ " + " ".join(command) + "\n" + completed.stdout)
        log_path.write_text("\n\n".join(combined_logs), encoding="utf-8")
        if completed.returncode != 0:
            raise RuntimeError(
                "CNN-BiLSTM independent-test evaluation failed. "
                f"See {log_path}\n\n{completed.stdout[-5000:]}"
            )

    if not source_result.is_file():
        raise FileNotFoundError(
            f"CNN-BiLSTM test report not found: {source_result}. "
            "Run threshold_calibration --mode evaluate-test first."
        )

    destination.write_bytes(source_result.read_bytes())
    report = json.loads(destination.read_text(encoding="utf-8"))
    return destination


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Evaluate final CNN-BiLSTM + Attention on the frozen 10-patient test set"
    )
    parser.add_argument("--device", choices=("cuda", "cpu", "auto"), default="cuda")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--manifest", type=Path, default=None)
    parser.add_argument("--cache-dir", type=Path, default=None)
    parser.add_argument("--hybrid-calibration", type=Path, default=None)
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument(
        "--skip-cnn-bilstm-eval",
        action="store_true",
        help="Reuse the existing CNN-BiLSTM calibrated_test_results.json instead of rerunning it.",
    )
    parser.add_argument(
        "--recalibrate-cnn-first",
        action="store_true",
        help=(
            "First rerun CNN-BiLSTM threshold calibration on development OOF predictions, "
            "then run --mode evaluate-test. This does not use test labels."
        ),
    )
    args = parser.parse_args()

    # Resolve project paths only after entering from the repository root.
    from backend.dl import attention_train as attention_training
    from backend.dl import dynamic_threshold
    from backend.dl import threshold_calibration as cnn_calibration
    from backend.dl.config import (
        ATTENTION_ARTIFACTS_DIR,
        DL_ARTIFACTS_DIR,
        EVENT_MATCH_MIN_OVERLAP_SECONDS,
        PREPROCESSED_MANIFEST_PATH,
        WINDOW_SECONDS,
    )
    from backend.dl import train as training_module
    from backend.dl.train import _load_split

    root = Path.cwd().resolve()
    if not (root / "backend").is_dir():
        raise RuntimeError(
            "Run this script from the minor-proj repository root (the folder containing backend/)."
        )

    manifest_path = (args.manifest or PREPROCESSED_MANIFEST_PATH).resolve()
    cache_dir = (args.cache_dir or (DL_ARTIFACTS_DIR / "data_cache")).resolve()
    output_dir = (args.output_dir or (DL_ARTIFACTS_DIR / "final_10_eval")).resolve()
    hybrid_calibration_path = (
        args.hybrid_calibration
        or (ATTENTION_ARTIFACTS_DIR / "hybrid_attention_threshold_calibration.json")
    ).resolve()

    output_dir.mkdir(parents=True, exist_ok=True)
    attention_training.seed_everything()
    device = attention_training.select_device(args.device)

    split = _load_split()
    dev_patients = [str(x) for x in split["dev_patients"]]
    test_patients = [str(x) for x in split["test_patients"]]
    dev_set, test_set = set(dev_patients), set(test_patients)

    if len(dev_set) != 10 or len(test_set) != 10:
        raise ValueError(
            f"Expected 10 development and 10 independent-test patients; "
            f"got dev={len(dev_set)}, test={len(test_set)}."
        )
    if dev_set & test_set:
        raise ValueError(f"Patient leakage in frozen split: {sorted(dev_set & test_set)}")
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Preprocessed manifest not found: {manifest_path}")
    if not hybrid_calibration_path.is_file():
        raise FileNotFoundError(
            f"Hybrid calibration not found: {hybrid_calibration_path}. "
            "Generate it from development OOF predictions first; do not calibrate on test data."
        )

    # Verify the saved hybrid calibration and make its selected policy explicit.
    hybrid_calibration = json.loads(
        hybrid_calibration_path.read_text(encoding="utf-8")
    )
    policy = hybrid_calibration.get("selected")
    if not isinstance(policy, Mapping):
        raise ValueError("Hybrid calibration JSON has no selected policy.")
    if policy.get("method") != "hybrid_global_recording_quantile":
        raise ValueError(
            "The selected calibration is not the expected hybrid policy: "
            f"{policy.get('method')!r}"
        )
    for required_key in (
        "global_threshold", "quantile", "floor", "adaptive_blend",
        "quantile_method", "min_consecutive_windows", "max_gap_windows",
    ):
        if required_key not in policy:
            raise ValueError(f"Hybrid selected policy is missing {required_key!r}")

    # Checkpoint paths are fixed to the paths requested by the user.
    cnn_checkpoint = DL_ARTIFACTS_DIR / "checkpoints" / "final.pt"
    attention_checkpoint = ATTENTION_ARTIFACTS_DIR / "checkpoints" / "final.pt"
    if not cnn_checkpoint.is_file():
        raise FileNotFoundError(f"CNN-BiLSTM final checkpoint missing: {cnn_checkpoint}")
    if not attention_checkpoint.is_file():
        raise FileNotFoundError(f"Attention final checkpoint missing: {attention_checkpoint}")

    print("\n=== FROZEN PATIENT PARTITION ===")
    print(f"Development ({len(dev_patients)}): {', '.join(dev_patients)}")
    print(f"Independent test ({len(test_patients)}): {', '.join(test_patients)}")
    print("\n=== FIVE-FOLD DEVELOPMENT CV ===")
    for fold in split["folds"]:
        print(f"\nFold {fold['fold']}")
        print("  Train:", ", ".join(map(str, fold["training_patients"])))
        print("  Validation:", ", ".join(map(str, fold["validation_patients"])))

    # Stage 1 baseline: invoke the already-existing CNN-BiLSTM test evaluator.
    print("\n[1/4] Running CNN-BiLSTM calibrated independent-test evaluation...")
    cnn_report_path = run_cnn_bilstm_test(
        root=root,
        manifest_path=manifest_path,
        device=args.device,
        batch_size=args.batch_size,
        output_dir=output_dir,
        skip=args.skip_cnn_bilstm_eval,
        recalibrate_first=args.recalibrate_cnn_first,
        device_for_calibration=args.device,
        batch_size_for_calibration=args.batch_size,
        manifest_for_calibration=manifest_path,
    )
    cnn_report = json.loads(cnn_report_path.read_text(encoding="utf-8"))
    cnn_test_patients = set(map(str, cnn_report.get("test_patients", [])))
    if cnn_test_patients != test_set:
        raise ValueError(
            "CNN-BiLSTM evaluation patient list does not match the frozen test set: "
            f"reported={sorted(cnn_test_patients)}, expected={sorted(test_set)}"
        )
    if cnn_test_patients & dev_set:
        raise ValueError("CNN-BiLSTM result includes one or more development patients.")

    # Build/reuse the same deterministic preprocessing cache used by attention_train.
    print("\n[2/4] Loading frozen manifest and constructing test windows...")
    cache_manifest = attention_training.build_cache(
        manifest_path,
        cache_dir,
        canonical_channels=list(split["canonical_channels"]),
        rebuild=False,
    )
    cached_paths = {
        entry["source_path"]: entry["cache_path"]
        for entry in cache_manifest["entries"]
    }

    all_windows = attention_training.load_manifest_windows(
        manifest_path,
        canonical_channels=split["canonical_channels"],
        quarantine_report_path=DL_ARTIFACTS_DIR / "audit_report.json",
    )
    all_windows = [
        replace(
            window,
            path=cached_paths.get(window.path, window.path),
            channel_indices=(
                tuple(range(len(split["canonical_channels"])))
                if window.path in cached_paths else window.channel_indices
            ),
        )
        for window in all_windows
    ]

    by_patient: dict[str, list[Any]] = {}
    for window in all_windows:
        by_patient.setdefault(str(window.patient_id), []).append(window)

    missing_dev = sorted(dev_set - set(by_patient))
    missing_test = sorted(test_set - set(by_patient))
    if missing_dev:
        raise ValueError(f"Development patients missing from manifest windows: {missing_dev}")
    if missing_test:
        raise ValueError(f"Independent test patients missing from manifest windows: {missing_test}")

    dev_windows = [
        window for patient_id in dev_patients for window in by_patient[patient_id]
    ]
    test_windows = [
        window for patient_id in test_patients for window in by_patient[patient_id]
    ]
    if not dev_windows or not test_windows:
        raise ValueError("Development or independent-test window collection is empty.")
    if {str(w.patient_id) for w in test_windows} != test_set:
        raise ValueError("Test windows do not cover exactly the 10 independent patients.")
    if any(str(w.patient_id) in dev_set for w in test_windows):
        raise ValueError("A development patient entered the Attention test-window set.")

    # This is the same normalization-fitting population used by attention_train --mode final:
    # all development patients only; no test signal is used to fit mean/std.
    mean, std = attention_training.fit_channel_normalization(dev_windows)

    # Extract temporal representations from the final CNN-BiLSTM checkpoint.
    # Attention consumes these intermediate representations, NOT the sigmoid
    # probabilities produced by the CNN-BiLSTM classification head.
    feature_dir = output_dir / "attention_features"
    feature_path, feature_metadata_path, ordered_test = attention_training.extract_features(
        cnn_checkpoint,
        test_windows,
        canonical_channels=split["canonical_channels"],
        mean=mean,
        std=std,
        output_dir=feature_dir,
        split_name="test",
        fold=0,
        device=device,
        batch_size=args.batch_size,
    )

    metadata = [
        attention_training._metadata(window, 0) for window in ordered_test
    ]
    labels = np.asarray([int(window.label) for window in ordered_test], dtype=np.int64)
    metadata_labels = np.asarray([int(row["label"]) for row in metadata], dtype=np.int64)
    if not np.array_equal(labels, metadata_labels):
        raise RuntimeError("Attention test labels and window metadata are misaligned.")
    if {str(row["patient_id"]) for row in metadata} != test_set:
        raise RuntimeError("Attention test metadata contains a missing or extra patient.")
    if any(str(row["patient_id"]) in dev_set for row in metadata):
        raise RuntimeError("Development patient found in Attention test metadata.")

    # Run the existing final Attention classifier without any optimizer/training step.
    print("\n[3/4] Running Attention final.pt on CNN-BiLSTM temporal features...")
    feature_dataset = attention_training.FeatureDataset(feature_path, labels)
    loader = DataLoader(
        feature_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=0,
        pin_memory=device.type == "cuda",
    )

    attention_state = torch.load(
        attention_checkpoint, map_location=device, weights_only=False
    )
    if "model_state" not in attention_state:
        raise ValueError("Attention final.pt does not contain a model_state entry.")

    model = attention_training.AttentionClassifier().to(device)
    model.load_state_dict(attention_state["model_state"])
    model.eval()

    probability_batches: list[np.ndarray] = []
    with torch.no_grad():
        for features, _unused_labels in loader:
            features = features.to(device, non_blocking=device.type == "cuda")
            with torch.autocast(
                device_type=device.type,
                enabled=(device.type == "cuda" and attention_training.USE_CUDA_AMP),
            ):
                logits = model(features)
            probability_batches.append(
                torch.sigmoid(logits).detach().float().cpu().numpy().reshape(-1)
            )
    probabilities = np.concatenate(probability_batches).astype(np.float64)
    if len(probabilities) != len(labels):
        raise RuntimeError("Attention probability count does not match test windows.")
    if not np.isfinite(probabilities).all():
        raise ValueError("Attention produced NaN or infinite probabilities.")

    # Apply the already-frozen hybrid OOF policy to independent-test scores.
    # The labels are not passed to the thresholding function.
    print("\n[4/4] Applying frozen hybrid threshold and scoring test annotations...")
    hybrid_output = dynamic_threshold.apply_dynamic_threshold(
        probabilities,
        metadata,
        hybrid_calibration,
        window_seconds=float(policy.get("window_seconds", WINDOW_SECONDS)),
    )
    thresholds = np.asarray(hybrid_output["thresholds"], dtype=np.float64)
    if len(thresholds) != len(probabilities):
        raise RuntimeError("Hybrid threshold output has the wrong length.")
    verify_hybrid_thresholds(
        probabilities, metadata, hybrid_calibration, thresholds
    )

    ground_truth_events = attention_training.load_ground_truth_events(
        manifest_path,
        quarantine_report_path=DL_ARTIFACTS_DIR / "audit_report.json",
    )
    recording_durations = attention_training.load_recording_durations(
        manifest_path,
        quarantine_report_path=DL_ARTIFACTS_DIR / "audit_report.json",
    )
    attention_metrics = evaluate_hybrid_events(
        labels,
        probabilities,
        metadata,
        hybrid_output,
        ground_truth_events,
        recording_durations,
        min_overlap_seconds=float(EVENT_MATCH_MIN_OVERLAP_SECONDS),
    )

    # Per-window output. Test labels are included for offline scoring only.
    raw_window_predictions = np.asarray(
        hybrid_output["window_predictions"], dtype=np.int8
    )
    persistent_predictions = np.asarray(
        hybrid_output["persistent_window_predictions"], dtype=np.int8
    )
    window_rows = []
    for i, row in enumerate(metadata):
        window_rows.append({
            **row,
            "attention_probability": float(probabilities[i]),
            "hybrid_threshold": float(thresholds[i]),
            "raw_threshold_prediction": int(raw_window_predictions[i]),
            "persistent_prediction": int(persistent_predictions[i]),
        })
    write_csv(output_dir / "attention_test_window_predictions.csv", window_rows)
    write_csv(
        output_dir / "attention_test_recording_thresholds.csv",
        attention_metrics["per_recording_thresholds"],
    )
    write_csv(
        output_dir / "attention_test_alarm_episodes.csv",
        attention_metrics["alarm_episodes"],
    )
    write_csv(
        output_dir / "attention_test_patient_metrics.csv",
        attention_metrics["per_patient"],
    )

    # Save numeric arrays and aligned metadata for later plots/audits.
    np.savez_compressed(
        output_dir / "attention_test_predictions.npz",
        labels=labels,
        probabilities=probabilities,
        thresholds=thresholds,
        window_predictions=raw_window_predictions,
        persistent_window_predictions=persistent_predictions,
        metadata_json=np.asarray(json.dumps(metadata, separators=(",", ":"))),
    )

    # Save baseline and Attention reports together, preserving both independent
    # test outputs and the threshold policy provenance.
    attention_summary = {
        "model": "CNN-BiLSTM temporal feature extractor + four-head Attention classifier",
        "evaluation": (
            "independent patient-level test on the frozen 10-patient test set; "
            "hybrid threshold transferred unchanged from development OOF calibration"
        ),
        "test_patients": sorted(test_set),
        "test_windows": int(len(labels)),
        "test_positive_windows": int(labels.sum()),
        "test_negative_windows": int((labels == 0).sum()),
        "cnn_bilstm_checkpoint": str(cnn_checkpoint),
        "cnn_bilstm_checkpoint_sha256": sha256_file(cnn_checkpoint),
        "attention_checkpoint": str(attention_checkpoint),
        "attention_checkpoint_sha256": sha256_file(attention_checkpoint),
        "hybrid_calibration_path": str(hybrid_calibration_path),
        "hybrid_calibration_sha256": sha256_file(hybrid_calibration_path),
        "selected_hybrid_policy": dict(policy),
        "event_metrics": {
            key: value
            for key, value in attention_metrics.items()
            if key not in (
                "window_metrics", "per_patient", "alarm_episodes",
                "per_recording_thresholds",
            )
        },
        "window_metrics": attention_metrics["window_metrics"],
        "per_patient": attention_metrics["per_patient"],
        "per_recording_thresholds": attention_metrics["per_recording_thresholds"],
        "alarm_episodes": attention_metrics["alarm_episodes"],
        "normalization_fit_patients": sorted(dev_set),
        "feature_file": str(feature_path),
        "feature_metadata_file": str(feature_metadata_path),
        "warning": (
            "This is an offline research evaluation, not a clinically validated diagnostic result. "
            "The hybrid per-recording quantile uses the full recording score distribution; "
            "it is not a causal real-time threshold. OOF-to-final checkpoint probability "
            "transfer may shift. Do not tune the policy using these test results."
        ),
    }
    attention_report_path = output_dir / "attention_hybrid_test_results.json"
    write_json(attention_report_path, attention_summary)

    cnn_calibrated = cnn_report.get("calibrated_test", {})
    combined_summary = {
        "evaluation": "frozen independent patient-level test; 10 unseen patients",
        "test_patients": sorted(test_set),
        "development_patients": sorted(dev_set),
        "cnn_bilstm_baseline": {
            "report_path": str(cnn_report_path),
            "window_metrics": cnn_calibrated.get("window_metrics"),
            "event_metrics": cnn_calibrated.get("event_metrics"),
        },
        "attention_hybrid": {
            "report_path": str(attention_report_path),
            "window_metrics": attention_metrics["window_metrics"],
            "event_metrics": {
                key: value
                for key, value in attention_metrics.items()
                if key not in (
                    "window_metrics", "per_patient", "alarm_episodes",
                    "per_recording_thresholds",
                )
            },
            "per_patient": attention_metrics["per_patient"],
        },
        "warning": (
            "The hybrid policy was frozen using development OOF predictions. "
            "Do not tune the policy based on these independent-test results."
        ),
    }
    write_json(output_dir / "final_10_eval_summary.json", combined_summary)

    run_metadata = {
        "project_root": str(root),
        "manifest": str(manifest_path),
        "manifest_sha256": sha256_file(manifest_path),
        "split_manifest": str(training_module.SPLIT_PATH),
        "split_manifest_sha256": sha256_file(training_module.SPLIT_PATH),
        "development_patients": dev_patients,
        "independent_test_patients": sorted(test_set),
        "folds": split["folds"],
        "cnn_bilstm_test_report": str(cnn_report_path),
        "attention_test_report": str(attention_report_path),
        "combined_summary": str(output_dir / "final_10_eval_summary.json"),
        "hybrid_calibration": str(hybrid_calibration_path),
        "device": str(device),
        "batch_size": int(args.batch_size),
        "models_retrained": False,
        "thresholds_recalibrated_on_test": False,
    }
    write_json(output_dir / "run_metadata.json", run_metadata)

    print("\n=== INDEPENDENT 10-PATIENT EVALUATION COMPLETE ===")
    print("Output directory:", output_dir)
    print("\nCNN-BiLSTM test report:", cnn_report_path)
    print("Attention + hybrid event metrics:")
    for key in (
        "actual_seizure_events", "detected_events", "missed_events",
        "event_sensitivity", "event_precision", "event_f1",
        "false_alarms_per_hour", "mean_detection_latency_seconds",
        "median_detection_latency_seconds",
    ):
        print(f"  {key}: {attention_metrics.get(key)}")
    print("\nPer-patient report:", output_dir / "attention_test_patient_metrics.csv")
    print("Full Attention report:", attention_report_path)
    print("Combined summary:", output_dir / "final_10_eval_summary.json")
    print("\nNo model weights were trained or modified.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
