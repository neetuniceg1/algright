"""
Real-Time EEG Dashboard Backend
Flask + Socket.IO server that runs the adaptive EEG pipeline
and streams results to a React frontend in real-time.
"""
import sys
import os
import re
import json
import shlex
import time
import importlib.util
import numpy as np
import base64
import io
import threading
import traceback
import subprocess
from datetime import datetime
from pathlib import Path

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.dirname(BASE_DIR)
STATIC_DIR = os.path.join(BASE_DIR, "static")
UDA_RESULTS_DIR = Path(REPO_ROOT) / "results_uda"
LAST_RUN_PATH = Path(REPO_ROOT) / "results" / "dashboard_last_run.json"

sys.path.insert(0, REPO_ROOT)
sys.path.insert(0, BASE_DIR)

from flask import Flask, send_from_directory, send_file, jsonify, request, abort
from flask_socketio import SocketIO, emit
from studies_api import studies_bp
from files_api import files_bp

from config import PipelineConfig
from synthetic import generate_eeg_trials, inject_noise
from preprocessing import apply_bandpass, apply_notch
from adaptive_filter import AdaptiveFilter
from ai_denoising import DenoisingAutoencoder, train_dae, OnlineDenoiser
from classification import extract_csp_features, EEGClassifier
from self_learning import OnlineAdaptationEngine
from evaluation import evaluate_pipeline, measure_latency
from data_pipeline.dataset_fetcher import DATASETS

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.signal import welch

app = Flask(__name__, static_folder=STATIC_DIR)
app.register_blueprint(studies_bp)
app.register_blueprint(files_bp)
socketio = SocketIO(app, cors_allowed_origins="*", async_mode="threading")

ALL_DATASETS = ("all",) + tuple(DATASETS)

# Separate state for the UDA experiment runner so it cannot clash with the
# original live-pipeline "running" flag.
uda_state = {
    "running": False,
    "logs": [],
    "returncode": None,
    "dataset": None,
    "command": None,
    "started_at": None,
}
uda_lock = threading.Lock()

pipeline_state = {
    "running": False,
    "mode": None,
    "progress": 0,
    "phase": "",
    "metrics": {},
    "chart_data": {
        "eeg_noisy": [],
        "eeg_clean": [],
        "eeg_denoised": [],
        "loss_curve": [],
        "snr_history": [],
        "adaptation_events": [],
        "confusion_matrix": [],
        "band_power": {"delta": 0, "theta": 0, "alpha": 0, "beta": 0, "gamma": 0},
        "latency": {"mean_ms": 0, "std_ms": 0},
        "classification": {"train_acc": 0, "cv_acc": 0},
    },
}

lock = threading.Lock()
pipeline_stop_event = threading.Event()


class PipelineStopped(Exception):
    """Raised when the user cancels a running live pipeline."""


def _check_stop():
    if pipeline_stop_event.is_set():
        raise PipelineStopped("Pipeline stopped by user")


def _fresh_chart_data():
    return {
        "eeg_noisy": [],
        "eeg_clean": [],
        "eeg_denoised": [],
        "loss_curve": [],
        "snr_history": [],
        "adaptation_events": [],
        "confusion_matrix": [],
        "roc_curve": None,
        "stream_prediction": None,
        "dataset_loaded": None,
        "band_power": {"delta": 0, "theta": 0, "alpha": 0, "beta": 0, "gamma": 0},
        "latency": {"mean_ms": 0, "std_ms": 0},
        "classification": {"train_acc": 0, "cv_acc": 0},
    }


def _reset_pipeline_state(mode):
    with lock:
        pipeline_state["running"] = True
        pipeline_state["mode"] = mode
        pipeline_state["progress"] = 0
        pipeline_state["phase"] = "Starting..."
        pipeline_state["metrics"] = {}
        pipeline_state["chart_data"] = _fresh_chart_data()


def _sync_pipeline_state(event, data):
    """Keep REST /api/status consistent with WebSocket events."""
    if event == "pipeline_status":
        with lock:
            for key in ("phase", "progress", "mode"):
                if key in data:
                    pipeline_state[key] = data[key]
            if isinstance(data.get("running"), bool):
                pipeline_state["running"] = data["running"]
        return
    mapping = {
        "pipeline_metrics": ("metrics", None),
        "latency": ("chart_data", "latency"),
        "eeg_initial": ("chart_data", "eeg_noisy"),
        "eeg_denoised": ("chart_data", "eeg_denoised"),
        "training_progress": ("chart_data", "loss_curve"),
        "band_power": ("chart_data", "band_power"),
        "confusion_matrix": ("chart_data", "confusion_matrix"),
        "roc_curve": ("chart_data", "roc_curve"),
        "stream_prediction": ("chart_data", "stream_prediction"),
        "dataset_loaded": ("chart_data", "dataset_loaded"),
    }
    if event not in mapping:
        return
    section, key = mapping[event]
    value = _to_serializable(data.get("losses") if event == "training_progress"
                             else (data.get("matrix") if event == "confusion_matrix"
                                   else data))
    with lock:
        if key is None:
            pipeline_state[section] = _to_serializable(dict(data))
        else:
            pipeline_state[section][key] = value


def _load_last_run():
    try:
        return json.loads(LAST_RUN_PATH.read_text(encoding="utf-8"))
    except Exception:
        return None


def _save_last_run(mode, stopped=False):
    with lock:
        latency = pipeline_state["chart_data"]["latency"]
        latency_summary = {
            key: latency[key] for key in ("mean_ms", "std_ms", "min_ms", "max_ms")
            if key in latency
        }
        payload = {
            "mode": mode,
            "phase": pipeline_state["phase"],
            "progress": pipeline_state["progress"],
            "metrics": _to_serializable(pipeline_state["metrics"]),
            "latency": _to_serializable(latency_summary),
            "band_power": _to_serializable(pipeline_state["chart_data"]["band_power"]),
            "classification": _to_serializable(pipeline_state["chart_data"]["classification"]),
            "saved_at": datetime.now().isoformat(timespec="seconds"),
            "stopped": stopped,
        }
    try:
        LAST_RUN_PATH.parent.mkdir(parents=True, exist_ok=True)
        LAST_RUN_PATH.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    except Exception as exc:
        print(f"[dashboard] Could not persist last run: {exc}")


def _to_serializable(obj):
    """Recursively convert numpy types to JSON-serializable Python types."""
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        v = float(obj)
        if not np.isfinite(v):
            return 0.0
        return v
    if isinstance(obj, (np.bool_,)):
        return bool(obj)
    if isinstance(obj, dict):
        return {k: _to_serializable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_to_serializable(v) for v in obj]
    return obj


def emit_update(event, data):
    payload = _to_serializable(data)
    _sync_pipeline_state(event, payload)
    socketio.emit(event, payload)


def normalize_per_trial(data):
    out = np.zeros_like(data)
    for i in range(data.shape[0]):
        std = np.std(data[i])
        if std > 1e-10:
            out[i] = data[i] / std
        else:
            out[i] = data[i]
    return out


def fig_to_base64(fig):
    buf = io.BytesIO()
    fig.savefig(buf, format="png", bbox_inches="tight", dpi=100)
    buf.seek(0)
    b64 = base64.b64encode(buf.read()).decode("utf-8")
    plt.close(fig)
    return b64


def run_pipeline_thread(config, mode):
    stopped = False
    try:
        pipeline_stop_event.clear()
        _reset_pipeline_state(mode)
        emit_update("pipeline_status", {"running": True, "mode": mode,
                                        "phase": "Starting...", "progress": 0})

        if mode == "offline":
            _run_offline(config)
        elif mode == "dataset":
            _run_dataset(config)
        elif mode == "synthetic_stream":
            _run_synthetic_stream(config)
        else:
            raise ValueError(f"Unknown pipeline mode: {mode}")

    except PipelineStopped:
        stopped = True
        emit_update("pipeline_status", {"running": False, "phase": "Stopped by user"})
    except Exception as e:
        traceback.print_exc()
        emit_update("pipeline_error", {"error": str(e)})
    finally:
        with lock:
            pipeline_state["running"] = False
            pipeline_state["phase"] = "Stopped by user" if stopped else (
                "Failed" if pipeline_state["phase"] != "Pipeline Complete!" else "Complete"
            )
        emit_update("pipeline_status", {
            "running": False,
            "phase": pipeline_state["phase"],
            "progress": 100 if not stopped else pipeline_state["progress"],
        })
        emit_update("pipeline_complete", {"mode": mode, "stopped": stopped})
        if not stopped:
            _save_last_run(mode, stopped=False)


def _run_offline(config):
    # Phase 1: Generate Data
    emit_update("pipeline_status", {"phase": "Phase 1: Generating synthetic EEG data...", "progress": 5})
    labels = np.random.RandomState(42).randint(0, 2, size=200)
    clean_data = generate_eeg_trials(
        n_trials=200, n_channels=config.n_channels,
        n_samples=config.epoch_samples, sfreq=config.sfreq, labels=labels
    )
    noisy_data = inject_noise(clean_data, noise_type="all",
                              snr_db=config.noise_snr_db, sfreq=config.sfreq)

    n_train = int(0.8 * len(clean_data))
    train_clean, test_clean = clean_data[:n_train], clean_data[n_train:]
    train_noisy, test_noisy = noisy_data[:n_train], noisy_data[n_train:]
    train_labels, test_labels = labels[:n_train], labels[n_train:]

    sample_data = {
        "noisy": test_noisy[0].tolist(),
        "clean": test_clean[0].tolist(),
        "channels": test_noisy.shape[1],
        "samples": test_noisy.shape[2],
        "sfreq": config.sfreq,
    }
    emit_update("eeg_initial", sample_data)
    emit_update("pipeline_status", {"phase": "Phase 1: Data generated", "progress": 15})

    # Phase 2: Preprocessing
    emit_update("pipeline_status", {"phase": "Phase 2: Baseline preprocessing...", "progress": 20})

    def preprocess(data):
        out = apply_bandpass(data, config.l_freq, config.h_freq, config.sfreq)
        out = apply_notch(out, config.notch_freq, config.sfreq)
        return out

    train_pre = preprocess(train_noisy)
    test_pre = preprocess(test_noisy)
    emit_update("pipeline_status", {"phase": "Phase 2: Preprocessing complete", "progress": 30})

    # Phase 3: Adaptive Filtering
    emit_update("pipeline_status", {"phase": "Phase 3: LMS adaptive filtering...", "progress": 35})
    adapt_filter = AdaptiveFilter(
        n_channels=config.n_channels, method=config.filter_type,
        filter_length=config.lms_length, mu=config.lms_mu
    )

    train_norm = normalize_per_trial(train_pre)
    test_norm = normalize_per_trial(test_pre)

    train_adapted = np.zeros_like(train_norm)
    for i in range(train_norm.shape[0]):
        _check_stop()
        train_adapted[i] = adapt_filter.filter_signal(train_norm[i])
        if i % 20 == 0:
            emit_update("filter_progress", {"trial": i, "total": train_norm.shape[0], "stage": "train"})

    adapt_filter.reset()
    test_adapted = np.zeros_like(test_norm)
    for i in range(test_norm.shape[0]):
        _check_stop()
        test_adapted[i] = adapt_filter.filter_signal(test_norm[i])

    train_adapted = np.nan_to_num(train_adapted, nan=0.0)
    test_adapted = np.nan_to_num(test_adapted, nan=0.0)
    emit_update("pipeline_status", {"phase": "Phase 3: Adaptive filtering complete", "progress": 45})

    # Phase 4: AI Denoising
    emit_update("pipeline_status", {"phase": "Phase 4: Training DAE neural network...", "progress": 50})

    losses = []
    dae_model, full_losses = train_dae_stream(config, train_clean, config.noise_snr_db, emit_update, losses)
    denoiser = OnlineDenoiser(dae_model)

    train_denoised = np.nan_to_num(denoiser.denoise_batch(train_adapted), nan=0.0)
    test_denoised = np.nan_to_num(denoiser.denoise_batch(test_adapted), nan=0.0)
    emit_update("pipeline_status", {"phase": "Phase 4: DAE training complete", "progress": 65})

    with lock:
        pipeline_state["chart_data"]["loss_curve"] = full_losses

    # Phase 5: Classification
    emit_update("pipeline_status", {"phase": "Phase 5: CSP + SVM classification...", "progress": 70})
    n_comp = min(config.csp_n_components, train_denoised.shape[1] // 2)
    train_features, csp = extract_csp_features(train_denoised, train_labels, n_comp)
    test_features = csp.transform(test_denoised)

    train_features_clean, csp_clean = extract_csp_features(train_clean, train_labels, n_comp)
    test_features_clean = csp_clean.transform(test_clean)

    classifier = EEGClassifier(method="svm", kernel=config.svm_kernel)
    results_denoised = classifier.train(train_features, train_labels)

    classifier_clean = EEGClassifier(method="svm", kernel=config.svm_kernel)
    results_clean = classifier_clean.train(train_features_clean, train_labels)

    y_pred = classifier.predict(test_features)
    cm = _compute_confusion_matrix(test_labels, y_pred)
    emit_update("confusion_matrix", {"matrix": cm, "labels": ["Class 0", "Class 1"]})

    y_scores = classifier.predict_proba(test_features)
    roc_data = _compute_roc(test_labels, y_scores)
    emit_update("roc_curve", roc_data)

    with lock:
        pipeline_state["chart_data"]["classification"] = {
            "train_acc": results_denoised["train_accuracy"],
            "cv_acc": results_denoised["cv_mean"],
        }
        pipeline_state["chart_data"]["confusion_matrix"] = cm

    emit_update("pipeline_status", {"phase": "Phase 5: Classification complete", "progress": 80})

    # Band power analysis
    bp = _compute_band_power(test_noisy, test_denoised, test_clean, config.sfreq)
    emit_update("band_power", bp)

    with lock:
        pipeline_state["chart_data"]["band_power"] = bp

    # Phase 6: Self-learning
    emit_update("pipeline_status", {"phase": "Phase 6: Online adaptation...", "progress": 85})
    engine = OnlineAdaptationEngine(
        denoiser=denoiser, classifier=classifier,
        confidence_threshold=0.7, adaptation_interval=5,
        online_lr=config.online_lr, mini_batch_size=config.mini_batch_size
    )

    adapt_events = []
    for i in range(min(50, test_adapted.shape[0])):
        _check_stop()
        result = engine.process_epoch(
            test_denoised[i], features=test_features[i:i+1],
            clean_target=test_clean[i]
        )
        adapt_events.append({
            "epoch": i + 1,
            "adapted": result["adapted"],
            "confidence": 1.0 if not result.get("low_confidence", False) else 0.5,
            "shift": result.get("shift_detected", False),
        })
        if i % 10 == 0:
            emit_update("adaptation_progress", {"epoch": i, "total": min(50, test_adapted.shape[0])})

    with lock:
        pipeline_state["chart_data"]["adaptation_events"] = adapt_events

    # Evaluation
    emit_update("pipeline_status", {"phase": "Phase 6: Evaluation...", "progress": 90})
    metrics = evaluate_pipeline(
        test_adapted, test_denoised, test_clean,
        classifier=classifier, features=test_features, labels=test_labels
    )
    lat = measure_latency(denoiser.denoise_epoch, test_denoised[0], n_runs=20)

    # SNR history
    snr_before = metrics.get("avg_snr_before", 0)
    snr_after = metrics.get("avg_snr_after", 0)
    acc = metrics.get("classification_accuracy", 0)

    with lock:
        pipeline_state["metrics"] = {
            "snr_before": float(snr_before) if np.isfinite(snr_before) else 0,
            "snr_after": float(snr_after) if np.isfinite(snr_after) else 0,
            "mse_noisy": float(metrics.get("mse_noisy", 0)),
            "mse_denoised": float(metrics.get("mse_denoised", 0)),
            "accuracy": float(acc),
        }
        pipeline_state["chart_data"]["latency"] = _to_serializable(lat)

    # Send denoised EEG for live chart
    denoised_sample = {
        "denoised": test_denoised[0].tolist(),
        "adapted": test_adapted[0].tolist(),
    }
    emit_update("eeg_denoised", denoised_sample)

    emit_update("pipeline_metrics", pipeline_state["metrics"])
    emit_update("latency", lat)
    emit_update("pipeline_status", {"phase": "Pipeline Complete!", "progress": 100})


def _run_dataset(config):
    dataset_name = getattr(config, "dataset_name", None) or "physionet"
    subjects = getattr(config, "dataset_subjects", None) or [1, 2, 3]
    if dataset_name == "all":
        dataset_name = "physionet"
        emit_update("uda_log", {
            "line": "Live-pipeline mode supports one dataset at a time; "
                    "using PhysioNet. Use the UDA tab to run every dataset."
        })

    emit_update("pipeline_status", {
        "phase": f"Loading {dataset_name} dataset (subjects {subjects})...",
        "progress": 5,
    })

    from data_pipeline import fetch_eeg_dataset
    X, y, meta = fetch_eeg_dataset(dataset_name=dataset_name, subjects=subjects)

    if X.shape[0] == 0:
        emit_update("pipeline_error", {"error": "No trials loaded from dataset"})
        return

    config.n_channels = X.shape[1]
    config.sfreq = meta["sfreq"]
    config.notch_freq = 60.0 if meta["sfreq"] > 125 else meta["sfreq"] / 2.0 - 1.0

    emit_update("dataset_loaded", {
        "dataset": dataset_name,
        "n_trials": X.shape[0], "n_channels": X.shape[1],
        "n_samples": X.shape[2], "sfreq": meta["sfreq"],
        "labels": np.unique(y).tolist(),
    })
    emit_update("pipeline_status", {"phase": f"Dataset loaded: {X.shape[0]} trials", "progress": 15})

    unique_labels = np.unique(y)
    label_map = {lbl: i for i, lbl in enumerate(unique_labels)}
    y_int = np.array([label_map[lbl] for lbl in y])

    from sklearn.model_selection import train_test_split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y_int, test_size=0.2, random_state=42, stratify=y_int
    )

    # Send raw data sample
    sample_data = {
        "noisy": X_test[0].tolist(),
        "clean": X_test[0].tolist(),
        "channels": X_test.shape[1],
        "samples": X_test.shape[2],
        "sfreq": config.sfreq,
    }
    emit_update("eeg_initial", sample_data)

    # Preprocess
    emit_update("pipeline_status", {"phase": "Preprocessing...", "progress": 20})

    def preprocess(data):
        out = apply_bandpass(data, config.l_freq, config.h_freq, config.sfreq)
        out = apply_notch(out, config.notch_freq, config.sfreq)
        return out

    X_train_pre = np.nan_to_num(preprocess(X_train), nan=0.0)
    X_test_pre = np.nan_to_num(preprocess(X_test), nan=0.0)

    # Adaptive Filter
    emit_update("pipeline_status", {"phase": "LMS Adaptive Filter...", "progress": 30})
    adapt_filter = AdaptiveFilter(
        n_channels=config.n_channels, method=config.filter_type,
        filter_length=config.lms_length, mu=config.lms_mu
    )

    X_train_norm = normalize_per_trial(X_train_pre)
    X_test_norm = normalize_per_trial(X_test_pre)

    X_train_adapted = np.zeros_like(X_train_norm)
    for i in range(X_train_norm.shape[0]):
        _check_stop()
        X_train_adapted[i] = adapt_filter.filter_signal(X_train_norm[i])
    adapt_filter.reset()
    X_test_adapted = np.zeros_like(X_test_norm)
    for i in range(X_test_norm.shape[0]):
        _check_stop()
        X_test_adapted[i] = adapt_filter.filter_signal(X_test_norm[i])

    X_train_adapted = np.nan_to_num(X_train_adapted, nan=0.0)
    X_test_adapted = np.nan_to_num(X_test_adapted, nan=0.0)

    # DAE Training
    emit_update("pipeline_status", {"phase": "Training DAE...", "progress": 45})
    losses = []
    dae_model, full_losses = train_dae_stream(config, X_train_adapted, config.noise_snr_db, emit_update, losses)
    denoiser = OnlineDenoiser(dae_model)

    X_train_denoised = np.nan_to_num(denoiser.denoise_batch(X_train_adapted), nan=0.0)
    X_test_denoised = np.nan_to_num(denoiser.denoise_batch(X_test_adapted), nan=0.0)

    with lock:
        pipeline_state["chart_data"]["loss_curve"] = full_losses

    # Classification
    emit_update("pipeline_status", {"phase": "CSP + SVM Classification...", "progress": 65})
    n_classes = len(np.unique(y_train))
    n_comp = min(config.csp_n_components, X_train_denoised.shape[1] // 2)
    if n_comp < 1:
        n_comp = 1

    train_features, csp = extract_csp_features(X_train_denoised, y_train, n_comp)
    test_features = csp.transform(X_test_denoised)

    classifier = EEGClassifier(method="svm", kernel=config.svm_kernel)
    results = classifier.train(train_features, y_train)

    y_pred = classifier.predict(test_features)
    cm = _compute_confusion_matrix(y_test, y_pred)
    emit_update("confusion_matrix", {"matrix": cm, "labels": ["Class 0", "Class 1"]})

    y_scores = classifier.predict_proba(test_features)
    roc_data = _compute_roc(y_test, y_scores)
    emit_update("roc_curve", roc_data)

    bp = _compute_band_power(X_test_pre, X_test_denoised, X_test_adapted, config.sfreq)
    emit_update("band_power", bp)

    with lock:
        pipeline_state["chart_data"]["band_power"] = bp
        pipeline_state["chart_data"]["classification"] = {
            "train_acc": results["train_accuracy"],
            "cv_acc": results["cv_mean"],
        }

    # Self-learning
    emit_update("pipeline_status", {"phase": "Online Adaptation...", "progress": 75})
    engine = OnlineAdaptationEngine(
        denoiser=denoiser, classifier=classifier,
        confidence_threshold=0.7, adaptation_interval=5,
        online_lr=config.online_lr, mini_batch_size=config.mini_batch_size
    )

    adapt_events = []
    for i in range(min(50, X_test_denoised.shape[0])):
        _check_stop()
        result = engine.process_epoch(
            X_test_denoised[i], features=test_features[i:i+1],
            clean_target=X_test_adapted[i]
        )
        adapt_events.append({
            "epoch": i + 1,
            "adapted": result["adapted"],
            "confidence": 1.0 if not result.get("low_confidence", False) else 0.5,
        })

    with lock:
        pipeline_state["chart_data"]["adaptation_events"] = adapt_events

    # Evaluation
    emit_update("pipeline_status", {"phase": "Evaluation...", "progress": 90})
    metrics = evaluate_pipeline(
        X_test_adapted, X_test_denoised, X_test_adapted,
        classifier=classifier, features=test_features, labels=y_test
    )
    lat = measure_latency(denoiser.denoise_epoch, X_test_denoised[0], n_runs=20)

    denoised_sample = {"denoised": X_test_denoised[0].tolist(), "adapted": X_test_adapted[0].tolist()}
    emit_update("eeg_denoised", denoised_sample)

    with lock:
        snr_b = metrics.get("avg_snr_before", 0)
        snr_a = metrics.get("avg_snr_after", 0)
        acc = metrics.get("classification_accuracy", 0)
        pipeline_state["metrics"] = {
            "snr_before": float(snr_b) if np.isfinite(snr_b) else 0,
            "snr_after": float(snr_a) if np.isfinite(snr_a) else 0,
            "mse_noisy": float(metrics.get("mse_noisy", 0)),
            "mse_denoised": float(metrics.get("mse_denoised", 0)),
            "accuracy": float(acc),
        }
        pipeline_state["chart_data"]["latency"] = _to_serializable(lat)

    emit_update("pipeline_metrics", pipeline_state["metrics"])
    emit_update("latency", lat)
    emit_update("pipeline_status", {"phase": "Pipeline Complete!", "progress": 100})


def _run_synthetic_stream(config):
    """Stream synthetic EEG data in real-time (simulates live BCI)."""
    emit_update("pipeline_status", {"phase": "Starting real-time stream...", "progress": 5})

    data = generate_eeg_trials(
        n_trials=50, n_channels=config.n_channels,
        n_samples=config.epoch_samples, sfreq=config.sfreq
    )
    noisy = inject_noise(data, noise_type="all", snr_db=config.noise_snr_db, sfreq=config.sfreq)
    labels = np.random.randint(0, 2, size=data.shape[0])

    emit_update("pipeline_status", {"phase": "Streaming EEG...", "progress": 15})

    adapt_filter = AdaptiveFilter(
        n_channels=config.n_channels, method=config.filter_type,
        filter_length=config.lms_length, mu=config.lms_mu
    )

    def preprocess(d):
        out = apply_bandpass(d, config.l_freq, config.h_freq, config.sfreq)
        out = apply_notch(out, config.notch_freq, config.sfreq)
        return out

    n_train = 40
    train_data = preprocess(noisy[:n_train])
    train_norm = normalize_per_trial(train_data)
    train_adapted = np.zeros_like(train_norm)
    for i in range(train_norm.shape[0]):
        train_adapted[i] = adapt_filter.filter_signal(train_norm[i])
    train_adapted = np.nan_to_num(train_adapted, nan=0.0)

    dae_model, full_losses = train_dae_stream(config, data[:n_train], config.noise_snr_db, emit_update, [])
    denoiser = OnlineDenoiser(dae_model)
    train_denoised = np.nan_to_num(denoiser.denoise_batch(train_adapted), nan=0.0)

    n_comp = min(config.csp_n_components, train_denoised.shape[1] // 2)
    if n_comp < 1:
        n_comp = 1
    train_features, csp = extract_csp_features(train_denoised, labels[:n_train], n_comp)

    classifier = EEGClassifier(method="svm", kernel=config.svm_kernel)
    classifier.train(train_features, labels[:n_train])

    adapt_filter.reset()

    with lock:
        pipeline_state["chart_data"]["loss_curve"] = full_losses

    emit_update("pipeline_status", {"phase": "Streaming live data...", "progress": 60})

    for trial_idx in range(n_train, min(n_train + 10, data.shape[0])):
        _check_stop()
        test_raw = noisy[trial_idx:trial_idx + 1]
        test_pre = preprocess(test_raw)
        test_norm = normalize_per_trial(test_pre)
        test_adapted = adapt_filter.filter_signal(test_norm[0])
        test_adapted = np.nan_to_num(test_adapted, nan=0.0)
        test_denoised = denoiser.denoise_epoch(test_adapted)
        test_denoised = np.nan_to_num(test_denoised, nan=0.0)

        emit_update("stream_trial", {
            "trial": trial_idx - n_train + 1,
            "noisy": test_raw[0].tolist(),
            "adapted": test_adapted.tolist(),
            "denoised": test_denoised.tolist(),
            "clean": data[trial_idx].tolist(),
            "true_label": int(labels[trial_idx]),
        })

        test_feat = csp.transform(test_denoised.reshape(1, *test_denoised.shape))
        pred = classifier.predict(test_feat)
        proba = classifier.predict_proba(test_feat)

        emit_update("stream_prediction", {
            "predicted": int(pred[0]),
            "true_label": int(labels[trial_idx]),
            "confidence": float(np.max(proba)),
            "probabilities": proba[0].tolist(),
        })

        progress = 60 + int(40 * (trial_idx - n_train + 1) / 10)
        emit_update("pipeline_status", {"phase": f"Streaming trial {trial_idx - n_train + 1}/10...", "progress": min(progress, 99)})

        socketio.sleep(0.3)

    emit_update("pipeline_status", {"phase": "Stream complete!", "progress": 100})


def train_dae_stream(config, clean_data, noise_level_db, emit_fn, loss_collector):
    import torch
    from torch.utils.data import DataLoader
    from ai_denoising.trainer import DenoisingDataset, create_training_data
    from ai_denoising.model import DenoisingAutoencoder
    from utils import get_device

    device = get_device()
    noisy_data, target_data = create_training_data(clean_data, noise_level_db, config.sfreq)
    dataset = DenoisingDataset(target_data, noisy_data)
    dataloader = DataLoader(dataset, batch_size=config.batch_size, shuffle=True)

    n_channels = clean_data.shape[1]
    model = DenoisingAutoencoder(
        n_channels=n_channels, n_samples=clean_data.shape[2], latent_dim=config.latent_dim
    ).to(device)

    optimizer = torch.optim.Adam(model.parameters(), lr=config.lr)
    criterion = torch.nn.MSELoss()

    model.train()
    losses = []

    for epoch in range(config.epochs):
        _check_stop()
        epoch_loss = 0.0
        for batch_noisy, batch_clean in dataloader:
            batch_noisy = batch_noisy.to(device)
            batch_clean = batch_clean.to(device)
            optimizer.zero_grad()
            reconstructed = model(batch_noisy)
            loss = criterion(reconstructed, batch_clean)
            loss.backward()
            optimizer.step()
            epoch_loss += loss.item() * batch_noisy.shape[0]

        avg_loss = epoch_loss / len(dataset)
        losses.append(avg_loss)

        if (epoch + 1) % 5 == 0 or epoch == 0:
            emit_fn("training_progress", {
                "epoch": epoch + 1,
                "total_epochs": config.epochs,
                "loss": avg_loss,
                "losses": losses.copy(),
            })

    model.eval()
    if loss_collector is not None:
        loss_collector.extend(losses)
    return model, losses


def _compute_confusion_matrix(y_true, y_pred):
    from sklearn.metrics import confusion_matrix
    cm = confusion_matrix(y_true, y_pred)
    return cm.tolist()


def _compute_roc(y_true, y_scores):
    from sklearn.metrics import roc_curve, auc
    if y_scores.ndim > 1 and y_scores.shape[1] >= 2:
        y_score = y_scores[:, 1]
    else:
        y_score = y_scores.ravel()
    fpr, tpr, _ = roc_curve(y_true, y_score)
    roc_auc = auc(fpr, tpr)
    return {"fpr": fpr.tolist(), "tpr": tpr.tolist(), "auc": float(roc_auc)}


def _compute_band_power(X_noisy, X_denoised, X_clean, sfreq):
    f, p_noisy = welch(X_noisy[0, 0], fs=sfreq, nperseg=min(256, X_noisy.shape[2]))
    _, p_denoised = welch(X_denoised[0, 0], fs=sfreq, nperseg=min(256, X_denoised.shape[2]))
    _, p_clean = welch(X_clean[0, 0], fs=sfreq, nperseg=min(256, X_clean.shape[2]))

    freq_bands = {"delta": (0.5, 4), "theta": (4, 8), "alpha": (8, 13),
                  "beta": (13, 30), "gamma": (30, 50)}

    result = {}
    for name, (lo, hi) in freq_bands.items():
        idx = np.logical_and(f >= lo, f <= hi)
        _trapz = np.trapezoid if hasattr(np, "trapezoid") else np.trapz
        result[name] = {
            "noisy": float(_trapz(p_noisy[idx], f[idx])),
            "denoised": float(_trapz(p_denoised[idx], f[idx])),
            "clean": float(_trapz(p_clean[idx], f[idx])),
        }

    return result


@app.route("/")
def index():
    return send_from_directory(STATIC_DIR, "index.html")


@app.route("/static/<path:path>")
def serve_static(path):
    return send_from_directory(STATIC_DIR, path)


@app.route("/api/datasets")
def api_datasets():
    return jsonify({"datasets": list(ALL_DATASETS)})


@app.route("/api/datasets/cache")
def api_datasets_cache():
    from dataset_status import cache_root, dataset_status
    return jsonify(_to_serializable({
        "cache_root": str(cache_root()),
        "datasets": dataset_status(),
    }))


@app.route("/api/datasets/prepare", methods=["POST"])
def api_datasets_prepare():
    """Pre-download selected MOABB datasets into the local MNE_DATA cache."""
    payload = request.get_json(silent=True) or {}
    keys = payload.get("datasets")
    if not isinstance(keys, list) or not keys or any(k not in DATASETS for k in keys):
        return jsonify({"error": "Select one or more valid MOABB dataset keys"}), 400
    cmd = [sys.executable, "-m", "dashboard.download_datasets", "--datasets", *keys]
    raw_subjects = payload.get("subjects")
    if raw_subjects:
        try:
            subjects = _parse_int_list(raw_subjects, [], low=1, high=200)
        except ValueError as exc:
            return jsonify({"error": str(exc)}), 400
        if subjects:
            cmd += ["--subjects", *(str(s) for s in subjects)]
    result, status = _launch_command(
        cmd, "Download datasets: " + ", ".join(keys),
        "module:dashboard.download_datasets",
    )
    return jsonify(result), status


@app.route("/api/status")
def api_status():
    data = _to_serializable(dict(pipeline_state))
    data["last_run"] = _load_last_run()
    return jsonify(data)


@socketio.on("connect")
def handle_connect():
    print("[WS] Client connected")
    emit("connected", {"status": "ok"})


@socketio.on("disconnect")
def handle_disconnect():
    print("[WS] Client disconnected")


def _parse_int_list(raw, default, low=1, high=200):
    parts = raw.replace(",", " ").split() if isinstance(raw, str) else list(raw or [])
    try:
        values = [int(v) for v in parts]
    except (TypeError, ValueError) as exc:
        raise ValueError(f"Expected integer IDs, got {raw!r}") from exc
    if not values:
        return list(default)
    if any(v < low or v > high for v in values):
        raise ValueError(f"Subject IDs must be in [{low}, {high}]")
    return values


def _build_pipeline_config(data):
    """Validate UI parameters before starting a real pipeline thread."""
    mode = str(data.get("mode", "offline"))
    if mode not in ("offline", "dataset", "synthetic_stream"):
        raise ValueError(f"Unknown pipeline mode: {mode}")

    def _number(key, default, low, high, cast):
        try:
            value = cast(data.get(key, default))
        except (TypeError, ValueError) as exc:
            raise ValueError(f"Invalid {key}: {data.get(key)!r}") from exc
        if value < low or value > high:
            raise ValueError(f"{key} must be in [{low}, {high}]")
        return value

    channels = _number("channels", 64, 1, 256, int)
    sfreq = _number("sfreq", 250, 50, 2000, int)
    snr = _number("snr", -5.0, -40.0, 20.0, float)
    epochs = _number("epochs", 30, 1, 200, int)
    batch_size = _number("batch_size", 64, 1, 512, int)
    filter_type = str(data.get("filter", "lms"))
    if filter_type not in ("lms", "rls"):
        raise ValueError("filter must be 'lms' or 'rls'")
    classifier = str(data.get("classifier", "auto"))
    if classifier not in ("svm", "lda", "auto"):
        raise ValueError("classifier must be 'svm', 'lda' or 'auto'")
    dataset_name = str(data.get("dataset", "physionet"))
    if dataset_name not in ALL_DATASETS:
        raise ValueError(f"Unknown dataset: {dataset_name}")
    subject_list = _parse_int_list(data.get("subjects", "1 2 3"), [1, 2, 3])

    return PipelineConfig(
        n_channels=channels,
        sfreq=sfreq,
        noise_snr_db=snr,
        epochs=epochs,
        batch_size=batch_size,
        filter_type=filter_type,
        classifier=classifier,
        dataset_name=dataset_name,
        dataset_subjects=subject_list,
    ), mode


def start_pipeline_from_payload(data):
    """Shared launcher for both WebSocket and REST endpoints."""
    with lock:
        if pipeline_state["running"]:
            return None, "Pipeline already running"
    try:
        config, mode = _build_pipeline_config(data or {})
    except ValueError as exc:
        return None, str(exc)
    t = threading.Thread(target=run_pipeline_thread, args=(config, mode), daemon=True)
    t.start()
    return {"started": True, "mode": mode, "dataset": config.dataset_name,
            "epochs": config.epochs, "channels": config.n_channels}, None


def stop_pipeline():
    with lock:
        running = bool(pipeline_state["running"])
    if running:
        pipeline_stop_event.set()
    return {"stopped": running}


@socketio.on("start_pipeline")
def handle_start_pipeline(data):
    payload, error = start_pipeline_from_payload(data)
    if error:
        emit("pipeline_error", {"error": error})
    else:
        emit("pipeline_status", {"running": True, "mode": payload["mode"],
                                 "phase": "Starting...", "progress": 0})


@socketio.on("stop_pipeline")
def handle_stop_pipeline():
    result = stop_pipeline()
    if result["stopped"]:
        emit_update("pipeline_status", {"running": True, "phase": "Stopping..."})


@app.route("/api/pipeline/start", methods=["POST"])
def api_pipeline_start():
    payload, error = start_pipeline_from_payload(request.get_json(silent=True))
    if error:
        return jsonify({"error": error}), 409 if "already running" in error else 400
    return jsonify(payload)


@app.route("/api/pipeline/stop", methods=["POST"])
def api_pipeline_stop():
    return jsonify(stop_pipeline())


# ---------------------------------------------------------------------------
# UDA results browser + experiment runner
# ---------------------------------------------------------------------------
def _uda_run_dir(name):
    """Resolve a run folder safely (no path traversal)."""
    if not name or Path(name).name != name or not re.fullmatch(r"run_[A-Za-z0-9_\-]+", name):
        return None
    path = UDA_RESULTS_DIR / name
    return path if path.is_dir() else None


def _read_csv_records(path):
    try:
        import pandas as pd
        return _to_serializable(pd.read_csv(path).to_dict(orient="records"))
    except Exception:
        return []


def _config_of(run_dir):
    try:
        with open(run_dir / "config.json", "r", encoding="utf-8") as fh:
            return json.load(fh)
    except Exception:
        return {}


def list_uda_runs():
    """Summarise every results_uda/run_* folder for the dashboard."""
    if not UDA_RESULTS_DIR.exists():
        return []
    runs = []
    for path in sorted(UDA_RESULTS_DIR.iterdir(), reverse=True):
        if not path.is_dir() or not path.name.startswith("run_"):
            continue
        cfg = _config_of(path)
        summary = _read_csv_records(path / "summary.csv")
        best_accuracy = None
        if summary:
            values = [r.get("accuracy_mean") for r in summary
                      if isinstance(r.get("accuracy_mean"), (int, float))]
            best_accuracy = max(values) if values else None
        runs.append({
            "name": path.name,
            "timestamp": path.name.replace("run_", "", 1),
            "dataset": cfg.get("dataset_name") or path.name.split("_")[-1],
            "mode": cfg.get("mode", ""),
            "methods": cfg.get("methods", []),
            "proportions": cfg.get("target_proportions", []),
            "n_subjects": cfg.get("synthetic_subjects") if cfg.get("mode") == "synthetic"
                          else len(cfg.get("subjects", [])),
            "n_summary_rows": len(summary),
            "best_accuracy": best_accuracy,
            "figures": sorted(p.name for p in path.glob("fig*.png")),
            "excel": sorted(p.name for p in path.glob("*.xlsx")),
        })
    return runs


def load_uda_run(name):
    run_dir = _uda_run_dir(name)
    if run_dir is None:
        return None
    tables = {
        "summary": _read_csv_records(run_dir / "summary.csv"),
        "subject_level": _read_csv_records(run_dir / "subject_level.csv"),
        "alignment": _read_csv_records(run_dir / "alignment.csv"),
        "statistics": _read_csv_records(run_dir / "statistics.csv"),
    }
    return {
        "name": run_dir.name,
        "config": _config_of(run_dir),
        "tables": tables,
        "figures": sorted(p.name for p in run_dir.glob("fig*.png")),
        "excel": sorted(p.name for p in run_dir.glob("*.xlsx")),
        "combined_excel": sorted(p.name for p in UDA_RESULTS_DIR.glob(
            "results_uda_summary_*.xlsx"
        )) if UDA_RESULTS_DIR.exists() else [],
    }


def _append_uda_log(line):
    with uda_lock:
        uda_state["logs"].append({"line": line.rstrip()})
        uda_state["logs"] = uda_state["logs"][-800:]
    emit_update("uda_log", {"line": line.rstrip()})


def _stream_uda_process(proc, dataset):
    try:
        for line in iter(proc.stdout.readline, ""):
            if line:
                _append_uda_log(line)
        returncode = proc.wait()
    except Exception as exc:
        _append_uda_log(f"[dashboard] Failed to read process output: {exc}")
        returncode = -1
    finally:
        with uda_lock:
            uda_state["running"] = False
            uda_state["returncode"] = returncode
            uda_state["process"] = None
        emit_update("uda_status", {
            "running": False, "returncode": returncode, "dataset": dataset
        })
        emit_update("uda_complete", {
            "dataset": dataset,
            "returncode": returncode,
            "success": returncode == 0,
        })


@app.route("/api/uda/runs")
def api_uda_runs():
    return jsonify(_to_serializable({"runs": list_uda_runs()}))


@app.route("/api/uda/run/<name>")
def api_uda_run(name):
    payload = load_uda_run(name)
    if payload is None:
        abort(404)
    return jsonify(payload)


@app.route("/api/uda/figure/<name>/<filename>")
def api_uda_figure(name, filename):
    run_dir = _uda_run_dir(name)
    if run_dir is None or not re.fullmatch(r"fig[0-9A-Za-z_\-]+\.png", filename):
        abort(404)
    return send_from_directory(str(run_dir), filename)


@app.route("/api/uda/status")
def api_uda_status():
    with uda_lock:
        data = dict(uda_state)
        data["process"] = None
    return jsonify(_to_serializable(data))


@app.route("/api/uda/run", methods=["POST"])
def api_uda_start():
    with uda_lock:
        if uda_state["running"]:
            return jsonify({"error": "A UDA run is already in progress"}), 409

    payload = request.get_json(silent=True) or {}
    mode = payload.get("mode", "dataset")
    if mode not in ("synthetic", "dataset"):
        return jsonify({"error": f"Unknown mode: {mode}"}), 400

    dataset = str(payload.get("dataset", "bci2a"))
    if mode == "dataset" and dataset not in ALL_DATASETS:
        return jsonify({"error": f"Unknown dataset: {dataset}"}), 400

    def _numbers(key, cast):
        raw = payload.get(key, "")
        if isinstance(raw, list):
            return [cast(v) for v in raw]
        return [cast(v) for v in str(raw).replace(",", " ").split() if str(v).strip()]

    def _choice(key, allowed, default):
        value = str(payload.get(key, default))
        if value not in allowed:
            raise ValueError(f"{key} must be one of {sorted(allowed)}")
        return value

    def _bounded(key, default, low, high, cast):
        try:
            value = cast(payload.get(key, default))
        except (TypeError, ValueError) as exc:
            raise ValueError(f"Invalid {key}: {payload.get(key)!r}") from exc
        if not np.isfinite(value) or value < low or value > high:
            raise ValueError(f"{key} must be in [{low}, {high}]")
        return value

    try:
        subjects = _numbers("subjects", int) or [1, 2, 3]
        if any(s < 1 or s > 200 for s in subjects):
            raise ValueError("Subject IDs must be in [1, 200]")
        proportions = _numbers("proportions", float) or [1.0]
        epochs = int(_bounded("epochs", 60, 1, 200, float))
        lambda_coral = _bounded("lambda_coral", 1000.0, 0.0, 1e6, float)
        lambda_mmd = _bounded("lambda_mmd", 1.0, 0.0, 1e4, float)
        lambda_dann = _bounded("lambda_dann", 1.0, 0.0, 1e4, float)
        seed = int(_bounded("seed", 42, 0, 2**31 - 1, float))
        scaler_fit = _choice("scaler_fit", ("source_only", "source_plus_target_adapt"), "source_only")
        feature_kind = _choice("feature_kind", ("fbcsp", "logpower", "riemann_tangent"), "fbcsp")
        target_split = _choice("target_split", ("stratified", "chronological"), "stratified")
    except ValueError as exc:
        return jsonify({"error": f"Invalid parameter: {exc}"}), 400

    if not proportions or any(p <= 0 or p > 1 for p in proportions):
        return jsonify({"error": "Proportions must be numbers in (0, 1]"}), 400

    cmd = [
        sys.executable, "-m", "uda_cross_subject.run_uda",
        "--mode", mode,
        "--output-dir", str(UDA_RESULTS_DIR),
        "--epochs", str(epochs),
        "--lambda-coral", str(lambda_coral),
        "--lambda-mmd", str(lambda_mmd),
        "--lambda-dann", str(lambda_dann),
        "--scaler-fit", scaler_fit,
        "--feature-kind", feature_kind,
        "--target-split", target_split,
        "--seed", str(seed),
        "--proportions", *(str(p) for p in proportions),
    ]
    if mode == "dataset":
        cmd += ["--dataset", dataset, "--subjects", *(str(s) for s in subjects)]

    with uda_lock:
        uda_state["running"] = True
        uda_state["logs"] = []
        uda_state["returncode"] = None
        uda_state["dataset"] = dataset
        uda_state["command"] = cmd
        uda_state["started_at"] = datetime.now().isoformat(timespec="seconds")
    _append_uda_log("[dashboard] " + " ".join(cmd))

    try:
        proc = subprocess.Popen(
            cmd,
            cwd=REPO_ROOT,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
            errors="replace",
            bufsize=1,
        )
    except Exception as exc:
        with uda_lock:
            uda_state["running"] = False
        return jsonify({"error": f"Could not start UDA process: {exc}"}), 500

    with uda_lock:
        uda_state["process"] = proc
    threading.Thread(
        target=_stream_uda_process, args=(proc, dataset), daemon=True
    ).start()
    return jsonify({"started": True, "dataset": dataset, "command": cmd})


@app.route("/api/uda/stop", methods=["POST"])
def api_uda_stop():
    with uda_lock:
        proc = uda_state.get("process")
    if proc is None or proc.poll() is not None:
        return jsonify({"stopped": False})
    proc.terminate()
    _append_uda_log("[dashboard] UDA run terminated by user")
    return jsonify({"stopped": True})


# ---------------------------------------------------------------------------
# Study command launcher (allowlisted entrypoints only)
# ---------------------------------------------------------------------------
# Only these Python modules / PowerShell script may be launched from the UI.
# Every run uses cwd=REPO_ROOT, no shell, and keeps study outputs in their own
# fixed folders (users cannot redirect output paths via extra arguments).
ALLOWED_TARGETS = {
    "module:signal_fidelity_study.run_expanded": "Signal Fidelity study CLI",
    "module:robust_eeg_noise_shift_study.runner": "Robust Noise Shift study CLI",
    "module:uda_cross_subject.run_uda": "UDA experiment CLI",
    "module:uda_cross_subject.aggregate_100pct": "UDA 100% aggregation CLI",
    "module:uda_cross_subject.paper_analysis": "UDA paper analysis CLI (user-owned, local only)",
    "script:uda_cross_subject/re_run_strict_baseline.ps1": "UDA strict baseline rerun script (~2.5 h, user-owned, local only)",
    "module:run_pipeline": "Original adaptive denoising pipeline CLI",
    "module:run_streaming": "Mock EEG LSL streamer CLI",
    "module:view_data": "EEG raw data / dataset inspection CLI (results/data_preview_*.png)",
    "module:make_results_excel": "Aggregate pipeline metrics.json into Excel workbooks",
    "module:make_paper_tables": "Regenerate Paper_Tables_Filled.md from saved results",
    "module:make_viva_excel": "Regenerate Viva_Questions_Answers.xlsx",
    "module:realtime_lr_rest_controller.run_phase1": "Real-time LR/Rest controller phase-1 simulation",
    "module:pytest": "Run the real-time controller test suite",
    "module:dashboard.download_datasets": "MOABB dataset pre-download CLI (MNE_DATA cache)",
    "module:dashboard.results_bundle": "Portable results bundle export/import CLI (SHA-256 manifest)",
}

CONTROLLER_PYTHONPATH = str(Path(REPO_ROOT) / "realtime_lr_rest_controller" / "src")
TARGET_ENV = {
    "module:realtime_lr_rest_controller.run_phase1": {"PYTHONPATH": CONTROLLER_PYTHONPATH},
    "module:pytest": {"PYTHONPATH": CONTROLLER_PYTHONPATH},
}
# Path-valued flags, limited to one approved root per target. Study runners
# intentionally have no entry here so their output locations cannot be changed.
PATH_FLAGS_BY_TARGET = {
    "module:make_results_excel": {"--base": "results", "--out": "results"},
    "module:realtime_lr_rest_controller.run_phase1": {"--output-dir": "realtime_lr_rest_controller"},
    "module:uda_cross_subject.aggregate_100pct": {"--results-dir": "results_uda"},
    "module:uda_cross_subject.paper_analysis": {"--results-dir": "results_uda", "--out-dir": "results_uda"},
    "module:dashboard.results_bundle": {"--out": "results", "--bundle": "results"},
}

COMMAND_PRESETS = [
    {
        "id": "fidelity_smoke",
        "group": "Signal Fidelity",
        "label": "Smoke test (synthetic)",
        "target": "module:signal_fidelity_study.run_expanded",
        "default_args": "--smoke",
        "hint": "--smoke | --all-paper-datasets | --datasets physionet bci2a | --max-subjects 3",
        "description": "Fast synthetic end-to-end check of the signal fidelity audit.",
    },
    {
        "id": "fidelity_selected",
        "group": "Signal Fidelity",
        "label": "Selected datasets",
        "target": "module:signal_fidelity_study.run_expanded",
        "default_args": "--datasets physionet bci2a",
        "hint": "--datasets physionet bci2a | --max-subjects 3 | --protocol within_subject",
        "description": "Run the fidelity audit on specific MOABB datasets.",
    },
    {
        "id": "fidelity_all",
        "group": "Signal Fidelity",
        "label": "All paper datasets",
        "target": "module:signal_fidelity_study.run_expanded",
        "default_args": "--all-paper-datasets",
        "hint": "--all-paper-datasets | --max-subjects 3 | --dae-epochs 30",
        "description": "Full 8-dataset fidelity audit (long-running, downloads datasets).",
    },
    {
        "id": "fidelity_cross",
        "group": "Signal Fidelity",
        "label": "Cross-subject protocol",
        "target": "module:signal_fidelity_study.run_expanded",
        "default_args": "--all-paper-datasets --protocol cross_subject",
        "hint": "--all-paper-datasets --protocol cross_subject",
        "description": "Fidelity audit using the cross-subject protocol.",
    },
    {
        "id": "robust_smoke",
        "group": "Robust Noise Shift",
        "label": "Smoke test (synthetic)",
        "target": "module:robust_eeg_noise_shift_study.runner",
        "default_args": "--smoke",
        "hint": "--smoke | --datasets physionet bci2a | --all-paper-datasets",
        "description": "Fast synthetic end-to-end check of the noise-shift runner.",
    },
    {
        "id": "robust_selected",
        "group": "Robust Noise Shift",
        "label": "Selected datasets",
        "target": "module:robust_eeg_noise_shift_study.runner",
        "default_args": "--datasets physionet bci2a",
        "hint": "--datasets physionet bci2a | --reference-snr-db -5.0 --shift-db 3.0",
        "description": "Noise-shift study on specific datasets (-5.0 to -8.0 dB, 50 Hz notch/LMS).",
    },
    {
        "id": "robust_all",
        "group": "Robust Noise Shift",
        "label": "All paper datasets",
        "target": "module:robust_eeg_noise_shift_study.runner",
        "default_args": "--all-paper-datasets",
        "hint": "--all-paper-datasets | --reference-snr-db -5.0 --shift-db 3.0 --notch-freq 50.0",
        "description": "Full 10-dataset noise-shift run (long-running, downloads datasets).",
    },
    {
        "id": "robust_shift8",
        "group": "Robust Noise Shift",
        "label": "All datasets (-8.0 dB ref)",
        "target": "module:robust_eeg_noise_shift_study.runner",
        "default_args": "--all-paper-datasets --reference-snr-db -8.0 --shift-db 3.0 --notch-freq 50.0",
        "hint": "--reference-snr-db -8.0 --shift-db 3.0 --notch-freq 50.0",
        "description": "Sensitivity run with -8.0 dB reference and -11.0 dB shifted test.",
    },
    {
        "id": "uda_smoke",
        "group": "UDA",
        "label": "Synthetic smoke test",
        "target": "module:uda_cross_subject.run_uda",
        "default_args": "--mode synthetic --epochs 5 --synthetic-trials 20 --seed 42",
        "hint": "--mode synthetic --epochs 5 --synthetic-trials 20",
        "description": "Quick synthetic check of the UDA pipeline.",
    },
    {
        "id": "uda_bci2a_strict",
        "group": "UDA",
        "label": "BCI2A strict baseline (n=5)",
        "target": "module:uda_cross_subject.run_uda",
        "default_args": ("--mode dataset --dataset bci2a --subjects 1 2 3 4 5 "
                         "--proportions 1.0 --feature-kind fbcsp --scaler-fit source_only "
                         "--epochs 60 --seed 42 --target-split stratified"),
        "hint": "--mode dataset --dataset bci2a --subjects 1 2 3 4 5 --scaler-fit source_only",
        "description": "Strict source_only scaler, FBCSP, seed 42, 100% unlabelled target data.",
    },
    {
        "id": "uda_aggregate",
        "group": "UDA",
        "label": "Aggregate 100% results",
        "target": "module:uda_cross_subject.aggregate_100pct",
        "default_args": "",
        "hint": "No arguments required (reads results_uda/run_*)",
        "description": "Regenerate validated 100% aggregation CSVs from saved run folders.",
    },
    {
        "id": "uda_paper_analysis",
        "group": "UDA",
        "label": "Paper analysis + paired stats",
        "target": "module:uda_cross_subject.paper_analysis",
        "default_args": "",
        "hint": "No arguments required (reads results_uda/)",
        "description": "Regenerate canonical role selection, CIs and paired statistics.",
    },
    {
        "id": "uda_strict_rerun",
        "group": "UDA",
        "label": "Full strict baseline rerun (~2.5 h)",
        "target": "script:uda_cross_subject/re_run_strict_baseline.ps1",
        "default_args": "",
        "hint": "-SkipPilot | -SkipLimited | -SkipFinal (PowerShell switches)",
        "description": "Heavy multi-dataset strict source_only rerun + final aggregation.",
        "warning": "Long-running (~2.5 h with cached downloads). Stop button terminates the process tree.",
    },
    {
        "id": "pipeline_offline",
        "group": "Pipeline & Tools",
        "label": "Offline synthetic pipeline",
        "target": "module:run_pipeline",
        "default_args": "--mode offline",
        "hint": "--mode offline | --noise-snr -5.0 | --filter lms|rls",
        "description": "Original terminal pipeline entrypoint (offline synthetic).",
    },
    {
        "id": "pipeline_dataset",
        "group": "Pipeline & Tools",
        "label": "Pipeline on real dataset",
        "target": "module:run_pipeline",
        "default_args": "--mode dataset --dataset physionet --subjects 1 2 3",
        "hint": "--mode dataset --dataset physionet --subjects 1 2 3",
        "description": "Original terminal pipeline on one or more MOABB datasets.",
    },
    {
        "id": "streaming_mock",
        "group": "Pipeline & Tools",
        "label": "Mock LSL streamer",
        "target": "module:run_streaming",
        "default_args": "--duration 30",
        "hint": "--duration 30 --channels 64 --sfreq 250",
        "description": "Simulated EEG LSL stream for acquisition checks.",
    },
    {
        "id": "pipeline_all_datasets",
        "group": "Pipeline & Tools",
        "label": "Pipeline on all datasets",
        "target": "module:run_pipeline",
        "default_args": "--mode dataset --dataset all --subjects 1 2 3",
        "hint": "--mode dataset --dataset all --subjects 1 2 3 | --noise-snr -5.0 --filter lms --classifier auto",
        "description": "Original pipeline over all 13 MOABB datasets and Excel summary.",
    },
    {
        "id": "view_data_list",
        "group": "Data Inspection",
        "label": "List supported datasets",
        "target": "module:view_data",
        "default_args": "--list",
        "hint": "--list | --dataset bci2a --subject 1 --trial 0 --channel 0",
        "description": "Print MOABB dataset names and raw data folder; saves data_preview PNG when inspecting.",
    },
    {
        "id": "view_data_bci2a",
        "group": "Data Inspection",
        "label": "Inspect BCI2A subject 1",
        "target": "module:view_data",
        "default_args": "--dataset bci2a --subject 1 --trial 0 --channel 0",
        "hint": "--dataset bci2a --subject 1 --trial 0 --channel 0",
        "description": "Print real array shape/values/PSD and save results/data_preview_bci2a_s1.png.",
    },
    {
        "id": "excel_results",
        "group": "Reports & Exports",
        "label": "Build pipeline Excel summary",
        "target": "module:make_results_excel",
        "default_args": "--base results --master",
        "hint": "--base results --master --no-individual | --out results/custom.xlsx",
        "description": "Aggregate saved results/run_*/metrics.json into Excel workbooks.",
    },
    {
        "id": "paper_tables",
        "group": "Reports & Exports",
        "label": "Regenerate paper Tables 1-8",
        "target": "module:make_paper_tables",
        "default_args": "",
        "hint": "No arguments; reads saved results metadata and results_uda CSVs",
        "description": "Rebuild Paper_Tables_Filled.md strictly from saved validated results.",
    },
    {
        "id": "viva_excel",
        "group": "Reports & Exports",
        "label": "Regenerate Viva Q&A Excel",
        "target": "module:make_viva_excel",
        "default_args": "",
        "hint": "No arguments; writes Viva_Questions_Answers.xlsx",
        "description": "Rebuild the viva Q&A workbook including the documented commands sheet.",
    },
    {
        "id": "bundle_export_cli",
        "group": "Reports & Exports",
        "label": "Export portable results bundle",
        "target": "module:dashboard.results_bundle",
        "default_args": "export --out results/results_bundle.zip",
        "hint": "export --out results/results_bundle.zip | import results/results_bundle.zip",
        "description": "Package all saved validated study files with a SHA-256 manifest into one zip.",
    },
    {
        "id": "dataset_download_cli",
        "group": "Reports & Exports",
        "label": "Pre-download MOABB datasets",
        "target": "module:dashboard.download_datasets",
        "default_args": "--datasets physionet bci2a",
        "hint": "--datasets physionet bci2a --subjects 1 2 3",
        "description": "CLI equivalent of the Dataset Cache download panel.",
    },
    {
        "id": "controller_phase1",
        "group": "Controller & Tests",
        "label": "LR/Rest controller phase-1",
        "target": "module:realtime_lr_rest_controller.run_phase1",
        "default_args": "--windows 12 --debounce 2 --cooldown 0 --output-dir realtime_lr_rest_controller/runs",
        "hint": "--windows 40 --model logreg --confidence 0.65 --debounce 2 --cooldown 0.5 --output-dir realtime_lr_rest_controller/runs",
        "description": "Run the real-time left/right/rest controller simulation (PYTHONPATH configured automatically).",
    },
    {
        "id": "controller_tests",
        "group": "Controller & Tests",
        "label": "Controller pytest suite",
        "target": "module:pytest",
        "default_args": "realtime_lr_rest_controller/tests -q",
        "hint": "realtime_lr_rest_controller/tests -q",
        "description": "Run the phase-1 controller unit tests without leaving the dashboard.",
    },
]

command_state = {
    "running": False,
    "id": None,
    "label": None,
    "target": None,
    "command": None,
    "started_at": None,
    "finished_at": None,
    "returncode": None,
    "stopped": False,
    "logs": [],
    "process": None,
}
command_lock = threading.Lock()

FORBIDDEN_ARG_CHARS = (";", "|", "&", "<", ">", "`", "$", "\\", "\n", "\r")
FORBIDDEN_ARG_FLAGS = ("--output-dir", "--results-dir", "--out-dir", "--out", "--base", "--bundle")
_HELP_CACHE = {}


def _target_available(target):
    """True when the allowlisted module/script exists in this checkout."""
    if not target.startswith("module:"):
        return (Path(REPO_ROOT) / target.split(":", 1)[1]).is_file()
    mod_name = target.split(":", 1)[1]
    parts = mod_name.split(".")
    # Local modules and src-layout packages (controller) are checked on disk
    # first so availability does not depend on the server's own sys.path.
    for base in (Path(REPO_ROOT), Path(REPO_ROOT) / "realtime_lr_rest_controller" / "src"):
        candidate = base.joinpath(*parts)
        if candidate.with_suffix(".py").is_file() or (candidate / "__init__.py").is_file():
            return True
    try:
        return importlib.util.find_spec(mod_name) is not None
    except (ImportError, ValueError, ModuleNotFoundError):
        return False


def _validate_path_flag(flag, value, allowed_root):
    text = "" if value is None else str(value)
    if (not text or os.path.isabs(text) or ".." in Path(text).parts
            or re.match(r"^[A-Za-z]:", text) or text.startswith("/")):
        raise ValueError(f"{flag} must be a relative path inside {allowed_root}/")
    resolved = (Path(REPO_ROOT) / text).resolve()
    root = (Path(REPO_ROOT) / allowed_root).resolve()
    if resolved != root and root not in resolved.parents:
        raise ValueError(f"{flag} must stay inside {allowed_root}/ to keep study outputs separate")
    return text


def _parse_command_args(raw, target=None):
    """Tokenise extra args without a shell; confine path flags per target."""
    text = "" if raw is None else str(raw)
    if any(ch in text for ch in FORBIDDEN_ARG_CHARS):
        raise ValueError("Shell metacharacters and Windows paths are not allowed in arguments")
    try:
        tokens = shlex.split(text, posix=True)
    except ValueError as exc:
        raise ValueError(f"Could not parse arguments: {exc}") from exc
    allowed_paths = PATH_FLAGS_BY_TARGET.get(target, {})
    i = 0
    while i < len(tokens):
        token = tokens[i]
        if ".." in token or re.match(r"^[A-Za-z]:", token):
            raise ValueError(f"Path-like argument is not allowed: {token!r}")
        flag, sep, inline_value = token.partition("=")
        if flag in allowed_paths:
            if sep:
                _validate_path_flag(flag, inline_value, allowed_paths[flag])
            else:
                if i + 1 >= len(tokens):
                    raise ValueError(f"Missing value for {flag}")
                _validate_path_flag(flag, tokens[i + 1], allowed_paths[flag])
                i += 1
        elif flag in FORBIDDEN_ARG_FLAGS or flag.startswith(FORBIDDEN_ARG_FLAGS):
            raise ValueError("Output directory overrides are disabled for this target to keep studies separate")
        i += 1
    return tokens


def _command_env(target):
    env = os.environ.copy()
    env.update(TARGET_ENV.get(target, {}))
    return env


def _command_argv(target, extra_args):
    if target.startswith("module:"):
        return [sys.executable, "-m", target.split(":", 1)[1], *extra_args]
    return ["powershell", "-NoProfile", "-ExecutionPolicy", "Bypass",
            "-File", target.split(":", 1)[1], *extra_args]


def _append_command_log(line):
    line = line.rstrip()
    with command_lock:
        command_state["logs"].append({"line": line})
        command_state["logs"] = command_state["logs"][-1200:]
    emit_update("command_log", {"line": line})


def _terminate_process_tree(proc):
    if proc.poll() is not None:
        return
    try:
        if os.name == "nt":
            subprocess.run(["taskkill", "/PID", str(proc.pid), "/T", "/F"],
                           stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=10)
        else:
            proc.terminate()
    except Exception:
        proc.terminate()


def _stream_command_process(proc, stopped_flag):
    returncode = None
    try:
        for line in iter(proc.stdout.readline, ""):
            if line:
                _append_command_log(line)
        returncode = proc.wait()
    except Exception as exc:
        _append_command_log(f"[dashboard] Failed to read process output: {exc}")
        returncode = -1
    finally:
        with command_lock:
            command_state["running"] = False
            command_state["returncode"] = returncode
            command_state["finished_at"] = datetime.now().isoformat(timespec="seconds")
            command_state["process"] = None
        emit_update("command_status", {
            "running": False,
            "returncode": returncode,
            "stopped": bool(stopped_flag),
        })
        emit_update("command_complete", {
            "returncode": returncode,
            "stopped": bool(stopped_flag),
            "success": returncode == 0 and not stopped_flag,
        })


@app.route("/api/commands")
def api_commands_catalog():
    with command_lock:
        state = {k: v for k, v in command_state.items() if k != "process"}
    return jsonify({
        "presets": COMMAND_PRESETS,
        "targets": ALLOWED_TARGETS,
        "target_available": {t: _target_available(t) for t in ALLOWED_TARGETS},
        "state": _to_serializable(state),
    })


@app.route("/api/commands/help")
def api_commands_help():
    """Capture --help from an allowlisted target so users see every CLI flag."""
    target = request.args.get("target")
    if target not in ALLOWED_TARGETS:
        return jsonify({"error": "Command target is not allowlisted"}), 400
    if not _target_available(target):
        return jsonify({"error": "Target is not available in this checkout"}), 400
    if not target.startswith("module:"):
        preset = next((p for p in COMMAND_PRESETS if p["target"] == target), None)
        return jsonify({"target": target, "help": (preset or {}).get("hint", "No --help available for PowerShell scripts.")})
    if target in _HELP_CACHE:
        return jsonify({"target": target, "help": _HELP_CACHE[target]})
    cmd = [sys.executable, "-m", target.split(":", 1)[1], "--help"]
    try:
        proc = subprocess.run(cmd, cwd=REPO_ROOT, env=_command_env(target),
                              capture_output=True, text=True, encoding="utf-8",
                              errors="replace", timeout=25)
        text = (proc.stdout + proc.stderr).strip() or "No help text returned."
    except subprocess.TimeoutExpired:
        text = "Help request timed out."
    except OSError as exc:
        return jsonify({"error": f"Could not read help: {exc}"}), 500
    _HELP_CACHE[target] = text[:30000]
    return jsonify({"target": target, "help": _HELP_CACHE[target]})


@app.route("/api/commands/status")
def api_commands_status():
    with command_lock:
        state = {k: v for k, v in command_state.items() if k != "process"}
    return jsonify(_to_serializable(state))


def _launch_command(cmd, label, target, preset_id=None):
    """Start a validated subprocess under the shared command launcher state."""
    with command_lock:
        if command_state["running"]:
            return {"error": "A study command is already running"}, 409
        command_state["running"] = True
        command_state["label"] = label
    with uda_lock:
        if uda_state["running"]:
            with command_lock:
                command_state["running"] = False
            return {"error": "A UDA run is already running in the UDA Runs tab"}, 409

    stopped_flag = {"value": False}
    try:
        proc = subprocess.Popen(
            cmd,
            cwd=REPO_ROOT,
            env=_command_env(target),
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
            errors="replace",
            bufsize=1,
        )
    except Exception as exc:
        with command_lock:
            command_state["running"] = False
        return {"error": f"Could not start process: {exc}"}, 500

    with command_lock:
        command_state.update({
            "running": True,
            "id": preset_id,
            "label": label,
            "target": target,
            "command": cmd,
            "started_at": datetime.now().isoformat(timespec="seconds"),
            "finished_at": None,
            "returncode": None,
            "stopped": False,
            "logs": [],
            "process": proc,
        })
    _append_command_log("[dashboard] " + " ".join(cmd))
    threading.Thread(
        target=_stream_command_process, args=(proc, stopped_flag), daemon=True
    ).start()
    return {"started": True, "label": label, "command": cmd}, 200


@app.route("/api/commands/start", methods=["POST"])
def api_commands_start():
    payload = request.get_json(silent=True) or {}
    preset_id = payload.get("preset")
    preset = next((p for p in COMMAND_PRESETS if p["id"] == preset_id), None) if preset_id else None
    target = payload.get("target") or (preset["target"] if preset else None)
    if target not in ALLOWED_TARGETS:
        return jsonify({"error": f"Command target is not allowlisted: {target!r}"}), 400
    # Some study entrypoints are user-owned and may not exist in a fresh clone.
    if not _target_available(target):
        return jsonify({"error": f"Target is not available in this checkout: {target}"}), 400

    raw_args = payload.get("args")
    if raw_args is None:
        raw_args = preset["default_args"] if preset else ""
    try:
        extra_args = _parse_command_args(raw_args, target=target)
    except ValueError as exc:
        return jsonify({"error": str(exc)}), 400

    cmd = _command_argv(target, extra_args)
    label = preset["label"] if preset else (payload.get("label") or ALLOWED_TARGETS[target])
    result, status = _launch_command(cmd, label, target, preset_id=preset_id)
    return jsonify(result), status


@app.route("/api/commands/stop", methods=["POST"])
def api_commands_stop():
    with command_lock:
        proc = command_state.get("process")
        was_running = bool(command_state["running"] and proc is not None)
    if not was_running:
        return jsonify({"stopped": False})
    _terminate_process_tree(proc)
    with command_lock:
        command_state["stopped"] = True
    _append_command_log("[dashboard] Command stopped by user")
    return jsonify({"stopped": True})


# ---------------------------------------------------------------------------
# Portable validated-results bundle + UDA workbook downloads
# ---------------------------------------------------------------------------
@app.route("/api/uda/excel/<filename>")
def api_uda_excel(filename):
    if not re.fullmatch(r"results_uda_summary_[0-9A-Za-z_\-]+\.xlsx", filename):
        abort(404)
    path = UDA_RESULTS_DIR / filename
    if not path.is_file():
        abort(404)
    return send_from_directory(str(UDA_RESULTS_DIR), filename, as_attachment=True)


@app.route("/api/results-bundle/export")
def api_results_bundle_export():
    from results_bundle import build_bundle
    from io import BytesIO
    scope = request.args.get("scope", "studies")
    if scope not in ("studies", "all"):
        return jsonify({"error": "scope must be 'studies' or 'all'"}), 400
    try:
        payload, summary = build_bundle(REPO_ROOT, scope=scope)
    except Exception as exc:
        return jsonify({"error": f"Could not build bundle: {exc}"}), 500
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    return send_file(
        BytesIO(payload), as_attachment=True,
        download_name=f"eeg_results_bundle_{scope}_{stamp}.zip",
        mimetype="application/zip",
    )


@app.route("/api/results-bundle/import", methods=["POST"])
def api_results_bundle_import():
    from results_bundle import extract_bundle
    upload = request.files.get("bundle")
    if upload is None or not upload.filename:
        return jsonify({"error": "Upload a results bundle .zip file"}), 400
    try:
        result = extract_bundle(upload.read(), REPO_ROOT)
    except ValueError as exc:
        return jsonify({"error": str(exc)}), 400
    except Exception as exc:
        return jsonify({"error": f"Could not import bundle: {exc}"}), 500
    return jsonify({"imported": True, **result})


if __name__ == "__main__":
    print("=" * 50)
    print("  EEG Dashboard Server")
    print("  Open http://localhost:5000 in your browser")
    print("  Tabs: Live Pipeline | Study Results | UDA Runs | Run Commands | Files & Data")
    print("=" * 50)
    socketio.run(app, host="0.0.0.0", port=5000, debug=False, allow_unsafe_werkzeug=True)
