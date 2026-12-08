from __future__ import annotations

import argparse
import csv
import ctypes
import hashlib
import json
import math
import os
import platform
import random
import socket
import subprocess
import sys
import threading
import time
from ctypes import wintypes
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.nn.utils import clip_grad_norm_
from torch.utils.data import DataLoader, Dataset

PROJECT_ROOT = Path(__file__).resolve().parents[2]
TASK10C_SCRIPTS = PROJECT_ROOT / "reports" / "task_10c" / "scripts"
TASK10D_SCRIPTS = PROJECT_ROOT / "reports" / "task_10d" / "scripts"
for _path in (TASK10C_SCRIPTS, TASK10D_SCRIPTS):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

from patch_extractor import HISTORY_DAYS, PATCH_SIZE, PatchExtractor  # noqa: E402
from scaling import GlobalObservationScaler  # noqa: E402

OUTPUT_DIR = PROJECT_ROOT / "reports" / "task_13i_training_matrix"
RUNS_DIR = OUTPUT_DIR / "runs"
PREFLIGHT_PATH = OUTPUT_DIR / "preflight.json"
STATE_PATH = OUTPUT_DIR / "matrix_state.json"
RESULTS_PATH = OUTPUT_DIR / "matrix_results.json"
STATUS_CSV_PATH = OUTPUT_DIR / "run_status.csv"
STATUS_JSON_PATH = OUTPUT_DIR / "run_status.json"
RESOURCE_PATH = OUTPUT_DIR / "resource_runtime_summary.json"
REPORT_PATH = OUTPUT_DIR / "TASK_13I_REPORT.md"
CHECKSUMS_PATH = OUTPUT_DIR / "checksums.sha256"
EXECUTION_LOG_PATH = OUTPUT_DIR / "execution.log"

MATRIX_PATH = PROJECT_ROOT / "reports" / "task_11_experiment_matrix.csv"
BENCHMARK_PATH = PROJECT_ROOT / "reports" / "task_13_benchmark" / "benchmark_results.json"
TASK10F_DIR = PROJECT_ROOT / "reports" / "task_10f"
FOLD_COUNTS_PATH = TASK10F_DIR / "fold_counts.csv"
FOLD_INDEX_PATH = TASK10F_DIR / "fold_manifest_index.csv"
FOLD_ROOT = PROJECT_ROOT / "data" / "processed" / "task_10f" / "folds" / "primary_4_blocks_buffer_6"

TRAIN_NPZ = PROJECT_ROOT / "data" / "processed" / "task_10d" / "mlp" / "mlp_train.npz"
VALIDATION_NPZ = PROJECT_ROOT / "data" / "processed" / "task_10d" / "mlp" / "mlp_validation.npz"
MLP_SCALER_PATH = PROJECT_ROOT / "data" / "processed" / "task_10d" / "mlp" / "mlp_scaler.json"
MLP_SCALER_METADATA_PATH = PROJECT_ROOT / "data" / "processed" / "task_10d" / "mlp" / "mlp_scaler_metadata.json"
SPATIAL_SCALER_PATH = PROJECT_ROOT / "data" / "processed" / "task_10d" / "spatial" / "spatial_scaler.json"
SPATIAL_SCALER_METADATA_PATH = PROJECT_ROOT / "data" / "processed" / "task_10d" / "spatial" / "spatial_scaler_metadata.json"
CLASS_WEIGHTS_PATH = PROJECT_ROOT / "data" / "processed" / "task_10d" / "class_balance" / "train_class_weights.json"
SAMPLE_INDEX_PATH = PROJECT_ROOT / "data" / "processed" / "task_10c" / "sample_index.npz"
MLP_RAW_PATH = PROJECT_ROOT / "data" / "processed" / "task_10c" / "mlp_inputs_raw.npz"
SERIES_PATH = PROJECT_ROOT / "data" / "processed" / "imerg_v07_manabi_timeseries.npz"
LAND_MASK_PATH = PROJECT_ROOT / "data" / "processed" / "geographic_masks" / "land_mask.npz"

GLOBAL_TRAIN_SAMPLES = 1_145_786
GLOBAL_VALIDATION_SAMPLES = 228_278
GLOBAL_TRAIN_POSITIVES = 57_302
GLOBAL_VALIDATION_POSITIVES = 8_508
GLOBAL_POS_WEIGHT = 18.99556734494433

NUM_WORKERS = 2
GRADIENT_CLIP = 1.0
SCHEDULER_FACTOR = 0.5
SCHEDULER_PATIENCE = 3
SCHEDULER_MIN_LR = 1e-5
EARLY_STOPPING_PATIENCE = 8
EARLY_STOPPING_MIN_DELTA = 1e-4
MAX_TOTAL_HOURS = 30.0
CALIBRATION_FACTOR = 14.940285987261145 / 10.7597
OVERHEAD_FACTOR = 1.02

FOLD_IDS = ("B1", "B2", "B3", "B4")
FOLD_SCHEME = "4_blocks"
FOLD_BUFFER = 6
PROTOCOL = "C"

RUN_ORDER = [
    "T11-MLP-M",
    "T11-CNN-M",
    "T11-MLP-SPAT-B1",
    "T11-MLP-SPAT-B2",
    "T11-MLP-SPAT-B3",
    "T11-MLP-SPAT-B4",
    "T11-CNN-SPAT-B1",
    "T11-CNN-SPAT-B2",
    "T11-CNN-SPAT-B3",
    "T11-CNN-SPAT-B4",
    "T11-MLP-S",
    "T11-MLP-D",
    "T11-CNN-S",
    "T11-CNN-M-CENTER",
    "T11-CNN-M-NOMASK",
    "T11-MLP-M-LR3E4",
    "T11-MLP-M-LR3E3",
    "T11-CNN-M-LR3E4",
    "T11-CNN-M-LR3E3",
    "T11-MLP-STAB-S43",
    "T11-MLP-STAB-S44",
    "T11-CNN-STAB-S43",
    "T11-CNN-STAB-S44",
]


def _spec(
    run_id: str,
    family: str,
    model: str,
    parameters: int,
    priority: str,
    scope: str,
    fold: str | None,
    batch_size: int,
    max_epochs: int,
    learning_rate: float,
    dropout: float,
    seed: int,
    input_mode: str = "normal",
    hidden: list[int] | None = None,
    filters: list[int] | None = None,
) -> dict[str, Any]:
    return {
        "id": run_id,
        "family": family,
        "model": model,
        "parameters": int(parameters),
        "priority": priority,
        "scope": scope,
        "fold": fold,
        "batch_size": int(batch_size),
        "max_epochs": int(max_epochs),
        "learning_rate": float(learning_rate),
        "weight_decay": 1e-4,
        "dropout": float(dropout),
        "seed": int(seed),
        "input_mode": input_mode,
        "hidden": hidden,
        "filters": filters,
    }


RUN_SPECS: dict[str, dict[str, Any]] = {
    "T11-MLP-M": _spec("T11-MLP-M", "MLP", "mlp_m", 9345, "P1", "global", None, 512, 60, 1e-3, 0.2, 42, hidden=[128, 64]),
    "T11-CNN-M": _spec("T11-CNN-M", "CNN", "cnn_m", 72289, "P1", "global", None, 256, 40, 1e-3, 0.2, 42, filters=[32, 64, 64]),
    "T11-MLP-SPAT-B1": _spec("T11-MLP-SPAT-B1", "MLP", "mlp_m", 9345, "P1", "fold", "B1", 512, 60, 1e-3, 0.2, 42, hidden=[128, 64]),
    "T11-MLP-SPAT-B2": _spec("T11-MLP-SPAT-B2", "MLP", "mlp_m", 9345, "P1", "fold", "B2", 512, 60, 1e-3, 0.2, 42, hidden=[128, 64]),
    "T11-MLP-SPAT-B3": _spec("T11-MLP-SPAT-B3", "MLP", "mlp_m", 9345, "P1", "fold", "B3", 512, 60, 1e-3, 0.2, 42, hidden=[128, 64]),
    "T11-MLP-SPAT-B4": _spec("T11-MLP-SPAT-B4", "MLP", "mlp_m", 9345, "P1", "fold", "B4", 512, 60, 1e-3, 0.2, 42, hidden=[128, 64]),
    "T11-CNN-SPAT-B1": _spec("T11-CNN-SPAT-B1", "CNN", "cnn_m", 72289, "P1", "fold", "B1", 256, 40, 1e-3, 0.2, 42, filters=[32, 64, 64]),
    "T11-CNN-SPAT-B2": _spec("T11-CNN-SPAT-B2", "CNN", "cnn_m", 72289, "P1", "fold", "B2", 256, 40, 1e-3, 0.2, 42, filters=[32, 64, 64]),
    "T11-CNN-SPAT-B3": _spec("T11-CNN-SPAT-B3", "CNN", "cnn_m", 72289, "P1", "fold", "B3", 256, 40, 1e-3, 0.2, 42, filters=[32, 64, 64]),
    "T11-CNN-SPAT-B4": _spec("T11-CNN-SPAT-B4", "CNN", "cnn_m", 72289, "P1", "fold", "B4", 256, 40, 1e-3, 0.2, 42, filters=[32, 64, 64]),
    "T11-MLP-S": _spec("T11-MLP-S", "MLP", "mlp_s", 2625, "P2", "global", None, 512, 60, 1e-3, 0.2, 42, hidden=[64, 32]),
    "T11-MLP-D": _spec("T11-MLP-D", "MLP", "mlp_d", 25857, "P2", "global", None, 512, 60, 1e-3, 0.2, 42, hidden=[128, 128, 64]),
    "T11-CNN-S": _spec("T11-CNN-S", "CNN", "cnn_s", 43113, "P2", "global", None, 256, 40, 1e-3, 0.2, 42, filters=[24, 48, 48]),
    "T11-CNN-M-CENTER": _spec("T11-CNN-M-CENTER", "CNN", "cnn_m", 72289, "P1", "global", None, 256, 40, 1e-3, 0.2, 42, input_mode="center", filters=[32, 64, 64]),
    "T11-CNN-M-NOMASK": _spec("T11-CNN-M-NOMASK", "CNN", "cnn_m", 70273, "P2", "global", None, 256, 40, 1e-3, 0.2, 42, input_mode="no_mask", filters=[32, 64, 64]),
    "T11-MLP-M-LR3E4": _spec("T11-MLP-M-LR3E4", "MLP", "mlp_m", 9345, "P2", "global", None, 512, 60, 3e-4, 0.2, 42, hidden=[128, 64]),
    "T11-MLP-M-LR3E3": _spec("T11-MLP-M-LR3E3", "MLP", "mlp_m", 9345, "P2", "global", None, 512, 60, 3e-3, 0.2, 42, hidden=[128, 64]),
    "T11-CNN-M-LR3E4": _spec("T11-CNN-M-LR3E4", "CNN", "cnn_m", 72289, "P2", "global", None, 256, 40, 3e-4, 0.2, 42, filters=[32, 64, 64]),
    "T11-CNN-M-LR3E3": _spec("T11-CNN-M-LR3E3", "CNN", "cnn_m", 72289, "P2", "global", None, 256, 40, 3e-3, 0.2, 42, filters=[32, 64, 64]),
    "T11-MLP-STAB-S43": _spec("T11-MLP-STAB-S43", "MLP", "mlp_m", 9345, "P2", "global", None, 512, 60, 1e-3, 0.2, 43, hidden=[128, 64]),
    "T11-MLP-STAB-S44": _spec("T11-MLP-STAB-S44", "MLP", "mlp_m", 9345, "P2", "global", None, 512, 60, 1e-3, 0.2, 44, hidden=[128, 64]),
    "T11-CNN-STAB-S43": _spec("T11-CNN-STAB-S43", "CNN", "cnn_m", 72289, "P2", "global", None, 256, 40, 1e-3, 0.2, 43, filters=[32, 64, 64]),
    "T11-CNN-STAB-S44": _spec("T11-CNN-STAB-S44", "CNN", "cnn_m", 72289, "P2", "global", None, 256, 40, 1e-3, 0.2, 44, filters=[32, 64, 64]),
}


class MLPModel(nn.Module):
    def __init__(self, hidden: list[int], dropout: float) -> None:
        super().__init__()
        layers: list[nn.Module] = []
        previous = HISTORY_DAYS
        for width in hidden:
            layers.extend([nn.Linear(previous, int(width)), nn.ReLU(), nn.Dropout(float(dropout))])
            previous = int(width)
        layers.append(nn.Linear(previous, 1))
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x).squeeze(1)


class CNNModel(nn.Module):
    def __init__(self, filters: list[int], dropout: float, in_channels: int) -> None:
        super().__init__()
        first, second, third = (int(value) for value in filters)
        self.encoder = nn.Sequential(
            nn.Conv2d(in_channels, first, kernel_size=3, padding=1, bias=True),
            nn.BatchNorm2d(first),
            nn.ReLU(),
            nn.Conv2d(first, second, kernel_size=3, padding=1, bias=True),
            nn.BatchNorm2d(second),
            nn.ReLU(),
            nn.Conv2d(second, third, kernel_size=3, padding=1, bias=True),
            nn.BatchNorm2d(third),
            nn.ReLU(),
            nn.Dropout2d(float(dropout)),
        )
        self.center_projection = nn.Sequential(nn.Linear(third, third), nn.ReLU())
        self.head = nn.Sequential(
            nn.Linear(second + third, 64),
            nn.ReLU(),
            nn.Dropout(float(dropout)),
            nn.Linear(64, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        features = self.encoder(x)
        gap = features.mean(dim=(2, 3))
        center = self.center_projection(features[:, :, PATCH_SIZE // 2, PATCH_SIZE // 2])
        return self.head(torch.cat([gap, center], dim=1)).squeeze(1)


def build_model(spec: dict[str, Any]) -> nn.Module:
    if spec["family"] == "MLP":
        return MLPModel(spec["hidden"], spec["dropout"])
    in_channels = 7 if spec["input_mode"] == "no_mask" else 14
    return CNNModel(spec["filters"], spec["dropout"], in_channels)


def model_parameter_count(model: nn.Module) -> int:
    return int(sum(parameter.numel() for parameter in model.parameters()))


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def bytes_to_mib(value: int) -> float:
    return round(value / (1024**2), 3)


def bytes_to_gib(value: int) -> float:
    return round(value / (1024**3), 3)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def relative_path(path: Path) -> str:
    return str(Path(path).resolve().relative_to(PROJECT_ROOT.resolve())).replace("\\", "/")


def sanitize_json(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(key): sanitize_json(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [sanitize_json(item) for item in value]
    if isinstance(value, np.ndarray):
        return sanitize_json(value.tolist())
    if isinstance(value, (np.floating,)):
        value = float(value)
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.bool_,)):
        return bool(value)
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    return value


def atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + ".tmp")
    temp.write_text(text, encoding="utf-8")
    os.replace(temp, path)


def write_json(path: Path, payload: object) -> None:
    atomic_write_text(
        path,
        json.dumps(sanitize_json(payload), indent=2, ensure_ascii=False, allow_nan=False) + "\n",
    )


def read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def write_csv(path: Path, fieldnames: list[str], rows: Iterable[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + ".tmp")
    with temp.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    os.replace(temp, path)


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def group_ends(sorted_scores: np.ndarray) -> np.ndarray:
    if sorted_scores.size == 0:
        return np.empty(0, dtype=np.int64)
    return np.r_[np.flatnonzero(np.diff(sorted_scores) != 0), sorted_scores.size - 1].astype(np.int64)


def average_precision(y_true: np.ndarray, scores: np.ndarray) -> float:
    y = np.asarray(y_true, dtype=np.int8)
    s = np.asarray(scores, dtype=np.float64)
    if y.size == 0 or s.size != y.size:
        raise ValueError("invalid AP inputs")
    if not np.all(np.isfinite(s)):
        raise ValueError("non-finite AP scores")
    total_positive = int(y.sum())
    if total_positive == 0:
        raise ValueError("AP undefined without positives")
    order = np.argsort(-s, kind="mergesort")
    y_sorted = y[order]
    s_sorted = s[order]
    ends = group_ends(s_sorted)
    cumulative_tp = np.cumsum(y_sorted, dtype=np.int64)
    tp = cumulative_tp[ends]
    fp = (ends + 1) - tp
    precision = tp / np.maximum(tp + fp, 1)
    recall = tp / total_positive
    previous_recall = 0.0
    ap = 0.0
    for precision_value, recall_value in zip(precision, recall):
        ap += (float(recall_value) - previous_recall) * float(precision_value)
        previous_recall = float(recall_value)
    return float(ap)


def roc_auc(y_true: np.ndarray, scores: np.ndarray) -> float:
    y = np.asarray(y_true, dtype=np.int8)
    s = np.asarray(scores, dtype=np.float64)
    positive = int(y.sum())
    negative = int(y.size - positive)
    if positive == 0 or negative == 0:
        raise ValueError("ROC-AUC undefined without both classes")
    order = np.argsort(s, kind="mergesort")
    sorted_scores = s[order]
    sorted_labels = y[order]
    ranks = np.empty(sorted_scores.size, dtype=np.float64)
    start = 0
    while start < sorted_scores.size:
        end = start
        while end + 1 < sorted_scores.size and sorted_scores[end + 1] == sorted_scores[start]:
            end += 1
        average_rank = (start + 1 + end + 1) / 2.0
        ranks[start : end + 1] = average_rank
        start = end + 1
    positive_rank_sum = float(ranks[sorted_labels == 1].sum())
    return float(
        (positive_rank_sum - positive * (positive + 1) / 2.0) / (positive * negative)
    )


def best_f1_threshold(y_true: np.ndarray, scores: np.ndarray) -> dict[str, float | int]:
    y = np.asarray(y_true, dtype=np.int8)
    s = np.asarray(scores, dtype=np.float64)
    if y.size == 0 or s.size != y.size:
        raise ValueError("invalid threshold inputs")
    total_positive = int(y.sum())
    if total_positive == 0:
        raise ValueError("threshold undefined without positives")
    order = np.argsort(-s, kind="mergesort")
    y_sorted = y[order]
    s_sorted = s[order]
    ends = group_ends(s_sorted)
    cumulative_tp = np.cumsum(y_sorted, dtype=np.int64)
    tp = cumulative_tp[ends]
    fp = (ends + 1) - tp
    fn = total_positive - tp
    precision = tp / np.maximum(tp + fp, 1)
    recall = tp / total_positive
    f1 = 2.0 * precision * recall / np.maximum(precision + recall, 1e-12)
    thresholds = s_sorted[ends]
    best_index = max(
        range(thresholds.size),
        key=lambda index: (
            float(f1[index]),
            float(precision[index]),
            float(thresholds[index]),
            -abs(float(thresholds[index]) - 0.5),
        ),
    )
    return {
        "threshold": float(thresholds[best_index]),
        "f1": float(f1[best_index]),
        "precision": float(precision[best_index]),
        "recall": float(recall[best_index]),
        "tp": int(tp[best_index]),
        "fp": int(fp[best_index]),
        "fn": int(fn[best_index]),
        "predicted_positive": int(tp[best_index] + fp[best_index]),
    }


def validation_metrics(logits: torch.Tensor, targets: torch.Tensor) -> dict[str, Any]:
    logits = logits.float()
    targets = targets.float()
    loss = float(F.binary_cross_entropy_with_logits(logits, targets).item())
    probabilities = torch.sigmoid(logits).numpy().astype(np.float64)
    labels = targets.numpy().astype(np.int8)
    brier = float(np.mean((probabilities - labels.astype(np.float64)) ** 2))
    ap = average_precision(labels, probabilities)
    auc = roc_auc(labels, probabilities)
    threshold = best_f1_threshold(labels, probabilities)
    predictions = probabilities >= float(threshold["threshold"])
    tp = int(np.sum(predictions & (labels == 1)))
    fp = int(np.sum(predictions & (labels == 0)))
    tn = int(np.sum(~predictions & (labels == 0)))
    fn = int(np.sum(~predictions & (labels == 1)))
    accuracy = float((tp + tn) / labels.size)
    predicted_prevalence = float((tp + fp) / labels.size)
    sensitivity = float(tp / (tp + fn)) if (tp + fn) > 0 else 0.0
    ppv = float(tp / (tp + fp)) if (tp + fp) > 0 else 0.0
    return {
        "loss_unweighted": loss,
        "log_loss_unweighted": loss,
        "brier": brier,
        "average_precision": ap,
        "roc_auc": auc,
        **threshold,
        "tn": tn,
        "accuracy": accuracy,
        "predicted_prevalence": predicted_prevalence,
        "sensitivity": sensitivity,
        "positive_predictive_value": ppv,
        "confusion_matrix": {"tp": tp, "fp": fp, "tn": tn, "fn": fn},
    }


class MEMORYSTATUSEX(ctypes.Structure):
    _fields_ = [
        ("dwLength", wintypes.DWORD),
        ("dwMemoryLoad", wintypes.DWORD),
        ("ullTotalPhys", ctypes.c_ulonglong),
        ("ullAvailPhys", ctypes.c_ulonglong),
        ("ullTotalPageFile", ctypes.c_ulonglong),
        ("ullAvailPageFile", ctypes.c_ulonglong),
        ("ullTotalVirtual", ctypes.c_ulonglong),
        ("ullAvailVirtual", ctypes.c_ulonglong),
        ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
    ]


class PROCESS_MEMORY_COUNTERS(ctypes.Structure):
    _fields_ = [
        ("cb", wintypes.DWORD),
        ("PageFaultCount", wintypes.DWORD),
        ("PeakWorkingSetSize", ctypes.c_size_t),
        ("WorkingSetSize", ctypes.c_size_t),
        ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
        ("QuotaPagedPoolUsage", ctypes.c_size_t),
        ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
        ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
        ("PagefileUsage", ctypes.c_size_t),
        ("PeakPagefileUsage", ctypes.c_size_t),
    ]


KERNEL32 = ctypes.WinDLL("kernel32", use_last_error=True)
PSAPI = ctypes.WinDLL("psapi", use_last_error=True)
KERNEL32.GlobalMemoryStatusEx.argtypes = [ctypes.POINTER(MEMORYSTATUSEX)]
KERNEL32.GlobalMemoryStatusEx.restype = wintypes.BOOL
KERNEL32.GetCurrentProcess.restype = wintypes.HANDLE
PSAPI.GetProcessMemoryInfo.argtypes = [
    wintypes.HANDLE,
    ctypes.POINTER(PROCESS_MEMORY_COUNTERS),
    wintypes.DWORD,
]
PSAPI.GetProcessMemoryInfo.restype = wintypes.BOOL


def system_memory_bytes() -> tuple[int, int]:
    status = MEMORYSTATUSEX()
    status.dwLength = ctypes.sizeof(MEMORYSTATUSEX)
    if not KERNEL32.GlobalMemoryStatusEx(ctypes.byref(status)):
        raise OSError(ctypes.get_last_error(), "GlobalMemoryStatusEx failed")
    return int(status.ullTotalPhys), int(status.ullAvailPhys)


def process_memory_bytes() -> tuple[int, int]:
    counters = PROCESS_MEMORY_COUNTERS()
    counters.cb = ctypes.sizeof(PROCESS_MEMORY_COUNTERS)
    handle = KERNEL32.GetCurrentProcess()
    if not PSAPI.GetProcessMemoryInfo(handle, ctypes.byref(counters), counters.cb):
        raise OSError(ctypes.get_last_error(), "GetProcessMemoryInfo failed")
    return int(counters.WorkingSetSize), int(counters.PeakWorkingSetSize)


class ResourceMonitor(threading.Thread):
    def __init__(self, interval_seconds: float = 1.0) -> None:
        super().__init__(daemon=True)
        self.interval_seconds = float(interval_seconds)
        self._stop_event = threading.Event()
        self._lock = threading.Lock()
        total, available = system_memory_bytes()
        self.system_total_bytes = total
        self.system_used_baseline_bytes = total - available
        self.system_used_peak_bytes = self.system_used_baseline_bytes
        self.system_available_min_bytes = available
        self.main_working_set_peak_bytes = 0
        self.process_lifetime_peak_bytes = 0
        self.samples = 0

    def run(self) -> None:
        while not self._stop_event.is_set():
            self._sample()
            self._stop_event.wait(self.interval_seconds)

    def _sample(self) -> None:
        total, available = system_memory_bytes()
        working_set, lifetime_peak = process_memory_bytes()
        used = total - available
        with self._lock:
            self.system_total_bytes = total
            self.system_used_peak_bytes = max(self.system_used_peak_bytes, used)
            self.system_available_min_bytes = min(self.system_available_min_bytes, available)
            self.main_working_set_peak_bytes = max(self.main_working_set_peak_bytes, working_set)
            self.process_lifetime_peak_bytes = max(self.process_lifetime_peak_bytes, lifetime_peak)
            self.samples += 1

    def stop(self) -> None:
        self._stop_event.set()
        self.join(timeout=5.0)

    def snapshot(self) -> dict[str, int]:
        with self._lock:
            return {
                "system_total_bytes": int(self.system_total_bytes),
                "system_used_baseline_bytes": int(self.system_used_baseline_bytes),
                "system_used_peak_bytes": int(self.system_used_peak_bytes),
                "system_available_min_bytes": int(self.system_available_min_bytes),
                "main_working_set_peak_bytes": int(self.main_working_set_peak_bytes),
                "process_lifetime_peak_bytes": int(self.process_lifetime_peak_bytes),
                "samples": int(self.samples),
            }


def run_text(command: list[str], timeout: int = 15) -> str | None:
    try:
        return subprocess.check_output(
            command,
            text=True,
            stderr=subprocess.STDOUT,
            timeout=timeout,
        ).strip()
    except Exception:
        return None


def stats_or_none(values: list[float]) -> dict[str, float] | None:
    if not values:
        return None
    array = np.asarray(values, dtype=np.float64)
    return {
        "mean": float(array.mean()),
        "min": float(array.min()),
        "max": float(array.max()),
        "median": float(np.median(array)),
        "count": int(array.size),
    }


class GpuMonitor(threading.Thread):
    def __init__(self, interval_seconds: float = 2.0) -> None:
        super().__init__(daemon=True)
        self.interval_seconds = float(interval_seconds)
        self._stop_event = threading.Event()
        self._lock = threading.Lock()
        self.temperature_c: list[float] = []
        self.utilization_pct: list[float] = []
        self.memory_used_mib: list[float] = []
        self.errors: list[str] = []

    def run(self) -> None:
        while not self._stop_event.is_set():
            text = run_text(
                [
                    "nvidia-smi",
                    "--query-gpu=temperature.gpu,utilization.gpu,memory.used,memory.total",
                    "--format=csv,noheader,nounits",
                ]
            )
            if text:
                first = text.splitlines()[0]
                parts = [part.strip() for part in first.split(",")]
                if len(parts) >= 4:
                    try:
                        temperature = float(parts[0])
                        utilization = float(parts[1])
                        used = float(parts[2])
                        with self._lock:
                            self.temperature_c.append(temperature)
                            self.utilization_pct.append(utilization)
                            self.memory_used_mib.append(used)
                    except ValueError:
                        with self._lock:
                            self.errors.append(f"parse failure: {first}")
            else:
                with self._lock:
                    self.errors.append("nvidia-smi unavailable")
            self._stop_event.wait(self.interval_seconds)

    def stop(self) -> None:
        self._stop_event.set()
        self.join(timeout=5.0)

    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            return {
                "temperature_c": stats_or_none(self.temperature_c),
                "utilization_pct": stats_or_none(self.utilization_pct),
                "memory_used_mib": stats_or_none(self.memory_used_mib),
                "samples": len(self.temperature_c),
                "errors": list(self.errors[-5:]),
            }


class MLPFileDataset(Dataset):
    def __init__(self, path: Path, samples: int) -> None:
        self.path = str(path)
        self.samples = int(samples)
        self._x: np.ndarray | None = None
        self._y: np.ndarray | None = None

    def __len__(self) -> int:
        return self.samples

    def _ensure(self) -> None:
        if self._x is not None:
            return
        with np.load(self.path, allow_pickle=False) as payload:
            self._x = payload["X"].astype(np.float32, copy=False)
            self._y = payload["y"].astype(np.int8, copy=False)
        if self._x.shape != (self.samples, HISTORY_DAYS):
            raise ValueError(f"unexpected MLP X shape: {self._x.shape}")
        if self._y.shape != (self.samples,):
            raise ValueError(f"unexpected MLP y shape: {self._y.shape}")
        if not np.all(np.isfinite(self._x)):
            raise ValueError("MLP X contains non-finite values")

    def __getstate__(self) -> dict[str, Any]:
        state = self.__dict__.copy()
        state["_x"] = None
        state["_y"] = None
        return state

    def __getitem__(self, index: int) -> tuple[np.ndarray, np.int8]:
        self._ensure()
        assert self._x is not None and self._y is not None
        return self._x[int(index)], np.int8(self._y[int(index)])


class MLPArrayDataset(Dataset):
    def __init__(self, x: np.ndarray, y: np.ndarray) -> None:
        self.x = np.asarray(x, dtype=np.float32)
        self.y = np.asarray(y, dtype=np.int8)
        if self.x.ndim != 2 or self.x.shape[1] != HISTORY_DAYS:
            raise ValueError(f"unexpected fold MLP X shape: {self.x.shape}")
        if self.y.shape != (self.x.shape[0],):
            raise ValueError("fold MLP label shape mismatch")
        if not np.all(np.isfinite(self.x)):
            raise ValueError("fold MLP X contains non-finite values")

    def __len__(self) -> int:
        return int(self.x.shape[0])

    def __getitem__(self, index: int) -> tuple[np.ndarray, np.int8]:
        return self.x[int(index)], np.int8(self.y[int(index)])


class CNNDataset(Dataset):
    def __init__(
        self,
        sample_indices: np.ndarray,
        labels: np.ndarray,
        scope: str,
        split: str,
        fold_id: str | None,
        input_mode: str,
    ) -> None:
        if scope not in {"global", "fold"}:
            raise ValueError(f"unknown CNN scope: {scope}")
        if split not in {"train", "validation"}:
            raise ValueError("Task 13I never opens a test split")
        if input_mode not in {"normal", "center", "no_mask"}:
            raise ValueError(f"unknown CNN input mode: {input_mode}")
        self.sample_indices = np.asarray(sample_indices, dtype=np.int64)
        self.labels = np.asarray(labels, dtype=np.int8)
        if self.sample_indices.ndim != 1 or self.labels.shape != self.sample_indices.shape:
            raise ValueError("CNN dataset index/label shape mismatch")
        if self.sample_indices.size == 0:
            raise ValueError("empty CNN dataset")
        self.scope = scope
        self.split = split
        self.fold_id = fold_id
        self.input_mode = input_mode
        self.scaler_path = (
            SPATIAL_SCALER_PATH
            if scope == "global"
            else FOLD_ROOT / str(fold_id) / "spatial_scaler.json"
        )
        self.context_mask: np.ndarray | None = None
        if scope == "fold":
            manifest = np.load(FOLD_ROOT / str(fold_id) / "fold_manifest.npz", allow_pickle=False)
            context_key = "train_context_mask"
            self.context_mask = manifest[context_key].astype(bool, copy=True)
        self._extractor: PatchExtractor | None = None
        self._label_date_indices: np.ndarray | None = None
        self._target_storage_rows: np.ndarray | None = None
        self._target_storage_cols: np.ndarray | None = None
        self._scaler: GlobalObservationScaler | None = None

    def __len__(self) -> int:
        return int(self.sample_indices.size)

    def _ensure(self) -> None:
        if self._extractor is not None:
            return
        self._extractor = PatchExtractor(SERIES_PATH, LAND_MASK_PATH)
        with np.load(SAMPLE_INDEX_PATH, allow_pickle=False) as index:
            self._label_date_indices = index["label_date_indices"].astype(np.int64, copy=True)
            self._target_storage_rows = index["target_storage_rows"].astype(np.int64, copy=True)
            self._target_storage_cols = index["target_storage_cols"].astype(np.int64, copy=True)
        self._scaler = GlobalObservationScaler.from_dict(read_json(self.scaler_path))
        if int(self.sample_indices.min()) < 0 or int(self.sample_indices.max()) >= int(
            self._label_date_indices.size
        ):
            raise ValueError("CNN sample index outside sample-index range")
        if np.unique(self.sample_indices).size != self.sample_indices.size:
            raise ValueError("duplicate CNN sample indices")

    def __getstate__(self) -> dict[str, Any]:
        state = self.__dict__.copy()
        state["_extractor"] = None
        state["_label_date_indices"] = None
        state["_target_storage_rows"] = None
        state["_target_storage_cols"] = None
        state["_scaler"] = None
        return state

    def _fold_sample_context_mask(self, global_index: int) -> np.ndarray:
        assert (
            self._target_storage_rows is not None
            and self._target_storage_cols is not None
            and self.context_mask is not None
        )
        row = int(self._target_storage_rows[global_index])
        col = int(self._target_storage_cols[global_index])
        rows = np.arange(row - 3, row + 4)
        cols = np.arange(col - 3, col + 4)
        inside = (
            (rows[:, None] >= 0)
            & (rows[:, None] < self.context_mask.shape[0])
            & (cols[None, :] >= 0)
            & (cols[None, :] < self.context_mask.shape[1])
        )
        clipped_rows = np.clip(rows, 0, self.context_mask.shape[0] - 1)
        clipped_cols = np.clip(cols, 0, self.context_mask.shape[1] - 1)
        return self.context_mask[np.ix_(clipped_rows, clipped_cols)] & inside

    def __getitem__(self, index: int) -> tuple[np.ndarray, np.int8]:
        self._ensure()
        assert self._extractor is not None
        assert self._label_date_indices is not None
        assert self._target_storage_rows is not None
        assert self._target_storage_cols is not None
        assert self._scaler is not None
        global_index = int(self.sample_indices[int(index)])
        label_date_index = int(self._label_date_indices[global_index])
        row = int(self._target_storage_rows[global_index])
        col = int(self._target_storage_cols[global_index])
        raw_patch = self._extractor.extract_center(label_date_index, row, col)
        if self.scope == "global":
            allowed_context = raw_patch[:, 1, :, :] > 0.5
        else:
            allowed_context = (raw_patch[:, 1, :, :] > 0.5) & self._fold_sample_context_mask(
                global_index
            )[None, :, :]
        precipitation = raw_patch[:, 0, :, :]
        scaled = self._scaler.transform(precipitation)
        scaled = np.where(allowed_context, scaled, 0.0).astype(np.float32)
        if self.input_mode == "no_mask":
            patch = scaled
            if patch.shape != (HISTORY_DAYS, PATCH_SIZE, PATCH_SIZE):
                raise RuntimeError(f"unexpected no-mask patch shape: {patch.shape}")
        else:
            patch = np.stack(
                [scaled, allowed_context.astype(np.float32)],
                axis=1,
            ).reshape(HISTORY_DAYS * 2, PATCH_SIZE, PATCH_SIZE)
            if self.input_mode == "center":
                center_only = np.zeros_like(patch)
                center_only[:, PATCH_SIZE // 2, PATCH_SIZE // 2] = patch[
                    :, PATCH_SIZE // 2, PATCH_SIZE // 2
                ]
                patch = center_only
            if patch.shape != (HISTORY_DAYS * 2, PATCH_SIZE, PATCH_SIZE):
                raise RuntimeError(f"unexpected CNN patch shape: {patch.shape}")
        if not np.all(np.isfinite(patch)):
            raise RuntimeError("non-finite CNN patch")
        return patch, np.int8(self.labels[int(index)])


def worker_init(worker_id: int) -> None:
    seed = int(torch.initial_seed()) % (2**32)
    np.random.seed(seed + worker_id)
    random.seed(seed + worker_id)


def make_loader(dataset: Dataset, spec: dict[str, Any], shuffle: bool) -> DataLoader:
    generator = torch.Generator()
    generator.manual_seed(int(spec["seed"]))
    return DataLoader(
        dataset=dataset,
        batch_size=int(spec["batch_size"]),
        shuffle=shuffle,
        num_workers=NUM_WORKERS,
        pin_memory=True,
        drop_last=False,
        generator=generator,
        worker_init_fn=worker_init,
        persistent_workers=True,
        prefetch_factor=2,
        multiprocessing_context="spawn",
    )


def environment_snapshot(seed: int = 42) -> dict[str, Any]:
    total_ram, available_ram = system_memory_bytes()
    gpu_smi = run_text(
        [
            "nvidia-smi",
            "--query-gpu=name,driver_version,memory.total,temperature.gpu,utilization.gpu",
            "--format=csv,noheader,nounits",
        ]
    )
    properties = torch.cuda.get_device_properties(0)
    free_before, gpu_total = torch.cuda.mem_get_info()
    return {
        "timestamp_utc": utc_now(),
        "hostname": socket.gethostname(),
        "platform": platform.platform(),
        "python_version": sys.version,
        "python_executable": sys.executable,
        "torch_version": torch.__version__,
        "torch_cuda_version": torch.version.cuda,
        "cudnn_version": torch.backends.cudnn.version(),
        "cuda_available": bool(torch.cuda.is_available()),
        "gpu_name": torch.cuda.get_device_name(0),
        "gpu_capability": list(torch.cuda.get_device_capability(0)),
        "gpu_total_memory_bytes": int(gpu_total),
        "gpu_total_memory_gib": bytes_to_gib(gpu_total),
        "gpu_free_at_start_bytes": int(free_before),
        "gpu_free_at_start_gib": bytes_to_gib(free_before),
        "gpu_multiprocessor_count": int(properties.multi_processor_count),
        "gpu_driver_and_smi": gpu_smi,
        "cpu_count": os.cpu_count(),
        "ram_total_bytes": int(total_ram),
        "ram_total_gib": bytes_to_gib(total_ram),
        "ram_available_at_start_bytes": int(available_ram),
        "ram_available_at_start_gib": bytes_to_gib(available_ram),
        "torch_num_threads": int(torch.get_num_threads()),
        "torch_num_interop_threads": int(torch.get_num_interop_threads()),
        "cudnn_benchmark": bool(torch.backends.cudnn.benchmark),
        "cudnn_deterministic": bool(torch.backends.cudnn.deterministic),
        "seed": int(seed),
    }


def load_manifest(fold_id: str) -> dict[str, Any]:
    path = FOLD_ROOT / fold_id / "fold_manifest.npz"
    with np.load(path, allow_pickle=False) as payload:
        return {
            "train_sample_index": payload["train_sample_index"].astype(np.int64, copy=True),
            "validation_sample_index": payload["validation_sample_index"].astype(
                np.int64, copy=True
            ),
            "holdout_cell_positions": payload["holdout_cell_positions"].astype(
                np.int16, copy=True
            ),
            "buffer_cell_positions": payload["buffer_cell_positions"].astype(
                np.int16, copy=True
            ),
            "train_cell_positions": payload["train_cell_positions"].astype(np.int16, copy=True),
            "train_context_mask": payload["train_context_mask"].astype(bool, copy=True),
            "test_context_mask": payload["test_context_mask"].astype(bool, copy=True),
            "min_train_holdout_chebyshev": int(payload["min_train_holdout_chebyshev"]),
            "train_holdout_direct_overlap_pair_count": int(
                payload["train_holdout_direct_overlap_pair_count"]
            ),
            "path": relative_path(path),
            "sha256": sha256_file(path),
        }


def load_fold_counts() -> dict[str, dict[str, Any]]:
    rows = read_csv(FOLD_COUNTS_PATH)
    result: dict[str, dict[str, Any]] = {}
    for row in rows:
        if row["scheme"] != FOLD_SCHEME or row["buffer_width_cells"] != str(FOLD_BUFFER):
            continue
        fold = str(row["fold_block"])
        result[fold] = {
            "fold_id": row["fold_id"],
            "train_samples": int(row["train_samples"]),
            "train_positive": int(row["train_positive"]),
            "validation_samples": int(row["validation_samples"]),
            "validation_positive": int(row["validation_positive"]),
            "holdout_cells": int(row["holdout_cells"]),
            "buffer_cells": int(row["buffer_cells"]),
            "train_cells": int(row["train_cells"]),
            "min_train_holdout_chebyshev": int(row["min_train_holdout_chebyshev"]),
            "train_holdout_direct_overlap_pair_count": int(
                row["train_holdout_direct_overlap_pair_count"]
            ),
        }
    if set(result) != set(FOLD_IDS):
        raise RuntimeError(f"unexpected primary fold ids in fold_counts.csv: {sorted(result)}")
    return result


def load_global_split_data() -> dict[str, Any]:
    with np.load(TRAIN_NPZ, allow_pickle=False) as train:
        train_x = train["X"]
        train_y = train["y"].astype(np.int8, copy=True)
        train_indices = train["sample_index"].astype(np.int64, copy=True)
    with np.load(VALIDATION_NPZ, allow_pickle=False) as validation:
        validation_x = validation["X"]
        validation_y = validation["y"].astype(np.int8, copy=True)
        validation_indices = validation["sample_index"].astype(np.int64, copy=True)
    return {
        "train_x": train_x,
        "train_y": train_y,
        "train_indices": train_indices,
        "validation_x": validation_x,
        "validation_y": validation_y,
        "validation_indices": validation_indices,
    }


_RAW_X_CACHE: np.ndarray | None = None


def raw_mlp_x() -> np.ndarray:
    global _RAW_X_CACHE
    if _RAW_X_CACHE is None:
        with np.load(MLP_RAW_PATH, allow_pickle=False) as payload:
            _RAW_X_CACHE = payload["X"].astype(np.float32, copy=True)
    return _RAW_X_CACHE


def load_fold_arrays(fold_id: str, counts: dict[str, dict[str, Any]]) -> dict[str, Any]:
    manifest = load_manifest(fold_id)
    train_indices = manifest["train_sample_index"]
    validation_indices = manifest["validation_sample_index"]
    expected = counts[fold_id]
    if train_indices.size != expected["train_samples"]:
        raise RuntimeError(f"{fold_id} train sample count mismatch")
    if validation_indices.size != expected["validation_samples"]:
        raise RuntimeError(f"{fold_id} validation sample count mismatch")
    with np.load(SAMPLE_INDEX_PATH, allow_pickle=False) as sample_index:
        labels = sample_index["labels"].astype(np.int8, copy=False)
        train_y = labels[train_indices].astype(np.int8, copy=True)
        validation_y = labels[validation_indices].astype(np.int8, copy=True)
        if not np.all(sample_index["split"][train_indices].astype(str) == "train"):
            raise RuntimeError(f"{fold_id} train indices include non-train dates")
        if not np.all(sample_index["split"][validation_indices].astype(str) == "validation"):
            raise RuntimeError(f"{fold_id} validation indices include non-validation dates")
    if int(train_y.sum()) != expected["train_positive"]:
        raise RuntimeError(f"{fold_id} train positive count mismatch")
    if int(validation_y.sum()) != expected["validation_positive"]:
        raise RuntimeError(f"{fold_id} validation positive count mismatch")
    scaler_payload = read_json(FOLD_ROOT / fold_id / "mlp_scaler.json")
    if scaler_payload.get("fit_split") != "train":
        raise RuntimeError(f"{fold_id} MLP scaler is not train-fit")
    if bool(scaler_payload.get("validation_or_test_used_in_fit")):
        raise RuntimeError(f"{fold_id} MLP scaler used validation or test")
    if int(scaler_payload.get("fit_samples", -1)) != train_indices.size:
        raise RuntimeError(f"{fold_id} MLP scaler fit sample count mismatch")
    scaler = GlobalObservationScaler.from_dict(scaler_payload)
    all_x = raw_mlp_x()
    x_train = scaler.transform(all_x[train_indices]).astype(np.float32)
    x_validation = scaler.transform(all_x[validation_indices]).astype(np.float32)
    return {
        "manifest": manifest,
        "train_indices": train_indices,
        "validation_indices": validation_indices,
        "train_x": x_train,
        "train_y": train_y,
        "validation_x": x_validation,
        "validation_y": validation_y,
        "pos_weight": float((train_y.size - int(train_y.sum())) / int(train_y.sum())),
        "scaler": scaler_payload,
        "counts": expected,
    }


def planned_hours_by_run(benchmark: dict[str, Any]) -> dict[str, float]:
    exact = {
        str(item["experiment_id"]): float(item["upper_bound_hours"])
        for item in benchmark["matrix_estimate"]["runs"]
    }
    family_fallback = {
        "MLP": float(exact["T11-MLP-M"]),
        "CNN": float(exact["T11-CNN-M"]),
    }
    result: dict[str, float] = {}
    for run_id in RUN_ORDER:
        spec = RUN_SPECS[run_id]
        upper = float(exact.get(run_id, family_fallback[spec["family"]]))
        result[run_id] = upper * CALIBRATION_FACTOR * OVERHEAD_FACTOR
    return result


def validate_matrix_contract() -> dict[str, Any]:
    rows = read_csv(MATRIX_PATH)
    selected = [
        row
        for row in rows
        if row["priority"] in {"P1", "P2"} and str(row["phase"]) != "5"
    ]
    selected_ids = [str(row["experiment_id"]) for row in selected]
    if set(selected_ids) != set(RUN_ORDER) or len(selected_ids) != len(RUN_ORDER):
        missing = sorted(set(selected_ids) - set(RUN_ORDER))
        extra = sorted(set(RUN_ORDER) - set(selected_ids))
        raise RuntimeError(f"mandatory matrix mismatch: missing={missing} extra={extra}")
    rows_by_id = {str(row["experiment_id"]): row for row in selected}
    for run_id in RUN_ORDER:
        row = rows_by_id[run_id]
        spec = RUN_SPECS[run_id]
        if row["architecture"].upper() != spec["family"]:
            raise RuntimeError(f"{run_id} architecture mismatch")
        if row["priority"] != spec["priority"]:
            raise RuntimeError(f"{run_id} priority mismatch")
        if float(row["learning_rate"]) != spec["learning_rate"]:
            raise RuntimeError(f"{run_id} learning rate mismatch")
        if float(row["dropout"]) != spec["dropout"]:
            raise RuntimeError(f"{run_id} dropout mismatch")
        if int(row["batch_size"]) != spec["batch_size"]:
            raise RuntimeError(f"{run_id} batch size mismatch")
        if int(row["max_epochs"]) != spec["max_epochs"]:
            raise RuntimeError(f"{run_id} max epochs mismatch")
        if int(row["seeds"]) != spec["seed"]:
            raise RuntimeError(f"{run_id} seed mismatch")
        scope = str(row["train_scope"])
        if spec["scope"] == "fold":
            expected_scope = f"fold_{spec['fold']}_train"
            if scope != expected_scope:
                raise RuntimeError(f"{run_id} fold train scope mismatch")
        elif scope != "global_train":
            raise RuntimeError(f"{run_id} global train scope mismatch")
    return {
        "matrix_path": relative_path(MATRIX_PATH),
        "matrix_sha256": sha256_file(MATRIX_PATH),
        "total_rows": len(rows),
        "mandatory_runs": len(RUN_ORDER),
        "required_count": 23,
        "selected_ids": list(RUN_ORDER),
        "excluded_phase_5": [str(row["experiment_id"]) for row in rows if str(row["phase"]) == "5"],
        "excluded_p3": [str(row["experiment_id"]) for row in rows if row["priority"] == "P3"],
        "selected_priority_counts": {
            priority: sum(1 for row in selected if row["priority"] == priority)
            for priority in ("P1", "P2")
        },
        "selected_family_counts": {
            "MLP": sum(1 for run_id in RUN_ORDER if RUN_SPECS[run_id]["family"] == "MLP"),
            "CNN": sum(1 for run_id in RUN_ORDER if RUN_SPECS[run_id]["family"] == "CNN"),
        },
    }


def validate_data_contract() -> tuple[dict[str, Any], dict[str, dict[str, Any]]]:
    counts = load_fold_counts()
    global_data = load_global_split_data()
    train_indices = global_data["train_indices"]
    validation_indices = global_data["validation_indices"]
    train_y = global_data["train_y"]
    validation_y = global_data["validation_y"]
    if train_indices.size != GLOBAL_TRAIN_SAMPLES or validation_indices.size != GLOBAL_VALIDATION_SAMPLES:
        raise RuntimeError("global sample count mismatch")
    if int(train_y.sum()) != GLOBAL_TRAIN_POSITIVES:
        raise RuntimeError("global train positive count mismatch")
    if int(validation_y.sum()) != GLOBAL_VALIDATION_POSITIVES:
        raise RuntimeError("global validation positive count mismatch")
    if not np.array_equal(train_indices, np.arange(GLOBAL_TRAIN_SAMPLES, dtype=np.int64)):
        raise RuntimeError("global train indices are not contiguous from zero")
    if int(validation_indices.min()) != GLOBAL_TRAIN_SAMPLES:
        raise RuntimeError("global validation indices do not start after train")
    if int(validation_indices.max()) != GLOBAL_TRAIN_SAMPLES + GLOBAL_VALIDATION_SAMPLES - 1:
        raise RuntimeError("global validation index maximum mismatch")
    if np.intersect1d(train_indices, validation_indices, assume_unique=True).size:
        raise RuntimeError("global train/validation overlap")
    pos_weight = float((train_y.size - int(train_y.sum())) / int(train_y.sum()))
    if not math.isclose(pos_weight, GLOBAL_POS_WEIGHT, rel_tol=0.0, abs_tol=1e-12):
        raise RuntimeError("global pos_weight mismatch")
    class_weights = read_json(CLASS_WEIGHTS_PATH)
    if class_weights.get("status") != "PASS" or bool(class_weights.get("validation_test_used")):
        raise RuntimeError("global class-weight metadata failed validation")
    mlp_scaler = read_json(MLP_SCALER_PATH)
    mlp_metadata = read_json(MLP_SCALER_METADATA_PATH)
    if mlp_scaler.get("fit_split") != "train" or mlp_metadata.get("fit_split") != "train":
        raise RuntimeError("global MLP scaler is not train-fit")
    if bool(mlp_metadata.get("validation_or_test_used_in_fit")):
        raise RuntimeError("global MLP scaler used validation or test")
    if bool(mlp_metadata.get("labels_used_in_fit")):
        raise RuntimeError("global MLP scaler used labels")
    spatial_metadata = read_json(SPATIAL_SCALER_METADATA_PATH)
    if spatial_metadata.get("fit_split") != "train":
        raise RuntimeError("global spatial scaler is not train-fit")
    if bool(spatial_metadata.get("validation_or_test_used_in_fit")):
        raise RuntimeError("global spatial scaler used validation or test")
    with np.load(SAMPLE_INDEX_PATH, allow_pickle=False) as sample_index:
        split = sample_index["split"].astype(str)
        labels = sample_index["labels"].astype(np.int8)
        label_dates = sample_index["label_date"].astype(str)
        split_counts = {name: int((split == name).sum()) for name in ("train", "validation", "test")}
        train_label_date_max = max(label_dates[train_indices].tolist())
        validation_label_date_min = min(label_dates[validation_indices].tolist())
        validation_label_date_max = max(label_dates[validation_indices].tolist())
        if not np.array_equal(labels[train_indices], train_y):
            raise RuntimeError("global train labels do not match sample_index")
        if not np.array_equal(labels[validation_indices], validation_y):
            raise RuntimeError("global validation labels do not match sample_index")
    if train_label_date_max > "2017-12-31":
        raise RuntimeError("global train label dates exceed approved range")
    if validation_label_date_min <= train_label_date_max:
        raise RuntimeError("global validation dates overlap train")
    if validation_label_date_max > "2021-12-31":
        raise RuntimeError("global validation label dates exceed approved range")
    fold_index_rows = read_csv(FOLD_INDEX_PATH)
    fold_index = {
        str(row["fold_block"]): row
        for row in fold_index_rows
        if row["scheme"] == FOLD_SCHEME and bool(row["primary"])
    }
    fold_audit: dict[str, Any] = {}
    for fold_id in FOLD_IDS:
        manifest = load_manifest(fold_id)
        expected_hash = fold_index[fold_id]["sha256"]
        if manifest["sha256"] != expected_hash:
            raise RuntimeError(f"{fold_id} fold manifest checksum mismatch")
        expected = counts[fold_id]
        if manifest["train_sample_index"].size != expected["train_samples"]:
            raise RuntimeError(f"{fold_id} train count mismatch")
        if manifest["validation_sample_index"].size != expected["validation_samples"]:
            raise RuntimeError(f"{fold_id} validation count mismatch")
        if manifest["holdout_cell_positions"].size != expected["holdout_cells"]:
            raise RuntimeError(f"{fold_id} holdout cell count mismatch")
        if manifest["buffer_cell_positions"].size != expected["buffer_cells"]:
            raise RuntimeError(f"{fold_id} buffer cell count mismatch")
        if manifest["train_cell_positions"].size != expected["train_cells"]:
            raise RuntimeError(f"{fold_id} train cell count mismatch")
        if manifest["min_train_holdout_chebyshev"] != 7:
            raise RuntimeError(f"{fold_id} minimum Chebyshev distance is not 7")
        if manifest["train_holdout_direct_overlap_pair_count"] != 0:
            raise RuntimeError(f"{fold_id} direct train-holdout overlap is not zero")
        fold_audit[fold_id] = {
            "fold_id": expected["fold_id"],
            "scheme": FOLD_SCHEME,
            "protocol": PROTOCOL,
            "buffer_width_cells": FOLD_BUFFER,
            "train_samples": int(manifest["train_sample_index"].size),
            "validation_samples": int(manifest["validation_sample_index"].size),
            "train_positive": expected["train_positive"],
            "validation_positive": expected["validation_positive"],
            "holdout_cells": int(manifest["holdout_cell_positions"].size),
            "buffer_cells": int(manifest["buffer_cell_positions"].size),
            "train_cells": int(manifest["train_cell_positions"].size),
            "min_train_holdout_chebyshev": manifest["min_train_holdout_chebyshev"],
            "train_holdout_direct_overlap_pair_count": manifest[
                "train_holdout_direct_overlap_pair_count"
            ],
            "manifest_path": manifest["path"],
            "manifest_sha256": manifest["sha256"],
            "train_context_shape": list(manifest["train_context_mask"].shape),
            "test_context_accessed": False,
            "test_sample_index_accessed": False,
        }
    data_access = {
        "train_npz": relative_path(TRAIN_NPZ),
        "validation_npz": relative_path(VALIDATION_NPZ),
        "sample_index_metadata": relative_path(SAMPLE_INDEX_PATH),
        "mlp_scaler": relative_path(MLP_SCALER_PATH),
        "spatial_scaler": relative_path(SPATIAL_SCALER_PATH),
        "class_weights": relative_path(CLASS_WEIGHTS_PATH),
        "global_train_samples": int(train_indices.size),
        "global_validation_samples": int(validation_indices.size),
        "global_train_positive": int(train_y.sum()),
        "global_validation_positive": int(validation_y.sum()),
        "global_train_sample_index_min": int(train_indices.min()),
        "global_train_sample_index_max": int(train_indices.max()),
        "global_validation_sample_index_min": int(validation_indices.min()),
        "global_validation_sample_index_max": int(validation_indices.max()),
        "global_train_label_date_max": train_label_date_max,
        "global_validation_label_date_min": validation_label_date_min,
        "global_validation_label_date_max": validation_label_date_max,
        "global_pos_weight": pos_weight,
        "global_split_counts": split_counts,
        "folds": fold_audit,
        "test_used": False,
    }
    checks = {
        "global_train_contiguous_from_zero": True,
        "global_train_validation_overlap": 0,
        "global_labels_match_sample_index": True,
        "global_pos_weight": pos_weight,
        "global_mlp_scaler_fit_split": mlp_scaler.get("fit_split"),
        "global_spatial_scaler_fit_split": spatial_metadata.get("fit_split"),
        "fold_manifest_hashes_verified": True,
        "fold_test_accessed": False,
    }
    return {"data_access": data_access, "checks": checks}, counts


def preflight() -> dict[str, Any]:
    if Path.cwd() != PROJECT_ROOT:
        raise RuntimeError(f"run from project root: {PROJECT_ROOT}")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required")
    matrix = validate_matrix_contract()
    benchmark = read_json(BENCHMARK_PATH)
    if benchmark.get("status") != "ok":
        raise RuntimeError("benchmark results are not ok")
    planned = planned_hours_by_run(benchmark)
    if len(planned) != 23:
        raise RuntimeError("planned-hours map does not cover 23 runs")
    data_contract, counts = validate_data_contract()
    parameter_checks = {}
    for run_id in RUN_ORDER:
        spec = RUN_SPECS[run_id]
        model = build_model(spec)
        parameters = model_parameter_count(model)
        if parameters != int(spec["parameters"]):
            raise RuntimeError(
                f"{run_id} parameter count mismatch: {parameters} != {spec['parameters']}"
            )
        parameter_checks[run_id] = parameters
        del model
    global_data = load_global_split_data()
    fold_arrays = load_fold_arrays("B1", counts)
    mlp_probe = np.stack(
        [global_data["train_x"][0], fold_arrays["train_x"][0]], axis=0
    ).astype(np.float32)
    global_indices = global_data["train_indices"][:1]
    global_labels = global_data["train_y"][:1]
    fold_indices = fold_arrays["train_indices"][:1]
    fold_labels = fold_arrays["train_y"][:1]
    sample_shapes: dict[str, list[int]] = {}
    probe_models: dict[str, nn.Module] = {}
    dataset_probes = [
        ("global_normal", "global", None, "normal", global_indices, global_labels),
        ("global_center", "global", None, "center", global_indices, global_labels),
        ("global_no_mask", "global", None, "no_mask", global_indices, global_labels),
        ("fold_normal", "fold", "B1", "normal", fold_indices, fold_labels),
    ]
    for name, scope, fold_id, input_mode, indices, labels in dataset_probes:
        dataset = CNNDataset(indices, labels, scope, "train", fold_id, input_mode)
        sample, label = dataset[0]
        sample_shapes[name] = list(sample.shape)
        if not np.all(np.isfinite(sample)):
            raise RuntimeError(f"{name} probe contains non-finite values")
        if int(label) not in {0, 1}:
            raise RuntimeError(f"{name} probe label is not binary")
        expected_channels = 7 if input_mode == "no_mask" else 14
        if sample.shape != (expected_channels, PATCH_SIZE, PATCH_SIZE):
            raise RuntimeError(f"{name} probe shape mismatch: {sample.shape}")
    for run_id in RUN_ORDER:
        spec = RUN_SPECS[run_id]
        model = build_model(spec).to(torch.device("cuda", 0))
        if spec["family"] == "MLP":
            probe = torch.from_numpy(mlp_probe).to(torch.device("cuda", 0))
        else:
            shape_key = (
                "fold_normal"
                if spec["scope"] == "fold"
                else f"global_{spec['input_mode']}"
            )
            sample_dataset = CNNDataset(
                fold_indices if spec["scope"] == "fold" else global_indices,
                fold_labels if spec["scope"] == "fold" else global_labels,
                spec["scope"],
                "train",
                spec["fold"],
                spec["input_mode"],
            )
            sample = sample_dataset[0][0]
            probe = torch.from_numpy(np.stack([sample, sample], axis=0)).to(
                torch.device("cuda", 0)
            )
            if list(sample.shape) != sample_shapes[shape_key]:
                raise RuntimeError(f"{run_id} probe shape differs from preflight sample")
        with torch.no_grad():
            logits = model(probe)
        if not bool(torch.isfinite(logits).all().item()):
            raise RuntimeError(f"{run_id} model probe produced non-finite logits")
        if logits.ndim != 1 or int(logits.shape[0]) != 2:
            raise RuntimeError(f"{run_id} model probe logits shape mismatch")
        probe_models[run_id] = model.cpu()
        del model
        torch.cuda.empty_cache()
    planned_total = float(sum(planned.values()))
    preflight_payload = {
        "task": "13I",
        "status": "PASS",
        "generated_utc": utc_now(),
        "matrix": matrix,
        "environment": environment_snapshot(seed=42),
        "data_access": data_contract["data_access"],
        "checks": {
            **data_contract["checks"],
            "parameter_counts": parameter_checks,
            "cnn_probe_shapes": sample_shapes,
            "model_probes_passed": True,
        },
        "benchmark": {
            "path": relative_path(BENCHMARK_PATH),
            "matrix_upper_bound_hours": float(
                benchmark["matrix_estimate"]["totals_hours"]["upper_bound"]
            ),
            "calibration_factor": CALIBRATION_FACTOR,
            "overhead_factor": OVERHEAD_FACTOR,
            "planned_total_upper_hours": planned_total,
            "planned_run_hours": planned,
            "max_total_hours": MAX_TOTAL_HOURS,
            "fits_30h_budget": planned_total <= MAX_TOTAL_HOURS,
        },
        "test_used": False,
        "spatial_fold_used": True,
        "notes": [
            "Preflight is read-only and uses only train/validation data.",
            "No test sample index, test labels, test metrics, or test predictions are accessed.",
            "Fold validation uses the separate validation_sample_index key, not train_sample_index.",
        ],
    }
    for model in probe_models.values():
        del model
    torch.cuda.empty_cache()
    return preflight_payload


def append_log(run_id: str | None, message: str) -> None:
    line = f"[{utc_now()}] {message}"
    print(line, flush=True)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    with EXECUTION_LOG_PATH.open("a", encoding="utf-8") as handle:
        handle.write(line + "\n")
    if run_id is not None:
        run_dir = RUNS_DIR / run_id
        run_dir.mkdir(parents=True, exist_ok=True)
        with (run_dir / "run.log").open("a", encoding="utf-8") as handle:
            handle.write(line + "\n")


def train_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
) -> dict[str, Any]:
    model.train()
    total_loss = 0.0
    total_samples = 0
    data_wait_seconds = 0.0
    batches = 0
    torch.cuda.synchronize()
    start = time.perf_counter()
    iterator = iter(loader)
    while True:
        data_start = time.perf_counter()
        try:
            inputs, targets = next(iterator)
        except StopIteration:
            break
        data_wait_seconds += time.perf_counter() - data_start
        inputs = inputs.to(device, non_blocking=True)
        targets = targets.to(device, non_blocking=True).float()
        optimizer.zero_grad(set_to_none=True)
        logits = model(inputs)
        loss = criterion(logits, targets)
        if not bool(torch.isfinite(loss).all().item()):
            raise RuntimeError("non-finite training loss")
        loss.backward()
        clip_grad_norm_(model.parameters(), GRADIENT_CLIP)
        optimizer.step()
        batch_size = int(inputs.size(0))
        total_loss += float(loss.item()) * batch_size
        total_samples += batch_size
        batches += 1
    torch.cuda.synchronize()
    seconds = time.perf_counter() - start
    if total_samples == 0:
        raise RuntimeError("no training samples processed")
    return {
        "loss_weighted": total_loss / total_samples,
        "samples": int(total_samples),
        "batches": int(batches),
        "seconds": float(seconds),
        "samples_per_second": float(total_samples / seconds) if seconds > 0 else 0.0,
        "data_wait_seconds": float(data_wait_seconds),
        "data_wait_fraction": float(data_wait_seconds / seconds) if seconds > 0 else 0.0,
    }


@torch.no_grad()
def validate_epoch(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
) -> dict[str, Any]:
    model.eval()
    data_wait_seconds = 0.0
    first_batch_seconds = None
    batches = 0
    logits_parts: list[torch.Tensor] = []
    targets_parts: list[torch.Tensor] = []
    torch.cuda.synchronize()
    start = time.perf_counter()
    iterator = iter(loader)
    while True:
        data_start = time.perf_counter()
        try:
            inputs, targets = next(iterator)
        except StopIteration:
            break
        batch_wait = time.perf_counter() - data_start
        data_wait_seconds += batch_wait
        if first_batch_seconds is None:
            first_batch_seconds = batch_wait
        inputs = inputs.to(device, non_blocking=True)
        targets = targets.to(device, non_blocking=True).float()
        logits = model(inputs)
        logits_parts.append(logits.detach().cpu())
        targets_parts.append(targets.detach().cpu())
        batches += 1
    torch.cuda.synchronize()
    seconds = time.perf_counter() - start
    if not logits_parts:
        raise RuntimeError("no validation samples processed")
    logits = torch.cat(logits_parts).float()
    targets = torch.cat(targets_parts).float()
    metrics = validation_metrics(logits, targets)
    samples = int(targets.numel())
    metrics.update(
        {
            "samples": samples,
            "batches": int(batches),
            "seconds": float(seconds),
            "samples_per_second": float(samples / seconds) if seconds > 0 else 0.0,
            "data_wait_seconds": float(data_wait_seconds),
            "data_wait_fraction": float(data_wait_seconds / seconds) if seconds > 0 else 0.0,
            "first_batch_seconds": float(first_batch_seconds)
            if first_batch_seconds is not None
            else None,
        }
    )
    return metrics


def atomic_torch_save(payload: object, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + ".tmp")
    torch.save(payload, temp)
    os.replace(temp, path)


def save_checkpoint(
    path: Path,
    run_id: str,
    spec: dict[str, Any],
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    scheduler: torch.optim.lr_scheduler.ReduceLROnPlateau,
    epoch: int,
    best_ap: float,
    best_epoch: int,
    best_metrics: dict[str, Any] | None,
    epochs_without_improvement: int,
    history: list[dict[str, Any]],
    elapsed_seconds: float,
    started_utc: str,
    first_batch_seconds: float | None,
) -> None:
    payload = {
        "task": "13I",
        "run_id": run_id,
        "spec": spec,
        "epoch": int(epoch),
        "best_ap": float(best_ap) if math.isfinite(best_ap) else None,
        "best_epoch": int(best_epoch),
        "best_validation_metrics": best_metrics,
        "epochs_without_improvement": int(epochs_without_improvement),
        "history": history,
        "elapsed_seconds": float(elapsed_seconds),
        "started_utc": started_utc,
        "first_batch_seconds": first_batch_seconds,
        "model_state_dict": {key: value.detach().cpu() for key, value in model.state_dict().items()},
        "optimizer_state_dict": optimizer.state_dict(),
        "scheduler_state_dict": scheduler.state_dict(),
    }
    atomic_torch_save(payload, path)


def prepare_run_data(
    spec: dict[str, Any],
    counts: dict[str, dict[str, Any]],
    fold_cache: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    if spec["family"] == "MLP" and spec["scope"] == "global":
        train_dataset = MLPFileDataset(TRAIN_NPZ, GLOBAL_TRAIN_SAMPLES)
        validation_dataset = MLPFileDataset(VALIDATION_NPZ, GLOBAL_VALIDATION_SAMPLES)
        with np.load(TRAIN_NPZ, allow_pickle=False) as payload:
            train_y = payload["y"].astype(np.int8, copy=False)
        train_samples = GLOBAL_TRAIN_SAMPLES
        validation_samples = GLOBAL_VALIDATION_SAMPLES
        data_meta = {
            "scope": "global_train",
            "validation_scope": "global_validation",
            "train_samples": train_samples,
            "validation_samples": validation_samples,
            "train_positive": int(train_y.sum()),
            "validation_positive": GLOBAL_VALIDATION_POSITIVES,
            "scaler": "Task 10D global MLP log1p standard scaler",
            "fold": None,
        }
    elif spec["family"] == "MLP":
        fold_id = str(spec["fold"])
        if fold_id not in fold_cache:
            fold_cache[fold_id] = load_fold_arrays(fold_id, counts)
        fold_data = fold_cache[fold_id]
        train_dataset = MLPArrayDataset(fold_data["train_x"], fold_data["train_y"])
        validation_dataset = MLPArrayDataset(
            fold_data["validation_x"], fold_data["validation_y"]
        )
        train_y = fold_data["train_y"]
        train_samples = int(train_y.size)
        validation_samples = int(fold_data["validation_y"].size)
        data_meta = {
            "scope": f"fold_{fold_id}_train",
            "validation_scope": f"fold_{fold_id}_validation",
            "train_samples": train_samples,
            "validation_samples": validation_samples,
            "train_positive": int(train_y.sum()),
            "validation_positive": int(fold_data["validation_y"].sum()),
            "scaler": f"Task 10F fold {fold_id} MLP log1p standard scaler",
            "fold": fold_id,
            "fold_manifest_sha256": fold_data["manifest"]["sha256"],
        }
    else:
        global_data = load_global_split_data()
        if spec["scope"] == "global":
            train_indices = global_data["train_indices"]
            validation_indices = global_data["validation_indices"]
            train_y = global_data["train_y"]
            validation_y = global_data["validation_y"]
            fold_id = None
            scaler = "Task 10D global spatial standard scaler"
            data_meta = {
                "scope": "global_train",
                "validation_scope": "global_validation",
                "train_samples": int(train_indices.size),
                "validation_samples": int(validation_indices.size),
                "train_positive": int(train_y.sum()),
                "validation_positive": int(validation_y.sum()),
                "scaler": scaler,
                "fold": None,
            }
        else:
            fold_id = str(spec["fold"])
            if fold_id not in fold_cache:
                fold_cache[fold_id] = load_fold_arrays(fold_id, counts)
            fold_data = fold_cache[fold_id]
            train_indices = fold_data["train_indices"]
            validation_indices = fold_data["validation_indices"]
            with np.load(SAMPLE_INDEX_PATH, allow_pickle=False) as sample_index:
                labels = sample_index["labels"].astype(np.int8, copy=False)
                train_y = labels[train_indices].astype(np.int8, copy=True)
                validation_y = labels[validation_indices].astype(np.int8, copy=True)
            data_meta = {
                "scope": f"fold_{fold_id}_train",
                "validation_scope": f"fold_{fold_id}_validation",
                "train_samples": int(train_indices.size),
                "validation_samples": int(validation_indices.size),
                "train_positive": int(train_y.sum()),
                "validation_positive": int(validation_y.sum()),
                "scaler": f"Task 10F fold {fold_id} spatial standard scaler",
                "fold": fold_id,
                "fold_manifest_sha256": fold_data["manifest"]["sha256"],
            }
        train_dataset = CNNDataset(
            train_indices,
            train_y,
            spec["scope"],
            "train",
            fold_id,
            spec["input_mode"],
        )
        validation_dataset = CNNDataset(
            validation_indices,
            validation_y,
            spec["scope"],
            "validation",
            fold_id,
            spec["input_mode"],
        )
    positive = int(train_y.sum())
    if positive <= 0 or positive >= int(train_y.size):
        raise RuntimeError(f"{spec['id']} training split has invalid class counts")
    pos_weight = float((int(train_y.size) - positive) / positive)
    return {
        "train_dataset": train_dataset,
        "validation_dataset": validation_dataset,
        "pos_weight": pos_weight,
        "data_meta": data_meta,
    }


def result_summary(result: dict[str, Any]) -> dict[str, Any]:
    summary = result.get("summary", {})
    return {
        "run_id": result.get("run_id"),
        "family": result.get("config", {}).get("family"),
        "model": result.get("config", {}).get("model"),
        "priority": result.get("config", {}).get("priority"),
        "scope": result.get("data_access", {}).get("scope"),
        "fold": result.get("data_access", {}).get("fold"),
        "status": result.get("status"),
        "epochs_completed": summary.get("epochs_completed"),
        "max_epochs": summary.get("max_epochs"),
        "best_epoch": summary.get("best_epoch"),
        "best_validation_ap": summary.get("best_validation_ap"),
        "best_validation_roc_auc": (
            summary.get("best_validation_metrics") or {}
        ).get("roc_auc"),
        "best_validation_f1": (summary.get("best_validation_metrics") or {}).get("f1"),
        "best_threshold": (summary.get("best_validation_metrics") or {}).get("threshold"),
        "wall_seconds": summary.get("total_wall_seconds"),
        "wall_hours": summary.get("total_wall_hours"),
        "stop_reason": summary.get("stop_reason"),
        "checkpoint": summary.get("checkpoint"),
        "last_checkpoint": summary.get("last_checkpoint"),
        "error_type": result.get("error_type"),
        "error": result.get("error"),
    }


def run_single(
    spec: dict[str, Any],
    counts: dict[str, dict[str, Any]],
    state: dict[str, Any],
    fold_cache: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    run_id = str(spec["id"])
    run_dir = RUNS_DIR / run_id
    run_dir.mkdir(parents=True, exist_ok=True)
    result_path = run_dir / "result.json"
    history_path = run_dir / "history.json"
    best_path = run_dir / "best.pt"
    last_path = run_dir / "last.pt"
    if result_path.exists():
        existing = read_json(result_path)
        if existing.get("status") in {"completed", "early_stopped"}:
            if best_path.exists():
                append_log(run_id, f"skip completed run status={existing.get('status')}")
                return existing
    append_log(run_id, f"prepare run family={spec['family']} scope={spec['scope']} fold={spec['fold']}")
    prepared = prepare_run_data(spec, counts, fold_cache)
    train_loader = make_loader(prepared["train_dataset"], spec, shuffle=True)
    validation_loader = make_loader(prepared["validation_dataset"], spec, shuffle=False)
    device = torch.device("cuda", 0)
    torch.cuda.set_device(device)
    random.seed(int(spec["seed"]))
    np.random.seed(int(spec["seed"]))
    torch.manual_seed(int(spec["seed"]))
    torch.cuda.manual_seed_all(int(spec["seed"]))
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = False
    torch.use_deterministic_algorithms(False)
    torch.cuda.empty_cache()
    torch.cuda.synchronize()
    model = build_model(spec).to(device)
    parameters = model_parameter_count(model)
    if parameters != int(spec["parameters"]):
        raise RuntimeError(f"{run_id} parameter count mismatch: {parameters}")
    pos_weight = float(prepared["pos_weight"])
    criterion = nn.BCEWithLogitsLoss(
        pos_weight=torch.tensor(pos_weight, dtype=torch.float32, device=device)
    )
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=float(spec["learning_rate"]), weight_decay=float(spec["weight_decay"])
    )
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode="max",
        factor=SCHEDULER_FACTOR,
        patience=SCHEDULER_PATIENCE,
        min_lr=SCHEDULER_MIN_LR,
    )
    start_epoch = 1
    best_ap = -math.inf
    best_epoch = 0
    best_metrics: dict[str, Any] | None = None
    epochs_without_improvement = 0
    history: list[dict[str, Any]] = []
    previous_elapsed_seconds = 0.0
    started_utc = utc_now()
    first_batch_seconds: float | None = None
    resumed = False
    if last_path.exists():
        checkpoint = torch.load(last_path, map_location=device, weights_only=False)
        if checkpoint.get("run_id") != run_id:
            raise RuntimeError(f"{run_id} last checkpoint run id mismatch")
        model.load_state_dict(checkpoint["model_state_dict"])
        optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        scheduler.load_state_dict(checkpoint["scheduler_state_dict"])
        start_epoch = int(checkpoint["epoch"]) + 1
        best_ap = float(checkpoint["best_ap"]) if checkpoint.get("best_ap") is not None else -math.inf
        best_epoch = int(checkpoint.get("best_epoch", 0))
        best_metrics = checkpoint.get("best_validation_metrics")
        epochs_without_improvement = int(checkpoint.get("epochs_without_improvement", 0))
        history = list(checkpoint.get("history", []))
        previous_elapsed_seconds = float(checkpoint.get("elapsed_seconds", 0.0))
        started_utc = str(checkpoint.get("started_utc", started_utc))
        first_batch_seconds = checkpoint.get("first_batch_seconds")
        resumed = True
        if len(history) != start_epoch - 1:
            raise RuntimeError(f"{run_id} checkpoint history is inconsistent")
        append_log(
            run_id,
            f"resume from epoch={start_epoch - 1} best_epoch={best_epoch} best_ap={best_ap:.6f}",
        )
    else:
        append_log(
            run_id,
            f"start epoch=1 lr={spec['learning_rate']:.1e} batch={spec['batch_size']} "
            f"pos_weight={pos_weight:.6f}",
        )
    resource_monitor = ResourceMonitor()
    gpu_monitor = GpuMonitor()
    resource_monitor.start()
    gpu_monitor.start()
    torch.cuda.reset_peak_memory_stats()
    segment_start = time.perf_counter()
    early_stopped = False
    budget_stopped = False
    stop_reason = "completed_max_epochs"
    epochs = history
    try:
        if start_epoch == 1:
            probe_start = time.perf_counter()
            probe_iterator = iter(train_loader)
            next(probe_iterator)
            first_batch_seconds = time.perf_counter() - probe_start
            del probe_iterator
        for epoch in range(start_epoch, int(spec["max_epochs"]) + 1):
            elapsed_total_seconds = previous_elapsed_seconds + (time.perf_counter() - segment_start)
            elapsed_total_hours = elapsed_total_seconds / 3600.0
            if elapsed_total_hours >= MAX_TOTAL_HOURS:
                budget_stopped = True
                stop_reason = "budget_exhausted"
                append_log(run_id, f"stop before epoch={epoch}: matrix budget exhausted")
                break
            if history:
                mean_epoch_seconds = float(
                    np.mean([float(item["epoch_seconds"]) for item in history])
                )
                projected_hours = elapsed_total_hours + (
                    mean_epoch_seconds * (int(spec["max_epochs"]) - epoch + 1) / 3600.0
                )
                if projected_hours > MAX_TOTAL_HOURS:
                    budget_stopped = True
                    stop_reason = "budget_projection_exceeded"
                    append_log(
                        run_id,
                        f"stop before epoch={epoch}: projected={projected_hours:.3f}h "
                        f"> {MAX_TOTAL_HOURS:.1f}h",
                    )
                    break
            lr_start = float(optimizer.param_groups[0]["lr"])
            train_result = train_epoch(model, train_loader, criterion, optimizer, device)
            validation_result = validate_epoch(model, validation_loader, device)
            val_ap = float(validation_result["average_precision"])
            improved = val_ap > best_ap + EARLY_STOPPING_MIN_DELTA
            checkpoint_saved = False
            if improved:
                best_ap = val_ap
                best_epoch = epoch
                best_metrics = dict(validation_result)
                epochs_without_improvement = 0
                elapsed_seconds = previous_elapsed_seconds + (
                    time.perf_counter() - segment_start
                )
                save_checkpoint(
                    best_path,
                    run_id,
                    spec,
                    model,
                    optimizer,
                    scheduler,
                    epoch,
                    best_ap,
                    best_epoch,
                    best_metrics,
                    epochs_without_improvement,
                    history,
                    elapsed_seconds,
                    started_utc,
                    first_batch_seconds,
                )
                checkpoint_saved = True
            else:
                epochs_without_improvement += 1
            scheduler.step(val_ap)
            lr_after = float(optimizer.param_groups[0]["lr"])
            resource = resource_monitor.snapshot()
            epoch_payload = {
                "epoch": epoch,
                "lr_start": lr_start,
                "lr_after": lr_after,
                "train": train_result,
                "validation": validation_result,
                "epoch_seconds": float(train_result["seconds"] + validation_result["seconds"]),
                "epoch_samples_per_second": float(
                    (train_result["samples"] + validation_result["samples"])
                    / (train_result["seconds"] + validation_result["seconds"])
                ),
                "gpu_allocated_mib": bytes_to_mib(int(torch.cuda.memory_allocated())),
                "gpu_peak_allocated_mib": bytes_to_mib(int(torch.cuda.max_memory_allocated())),
                "gpu_reserved_mib": bytes_to_mib(int(torch.cuda.memory_reserved())),
                "gpu_peak_reserved_mib": bytes_to_mib(int(torch.cuda.max_memory_reserved())),
                "system_used_peak_gib": bytes_to_gib(resource["system_used_peak_bytes"]),
                "system_available_min_gib": bytes_to_gib(resource["system_available_min_bytes"]),
                "main_working_set_peak_mib": bytes_to_mib(resource["main_working_set_peak_bytes"]),
                "checkpoint_saved": checkpoint_saved,
                "is_best": improved,
                "epochs_without_improvement": epochs_without_improvement,
            }
            history.append(epoch_payload)
            elapsed_seconds = previous_elapsed_seconds + (time.perf_counter() - segment_start)
            save_checkpoint(
                last_path,
                run_id,
                spec,
                model,
                optimizer,
                scheduler,
                epoch,
                best_ap,
                best_epoch,
                best_metrics,
                epochs_without_improvement,
                history,
                elapsed_seconds,
                started_utc,
                first_batch_seconds,
            )
            append_log(
                run_id,
                f"epoch={epoch:02d} train_s={train_result['seconds']:.2f} "
                f"val_s={validation_result['seconds']:.2f} "
                f"train_loss={train_result['loss_weighted']:.6f} "
                f"val_loss={validation_result['loss_unweighted']:.6f} "
                f"val_ap={val_ap:.6f} val_auc={validation_result['roc_auc']:.6f} "
                f"val_brier={validation_result['brier']:.6f} "
                f"val_f1={validation_result['f1']:.6f} lr={lr_after:.3e} "
                f"best={improved} patience={epochs_without_improvement}",
            )
            if epochs_without_improvement >= EARLY_STOPPING_PATIENCE:
                early_stopped = True
                stop_reason = "early_stopping_patience"
                break
        total_seconds = previous_elapsed_seconds + (time.perf_counter() - segment_start)
    finally:
        if resource_monitor.is_alive():
            resource_monitor.stop()
        if gpu_monitor.is_alive():
            gpu_monitor.stop()
    if not best_path.exists() or best_metrics is None:
        raise RuntimeError(f"{run_id} finished without a best checkpoint")
    finished_utc = utc_now()
    resource = resource_monitor.snapshot()
    gpu = gpu_monitor.snapshot()
    total_train_seconds = sum(float(item["train"]["seconds"]) for item in history)
    total_validation_seconds = sum(float(item["validation"]["seconds"]) for item in history)
    total_train_samples = sum(int(item["train"]["samples"]) for item in history)
    total_validation_samples = sum(int(item["validation"]["samples"]) for item in history)
    status = (
        "early_stopped"
        if early_stopped
        else ("budget_stopped" if budget_stopped else "completed")
    )
    if not budget_stopped:
        stop_reason = "early_stopping_patience" if early_stopped else "completed_max_epochs"
    checkpoint_payload = {
        "path": relative_path(best_path),
        "size_bytes": int(best_path.stat().st_size),
        "sha256": sha256_file(best_path),
    }
    last_checkpoint_payload = {
        "path": relative_path(last_path),
        "size_bytes": int(last_path.stat().st_size),
        "sha256": sha256_file(last_path),
    }
    config = {
        "task": "13I",
        "run_id": run_id,
        **spec,
        "optimizer": "AdamW",
        "loss": "BCEWithLogitsLoss",
        "pos_weight": pos_weight,
        "gradient_clip_norm": GRADIENT_CLIP,
        "num_workers": NUM_WORKERS,
        "scheduler": {
            "name": "ReduceLROnPlateau",
            "mode": "max",
            "metric": "validation_average_precision",
            "factor": SCHEDULER_FACTOR,
            "patience": SCHEDULER_PATIENCE,
            "min_lr": SCHEDULER_MIN_LR,
        },
        "early_stopping": {
            "metric": "validation_average_precision",
            "patience": EARLY_STOPPING_PATIENCE,
            "min_delta": EARLY_STOPPING_MIN_DELTA,
        },
        "checkpoint_selection": "best validation average precision",
        "test_used": False,
        "resampling": False,
    }
    result = {
        "task": "13I",
        "run_id": run_id,
        "status": status,
        "generated_utc": finished_utc,
        "started_utc": started_utc,
        "finished_utc": finished_utc,
        "resumed": resumed,
        "config": config,
        "data_access": prepared["data_meta"],
        "epochs": history,
        "summary": {
            "epochs_completed": len(history),
            "max_epochs": int(spec["max_epochs"]),
            "early_stopped": early_stopped,
            "budget_stopped": budget_stopped,
            "stop_reason": stop_reason,
            "best_epoch": best_epoch,
            "best_validation_ap": float(best_ap) if math.isfinite(best_ap) else None,
            "best_validation_metrics": best_metrics,
            "total_wall_seconds": float(total_seconds),
            "total_wall_hours": float(total_seconds / 3600.0),
            "total_train_seconds": float(total_train_seconds),
            "total_validation_seconds": float(total_validation_seconds),
            "total_train_samples": int(total_train_samples),
            "total_validation_samples": int(total_validation_samples),
            "train_samples_per_second": float(total_train_samples / total_train_seconds)
            if total_train_seconds > 0
            else 0.0,
            "validation_samples_per_second": float(
                total_validation_samples / total_validation_seconds
            )
            if total_validation_seconds > 0
            else 0.0,
            "first_batch_seconds": first_batch_seconds,
            "peak_gpu_allocated_mib": bytes_to_mib(int(torch.cuda.max_memory_allocated())),
            "peak_gpu_reserved_mib": bytes_to_mib(int(torch.cuda.max_memory_reserved())),
            "peak_system_ram_gib": bytes_to_gib(resource["system_used_peak_bytes"]),
            "system_ram_total_gib": bytes_to_gib(resource["system_total_bytes"]),
            "system_ram_available_min_gib": bytes_to_gib(resource["system_available_min_bytes"]),
            "main_process_peak_mib": bytes_to_mib(resource["main_working_set_peak_bytes"]),
            "resource_monitor_samples": int(resource["samples"]),
            "gpu_monitor": gpu,
            "checkpoint": checkpoint_payload,
            "last_checkpoint": last_checkpoint_payload,
            "checkpoint_selection": "best validation average precision",
            "scheduler": config["scheduler"],
            "early_stopping": config["early_stopping"],
            "completed_normally": status == "completed",
        },
        "warnings": [
            "Validation-only run; no test labels, payloads, metrics, or predictions were used.",
            "No resampling, oversampling, undersampling, or SMOTE was used.",
            "Threshold is selected from validation F1 and is not applied to test in Task 13I.",
            "Peak system RAM includes all processes; DataLoader worker RSS is not separately instrumented.",
            "Spatial folds measure combined spatio-temporal generalisation, not pure spatial independence.",
        ],
    }
    write_json(history_path, {"run_id": run_id, "epochs": history})
    write_json(result_path, result)
    append_log(
        run_id,
        f"finished status={status} epochs={len(history)} best_epoch={best_epoch} "
        f"best_ap={best_ap:.6f} wall_h={total_seconds / 3600.0:.4f}",
    )
    torch.cuda.empty_cache()
    return result


def state_status_counts(state: dict[str, Any]) -> dict[str, int]:
    counts: dict[str, int] = {}
    for payload in state.get("runs", {}).values():
        status = str(payload.get("status", "pending"))
        counts[status] = counts.get(status, 0) + 1
    return counts


def write_status_outputs(state: dict[str, Any]) -> None:
    rows: list[dict[str, Any]] = []
    for run_id in RUN_ORDER:
        payload = state["runs"].get(run_id, {})
        rows.append(
            {
                "run_id": run_id,
                "family": RUN_SPECS[run_id]["family"],
                "priority": RUN_SPECS[run_id]["priority"],
                "scope": RUN_SPECS[run_id]["scope"],
                "fold": RUN_SPECS[run_id]["fold"] or "",
                "status": payload.get("status", "pending"),
                "planned_upper_hours": round(float(payload.get("planned_upper_hours", 0.0)), 6),
                "attempts": int(payload.get("attempts", 0)),
                "started_utc": payload.get("started_utc", ""),
                "finished_utc": payload.get("finished_utc", ""),
                "wall_hours": payload.get("wall_hours"),
                "best_epoch": payload.get("best_epoch"),
                "best_validation_ap": payload.get("best_validation_ap"),
                "best_validation_roc_auc": payload.get("best_validation_roc_auc"),
                "best_validation_f1": payload.get("best_validation_f1"),
                "stop_reason": payload.get("stop_reason"),
                "error_type": payload.get("error_type", ""),
                "error": payload.get("error", ""),
            }
        )
    fieldnames = list(rows[0].keys())
    write_csv(STATUS_CSV_PATH, fieldnames, rows)
    write_json(
        STATUS_JSON_PATH,
        {
            "task": "13I",
            "generated_utc": utc_now(),
            "status_counts": state_status_counts(state),
            "runs": rows,
        },
    )


def update_state_from_result(state: dict[str, Any], result: dict[str, Any]) -> None:
    run_id = str(result["run_id"])
    summary = result.get("summary", {})
    payload = state["runs"].setdefault(run_id, {})
    payload.update(
        {
            "status": result.get("status", "failed"),
            "started_utc": result.get("started_utc"),
            "finished_utc": result.get("finished_utc"),
            "wall_hours": summary.get("total_wall_hours"),
            "best_epoch": summary.get("best_epoch"),
            "best_validation_ap": summary.get("best_validation_ap"),
            "best_validation_roc_auc": (summary.get("best_validation_metrics") or {}).get(
                "roc_auc"
            ),
            "best_validation_f1": (summary.get("best_validation_metrics") or {}).get("f1"),
            "stop_reason": summary.get("stop_reason"),
            "error_type": result.get("error_type", ""),
            "error": result.get("error", ""),
        }
    )
    state["updated_utc"] = utc_now()
    write_json(STATE_PATH, state)


def remaining_budget_hours(state: dict[str, Any]) -> float:
    started = datetime.fromisoformat(str(state["budget_started_utc"]))
    elapsed = (datetime.now(timezone.utc) - started).total_seconds() / 3600.0
    return float(MAX_TOTAL_HOURS - elapsed)


def initialize_state(planned: dict[str, float]) -> dict[str, Any]:
    if STATE_PATH.exists():
        state = read_json(STATE_PATH)
    else:
        started = datetime.now(timezone.utc)
        state = {
            "task": "13I",
            "created_utc": started.isoformat(),
            "budget_started_utc": started.isoformat(),
            "budget_deadline_utc": (
                started.timestamp() + MAX_TOTAL_HOURS * 3600.0
            ),
            "max_total_hours": MAX_TOTAL_HOURS,
            "runs": {},
        }
        deadline = datetime.fromtimestamp(
            float(state["budget_deadline_utc"]), tz=timezone.utc
        )
        state["budget_deadline_utc"] = deadline.isoformat()
    for run_id in RUN_ORDER:
        payload = state["runs"].setdefault(run_id, {})
        payload.setdefault("status", "pending")
        payload.setdefault("attempts", 0)
        payload["planned_upper_hours"] = float(planned[run_id])
    state["planned_total_upper_hours"] = float(sum(planned.values()))
    state["updated_utc"] = utc_now()
    write_json(STATE_PATH, state)
    return state


def collect_results() -> list[dict[str, Any]]:
    results: list[dict[str, Any]] = []
    for run_id in RUN_ORDER:
        path = RUNS_DIR / run_id / "result.json"
        if path.exists():
            results.append(read_json(path))
    return results


def mean_sd_range(values: list[float]) -> dict[str, float | int | None]:
    finite = [float(value) for value in values if value is not None and math.isfinite(float(value))]
    if not finite:
        return {"count": 0, "mean": None, "sd": None, "min": None, "max": None, "range": None}
    array = np.asarray(finite, dtype=np.float64)
    return {
        "count": int(array.size),
        "mean": float(array.mean()),
        "sd": float(array.std(ddof=0)),
        "min": float(array.min()),
        "max": float(array.max()),
        "range": float(array.max() - array.min()),
    }


def build_matrix_results(state: dict[str, Any], preflight_payload: dict[str, Any]) -> dict[str, Any]:
    results = collect_results()
    compact = [result_summary(result) for result in results]
    for item in compact:
        run_state = state.get("runs", {}).get(str(item["run_id"]), {})
        item["attempts"] = int(run_state.get("attempts", 0))
    by_id = {str(item["run_id"]): item for item in compact}
    spatial_mlp = [
        by_id[f"T11-MLP-SPAT-B{index}"]["best_validation_ap"]
        for index in range(1, 5)
        if f"T11-MLP-SPAT-B{index}" in by_id
    ]
    spatial_cnn = [
        by_id[f"T11-CNN-SPAT-B{index}"]["best_validation_ap"]
        for index in range(1, 5)
        if f"T11-CNN-SPAT-B{index}" in by_id
    ]
    spatial_mlp_mean = float(np.mean(spatial_mlp)) if len(spatial_mlp) == 4 else None
    spatial_cnn_mean = float(np.mean(spatial_cnn)) if len(spatial_cnn) == 4 else None
    spatial_differences = []
    for index in range(1, 5):
        mlp = by_id.get(f"T11-MLP-SPAT-B{index}", {}).get("best_validation_ap")
        cnn = by_id.get(f"T11-CNN-SPAT-B{index}", {}).get("best_validation_ap")
        if mlp is not None and cnn is not None:
            spatial_differences.append(float(cnn) - float(mlp))
    seed_mlp = [
        by_id.get(run_id, {}).get("best_validation_ap")
        for run_id in ("T11-MLP-M", "T11-MLP-STAB-S43", "T11-MLP-STAB-S44")
    ]
    seed_cnn = [
        by_id.get(run_id, {}).get("best_validation_ap")
        for run_id in ("T11-CNN-M", "T11-CNN-STAB-S43", "T11-CNN-STAB-S44")
    ]
    completed_states = {"completed", "early_stopped"}
    completed = sum(1 for item in compact if item["status"] in completed_states)
    failed = sum(1 for item in compact if item["status"] == "failed")
    budget_stopped = sum(1 for item in compact if item["status"] == "budget_stopped")
    pending = len(RUN_ORDER) - len(compact)
    total_wall_hours = float(
        sum(float(item["wall_hours"] or 0.0) for item in compact)
    )
    return {
        "task": "13I",
        "status": state.get("status", "running"),
        "generated_utc": utc_now(),
        "mandatory_runs": 23,
        "completed_runs": completed,
        "failed_runs": failed,
        "budget_stopped_runs": budget_stopped,
        "pending_runs": pending,
        "test_used": False,
        "matrix_contract": preflight_payload.get("matrix"),
        "budget": {
            "max_total_hours": MAX_TOTAL_HOURS,
            "budget_started_utc": state.get("budget_started_utc"),
            "budget_deadline_utc": state.get("budget_deadline_utc"),
            "planned_total_upper_hours": state.get("planned_total_upper_hours"),
            "observed_total_wall_hours": total_wall_hours,
            "status_counts": state_status_counts(state),
        },
        "runs": compact,
        "spatial_summary": {
            "mlp_fold_ap": spatial_mlp,
            "cnn_fold_ap": spatial_cnn,
            "mlp_mean_ap": spatial_mlp_mean,
            "cnn_mean_ap": spatial_cnn_mean,
            "cnn_minus_mlp_paired_differences": spatial_differences,
            "note": "Arithmetic mean over four primary folds; predictions are not concatenated.",
        },
        "seed_stability": {
            "MLP_seeds_42_43_44": mean_sd_range(seed_mlp),
            "CNN_seeds_42_43_44": mean_sd_range(seed_cnn),
            "seed_42_is_reference": True,
            "retrospective_seed_selection": False,
        },
    }


def markdown_table(rows: list[dict[str, Any]], columns: list[tuple[str, str]]) -> str:
    header = "| " + " | ".join(label for _, label in columns) + " |"
    separator = "|" + "|".join("---" for _ in columns) + "|"
    body = []
    for row in rows:
        values = []
        for key, _ in columns:
            value = row.get(key)
            if isinstance(value, float):
                values.append(f"{value:.6f}")
            elif value is None:
                values.append("")
            else:
                values.append(str(value))
        body.append("| " + " | ".join(values) + " |")
    return "\n".join([header, separator] + body)


def write_report(state: dict[str, Any], matrix_results: dict[str, Any]) -> None:
    compact = matrix_results["runs"]
    completed = matrix_results["completed_runs"]
    failed = matrix_results["failed_runs"]
    pending = matrix_results["pending_runs"]
    budget_stopped = matrix_results["budget_stopped_runs"]
    retried = [
        str(item["run_id"]) for item in compact if int(item.get("attempts", 0)) > 1
    ]
    lines = [
        "# Task 13I - Training Matrix Report",
        "",
        f"Generated UTC: {matrix_results['generated_utc']}",
        "",
        "## Status",
        "",
        f"- Mandatory P1/P2 runs: 23",
        f"- Completed or early-stopped: {completed}",
        f"- Failed: {failed}",
        f"- Budget-stopped: {budget_stopped}",
        f"- Pending: {pending}",
        f"- Runs with multiple attempts: {', '.join(retried) if retried else 'none'}",
        f"- Test used: no",
        f"- Max wall-clock budget: {MAX_TOTAL_HOURS:.1f} h",
        f"- Planned conservative upper bound: {state.get('planned_total_upper_hours', 0.0):.4f} h",
        f"- Observed run wall time: {matrix_results['budget']['observed_total_wall_hours']:.4f} h",
        "",
        "## Runs",
        "",
        markdown_table(
            compact,
            [
                ("run_id", "Run"),
                ("family", "Family"),
                ("scope", "Scope"),
                ("fold", "Fold"),
                ("status", "Status"),
                ("attempts", "Attempts"),
                ("epochs_completed", "Epochs"),
                ("best_epoch", "Best epoch"),
                ("best_validation_ap", "Val AP"),
                ("best_validation_roc_auc", "Val ROC-AUC"),
                ("best_validation_f1", "Val F1"),
                ("wall_hours", "Wall h"),
            ],
        ),
        "",
        "## Spatial Summary",
        "",
        f"- MLP fold AP: {matrix_results['spatial_summary']['mlp_fold_ap']}",
        f"- CNN fold AP: {matrix_results['spatial_summary']['cnn_fold_ap']}",
        f"- MLP mean AP: {matrix_results['spatial_summary']['mlp_mean_ap']}",
        f"- CNN mean AP: {matrix_results['spatial_summary']['cnn_mean_ap']}",
        f"- Paired CNN-minus-MLP differences: {matrix_results['spatial_summary']['cnn_minus_mlp_paired_differences']}",
        "",
        "## Seed Stability",
        "",
        f"- MLP seeds 42/43/44: {matrix_results['seed_stability']['MLP_seeds_42_43_44']}",
        f"- CNN seeds 42/43/44: {matrix_results['seed_stability']['CNN_seeds_42_43_44']}",
        "- Seed 42 remains the reference seed; no retrospective seed selection was performed.",
        "",
        "## Protocol Notes",
        "",
        "- Task 13I performs validation-only training for the mandatory P1/P2 matrix.",
        "- The test split is sealed and was not used for labels, metrics, predictions, threshold selection, or model selection.",
        "- AP is the primary metric and treats tied scores as one threshold group.",
        "- ROC-AUC, Brier score, log loss, F1, precision, recall, sensitivity, PPV, and confusion counts are secondary diagnostics.",
        "- Spatial folds use Task 10F protocol C, four primary blocks, buffer 6, fold-specific MLP/spatial scalers, and fold-specific positive weights.",
        "- Task 10F `validation_sample_index` was used for validation; the train index was never substituted for validation.",
        "- Test-fold indices were not accessed.",
        "- Runs with more than one attempt indicate an interrupted prior attempt; only the final completed or early-stopped result is included in the reported metrics.",
        "- No data, labels, masks, splits, folds, dependencies, or earlier artifacts were modified.",
        "",
        "## Artifacts",
        "",
        "- `preflight.json`",
        "- `matrix_state.json`",
        "- `matrix_results.json`",
        "- `run_status.csv` / `run_status.json`",
        "- `resource_runtime_summary.json`",
        "- `execution.log`",
        "- `runs/<run_id>/result.json`, `history.json`, `best.pt`, `last.pt`, `run.log`",
        "- `checksums.sha256`",
        "",
    ]
    atomic_write_text(REPORT_PATH, "\n".join(lines) + "\n")


def write_resource_summary(matrix_results: dict[str, Any]) -> None:
    runs = []
    for item in matrix_results["runs"]:
        runs.append(
            {
                "run_id": item["run_id"],
                "family": item["family"],
                "status": item["status"],
                "wall_seconds": item["wall_seconds"],
                "wall_hours": item["wall_hours"],
                "epochs_completed": item["epochs_completed"],
                "best_epoch": item["best_epoch"],
                "best_validation_ap": item["best_validation_ap"],
                "checkpoint": item["checkpoint"],
                "last_checkpoint": item["last_checkpoint"],
            }
        )
    payload = {
        "task": "13I",
        "generated_utc": utc_now(),
        "max_total_hours": MAX_TOTAL_HOURS,
        "observed_total_wall_hours": matrix_results["budget"]["observed_total_wall_hours"],
        "runs": runs,
        "note": "Per-run wall time includes resumed segments; peak resource fields are in each result.json.",
    }
    write_json(RESOURCE_PATH, payload)


def write_checksums() -> None:
    entries: list[tuple[str, str]] = []
    for path in sorted(OUTPUT_DIR.rglob("*")):
        if not path.is_file() or path == CHECKSUMS_PATH or path.name.endswith(".tmp"):
            continue
        entries.append((sha256_file(path), relative_path(path)))
    text = "\n".join(f"{digest}  {name}" for digest, name in entries) + "\n"
    atomic_write_text(CHECKSUMS_PATH, text)


def execute_matrix(preflight_payload: dict[str, Any], counts: dict[str, dict[str, Any]]) -> int:
    planned = planned_hours_by_run(read_json(BENCHMARK_PATH))
    state = initialize_state(planned)
    fold_cache: dict[str, dict[str, Any]] = {}
    state["status"] = "running"
    write_json(STATE_PATH, state)
    write_status_outputs(state)
    for run_id in RUN_ORDER:
        spec = RUN_SPECS[run_id]
        payload = state["runs"].setdefault(run_id, {})
        result_path = RUNS_DIR / run_id / "result.json"
        if result_path.exists():
            existing = read_json(result_path)
            if existing.get("status") in {"completed", "early_stopped"}:
                update_state_from_result(state, existing)
                write_status_outputs(state)
                continue
        remaining = remaining_budget_hours(state)
        if remaining <= 0:
            payload["status"] = "pending_budget"
            state["status"] = "stopped_budget"
            state["updated_utc"] = utc_now()
            write_json(STATE_PATH, state)
            write_status_outputs(state)
            append_log(run_id, "not started: matrix budget exhausted")
            break
        if remaining < float(planned[run_id]):
            payload["status"] = "pending_budget"
            state["status"] = "stopped_budget"
            state["updated_utc"] = utc_now()
            write_json(STATE_PATH, state)
            write_status_outputs(state)
            append_log(
                run_id,
                f"not started: remaining={remaining:.4f}h < planned={planned[run_id]:.4f}h",
            )
            break
        payload["status"] = "running"
        payload["attempts"] = int(payload.get("attempts", 0)) + 1
        payload["started_utc"] = utc_now()
        state["updated_utc"] = utc_now()
        write_json(STATE_PATH, state)
        write_status_outputs(state)
        try:
            result = run_single(spec, counts, state, fold_cache)
            update_state_from_result(state, result)
        except Exception as exc:
            payload["status"] = "failed"
            payload["finished_utc"] = utc_now()
            payload["error_type"] = type(exc).__name__
            payload["error"] = str(exc)
            state["updated_utc"] = utc_now()
            write_json(STATE_PATH, state)
            append_log(run_id, f"FAILED {type(exc).__name__}: {exc}")
            failure = {
                "task": "13I",
                "run_id": run_id,
                "status": "failed",
                "generated_utc": utc_now(),
                "error_type": type(exc).__name__,
                "error": str(exc),
                "config": spec,
                "test_used": False,
            }
            write_json(RUNS_DIR / run_id / "result.json", failure)
        write_json(STATE_PATH, state)
        write_status_outputs(state)
    state = read_json(STATE_PATH)
    statuses = state_status_counts(state)
    if statuses.get("pending", 0) or statuses.get("pending_budget", 0):
        state["status"] = "stopped_budget"
    elif statuses.get("failed", 0):
        state["status"] = "completed_with_failures"
    else:
        state["status"] = "completed"
    state["finished_utc"] = utc_now()
    state["updated_utc"] = utc_now()
    write_json(STATE_PATH, state)
    write_status_outputs(state)
    matrix_results = build_matrix_results(state, preflight_payload)
    write_json(RESULTS_PATH, matrix_results)
    write_resource_summary(matrix_results)
    write_report(state, matrix_results)
    write_checksums()
    append_log(
        None,
        f"matrix finished status={state['status']} counts={state_status_counts(state)}",
    )
    return 0


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Task 13I mandatory P1/P2 training matrix")
    parser.add_argument("--check-only", action="store_true", help="validate inputs without training")
    parser.add_argument("--run", action="store_true", help="execute the 23-run matrix with resume")
    parser.add_argument("--report-only", action="store_true", help="rebuild status/report/checksums")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if sum(bool(value) for value in (args.check_only, args.run, args.report_only)) != 1:
        raise SystemExit("provide exactly one of --check-only, --run, or --report-only")
    if args.report_only:
        if not STATE_PATH.exists():
            raise SystemExit("matrix_state.json not found")
        preflight_payload = read_json(PREFLIGHT_PATH) if PREFLIGHT_PATH.exists() else {}
        state = read_json(STATE_PATH)
        matrix_results = build_matrix_results(state, preflight_payload)
        write_json(RESULTS_PATH, matrix_results)
        write_resource_summary(matrix_results)
        write_report(state, matrix_results)
        write_status_outputs(state)
        write_checksums()
        return 0
    try:
        preflight_payload = preflight()
    except Exception as exc:
        print(f"[13I] PREFLIGHT FAILED {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1
    write_json(PREFLIGHT_PATH, preflight_payload)
    if args.check_only:
        print(json.dumps(sanitize_json(preflight_payload), indent=2, ensure_ascii=False, allow_nan=False))
        return 0
    counts = load_fold_counts()
    return execute_matrix(preflight_payload, counts)


if __name__ == "__main__":
    raise SystemExit(main())
