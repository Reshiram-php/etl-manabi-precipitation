from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

SCRIPTS_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = Path(__file__).resolve().parents[3]
TASK10C_SCRIPTS_DIR = PROJECT_ROOT / "reports" / "task_10c" / "scripts"
for path in (SCRIPTS_DIR, TASK10C_SCRIPTS_DIR):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from patch_extractor import HISTORY_DAYS, PATCH_SIZE, PatchExtractor
from scaling import GlobalObservationScaler

DEFAULT_SERIES_PATH = PROJECT_ROOT / "data" / "processed" / "imerg_v07_manabi_timeseries.npz"
DEFAULT_LAND_MASK_PATH = (
    PROJECT_ROOT / "data" / "processed" / "geographic_masks" / "land_mask.npz"
)
DEFAULT_SAMPLE_INDEX_PATH = (
    PROJECT_ROOT / "data" / "processed" / "task_10c" / "sample_index.npz"
)
DEFAULT_SCALER_PATH = (
    PROJECT_ROOT / "data" / "processed" / "task_10d" / "spatial" / "spatial_scaler.json"
)
SPLIT_NAMES = ("train", "validation", "test")


def mlp_contract(X: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    features = np.asarray(X)
    labels = np.asarray(y)
    if features.ndim != 2 or features.shape[1] != HISTORY_DAYS:
        raise ValueError(f"expected MLP X shape (B,{HISTORY_DAYS}), got {features.shape}")
    if labels.ndim != 1 or labels.shape[0] != features.shape[0]:
        raise ValueError(f"expected MLP y shape (B,), got {labels.shape}")
    if features.shape[0] == 0:
        raise ValueError("empty MLP batch")
    if not np.issubdtype(features.dtype, np.floating):
        raise TypeError(f"MLP X must be floating point, got {features.dtype}")
    if not np.all(np.isfinite(features)):
        raise ValueError("MLP X contains non-finite values")
    if not np.all(np.isin(labels, np.array([0, 1], dtype=labels.dtype))):
        raise ValueError("MLP y must contain only 0 and 1")
    return features, labels


def _validate_patch_batch(patches: np.ndarray) -> np.ndarray:
    array = np.asarray(patches)
    expected = (HISTORY_DAYS, 2, PATCH_SIZE, PATCH_SIZE)
    if array.ndim != 5 or array.shape[1:] != expected:
        raise ValueError(f"expected spatial patch shape (B,{expected}), got {array.shape}")
    if array.shape[0] == 0:
        raise ValueError("empty spatial batch")
    if not np.issubdtype(array.dtype, np.floating):
        raise TypeError(f"spatial patches must be floating point, got {array.dtype}")
    if not np.all(np.isfinite(array)):
        raise ValueError("spatial patches contain non-finite values")
    return array


def cnn_contract(patches: np.ndarray) -> np.ndarray:
    array = _validate_patch_batch(patches)
    return array.reshape(array.shape[0], HISTORY_DAYS * 2, PATCH_SIZE, PATCH_SIZE)


def cnn_lstm_contract(patches: np.ndarray) -> np.ndarray:
    return _validate_patch_batch(patches)


def convlstm_contract(patches: np.ndarray) -> np.ndarray:
    return _validate_patch_batch(patches)


class SpatialPatchDataset:
    def __init__(
        self,
        series_path: str | Path = DEFAULT_SERIES_PATH,
        land_mask_path: str | Path = DEFAULT_LAND_MASK_PATH,
        sample_index_path: str | Path = DEFAULT_SAMPLE_INDEX_PATH,
        scaler_path: str | Path = DEFAULT_SCALER_PATH,
        sample_indices: np.ndarray | list[int] | None = None,
        split: str | None = None,
    ) -> None:
        if sample_indices is not None and split is not None:
            raise ValueError("provide sample_indices or split, not both")
        self._index = np.load(sample_index_path, allow_pickle=False)
        self._n_total = int(len(self._index["labels"]))
        if split is not None:
            if split not in SPLIT_NAMES:
                raise ValueError(f"unknown split: {split}")
            selected = np.flatnonzero(self._index["split"] == split)
        elif sample_indices is not None:
            selected = np.asarray(sample_indices, dtype=np.int64)
        else:
            selected = np.arange(self._n_total, dtype=np.int64)
        selected = selected.reshape(-1)
        if selected.size == 0:
            raise ValueError("empty sample selection")
        if np.any(selected < 0) or np.any(selected >= self._n_total):
            raise ValueError("sample index outside Task 10C sample range")
        if np.unique(selected).size != selected.size:
            raise ValueError("duplicate sample indices")
        self.sample_indices = selected.astype(np.int64, copy=False)
        self.series_path = Path(series_path)
        self.land_mask_path = Path(land_mask_path)
        self.sample_index_path = Path(sample_index_path)
        self.scaler_path = Path(scaler_path)
        self._extractor = PatchExtractor(series_path, land_mask_path)
        scaler_payload = json.loads(Path(scaler_path).read_text(encoding="utf-8"))
        self.scaler = GlobalObservationScaler.from_dict(scaler_payload)

    def __len__(self) -> int:
        return int(self.sample_indices.size)

    def global_index(self, local_index: int) -> int:
        local_index = int(local_index)
        if local_index < 0 or local_index >= len(self):
            raise IndexError("local sample index out of range")
        return int(self.sample_indices[local_index])

    def raw_patch(self, local_index: int) -> np.ndarray:
        global_index = self.global_index(local_index)
        return self._extractor.extract_sample(global_index, self._index)

    def label(self, local_index: int) -> np.int8:
        global_index = self.global_index(local_index)
        return np.int8(self._index["labels"][global_index])

    def target_cell_id(self, local_index: int) -> str:
        global_index = self.global_index(local_index)
        return str(self._index["target_cell_ids"][global_index])

    def history_dates(self, local_index: int) -> list[str]:
        global_index = self.global_index(local_index)
        return self._extractor.sample_history_dates(global_index, self._index)

    def scaled_patch(self, local_index: int) -> np.ndarray:
        raw_patch = self.raw_patch(local_index)
        precipitation = raw_patch[:, 0, :, :]
        context_mask = raw_patch[:, 1, :, :]
        scaled_precipitation = self.scaler.transform(precipitation)
        scaled_precipitation = np.where(
            context_mask > 0.5, scaled_precipitation, 0.0
        ).astype(np.float32)
        patch = np.stack(
            [scaled_precipitation, context_mask.astype(np.float32, copy=False)],
            axis=1,
        )
        if patch.shape != (HISTORY_DAYS, 2, PATCH_SIZE, PATCH_SIZE):
            raise RuntimeError(f"unexpected scaled patch shape: {patch.shape}")
        if not np.all(np.isfinite(patch)):
            raise RuntimeError("scaled patch contains non-finite values")
        if not np.all(np.isin(patch[:, 1, :, :], np.array([0.0, 1.0], dtype=np.float32))):
            raise RuntimeError("scaled patch mask is not binary")
        return patch

    def __getitem__(self, local_index: int) -> tuple[np.ndarray, np.int8]:
        return self.scaled_patch(local_index), self.label(local_index)

    def get_batch(self, local_indices: np.ndarray | list[int]) -> tuple[np.ndarray, np.ndarray]:
        indices = [int(index) for index in local_indices]
        patches = np.stack([self.scaled_patch(index) for index in indices], axis=0)
        labels = np.asarray([self.label(index) for index in indices], dtype=np.int8)
        return patches, labels
