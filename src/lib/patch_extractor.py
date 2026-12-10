from __future__ import annotations

from pathlib import Path

import numpy as np

FILL_VALUE = -9999.9
PATCH_RADIUS = 3
PATCH_SIZE = 7
HISTORY_DAYS = 7


class PatchExtractor:
    def __init__(self, series_path: str | Path, land_mask_path: str | Path):
        series = np.load(series_path, allow_pickle=False)
        self.precipitation = series["precipitation"].astype(np.float32, copy=False)
        self.precipitation_cnt = series["precipitation_cnt"]
        self.dates = series["dates"].astype(str)
        self.lat = series["lat"].astype(np.float64)
        self.lon = series["lon"].astype(np.float64)
        land = np.load(land_mask_path, allow_pickle=False)
        self.land_mask = land["land_mask"].astype(bool)
        self.valid_precipitation = (
            np.isfinite(self.precipitation)
            & (self.precipitation != np.float32(FILL_VALUE))
            & (self.precipitation >= 0.0)
            & (self.precipitation_cnt > 0)
        )
        if self.precipitation.shape[1:] != self.land_mask.shape:
            raise ValueError("series grid does not match land mask")
        if self.precipitation.shape[0] != len(self.dates):
            raise ValueError("series date length mismatch")

    def history_indices(self, label_date_index: int) -> np.ndarray:
        label_date_index = int(label_date_index)
        if label_date_index < HISTORY_DAYS:
            raise ValueError("label date has no complete seven-day history")
        return np.arange(label_date_index - HISTORY_DAYS, label_date_index, dtype=np.int32)

    def _crop(self, center_row: int, center_col: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        center_row = int(center_row)
        center_col = int(center_col)
        if not (0 <= center_row < self.land_mask.shape[0] and 0 <= center_col < self.land_mask.shape[1]):
            raise ValueError("patch center outside grid")
        rows = np.arange(center_row - PATCH_RADIUS, center_row + PATCH_RADIUS + 1)
        cols = np.arange(center_col - PATCH_RADIUS, center_col + PATCH_RADIUS + 1)
        inside = (
            (rows[:, None] >= 0)
            & (rows[:, None] < self.land_mask.shape[0])
            & (cols[None, :] >= 0)
            & (cols[None, :] < self.land_mask.shape[1])
        )
        clipped_rows = np.clip(rows, 0, self.land_mask.shape[0] - 1)
        clipped_cols = np.clip(cols, 0, self.land_mask.shape[1] - 1)
        return clipped_rows, clipped_cols, inside

    def extract_center(self, label_date_index: int, center_row: int, center_col: int) -> np.ndarray:
        history = self.history_indices(label_date_index)
        clipped_rows, clipped_cols, inside = self._crop(center_row, center_col)
        precipitation = self.precipitation[history][:, clipped_rows[:, None], clipped_cols[None, :]]
        valid_precipitation = self.valid_precipitation[history][:, clipped_rows[:, None], clipped_cols[None, :]]
        context_mask = (
            self.land_mask[clipped_rows[:, None], clipped_cols[None, :]][None, :, :]
            & inside[None, :, :]
            & valid_precipitation
        )
        precipitation_placeholder = np.where(context_mask, precipitation, np.float32(0.0)).astype(np.float32)
        patch = np.stack([precipitation_placeholder, context_mask.astype(np.float32)], axis=1)
        if patch.shape != (HISTORY_DAYS, 2, PATCH_SIZE, PATCH_SIZE):
            raise RuntimeError(f"unexpected patch shape: {patch.shape}")
        return patch

    def extract_sample(self, sample_index: int, index_data: np.lib.npyio.NpzFile) -> np.ndarray:
        sample_index = int(sample_index)
        label_date_index = int(index_data["label_date_indices"][sample_index])
        row = int(index_data["target_storage_rows"][sample_index])
        col = int(index_data["target_storage_cols"][sample_index])
        return self.extract_center(label_date_index, row, col)

    def sample_history_dates(self, sample_index: int, index_data: np.lib.npyio.NpzFile) -> list[str]:
        indices = index_data["history_indices"][int(sample_index)]
        return [str(self.dates[int(index)]) for index in indices]


def reshape_for_cnn(patch: np.ndarray) -> np.ndarray:
    patch = np.asarray(patch)
    if patch.shape[-4:] != (HISTORY_DAYS, 2, PATCH_SIZE, PATCH_SIZE):
        raise ValueError(f"expected trailing shape (7,2,7,7), got {patch.shape}")
    return patch.reshape(patch.shape[:-4] + (HISTORY_DAYS * 2, PATCH_SIZE, PATCH_SIZE))


def reshape_for_cnn_lstm(patch: np.ndarray) -> np.ndarray:
    patch = np.asarray(patch)
    if patch.shape[-4:] != (HISTORY_DAYS, 2, PATCH_SIZE, PATCH_SIZE):
        raise ValueError(f"expected trailing shape (7,2,7,7), got {patch.shape}")
    return patch


def layout_description() -> dict[str, str]:
    return {
        "logical_patch": "(7, 2, 7, 7) = (time, channel, height, width)",
        "channel_0": "precipitation in mm/day; placeholder 0 where context_mask is 0",
        "channel_1": "context_mask: land_mask AND inside_crop AND valid_precipitation",
        "cnn_shape": "(B, 14, 7, 7)",
        "cnn_reshape": "patch.reshape(B, 14, 7, 7) from C-order patch (B,7,2,7,7); axis-1 index = time * 2 + channel",
        "cnn_lstm_shape": "(B, 7, 2, 7, 7)",
        "cnn_lstm_reshape": "no reshape; preserve (B, time, channel, height, width)",
        "orientation": "height follows the descending-latitude rows; width follows the ascending-longitude columns; no flips are applied",
        "center": "patch[:, :, 3, 3] is the target cell",
    }
