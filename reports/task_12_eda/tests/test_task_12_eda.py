from __future__ import annotations

import csv
import json
import sys
import unittest
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import build_task_12_eda as build


FOLD_ROOT = build.PROJECT_ROOT / "data" / "processed" / "task_10f" / "folds" / "primary_4_blocks_buffer_6" / "B1"
FOLD_MANIFEST = FOLD_ROOT / "fold_manifest.npz"
MLP_TEST = build.PROJECT_ROOT / "data" / "processed" / "task_10d" / "mlp" / "mlp_test.npz"
LABELS_ARCHIVE = build.PROJECT_ROOT / "data" / "processed" / "imerg_v07_manabi_labels.npz"


class PrefixReaderTests(unittest.TestCase):
    def test_prefix_matches_full_static_metadata(self) -> None:
        reader = build.Task12Reader()
        prefix = reader.read_prefix(
            build.THRESHOLDS_PATH,
            "q95_all.npy",
            5,
            "unit-test prefix",
            "static",
        )
        with np.load(build.THRESHOLDS_PATH, allow_pickle=False) as archive:
            expected = archive["q95_all"][:5]
        np.testing.assert_array_equal(prefix, expected)
        record = reader.records[-1]
        self.assertEqual(record["rows_read"], 5)
        self.assertEqual(record["rows_total"], 158)
        self.assertEqual(record["payload_uncompressed_bytes"], 5 * np.dtype(record["dtype"]).itemsize)
        self.assertEqual(record["decompressed_bytes"], record["header_uncompressed_bytes"] + record["payload_uncompressed_bytes"])
        self.assertGreater(record["uncompressed_bytes_not_decompressed"], 0)

    def test_prefix_reader_stops_before_full_compressed_member(self) -> None:
        reader = build.Task12Reader()
        prefix = reader.read_prefix(
            build.SAMPLE_INDEX_PATH,
            "labels.npy",
            7,
            "unit-test prefix",
            "train",
        )
        record = reader.records[-1]
        self.assertEqual(prefix.shape, (7,))
        self.assertTrue(np.all(np.isin(prefix, np.array([0, 1], dtype=np.int8))))
        self.assertEqual(record["header_byte_range_uncompressed"][0], 0)
        self.assertEqual(record["payload_byte_range_uncompressed"][0], record["header_uncompressed_bytes"])
        self.assertEqual(record["payload_byte_range_uncompressed"][1], record["header_uncompressed_bytes"] + 7)
        self.assertEqual(record["decompressed_bytes"], record["header_uncompressed_bytes"] + 7)
        self.assertLess(record["compressed_bytes_read"], record["compressed_member_bytes"])
        self.assertGreater(record["uncompressed_bytes_not_decompressed"], 0)
        self.assertTrue(record["strict_train_prefix"])

    def test_out_of_range_prefix_is_rejected(self) -> None:
        reader = build.Task12Reader()
        with self.assertRaises(build.ReadIsolationError):
            reader.read_prefix(
                build.THRESHOLDS_PATH,
                "q95_all.npy",
                159,
                "unit-test invalid prefix",
                "static",
            )

    def test_denied_observation_validity_member_is_rejected(self) -> None:
        reader = build.Task12Reader()
        with self.assertRaises(build.ReadIsolationError):
            reader.read_prefix(
                LABELS_ARCHIVE,
                "label_observation_valid.npy",
                1,
                "unit-test denied member",
                "static",
            )

    def test_denied_split_member_is_rejected(self) -> None:
        reader = build.Task12Reader()
        with self.assertRaises(build.ReadIsolationError):
            reader.read_prefix(
                build.SAMPLE_INDEX_PATH,
                "split.npy",
                1,
                "unit-test denied member",
                "static",
            )

    def test_denied_fold_test_member_is_rejected(self) -> None:
        reader = build.Task12Reader()
        with self.assertRaises(build.ReadIsolationError):
            reader.read_prefix(
                FOLD_MANIFEST,
                "test_sample_index.npy",
                1,
                "unit-test denied member",
                "test",
            )

    def test_denied_validation_fold_member_is_rejected(self) -> None:
        reader = build.Task12Reader()
        with self.assertRaises(build.ReadIsolationError):
            reader.read_prefix(
                FOLD_MANIFEST,
                "validation_sample_index.npy",
                1,
                "unit-test denied member",
                "validation",
            )

    def test_denied_test_archive_is_rejected(self) -> None:
        reader = build.Task12Reader()
        with self.assertRaises(build.ReadIsolationError):
            reader.read_prefix(
                MLP_TEST,
                "unused.npy",
                1,
                "unit-test denied archive",
                "test",
            )


class TrainPrefixTests(unittest.TestCase):
    def test_train_prefix_dimensions_and_lag_indices(self) -> None:
        reader = build.Task12Reader()
        history = reader.read_prefix(
            build.SAMPLE_INDEX_PATH,
            "history_indices.npy",
            build.TRAIN_SAMPLES,
            "unit-test train lag prefix",
            "train",
        )
        label_indices = reader.read_prefix(
            build.SAMPLE_INDEX_PATH,
            "label_date_indices.npy",
            build.TRAIN_SAMPLES,
            "unit-test train label prefix",
            "train",
        )
        labels = reader.read_prefix(
            build.SAMPLE_INDEX_PATH,
            "labels.npy",
            build.TRAIN_SAMPLES,
            "unit-test train label prefix",
            "train",
        )
        self.assertEqual(history.shape, (build.TRAIN_SAMPLES, build.HISTORY_STEPS))
        self.assertEqual(label_indices.shape, (build.TRAIN_SAMPLES,))
        self.assertEqual(labels.shape, (build.TRAIN_SAMPLES,))
        self.assertGreaterEqual(int(history.min()), 0)
        self.assertLess(int(history.max()), build.TRAIN_HISTORY_DAYS)
        self.assertGreaterEqual(int(label_indices.min()), build.HISTORY_STEPS)
        self.assertLessEqual(int(label_indices.max()), build.TRAIN_HISTORY_DAYS)
        self.assertTrue(np.all(np.diff(history, axis=1) == 1))
        self.assertTrue(np.all(history < label_indices[:, None]))
        self.assertTrue(np.all(np.isin(labels, np.array([0, 1], dtype=np.int8))))
        self.assertEqual(int(labels.sum()), 57_302)


class OutputConsistencyTests(unittest.TestCase):
    def test_inventory_and_audit_consistency(self) -> None:
        inventory = json.loads((build.OUTPUT_DIR / "train_data_inventory.json").read_text(encoding="utf-8"))
        audit = json.loads((build.OUTPUT_DIR / "train_read_isolation_audit.json").read_text(encoding="utf-8"))
        self.assertEqual(inventory["status"], "PASS")
        self.assertEqual(audit["status"], "PASS")
        self.assertEqual(inventory["train_inventory"]["train_samples"], build.TRAIN_SAMPLES)
        self.assertEqual(inventory["physical_isolation"], audit["summary"])
        self.assertEqual(audit["summary"]["validation_payload_bytes_decompressed"], 0)
        self.assertEqual(audit["summary"]["test_payload_bytes_decompressed"], 0)
        self.assertEqual(audit["summary"]["train_prefix_violations"], 0)
        self.assertEqual(audit["summary"]["denied_members_opened"], 0)
        self.assertEqual({record["member"] for record in audit["records"]} & build.DENIED_MEMBERS, set())
        self.assertEqual(len(audit["records"]), 15)
        strict = [record for record in audit["records"] if record["strict_train_prefix"]]
        self.assertEqual(len(strict), 10)
        for record in strict:
            self.assertLess(record["rows_read"], record["rows_total"])
            self.assertGreater(record["uncompressed_bytes_not_decompressed"], 0)
            self.assertLess(record["compressed_bytes_read"], record["compressed_member_bytes"])

    def test_cell_and_temporal_tables(self) -> None:
        with (build.OUTPUT_DIR / "train_cell_summary.csv").open(newline="", encoding="utf-8") as handle:
            cells = list(csv.DictReader(handle))
        with (build.OUTPUT_DIR / "train_temporal_summary.csv").open(newline="", encoding="utf-8") as handle:
            temporal = list(csv.DictReader(handle))
        self.assertEqual(len(cells), build.CELL_COUNT)
        self.assertEqual(sum(int(row["train_samples"]) for row in cells), build.TRAIN_SAMPLES)
        self.assertEqual(sum(int(row["train_positive"]) for row in cells), 57_302)
        self.assertTrue(all(int(row["train_samples"]) == build.TRAIN_LABEL_DATES for row in cells))
        monthly = [row for row in temporal if row["period_type"] == "monthly"]
        yearly = [row for row in temporal if row["period_type"] == "yearly"]
        self.assertEqual(len(monthly), 240)
        self.assertEqual(len(yearly), 20)
        self.assertEqual(sum(int(row["samples"]) for row in monthly), build.TRAIN_SAMPLES)
        self.assertEqual(sum(int(row["samples"]) for row in yearly), build.TRAIN_SAMPLES)
        self.assertEqual(sum(int(row["positives"]) for row in monthly), 57_302)
        self.assertEqual(sum(int(row["positives"]) for row in yearly), 57_302)

    def test_feature_summary_and_report(self) -> None:
        feature = json.loads((build.OUTPUT_DIR / "train_feature_summary.json").read_text(encoding="utf-8"))
        report = (build.OUTPUT_DIR / "TASK_12_EDA_REPORT.md").read_text(encoding="utf-8")
        self.assertEqual(feature["target_cell_days"], build.CELL_COUNT * build.TRAIN_HISTORY_DAYS)
        self.assertEqual(len(feature["raw_seven_day_lag_summary"]), build.HISTORY_STEPS)
        self.assertEqual(feature["history_validation"]["history_shape"], [build.TRAIN_SAMPLES, build.HISTORY_STEPS])
        self.assertTrue(feature["history_validation"]["history_consecutive"])
        self.assertTrue(feature["history_validation"]["history_precedes_label"])
        self.assertTrue(feature["history_validation"]["lag_finite_nonnegative"])
        self.assertIn("Physical read isolation: **PASS**", report)
        self.assertIn("Validation and test features, labels, precipitation values, and metrics were not inspected.", report)
        yearly_line = next(line for line in report.splitlines() if line.startswith("- Lowest yearly prevalence:"))
        self.assertNotIn("1998-11", yearly_line)

    def test_figures_are_svg_documents(self) -> None:
        figures = sorted((build.OUTPUT_DIR / "figures").glob("*.svg"))
        self.assertEqual(len(figures), 6)
        for figure in figures:
            root = ET.parse(figure).getroot()
            self.assertTrue(root.tag.endswith("svg"))
            self.assertIsNotNone(root.find("{http://www.w3.org/2000/svg}title"))

    def test_input_register_hashes(self) -> None:
        with (build.OUTPUT_DIR / "input_register.csv").open(newline="", encoding="utf-8") as handle:
            rows = list(csv.DictReader(handle))
        self.assertEqual(len(rows), 5)
        for row in rows:
            path = build.PROJECT_ROOT / row["path"]
            self.assertTrue(path.is_file())
            self.assertEqual(int(row["bytes"]), path.stat().st_size)
            self.assertEqual(row["sha256"], build.sha256_file(path))


if __name__ == "__main__":
    unittest.main()
