from __future__ import annotations

import csv
import hashlib
import json
import sys
import unittest
from pathlib import Path

import numpy as np

TEST_DIR = Path(__file__).resolve().parent
REPORT_DIR = TEST_DIR.parent
PROJECT_ROOT = REPORT_DIR.parents[1]
DATA_DIR = PROJECT_ROOT / "data" / "processed"
SERIES_PATH = DATA_DIR / "imerg_v07_manabi_timeseries.npz"
LABELS_PATH = DATA_DIR / "imerg_v07_manabi_labels.npz"
THRESHOLDS_PATH = DATA_DIR / "imerg_v07_manabi_thresholds.npz"
SAMPLE_INDEX_PATH = DATA_DIR / "task_10c" / "sample_index.npz"
LAND_MASK_PATH = DATA_DIR / "geographic_masks" / "land_mask.npz"
GEO_MASK_PATH = DATA_DIR / "geographic_masks" / "geographic_target_mask.npz"
MLP_RAW_PATH = DATA_DIR / "task_10c" / "mlp_inputs_raw.npz"
TASK10B_CHECKSUMS_PATH = PROJECT_ROOT / "reports" / "task_10b" / "checksums.sha256"
TASK10C_CHECKSUMS_PATH = PROJECT_ROOT / "reports" / "task_10c" / "checksums.sha256"
TASK10D_CHECKSUMS_PATH = PROJECT_ROOT / "reports" / "task_10d" / "checksums.sha256"
TASK10E_DATA_DIR = DATA_DIR / "task_10e"

EXPECTED_INPUT_HASHES = {
    SERIES_PATH: "157a004b076ef40714e4e5d64f51f108e5f61fb30e32fa9a6da6a1b959cfe017",
    LABELS_PATH: "fa38dc43655e3e2204d7ac10f1152c68070a62e7a6eb7dd1c4474dd9cae5cdc8",
    THRESHOLDS_PATH: "960f02baaeaf7e27a41c5d12ce4ddbb9f44357695dc18f9717d9303b1aa1014e",
    SAMPLE_INDEX_PATH: "e9a629b377b7f60dd71025d1bdeae75612bd61c2cc88d829abaf398f97191da0",
    LAND_MASK_PATH: "9a651e9817aa16425dfbaefde007fd8120972dbcedde308ce453ba1f213d1899",
    GEO_MASK_PATH: "e3effb88bed57e0d6f215b824db289cb9556f8a625ffa27f0e876f60e0b7329c",
}
EXPECTED_SPLITS = {
    "train": (1145786, 57302, 1088484),
    "validation": (228278, 8508, 219770),
    "test": (213834, 10487, 203347),
}
EXPECTED_BLOCK_ROWS = {
    4: [(3, 10), (11, 14), (15, 18), (19, 25)],
    5: [(3, 9), (10, 12), (13, 15), (16, 18), (19, 25)],
}
EXPECTED_BLOCK_CELLS = {
    4: [44, 38, 39, 36],
    5: [34, 30, 27, 30, 36],
}
EXPECTED_3_BUFFER = {
    ("4_blocks", "B1"): (44, 29, 84, 613032, 30659, 582373, 4, True, 445),
    ("4_blocks", "B2"): (38, 56, 63, 459774, 22994, 436780, 4, True, 595),
    ("4_blocks", "B3"): (39, 47, 71, 518158, 25914, 492244, 4, True, 781),
    ("4_blocks", "B4"): (36, 30, 91, 664118, 33213, 630905, 4, True, 292),
    ("5_blocks", "B1"): (34, 30, 93, 678714, 33943, 644771, 4, True, 397),
    ("5_blocks", "B2"): (30, 49, 78, 569244, 28469, 540775, 4, True, 669),
    ("5_blocks", "B3"): (27, 58, 72, 525456, 26279, 499177, 4, True, 705),
    ("5_blocks", "B4"): (30, 47, 80, 583840, 29199, 554641, 4, True, 730),
    ("5_blocks", "B5"): (36, 30, 91, 664118, 33213, 630905, 4, True, 292),
}
EXPECTED_6_BUFFER = {
    ("4_blocks", "B1"): (44, 57, 56, 408688, 20440, 388248, 7, False, 0),
    ("4_blocks", "B2"): (38, 93, 26, 189748, 9490, 180258, 7, False, 0),
    ("4_blocks", "B3"): (39, 92, 26, 189748, 9489, 180259, 7, False, 0),
    ("4_blocks", "B4"): (36, 57, 64, 467072, 23359, 443713, 7, False, 0),
    ("5_blocks", "B1"): (34, 57, 66, 481668, 24089, 457579, 7, False, 0),
    ("5_blocks", "B2"): (30, 90, 37, 270026, 13505, 256521, 7, False, 0),
    ("5_blocks", "B3"): (27, 102, 28, 204344, 10220, 194124, 7, False, 0),
    ("5_blocks", "B4"): (30, 91, 36, 262728, 13139, 249589, 7, False, 0),
    ("5_blocks", "B5"): (36, 57, 64, 467072, 23359, 443713, 7, False, 0),
}
EXPECTED_3_OVERLAP_ZONE = {
    ("4_blocks", "B1"): (28, 204344, 10219),
    ("4_blocks", "B2"): (37, 270026, 13504),
    ("4_blocks", "B3"): (45, 328410, 16425),
    ("4_blocks", "B4"): (27, 197046, 9854),
    ("5_blocks", "B1"): (27, 197046, 9854),
    ("5_blocks", "B2"): (41, 299218, 14964),
    ("5_blocks", "B3"): (44, 321112, 16059),
    ("5_blocks", "B4"): (44, 321112, 16060),
    ("5_blocks", "B5"): (27, 197046, 9854),
}
EXPECTED_PROTOCOL_C_3 = {
    "B1": (613032, 30659, 122136, 4366, 59928, 2840),
    "B2": (459774, 22994, 91602, 3396, 51756, 2417),
    "B3": (518158, 25914, 103234, 3995, 53118, 2616),
    "B4": (664118, 33213, 132314, 5116, 49032, 2614),
}
EXPECTED_PROTOCOL_C_6 = {
    "B1": (408688, 20440, 81424, 2881, 59928, 2840),
    "B2": (189748, 9490, 37804, 1413, 51756, 2417),
    "B3": (189748, 9489, 37804, 1546, 53118, 2616),
    "B4": (467072, 23359, 93056, 3645, 49032, 2614),
}


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def load_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def assert_checksum_manifest(testcase: unittest.TestCase, path: Path) -> None:
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        digest, name = line.split(None, 1)
        testcase.assertEqual(sha256_file(PROJECT_ROOT / name.strip()), digest, msg=name)


class RecordingResult(unittest.TextTestResult):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.records: dict[str, str] = {}

    def addSuccess(self, test):
        super().addSuccess(test)
        self.records[test.id()] = "PASS"

    def addFailure(self, test, err):
        super().addFailure(test, err)
        self.records[test.id()] = "FAIL"

    def addError(self, test, err):
        super().addError(test, err)
        self.records[test.id()] = "ERROR"

    def addSkip(self, test, reason):
        super().addSkip(test, reason)
        self.records[test.id()] = "SKIP"


class Task10ETests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.si = np.load(SAMPLE_INDEX_PATH, allow_pickle=False)
        cls.labels = cls.si["labels"].astype(np.int8)
        cls.splits = cls.si["split"].astype(str)
        cls.blocks_4 = read_csv(REPORT_DIR / "spatial_blocks_4.csv")
        cls.blocks_5 = read_csv(REPORT_DIR / "spatial_blocks_5.csv")
        cls.eligible = read_csv(REPORT_DIR / "eligible_target_cells.csv")
        cls.geometry = read_csv(REPORT_DIR / "block_geometry_summary.csv")
        cls.distribution = read_csv(REPORT_DIR / "block_distribution_by_split.csv")
        cls.fold_buffer = read_csv(REPORT_DIR / "fold_buffer_summary.csv")
        cls.overlap_zone = read_csv(REPORT_DIR / "buffer_overlap_zone.csv")
        cls.protocol = read_csv(REPORT_DIR / "protocol_comparison.csv")
        cls.audit = load_json(REPORT_DIR / "audit_summary.json")
        cls.buffer_audit = load_json(REPORT_DIR / "buffer_geometry_audit.json")
        cls.decision = load_json(REPORT_DIR / "design_decision_required.json")
        cls.docs = load_json(REPORT_DIR / "documentation_consistency.json")
        cls.architecture = load_json(REPORT_DIR / "architecture_compatibility.json")
        cls.temporal = cls.audit["temporal_partitions_unchanged"]
        cls.first = np.unique(cls.si["target_cell_indices"], return_index=True)[1]
        order = np.argsort(cls.si["target_cell_indices"][cls.first])
        cls.cell_rows = cls.si["target_storage_rows"][cls.first][order].astype(np.int64)
        cls.cell_cols = cls.si["target_storage_cols"][cls.first][order].astype(np.int64)
        cls.cell_ids = cls.si["target_cell_ids"][cls.first][order].astype(str)

    def test_01_core_input_hashes_unchanged(self) -> None:
        for path, expected in EXPECTED_INPUT_HASHES.items():
            self.assertEqual(sha256_file(path), expected, msg=str(path))

    def test_02_prior_checksum_manifests_unchanged(self) -> None:
        for path in (TASK10B_CHECKSUMS_PATH, TASK10C_CHECKSUMS_PATH, TASK10D_CHECKSUMS_PATH):
            assert_checksum_manifest(self, path)

    def test_03_target_counts_and_excluded_cell(self) -> None:
        self.assertEqual(self.audit["eligible_cells"], 157)
        self.assertEqual(self.audit["excluded_cells"], ["T13C08"])
        self.assertEqual(len(self.eligible), 157)
        self.assertNotIn("T13C08", {row["target_cell_id"] for row in self.eligible})
        excluded = read_csv(REPORT_DIR / "excluded_target_cells.csv")
        self.assertEqual(len(excluded), 1)
        self.assertEqual(excluded[0]["target_cell_id"], "T13C08")
        self.assertEqual(excluded[0]["labels_all"], "-1")
        self.assertEqual(excluded[0]["exclusion_reason"], "not_in_geographic_target_mask")

    def test_04_candidate_block_boundaries_are_exact(self) -> None:
        for scheme, expected_rows in EXPECTED_BLOCK_ROWS.items():
            blocks = self.audit[f"blocks_{scheme}"]
            self.assertEqual([(block["row_min"], block["row_max"]) for block in blocks], expected_rows)
            self.assertEqual([block["cells"] for block in blocks], EXPECTED_BLOCK_CELLS[scheme])
        self.assertEqual([block["row_min"] for block in self.audit["blocks_4"]], [3, 11, 15, 19])
        self.assertEqual([block["row_min"] for block in self.audit["blocks_5"]], [3, 10, 13, 16, 19])

    def test_05_block_assignments_are_complete_and_disjoint(self) -> None:
        for scheme, rows in ((4, self.blocks_4), (5, self.blocks_5)):
            ids = [row["target_cell_id"] for row in rows]
            self.assertEqual(len(rows), 157)
            self.assertEqual(len(set(ids)), 157)
            self.assertEqual(set(ids), set(self.cell_ids))
            counts = {}
            for row in rows:
                counts[row["block_id"]] = counts.get(row["block_id"], 0) + 1
            self.assertEqual([counts[f"B{index + 1}"] for index in range(scheme)], EXPECTED_BLOCK_CELLS[scheme])

    def test_06_eligible_cell_table_contains_both_schemes(self) -> None:
        self.assertEqual(len(self.eligible), 157)
        for row in self.eligible:
            self.assertIn(row["block_id_4"], {"B1", "B2", "B3", "B4"})
            self.assertIn(row["block_id_5"], {"B1", "B2", "B3", "B4", "B5"})
        lookup_4 = {row["target_cell_id"]: row["block_id"] for row in self.blocks_4}
        lookup_5 = {row["target_cell_id"]: row["block_id"] for row in self.blocks_5}
        for row in self.eligible:
            self.assertEqual(row["block_id_4"], lookup_4[row["target_cell_id"]])
            self.assertEqual(row["block_id_5"], lookup_5[row["target_cell_id"]])

    def test_07_geometry_counts_match_assignment(self) -> None:
        for row in self.geometry:
            scheme = int(row["scheme"].split("_")[0])
            block_id = row["block_id"]
            assigned = [item for item in (self.blocks_4 if scheme == 4 else self.blocks_5) if item["block_id"] == block_id]
            self.assertEqual(int(row["eligible_cells"]), len(assigned))
            self.assertGreaterEqual(int(row["nominal_target_cells"]), int(row["eligible_cells"]))

    def test_08_split_counts_and_temporal_order(self) -> None:
        for name, expected in EXPECTED_SPLITS.items():
            mask = self.splits == name
            self.assertEqual(int(mask.sum()), expected[0])
            self.assertEqual(int(np.sum(self.labels[mask] == 1)), expected[1])
            self.assertEqual(int(np.sum(self.labels[mask] == 0)), expected[2])
        train_indices = np.flatnonzero(self.splits == "train")
        validation_indices = np.flatnonzero(self.splits == "validation")
        test_indices = np.flatnonzero(self.splits == "test")
        self.assertEqual(int(train_indices.max()) + 1, int(validation_indices.min()))
        self.assertEqual(int(validation_indices.max()) + 1, int(test_indices.min()))
        self.assertTrue(self.temporal)

    def test_09_block_distribution_totals_match_split_totals(self) -> None:
        for scheme in (4, 5):
            rows = [row for row in self.distribution if row["scheme"] == f"{scheme}_blocks"]
            for split_name, expected in EXPECTED_SPLITS.items():
                split_rows = [row for row in rows if row["split"] == split_name]
                self.assertEqual(len(split_rows), scheme)
                self.assertEqual(sum(int(row["samples"]) for row in split_rows), expected[0])
                self.assertEqual(sum(int(row["positive"]) for row in split_rows), expected[1])
                self.assertEqual(sum(int(row["negative"]) for row in split_rows), expected[2])

    def test_10_block_distribution_exact_4_block_counts(self) -> None:
        expected = {
            ("B1", "train"): (321112, 16059),
            ("B1", "validation"): (63976, 2557),
            ("B1", "test"): (59928, 2840),
            ("B2", "train"): (277324, 13869),
            ("B2", "validation"): (55252, 2081),
            ("B2", "test"): (51756, 2417),
            ("B3", "train"): (284622, 14234),
            ("B3", "validation"): (56706, 2003),
            ("B3", "test"): (53118, 2616),
            ("B4", "train"): (262728, 13140),
            ("B4", "validation"): (52344, 1867),
            ("B4", "test"): (49032, 2614),
        }
        rows = [row for row in self.distribution if row["scheme"] == "4_blocks"]
        self.assertEqual(len(rows), 12)
        for row in rows:
            key = (row["block_id"], row["split"])
            self.assertEqual((int(row["samples"]), int(row["positive"])), expected[key])

    def test_11_buffer_geometry_contract(self) -> None:
        self.assertEqual(self.buffer_audit["patch_radius_cells"], 3)
        self.assertEqual(self.buffer_audit["patch_size_cells"], 7)
        self.assertEqual(self.buffer_audit["minimum_center_separation_for_no_direct_overlap_cells"], 7)
        self.assertFalse(self.buffer_audit["approved_buffer_sufficient_for_no_direct_overlap"])
        self.assertEqual(self.buffer_audit["strict_no_direct_overlap_buffer_width_cells"], 6)
        self.assertFalse(self.buffer_audit["autocorrelation_removed"])
        self.assertFalse(self.buffer_audit["meteorological_dependence_removed"])

    def test_12_three_cell_buffer_is_insufficient_exact(self) -> None:
        rows = [row for row in self.fold_buffer if row["buffer_width_cells"] == "3"]
        self.assertEqual(len(rows), 9)
        for row in rows:
            key = (row["scheme"], row["fold_block"])
            actual = (
                int(row["holdout_cells"]),
                int(row["buffer_cells"]),
                int(row["train_cells"]),
                int(row["train_samples"]),
                int(row["train_positive"]),
                int(row["train_negative"]),
                int(row["min_training_chebyshev_distance"]),
                row["direct_overlap_possible"] == "True",
                int(row["overlap_pair_count"]),
            )
            self.assertEqual(actual, EXPECTED_3_BUFFER[key], msg=str(key))
            self.assertTrue(actual[7])
            self.assertLess(actual[6], 7)

    def test_13_six_cell_buffer_has_no_direct_patch_overlap(self) -> None:
        rows = [row for row in self.fold_buffer if row["buffer_width_cells"] == "6"]
        self.assertEqual(len(rows), 9)
        for row in rows:
            key = (row["scheme"], row["fold_block"])
            actual = (
                int(row["holdout_cells"]),
                int(row["buffer_cells"]),
                int(row["train_cells"]),
                int(row["train_samples"]),
                int(row["train_positive"]),
                int(row["train_negative"]),
                int(row["min_training_chebyshev_distance"]),
                row["direct_overlap_possible"] == "True",
                int(row["overlap_pair_count"]),
            )
            self.assertEqual(actual, EXPECTED_6_BUFFER[key], msg=str(key))
            self.assertFalse(actual[7])
            self.assertEqual(actual[8], 0)
            self.assertGreaterEqual(actual[6], 7)

    def test_14_overlap_zone_counts_recomputed_exact(self) -> None:
        rows = [row for row in self.overlap_zone]
        self.assertEqual(len(rows), 9)
        for row in rows:
            key = (row["scheme"], row["fold_block"])
            actual = (
                int(row["overlap_zone_cells"]),
                int(row["overlap_zone_samples_train"]),
                int(row["overlap_zone_positive_train"]),
            )
            self.assertEqual(actual, EXPECTED_3_OVERLAP_ZONE[key], msg=str(key))

    def test_15_overlap_geometry_recomputed_from_coordinates(self) -> None:
        for row in self.fold_buffer:
            width = int(row["buffer_width_cells"])
            scheme = int(row["scheme"].split("_")[0])
            block_id = row["fold_block"]
            if width not in (3, 6):
                continue
            block_index = int(block_id[1:]) - 1
            blocks = self.audit[f"blocks_{scheme}"]
            block = blocks[block_index]
            hold = (self.cell_rows >= block["row_min"]) & (self.cell_rows <= block["row_max"])
            distance_to_hold = np.min(
                np.maximum(
                    np.abs(self.cell_rows[:, None] - self.cell_rows[hold][None, :]),
                    np.abs(self.cell_cols[:, None] - self.cell_cols[hold][None, :]),
                ),
                axis=1,
            )
            train = (~hold) & (distance_to_hold > width)
            chebyshev = np.maximum(
                np.abs(self.cell_rows[:, None] - self.cell_rows[None, :]),
                np.abs(self.cell_cols[:, None] - self.cell_cols[None, :]),
            )
            pair_count = int(np.sum((chebyshev <= 6)[train][:, hold]))
            if width == 3:
                self.assertGreater(pair_count, 0)
            else:
                self.assertEqual(pair_count, 0)

    def test_16_merge_rule_not_triggered(self) -> None:
        self.assertEqual(self.buffer_audit["merge_audit"]["violations_count"], 0)
        self.assertFalse(self.buffer_audit["merge_audit"]["required_under_candidate"])
        for row in self.fold_buffer:
            self.assertGreaterEqual(int(row["train_positive"]), 20)

    def test_17_protocol_c_primary_and_temporally_isolated(self) -> None:
        rows = [row for row in self.protocol if row["protocol"] == "C"]
        self.assertEqual(len(rows), 8)
        for row in rows:
            self.assertEqual(row["temporal_isolation"], "yes")
            self.assertEqual(row["test_labels_used_for_threshold"], "False")
            self.assertEqual(row["train_label_date_max"], "2017-12-31")
            self.assertEqual(row["test_label_date_min"], "2022-01-08")
            self.assertEqual(row["test_label_date_max"], "2025-09-30")
        for width, expected in ((3, EXPECTED_PROTOCOL_C_3), (6, EXPECTED_PROTOCOL_C_6)):
            selected = [row for row in rows if int(row["buffer_width_cells"]) == width]
            self.assertEqual(len(selected), 4)
            for row in selected:
                actual = (
                    int(row["train_samples"]),
                    int(row["train_positive"]),
                    int(row["validation_samples"]),
                    int(row["validation_positive"]),
                    int(row["test_samples"]),
                    int(row["test_positive"]),
                )
                self.assertEqual(actual, expected[row["fold_block"]], msg=f"{width}-{row['fold_block']}")

    def test_18_protocol_a_and_b_are_documented_as_blocked_or_rejected(self) -> None:
        rows_a = [row for row in self.protocol if row["protocol"] == "A"]
        rows_b = [row for row in self.protocol if row["protocol"] == "B"]
        self.assertEqual(len(rows_a), 8)
        self.assertEqual(len(rows_b), 8)
        for row in rows_a:
            self.assertEqual(row["validation_samples"], "0")
            self.assertIn("inner temporal validation", row["notes"])
        for row in rows_b:
            self.assertEqual(row["temporal_isolation"], "no")
            self.assertIn("no temporal validation", row["notes"])
        protocol = load_json(REPORT_DIR / "protocol_comparison.json")
        self.assertEqual(protocol["recommended_protocol"], "C")
        self.assertFalse(protocol["protocol_B_recommended"])
        self.assertIn("combined space-time", protocol["warning"])

    def test_19_documentation_conflict_is_recorded(self) -> None:
        self.assertEqual(self.docs["status"], "CONFLICT")
        four = self.docs["schemes"]["4_blocks"]
        five = self.docs["schemes"]["5_blocks"]
        self.assertFalse(four["matches_documented_holdout_range"])
        self.assertFalse(four["matches_documented_training_range"])
        self.assertFalse(five["matches_documented_holdout_range"])
        self.assertTrue(five["matches_documented_training_range"])
        self.assertEqual(four["actual_candidate_cell_counts"], [44, 38, 39, 36])
        self.assertEqual(five["actual_candidate_cell_counts"], [34, 30, 27, 30, 36])
        self.assertEqual(four["actual_candidate_training_cells_after_3_buffer"], [84, 63, 71, 91])

    def test_20_architecture_compatibility_shapes(self) -> None:
        self.assertEqual(self.architecture["status"], "PASS")
        self.assertTrue(self.architecture["same_target_cells_and_labels_for_all_architectures"])
        self.assertTrue(self.architecture["lazy_patch_access_preserved"])
        self.assertFalse(self.architecture["patches_materialized_for_all_samples"])
        self.assertEqual(self.architecture["mlp"]["shape"], [4, 7])
        self.assertEqual(self.architecture["cnn"]["reshaped_shape"], [4, 14, 7, 7])
        self.assertEqual(self.architecture["cnn_lstm"]["shape"], [4, 7, 2, 7, 7])
        self.assertEqual(self.architecture["convlstm"]["shape"], [4, 7, 2, 7, 7])

    def test_21_status_is_blocked_pending_approval(self) -> None:
        self.assertEqual(self.audit["status"], "BLOCKED_PENDING_APPROVAL")
        self.assertEqual(self.audit["design_audit_status"], "PASS")
        self.assertEqual(self.decision["status"], "BLOCKED_PENDING_APPROVAL")
        self.assertEqual(
            [item["id"] for item in self.decision["blockers"]],
            ["D1", "D2", "D3", "D4"],
        )
        self.assertEqual(self.decision["recommended_configuration"]["blocks"], 4)
        self.assertEqual(self.decision["recommended_configuration"]["primary_protocol"], "C")
        self.assertEqual(self.decision["recommended_configuration"]["strict_buffer_width_cells"], 6)
        self.assertTrue(self.decision["recommended_configuration"]["fold_specific_scalers_required"])

    def test_22_no_training_downloads_or_datasets(self) -> None:
        self.assertFalse(self.audit["training_performed"])
        self.assertEqual(self.audit["models_trained"], 0)
        self.assertFalse(self.audit["downloads_performed"])
        self.assertFalse(self.audit["datasets_created"])
        self.assertFalse(self.audit["prior_artifacts_modified"])
        self.assertFalse(TASK10E_DATA_DIR.exists())
        forbidden = {".pt", ".pth", ".h5", ".keras", ".pkl", ".joblib", ".onnx", ".ckpt", ".npz"}
        offenders = [
            path
            for path in REPORT_DIR.rglob("*")
            if path.is_file() and path.suffix.lower() in forbidden and "__pycache__" not in path.parts
        ]
        self.assertEqual(offenders, [])

    def test_23_input_and_output_registers_are_complete(self) -> None:
        inputs = read_csv(REPORT_DIR / "input_register.csv")
        self.assertEqual(len(inputs), 18)
        for row in inputs:
            self.assertEqual(sha256_file(PROJECT_ROOT / row["path"]), row["sha256"])
        outputs = read_csv(REPORT_DIR / "output_register.csv")
        output_paths = {row["path"] for row in outputs}
        for required in (
            "reports/task_10e/audit_summary.json",
            "reports/task_10e/block_boundaries.json",
            "reports/task_10e/eligible_target_cells.csv",
            "reports/task_10e/fold_buffer_summary.csv",
            "reports/task_10e/protocol_comparison.csv",
            "reports/task_10e/input_register.csv",
            "reports/task_10e/execution_audit.json",
            "reports/task_10e/spatial_blocks_4.svg",
            "reports/task_10e/spatial_blocks_5.svg",
            "reports/task_10e/protocol_comparison.svg",
            "reports/task_10e/scripts/spatial_design_audit.py",
            "reports/task_10e/tests/test_spatial_design.py",
        ):
            self.assertIn(required, output_paths)
        for row in outputs:
            path = PROJECT_ROOT / row["path"]
            self.assertTrue(path.exists(), msg=row["path"])
            self.assertEqual(sha256_file(path), row["sha256"], msg=row["path"])
            self.assertEqual(path.stat().st_size, int(row["bytes"]), msg=row["path"])

    def test_24_execution_audit_scope_flags(self) -> None:
        execution = load_json(REPORT_DIR / "execution_audit.json")
        self.assertEqual(execution["status"], "BLOCKED_PENDING_APPROVAL")
        self.assertTrue(execution["no_training"])
        self.assertTrue(execution["no_downloads"])
        self.assertTrue(execution["no_datasets_created"])
        self.assertTrue(execution["no_prior_modifications"])
        self.assertTrue(execution["preexisting_unchanged"])


def main() -> int:
    suite = unittest.defaultTestLoader.loadTestsFromTestCase(Task10ETests)
    result = unittest.TextTestRunner(verbosity=2, resultclass=RecordingResult).run(suite)
    payload = {
        "status": "PASS" if result.wasSuccessful() else "FAIL",
        "tests_run": result.testsRun,
        "failures": len(result.failures),
        "errors": len(result.errors),
        "skipped": len(result.skipped),
        "records": result.records,
    }
    (REPORT_DIR / "test_results.json").write_text(
        json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    return 0 if result.wasSuccessful() else 1


if __name__ == "__main__":
    raise SystemExit(main())
