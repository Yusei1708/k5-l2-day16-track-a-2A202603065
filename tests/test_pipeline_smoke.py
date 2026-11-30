"""Lightweight local smoke tests (pure Python stdlib, <1s, no GPU/COCO required)."""

from __future__ import annotations

import csv
import json
import py_compile
import sys
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = REPO_ROOT / "src"
sys.path.insert(0, str(SRC_DIR))

import config  # noqa: E402
import metrics  # noqa: E402
import sahi_utils  # noqa: E402


class TestTrackAPipelineSmoke(unittest.TestCase):
    def test_iou_and_boundary_height(self) -> None:
        self.assertAlmostEqual(metrics.compute_iou([0, 0, 10, 10], [0, 0, 10, 10]), 1.0)
        self.assertAlmostEqual(metrics.compute_iou([0, 0, 10, 10], [20, 20, 30, 30]), 0.0)
        self.assertAlmostEqual(metrics.compute_iou([0, 0, 10, 10], [5, 0, 15, 10]), 1.0 / 3.0)

        # Boundary test: 31.9 px is small (<32), 32.0 px is NOT small, iscrowd=1 ignored
        gt = [
            {"bbox": [10, 10, 12, 31.9], "iscrowd": 0},   # missed small -> triggers failure
            {"bbox": [100, 100, 14, 32.0], "iscrowd": 0}, # >= 32 px -> NOT small
            {"bbox": [200, 200, 10, 15.0], "iscrowd": 1}, # crowd -> ignored
        ]
        preds = [{"bbox": [100, 100, 114, 132], "conf": 0.90}]
        res = metrics.evaluate_image_target_failure(gt, preds, conf_thresh=0.30, iou_thresh=0.50, small_height_px=32.0)
        self.assertTrue(res["has_target_failure"])
        self.assertEqual(res["num_gt_small"], 1)
        self.assertEqual(res["num_missed_small"], 1)

        # Now test when the 31.9px person IS detected at conf >= 0.30 and IoU >= 0.50
        preds_hit = [{"bbox": [10, 10, 22, 41.9], "conf": 0.35}]
        res_hit = metrics.evaluate_image_target_failure(gt, preds_hit, conf_thresh=0.30, iou_thresh=0.50, small_height_px=32.0)
        self.assertFalse(res_hit["has_target_failure"])
        self.assertEqual(res_hit["num_missed_small"], 0)

    def test_greedy_one_to_one_matching(self) -> None:
        gt = [{"bbox": [0, 0, 10, 20], "iscrowd": 0}]
        preds = [
            {"bbox": [0, 0, 10, 20], "conf": 0.90},
            {"bbox": [0, 0, 10, 20], "conf": 0.80},
        ]
        res = metrics.evaluate_image_target_failure(gt, preds)
        self.assertFalse(res["has_target_failure"])
        self.assertEqual(len(res["matched_pairs"]), 1)
        self.assertEqual(len(res["unmatched_pred_indices"]), 1)

    def test_stats_helpers(self) -> None:
        lo, hi = metrics.wilson_ci(35, 50)
        self.assertTrue(0.50 < lo < 0.70 < hi < 0.85)
        p = metrics.fisher_exact_two_sided(35, 50, 5, 50)
        self.assertLess(p, 1e-8)

    def test_sahi_slice_coverage(self) -> None:
        boxes_2x2 = sahi_utils.compute_slice_boxes(640, 480, grid=2, overlap=0.20)
        self.assertEqual(len(boxes_2x2), 4)
        self.assertEqual(boxes_2x2[0][0], 0)
        self.assertEqual(boxes_2x2[-1][2], 640)
        self.assertEqual(boxes_2x2[-1][3], 480)

        boxes_3x3 = sahi_utils.compute_slice_boxes(640, 480, grid=3, overlap=0.20)
        self.assertEqual(len(boxes_3x3), 9)

    def test_static_anti_leakage_03_select_and_lock(self) -> None:
        import ast

        text = (SRC_DIR / "03_select_and_lock.py").read_text(encoding="utf-8")
        tree = ast.parse(text)
        string_literals = [
            node.value
            for node in ast.walk(tree)
            if isinstance(node, ast.Constant) and isinstance(node.value, str)
        ]
        for s in string_literals:
            self.assertNotIn("instances_val2017", s)
            self.assertNotIn("annotations", s)

    def test_all_python_files_compile(self) -> None:
        for py_file in sorted(SRC_DIR.glob("*.py")):
            py_compile.compile(str(py_file), doraise=True)

    def test_template_csv_headers_and_json_preserved(self) -> None:
        with open(config.DATA_MANIFEST_PATH, "r", encoding="utf-8") as fh:
            header = next(csv.reader(fh))
        self.assertEqual(header, config.DATA_MANIFEST_COLUMNS)

        with open(config.SELECTED_CSV_PATH, "r", encoding="utf-8") as fh:
            sel_header = next(csv.reader(fh))
        self.assertEqual(sel_header, config.SELECTED_CSV_COLUMNS)

        with open(config.SUBMISSION_JSON_PATH, "r", encoding="utf-8") as fh:
            sub = json.load(fh)
        self.assertEqual(sub["schema"], "day16-codex-v1")
        self.assertEqual(sub["track"], "A")

    def test_notebook_valid_json(self) -> None:
        nb_path = REPO_ROOT / "notebooks" / "day16_track_a_colab_kaggle.ipynb"
        self.assertTrue(nb_path.exists(), "Notebook file missing")
        nb = json.loads(nb_path.read_text(encoding="utf-8"))
        self.assertEqual(nb.get("nbformat"), 4)
        self.assertGreaterEqual(len(nb.get("cells", [])), 6)


if __name__ == "__main__":
    unittest.main()
