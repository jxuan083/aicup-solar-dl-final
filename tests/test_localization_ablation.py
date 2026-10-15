import json
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"src"))
from localization_ablation import (calibrated_geometry, geometry, geometry_layer,
                                   localization_source_arms, matching_diagnostics,
                                   polygon_nms, tile_starts,
                                   touches_internal_edge)
from localization_adaptive_crop import (choose_proposals, expanded_box_crop,
                                         uniform_windows)


def box(x, y, width, height, confidence=.9):
    return {"label": "solar_panel", "confidence": confidence,
            "points": [[x, y], [x+width, y], [x+width, y+height], [x, y+height]]}


class AblationTests(unittest.TestCase):
    def test_expanded_crop_uses_original_bounds_and_clips_to_image(self):
        image = np.zeros((100, 120, 3), dtype=np.uint8)
        crop = expanded_box_crop(image, box(2, 3, 10, 20), scale=2)
        self.assertIsNotNone(crop)
        left, top, right, bottom = crop
        self.assertGreaterEqual(left, 0); self.assertGreaterEqual(top, 0)
        self.assertLessEqual(right, 120); self.assertLessEqual(bottom, 100)
        self.assertGreaterEqual(right-left, 20)
        self.assertGreaterEqual(bottom-top, 40)

    def test_proposal_selection_prioritizes_low_confidence_and_respects_budget(self):
        objects = [box(0, 0, 10, 10, .9), box(20, 0, 10, 10, .2), box(40, 0, 10, 10, .5)]
        selected = choose_proposals(objects, 2)
        self.assertEqual([x["confidence"] for x in selected], [.2, .5])

    def test_uniform_crop_control_matches_crop_count_and_dimensions(self):
        shape = (100, 200, 3)
        templates = [(10, 10, 50, 30), (20, 20, 80, 60), (0, 0, 30, 30)]
        windows = uniform_windows(shape, templates)
        self.assertEqual(len(windows), len(templates))
        self.assertEqual([(b-a, d-c) for a, c, b, d in windows],
                         [(r-l, bot-top) for l, top, r, bot in templates])

    def test_tiles_cover_every_pixel_including_terminal_edge(self):
        for length, tile in [(640, 320), (512, 320), (640, 384), (512, 256), (200, 320)]:
            starts = tile_starts(length, tile)
            covered = np.zeros(length, dtype=bool)
            for start in starts:
                covered[start:start+tile] = True
            self.assertTrue(covered.all())
            self.assertEqual(len(starts), len(set(starts)))

    def test_internal_cut_is_rejected_but_original_image_border_is_not(self):
        points = np.asarray(box(0, 0, 20, 30)["points"])
        self.assertFalse(touches_internal_edge(points, 0, 0, 320, 320, 640, 512))
        self.assertTrue(touches_internal_edge(points, 100, 100, 320, 320, 640, 512))

    def test_polygon_dedup_does_not_remove_adjacent_panels(self):
        first, second = box(0, 0, 10, 20), box(10, 0, 10, 20)
        duplicate = box(0, 0, 10, 20, .3)
        self.assertEqual(len(polygon_nms([first, second, duplicate])), 2)

    def test_source_ablation_keeps_tile_only_separate_from_full_candidates(self):
        full = [{**box(0, 0, 20, 20), "source": "full"}]
        tile = [{**box(30, 0, 20, 20), "source": "tile"}]
        arms = localization_source_arms(full, tile)
        self.assertEqual([obj["source"] for obj in arms["tile_only"]], ["tile"])
        self.assertEqual({obj["source"] for obj in arms["full_plus_tiles"]}, {"full", "tile"})

    def test_tilted_aabb_overlap_is_not_a_polygon_duplicate(self):
        first = {"points": [[0, 0], [20, 20], [22, 18], [2, -2]], "confidence": .9}
        second = {"points": [[5, 0], [25, 20], [27, 18], [7, -2]], "confidence": .8}
        self.assertEqual(len(polygon_nms([first, second])), 2)

    def test_merged_parent_does_not_suppress_complete_small_children(self):
        merged = box(0, 0, 30, 20)
        children = [box(0, 0, 9, 20, .8), box(10, 0, 9, 20, .8), box(20, 0, 9, 20, .8)]
        self.assertEqual(len(polygon_nms([merged]+children)), 4)

    def test_calibration_does_not_open_validation_labels(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)
            (path/"train_a.json").write_text(json.dumps({"shapes": [box(0, 0, 20, 30)]}))
            calibration = calibrated_geometry({"split": {"train_a": "train", "missing_val": "val"}}, path)
            self.assertEqual(calibration["n_train_panels"], 1)

    def test_geometry_recovery_adds_only_uncovered_foreground_candidate(self):
        calibration = {"norm_area_min": 0, "norm_area_max": 1, "aspect_max": 10, "rectangularity_min": .2}
        original, missing = box(0, 0, 20, 30), box(30, 0, 20, 30)
        filtered, recovered, actions = geometry_layer([original], [original, missing], calibration, 640, 512)
        self.assertEqual(len(filtered), 1)
        self.assertEqual(len(recovered), 2)
        self.assertEqual(actions["added"], 1)

    def test_diagnostics_keep_empty_predictions_and_greedy_one_to_one(self):
        first, second = "train/IR/image/a.jpg", "train/IR/image/b.jpg"
        gt = {first: [box(0, 0, 20, 30)], second: [box(0, 0, 20, 30)]}
        pred = {first: [box(0, 0, 20, 30), box(0, 0, 20, 30)], second: []}
        report = matching_diagnostics(gt, pred, {"a": 1, "b": 2})
        self.assertEqual(report["count_metrics"]["tp"], 1)
        self.assertEqual(report["count_metrics"]["fp"], 1)
        self.assertEqual(report["count_metrics"]["fn"], 1)
        self.assertEqual(report["count_metrics"]["recall"], .5)
        self.assertEqual(len(report["images"]), 2)

    def test_zero_area_baseline_does_not_crash_geometry_or_enter_recovery(self):
        calibration = {"norm_area_min": 0, "norm_area_max": 1, "aspect_max": 10, "rectangularity_min": .2}
        degenerate = {"label": "solar_panel", "points": [[0, 0], [1, 0], [2, 0], [3, 0]]}
        self.assertFalse(geometry(degenerate)["valid"])
        filtered, recovered, detail = geometry_layer([degenerate], [degenerate], calibration, 640, 512)
        self.assertEqual(filtered, [])
        self.assertEqual(recovered, [])
        self.assertEqual(detail["removed"], 1)


if __name__ == "__main__":
    unittest.main()
