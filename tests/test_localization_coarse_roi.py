import unittest
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"src"))
from localization_coarse_roi import (grid_windows, roi_scores, select_guided,
                                     select_uniform, select_with_coverage,
                                     allocate_global_budget)
from localization_global_budget_unseen import choose_unseen_scene_images


def box(x, y, confidence):
    return {"points": [[x, y], [x+2, y], [x+2, y+2], [x, y+2]],
            "confidence": confidence}


class CoarseRoiTests(unittest.TestCase):
    def test_grid_tiles_cover_full_image_with_overlap(self):
        windows = grid_windows((50, 70, 3), tile=32, overlap=.25)
        covered = np.zeros((50, 70), dtype=bool)
        for left, top, right, bottom in windows:
            covered[top:bottom, left:right] = True
        self.assertTrue(covered.all())
        self.assertEqual(len(windows), len(set(windows)))

    def test_density_and_uncertainty_heatmaps_rank_different_regions(self):
        windows = [(0, 0, 20, 20), (20, 0, 40, 20), (40, 0, 60, 20), (60, 0, 80, 20)]
        objects = [box(4, 4, .9), box(8, 8, .9), box(12, 12, .9), box(24, 4, .1)]
        scores = roi_scores(objects, windows)
        self.assertGreater(scores[0]["density"], scores[1]["density"])
        self.assertGreater(scores[1]["uncertainty"], scores[0]["uncertainty"])
        density = select_guided(scores, windows, 1, "density")
        uncertainty = select_guided(scores, windows, 1, "uncertainty")
        self.assertEqual(density, [0])
        self.assertEqual(uncertainty, [1])

    def test_guided_coverage_and_uniform_selection_respect_exact_budget(self):
        windows = [(x, y, x+20, y+20) for y in (0, 20, 40) for x in (0, 20, 40, 60)]
        scores = [{"density": float(i == 0), "uncertainty": 0.0,
                   "hybrid": float(i == 0)} for i in range(len(windows))]
        guided = select_guided(scores, windows, 8, "hybrid")
        hybrid = select_with_coverage(scores, windows, 8, "hybrid", .25)
        uniform = select_uniform(windows, 8)
        for selected in (guided, hybrid, uniform):
            self.assertEqual(len(selected), 8)
            self.assertEqual(len(set(selected)), 8)
        self.assertIn(0, hybrid)
        self.assertNotEqual(guided, uniform)

    def test_invalid_coverage_fraction_is_rejected(self):
        with self.assertRaises(ValueError):
            select_with_coverage([], [], 1, "hybrid", 1.1)

    def test_global_budget_keeps_minimum_coverage_and_exact_total(self):
        windows = [[(x, y, x+20, y+20) for y in (0, 20) for x in (0, 20, 40)] for _ in range(3)]
        scores = [[{"hybrid": float(i == 0)} for i in range(6)],
                  [{"hybrid": 0.0} for _ in range(6)],
                  [{"hybrid": 0.0} for _ in range(6)]]
        selected = allocate_global_budget(scores, windows, 7, min_per_image=2, max_per_image=6)
        self.assertGreaterEqual(len(selected[0]), len(selected[1]))
        self.assertEqual(sum(map(len, selected)), 7)
        self.assertTrue(all(len(row) >= 2 for row in selected))
        self.assertTrue(all(len(row) == len(set(row)) for row in selected))

    def test_global_budget_respects_per_image_cap_and_exact_crop_count(self):
        windows = [[(i*10, 0, i*10+10, 10) for i in range(8)] for _ in range(3)]
        scores = [[{"hybrid": float(i == 0)} for i in range(8)] for _ in windows]
        selected = allocate_global_budget(scores, windows, 18, min_per_image=2, max_per_image=7)
        self.assertEqual(sum(map(len, selected)), 18)
        self.assertLessEqual(max(map(len, selected)), 7)

    def test_global_budget_rejects_impossible_configuration(self):
        windows = [[(0, 0, 10, 10)]]
        scores = [[{"hybrid": 0.0}]]
        with self.assertRaises(ValueError):
            allocate_global_budget(scores, windows, 2, min_per_image=1, max_per_image=1)

    def test_unseen_scene_sample_excludes_checkpoint_training_groups(self):
        split = {"split": {}, "groups": {}}
        for group, ids in (("seen", ["a1", "a2", "a3", "a4"]),
                           ("new1", ["b1", "b2", "b3", "b4"]),
                           ("new2", ["c1", "c2", "c3", "c4"])):
            for file_id in ids:
                split["split"][file_id] = "train"
                split["groups"][file_id] = group
        ids1, groups1 = choose_unseen_scene_images(split, ["a1"], 2, 2, 7)
        ids2, groups2 = choose_unseen_scene_images(split, ["a1"], 2, 2, 7)
        self.assertEqual((ids1, groups1), (ids2, groups2))
        self.assertEqual(len(ids1), 4)
        self.assertNotIn("seen", groups1)
        self.assertTrue(all(split["groups"][file_id] in groups1 for file_id in ids1))


if __name__ == "__main__":
    unittest.main()
