import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"src"))
from defect_linear_probe import best_threshold, grouped_oof, rectify, validate_candidates, validate_split


class ProbeValidationTests(unittest.TestCase):
    def test_rejects_scene_leakage_in_fixed_split(self):
        with self.assertRaises(ValueError):
            validate_split({"split": {"a": "train", "b": "val"}, "groups": {"a": 1, "b": 1}})

    def test_requires_all_val_images_and_rejects_train_keys(self):
        with self.assertRaises(ValueError):
            validate_candidates({"train/IR/image/a.jpg": []}, ["a", "b"], "IR")
        with self.assertRaises(ValueError):
            validate_candidates({"train/IR/image/a.jpg": [], "train/IR/image/train.jpg": []}, ["a"], "IR")

    def test_threshold_cannot_split_equal_scores(self):
        self.assertEqual(best_threshold([1, 0, 0], [.5, .5, .1]), .5)
        self.assertEqual(best_threshold([0, 1, 0], [.5, .5, .1]), .5)

    def test_oof_never_fits_the_held_scene(self):
        groups = np.repeat(np.arange(9).astype(str), 4)
        labels = np.tile([0, 0, 1, 1], 9)
        x = np.column_stack([labels, np.arange(36)/36]).astype(float)
        scores, folds = grouped_oof(x, labels, groups)
        self.assertTrue(np.isfinite(scores).all())
        held = []
        for fold in folds:
            self.assertFalse(set(fold["fit_scenes"]) & set(fold["held_out_scenes"]))
            held.extend(fold["held_out_scenes"])
        self.assertEqual(sorted(held), sorted(set(groups)))

    def test_rectification_accepts_clipped_multivertex_panels(self):
        image = np.full((40, 60, 3), 100, np.uint8)
        crop = rectify(image, [[0, 5], [20, 5], [22, 10], [20, 30], [0, 30]])
        self.assertEqual(crop.shape, (160, 96, 3))
        with self.assertRaises(ValueError):
            rectify(image, [[1, 1], [1, 1], [1, 1]])


if __name__ == "__main__":
    unittest.main()
