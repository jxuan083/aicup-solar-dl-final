import sys
import unittest
from pathlib import Path

import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from text_baseline import evaluate_partition, select_templates


class TextSelectionTests(unittest.TestCase):
    def test_medoid_cannot_use_validation_only_candidate(self):
        sentences = ["train-a", "train-b", "val-only"]
        matrix = np.array([[1, .2, .8], [.2, 1, .9], [1, 1, 1.]])
        train = [{"reason": "train-a", "group": 1}, {"reason": "train-b", "group": 2}]
        selected = select_templates(train, sentences, matrix)
        self.assertNotIn("val-only", selected.values())

    def test_scene_weighting_reduces_duplicate_scene_dominance(self):
        rows = [{"reason": "a", "group": 1}] * 100 + [{"reason": "b", "group": 2}, {"reason": "b", "group": 3}]
        selected = select_templates(rows, ["a", "b"], np.eye(2))
        self.assertEqual(selected["frequency"], "a")
        self.assertEqual(selected["instance_medoid"], "a")
        self.assertEqual(selected["scene_medoid"], "b")

    def test_same_scene_cannot_appear_in_train_and_validation(self):
        with self.assertRaises(AssertionError):
            evaluate_partition([{"reason": "a", "group": 1}],
                               [{"reason": "a", "group": 1}], ["a"], np.eye(1), None)


if __name__ == "__main__":
    unittest.main()
