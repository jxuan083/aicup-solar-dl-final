import sys
import unittest
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'src'))
from apply_panel_cnn import assign_labels


class FrozenInferenceTests(unittest.TestCase):
    def test_shuffled_crop_rows_keep_geometry_order_and_ignore_candidate_labels(self):
        points = [[0, 0], [2, 0], [2, 2], [0, 2]]
        candidates = {'train/IR/image/a.jpg': [{'label': 'crack', 'points': points},
                      {'label': 'hotspot', 'reason': 'DO NOT COPY', 'points': points}],
                      'train/IR/image/b.jpg': []}
        output = assign_labels(candidates, [('a', 1), ('a', 0)], [.2, .8], 'IR', .8, 'train reason')
        self.assertEqual(list(output), list(candidates))
        self.assertEqual(output['train/IR/image/b.jpg'], [])
        self.assertEqual(output['train/IR/image/a.jpg'], [
            {'label': 'hotspot', 'points': points, 'reason': 'train reason'},
            {'label': 'solar_panel', 'points': points}])

    def test_incomplete_duplicate_and_nonfinite_scores_are_rejected(self):
        candidates = {'train/EO/image/a.jpg': [{'points': []}, {'points': []}]}
        for rows, scores in [([('a', 0)], [.5]), ([('a', 0), ('a', 0)], [.5, .6]),
                             ([('a', 0), ('a', 1)], [.5, np.nan])]:
            with self.assertRaises(ValueError):
                assign_labels(candidates, rows, scores, 'EO', .8, 'reason')


if __name__ == '__main__':
    unittest.main()
