import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'src'))
from eo_cnn_probe import build_crops, scene_folds


class EOTrainingBoundaryTests(unittest.TestCase):
    def test_oof_never_shares_scenes_and_covers_each_row_once(self):
        labels = np.tile([0, 0, 1, 1], 9)
        groups = np.repeat(np.arange(9), 4)
        visits = np.zeros(len(labels), dtype=int)
        for fit, hold in scene_folds(labels, groups):
            self.assertFalse(set(groups[fit]) & set(groups[hold]))
            self.assertEqual(set(labels[fit]), {0, 1})
            visits[hold] += 1
        np.testing.assert_array_equal(visits, np.ones(len(labels), dtype=int))

    def test_too_few_positive_scenes_is_rejected(self):
        with self.assertRaisesRegex(ValueError, 'positive training scenes'):
            scene_folds([0, 1, 0, 1, 0, 0], [1, 1, 2, 2, 3, 3])

    def test_crops_keep_object_indices_and_convert_bgr_to_rgb(self):
        image = np.full((32, 32, 3), [3, 17, 91], dtype=np.uint8)
        obj = {'points': [[0, 0], [31, 0], [31, 31], [0, 31]]}
        with tempfile.TemporaryDirectory() as tmp, patch('eo_cnn_probe.cv2.imread', return_value=image):
            crops, rows = build_crops({'b': [obj, obj], 'a': [obj]}, Path('unused'), Path(tmp)/'crops.npy')
            self.assertEqual(rows, [('a', 0), ('b', 0), ('b', 1)])
            self.assertEqual(crops.shape, (3, 3, 224, 128))
            np.testing.assert_array_equal(crops[0, :, 100, 60], [91, 17, 3])


if __name__ == '__main__':
    unittest.main()
