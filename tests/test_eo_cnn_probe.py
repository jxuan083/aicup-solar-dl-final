import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'src'))
from eo_cnn_probe import build_crops, scene_folds, sampling_weights, panel_logits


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

    def test_sampling_is_class_balanced_without_discarding_normal_panels(self):
        labels = np.asarray([0]*100 + [1]*2)
        for fraction in (.25, .5):
            weights = sampling_weights(labels, fraction)
            self.assertAlmostEqual(weights[labels == 1].sum(), fraction)
            self.assertAlmostEqual(weights[labels == 0].sum(), 1-fraction)
            self.assertTrue((weights > 0).all())
        with self.assertRaises(ValueError):
            sampling_weights(labels, 1)

    def test_local_pooling_keeps_each_panels_views_aligned(self):
        import torch
        x = torch.zeros(2, 3, 448, 256)
        x[0, :, :224, :128] = 7
        x[1, :, 224:, 128:] = 13
        logits = panel_logits(lambda views: views.mean(dim=(1, 2, 3)), x, 'global-local')
        torch.testing.assert_close(logits, torch.tensor([7., 13.]))
        with self.assertRaises(ValueError):
            panel_logits(lambda views: views, x[:, :, :224, :128], 'global-local')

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
