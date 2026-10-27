import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'src'))
from eo_cnn_probe import build_crops, scene_folds, sampling_weights, panel_logits, panel_loss, palette_rgb, crop_size_for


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

    def test_overlapping_view_captures_center_without_cross_panel_mixing(self):
        import torch
        x = torch.zeros(2, 3, 448, 256)
        x[0, :, 112:336, 64:192] = 9
        x[1, :, 112:336, 64:192] = 15
        model = lambda views: views.mean(dim=(1, 2, 3))
        torch.testing.assert_close(panel_logits(model, x, 'global-local-overlap'), torch.tensor([9., 15.]))
        self.assertTrue((panel_logits(model, x, 'global-local') < torch.tensor([9., 15.])).all())
        constant = torch.full_like(x, 4.)
        for mode in ('global-local', 'global-local-overlap'):
            torch.testing.assert_close(panel_logits(model, constant, mode, 'logmeanexp'), torch.tensor([4., 4.]))

    def test_hard_negative_focus_keeps_class_mass_and_gradients_finite(self):
        import torch
        targets = torch.tensor([1., 0., 0., 0., 0.])
        logits = torch.tensor([0., -5., -2., 1., 3.], requires_grad=True)
        losses = torch.nn.functional.binary_cross_entropy_with_logits(logits, targets, reduction='none')
        expected = (losses[0]+losses[1:].topk(2).values.mean()*4)/5
        torch.testing.assert_close(panel_loss(logits, targets, 'hard-negative'), expected)
        panel_loss(logits, targets, 'hard-negative').backward()
        self.assertEqual(float(logits.grad[1]), 0)
        self.assertEqual(float(logits.grad[2]), 0)
        self.assertTrue(torch.isfinite(logits.grad).all())
        for targets in (torch.zeros(2), torch.ones(2)):
            self.assertTrue(torch.isfinite(panel_loss(torch.zeros(2), targets, 'hard-negative')))

    def test_focal_reduces_easy_example_contribution_and_preserves_bce_default(self):
        import torch
        y = torch.tensor([1., 0.])
        easy, hard = torch.tensor([6., -6.]), torch.tensor([-2., 2.])
        ratio_easy = panel_loss(easy, y, 'focal')/panel_loss(easy, y)
        ratio_hard = panel_loss(hard, y, 'focal')/panel_loss(hard, y)
        self.assertLess(float(ratio_easy), float(ratio_hard))
        torch.testing.assert_close(panel_loss(easy, y), torch.nn.functional.binary_cross_entropy_with_logits(easy, y))
        with self.assertRaises(ValueError):
            panel_loss(easy, y, 'unknown')

    def test_palette_is_deterministic_rgb_and_keeps_panel_alignment(self):
        import torch
        x = torch.stack([torch.zeros(3, 4, 6), torch.ones(3, 4, 6)])
        for name in ('inferno', 'jet'):
            result = palette_rgb(x, name)
            self.assertEqual(result.shape, x.shape)
            self.assertTrue(((result >= 0) & (result <= 1)).all())
            torch.testing.assert_close(result, palette_rgb(x, name))
            self.assertFalse(torch.equal(result[0], result[1]))
        self.assertEqual(crop_size_for('full'), (128, 224))
        self.assertEqual(crop_size_for('highres'), (256, 448))
        with self.assertRaises(ValueError):
            crop_size_for('unknown')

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
