import sys
import unittest
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"src"))
from crack_texture_baseline import describe, rectified_patch


class CrackTextureBaselineTests(unittest.TestCase):
    def test_rectification_and_feature_vector_are_finite(self):
        image = np.full((80, 100, 3), 128, dtype=np.uint8)
        points = [[10, 20], [80, 15], [85, 55], [15, 60]]
        patch, mask = rectified_patch(image, points)
        features = describe(image, points)
        self.assertEqual(patch.shape, (32, 32, 3))
        self.assertGreater(int(mask.sum()), 80)
        self.assertTrue(np.isfinite(features).all())


if __name__ == "__main__":
    unittest.main()
