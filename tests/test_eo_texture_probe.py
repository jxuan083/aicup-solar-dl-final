import sys
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"src"))
from eo_texture_probe import TEXTURE_DIM, texture_matrix


class TextureAlignmentTests(unittest.TestCase):
    def test_features_keep_cache_order_across_sorted_image_reads(self):
        objects = {"a": [{"points": [[3, 0]]}],
                   "b": [{"points": [[7, 0]]}, {"points": [[9, 0]]}]}
        cache = {"file_ids": np.array(["b", "a", "b"]), "indices": np.array([1, 0, 0])}
        with patch("eo_texture_probe.cv2.imread", return_value=np.zeros((10, 10, 3), np.uint8)), \
             patch("eo_texture_probe.describe", side_effect=lambda im, p: np.full(TEXTURE_DIM, p[0][0])):
            features = texture_matrix(objects, cache, Path("unused"), "synthetic")
        np.testing.assert_array_equal(features[:, 0], [9, 3, 7])
        np.testing.assert_array_equal(features[:, -1], [1, 1, 1])

    def test_unusable_crop_keeps_its_row_with_a_missing_indicator(self):
        cache = {"file_ids": np.array(["a"]), "indices": np.array([0])}
        with patch("eo_texture_probe.cv2.imread", return_value=np.zeros((10, 10, 3), np.uint8)), \
             patch("eo_texture_probe.describe", return_value=None):
            features = texture_matrix({"a": [{"points": []}]}, cache, Path("unused"), "synthetic")
        self.assertEqual(features.shape, (1, TEXTURE_DIM+1))
        self.assertEqual(float(features.sum()), 0)


if __name__ == "__main__":
    unittest.main()
