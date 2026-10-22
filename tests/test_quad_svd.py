import sys
import unittest
from pathlib import Path
from unittest.mock import patch
import cv2
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'src'))
from mask_baseline import fit_quad


class QuadSVDTests(unittest.TestCase):
    def test_compact_svd_preserves_fitted_corners(self):
        original = np.linalg.svd
        for corners in ([[10, 10], [170, 16], [165, 110], [5, 100]],
                        [[5, 10], [60, 5], [75, 110], [15, 115]]):
            mask = np.zeros((128, 192), np.uint8)
            cv2.fillPoly(mask, [np.array(corners, np.int32)], 1)
            contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
            contour = contours[0][:, 0, :]
            compact = fit_quad(contour)
            with patch('mask_baseline.np.linalg.svd', side_effect=lambda a, **kw: original(a, full_matrices=True)):
                historical = fit_quad(contour)
            np.testing.assert_allclose(compact, historical, atol=1e-10, rtol=0)


if __name__ == '__main__':
    unittest.main()
