import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"src"))
from pilot_localization import localization_shapes, normalize_polygon


class LocalizationLabelTests(unittest.TestCase):
    def test_boundary_roundoff_is_tolerated_but_real_overruns_are_rejected(self):
        points = normalize_polygon([[-3e-15, 0], [640, 512 + 4e-13], [1, 1]], 640, 512)
        self.assertEqual(points[0, 0], 0)
        self.assertEqual(points[1, 1], 1)
        for bad in ([[0, -0.01]], [[640.01, 0]], [[float('nan'), 0]]):
            with self.assertRaises(ValueError):
                normalize_polygon(bad, 640, 512)

    def test_defect_panels_are_training_targets_in_all_panel_arm(self):
        shapes = [{"label": name, "points": [[0, 0], [1, 0], [1, 1], [0, 1]]}
                  for name in ("solar_panel", "hotspot", "crack")]
        self.assertEqual(len(localization_shapes(shapes, True)), 3)
        self.assertEqual(len(localization_shapes(shapes)), 3)
        self.assertEqual(len(localization_shapes(shapes, False)), 1)
        self.assertEqual([s["label"] for s in shapes], ["solar_panel", "hotspot", "crack"])

    def test_all_panel_arm_rejects_unrelated_annotations(self):
        with self.assertRaises(ValueError):
            localization_shapes([{"label": "roof"}], True)


if __name__ == "__main__":
    unittest.main()
