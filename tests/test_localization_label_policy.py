import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"src"))
from pilot_localization import localization_shapes


class LocalizationLabelTests(unittest.TestCase):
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
