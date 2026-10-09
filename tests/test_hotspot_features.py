"""Synthetic checks only: no competition images or model execution."""
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from hotspot_baseline import classify, extract


class FeatureTests(unittest.TestCase):
    def setUp(self):
        self.image = np.zeros((40, 80, 3), dtype=np.uint8)
        self.image[2:32, 2:32] = 80
        self.image[2:32, 42:72] = 80
        self.objects = [{"label": "solar_panel", "points": [[2, 2], [31, 2], [31, 31], [2, 31]]},
                        {"label": "solar_panel", "points": [[42, 2], [71, 2], [71, 31], [42, 31]]}]

    def test_equal_panels_have_no_brightness_difference(self):
        features = extract(self.image, self.objects, "white-hot")
        self.assertEqual(features[0]["d2"], 0)
        self.assertEqual(features[0]["scores"]["M0"], 0)
        self.assertIsNone(features[0]["mad_z"])

    def test_local_spot_is_not_erased_by_neighbors(self):
        self.image[12:20, 12:20] = 200
        features = extract(self.image, self.objects, "white-hot")
        model = {"rule": "M2", "threshold": 50}
        predicted = classify(self.objects, features, model, "測試")
        self.assertEqual([o["label"] for o in predicted], ["hotspot", "solar_panel"])
        self.assertEqual(predicted[0]["points"], self.objects[0]["points"])

    def test_gt_label_does_not_change_neighbor_features(self):
        first = extract(self.image, self.objects, "white-hot")
        self.objects[1]["label"] = "hotspot"
        self.assertEqual(first, extract(self.image, self.objects, "white-hot"))

    def test_unknown_color_palette_is_not_interpreted_as_heat(self):
        image = self.image.copy()
        image[2:32, 2:32] = [255, 0, 0]
        self.assertIsNone(extract(image, self.objects, "white-hot"))
        predicted = classify(self.objects, None, {"rule": "M0", "threshold": 1}, "測試")
        self.assertTrue(all(o["label"] == "solar_panel" for o in predicted))


if __name__ == "__main__":
    unittest.main()
