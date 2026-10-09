import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from hotspot_rules import average_precision, calibrate, metrics


class CalibrationTests(unittest.TestCase):
    def test_ties_do_not_get_artificially_perfect_ap(self):
        self.assertEqual(average_precision([1, 0], [5, 5]), 0.5)
        self.assertEqual(average_precision([0, 1], [5, 5]), 0.5)

    def test_threshold_uses_greater_equal_and_separates_hotspot(self):
        labels, scores = [0, 0, 1, 1], [0, 2, 5, 7]
        threshold = calibrate(labels, scores)
        self.assertEqual(threshold, 5)
        self.assertEqual(metrics(labels, scores, threshold)["f1"], 1)

    def test_missing_positives_is_not_a_valid_calibration(self):
        with self.assertRaises(ValueError):
            calibrate([0, 0], [1, 2])
        self.assertIsNone(average_precision([0, 0], [1, 2]))


if __name__ == "__main__":
    unittest.main()
