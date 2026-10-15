import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"src"))
from defect_cv_diagnostics import grouped_oof


class DefectCVDiagnosticTests(unittest.TestCase):
    def test_each_scene_is_scored_using_threshold_from_other_scenes(self):
        rows = []
        for group, normal_score, defect_score in (("a", 0, 10), ("b", 0, 10), ("c", 0, 10)):
            rows.extend([
                {"group": group, "hotspot": 0, "scores": {"M0": normal_score}},
                {"group": group, "hotspot": 0, "scores": {"M0": normal_score}},
                {"group": group, "hotspot": 1, "scores": {"M0": defect_score}},
            ])
        result = grouped_oof(rows, rules=("M0",))["rules"]["M0"]["grouped_oof"]
        self.assertEqual(result["tp"], 3)
        self.assertEqual(result["fp"], 0)
        self.assertEqual(result["fn"], 0)
        self.assertEqual(result["f1"], 1)


if __name__ == "__main__":
    unittest.main()
