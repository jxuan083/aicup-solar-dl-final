import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from pilot_localization import sample_scenes


class PilotSplitTests(unittest.TestCase):
    def test_scene_coverage_before_repeat_and_partition_isolation(self):
        split = {"split": {"a": "train", "b": "train", "c": "train", "d": "val"},
                 "groups": {"a": 1, "b": 1, "c": 2, "d": 3}}
        selected = sample_scenes(split, "train", 2, 0)
        self.assertEqual({split["groups"][i] for i in selected}, {1, 2})
        self.assertNotIn("d", selected)
        self.assertEqual(selected, sample_scenes(split, "train", 2, 0))

    def test_insufficient_data_is_an_error(self):
        with self.assertRaises(ValueError):
            sample_scenes({"split": {"a": "train"}, "groups": {"a": 1}}, "train", 2, 0)


if __name__ == "__main__":
    unittest.main()
