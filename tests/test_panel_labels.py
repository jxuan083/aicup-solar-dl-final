import unittest

from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"src"))

from panel_labels import panel_shapes


class PanelLabelTests(unittest.TestCase):
    def test_single_class_panel_training_excludes_defect_annotations(self):
        shapes = [
            {"label": "solar_panel", "points": [[0, 0], [1, 0], [1, 1]]},
            {"label": "hotspot", "points": [[2, 2], [3, 2], [3, 3]]},
            {"label": "crack", "points": [[4, 4], [5, 4], [5, 5]]},
        ]
        self.assertEqual(panel_shapes(shapes), [shapes[0]])

    def test_unknown_labels_are_not_silently_promoted_to_panels(self):
        self.assertEqual(panel_shapes([{"label": "unknown"}]), [])


if __name__ == "__main__":
    unittest.main()
