import tempfile
import unittest
from pathlib import Path
import sys

import numpy as np
from shapely.geometry import Polygon

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"src"))
from slicing_finetune import (clipped_tile_polygon, sample_positive_tiles,
                              tile_starts, write_yolo_label)


class SlicingFineTuneTests(unittest.TestCase):
    def test_tiles_cover_image_and_overlap_without_duplicate_terminal_crop(self):
        starts = tile_starts(640, 128, .25)
        self.assertEqual(starts, [0, 96, 192, 288, 384, 480, 512])
        covered = np.zeros(640, dtype=bool)
        for x in starts:
            covered[x:min(x+128, 640)] = True
        self.assertTrue(covered.all())

    def test_tile_clipping_keeps_visible_polygon_in_local_normalized_coordinates(self):
        points = [[90, 20], [130, 20], [130, 60], [90, 60]]
        clipped = clipped_tile_polygon(points, 96, 0, 128, min_area=8, min_visible=.5)
        self.assertIsNotNone(clipped)
        self.assertGreaterEqual(float(clipped.min()), 0)
        self.assertLessEqual(float(clipped.max()), 1)
        area = Polygon(clipped*128).area
        self.assertAlmostEqual(area, 34*40, delta=1e-4)

    def test_tile_sliver_below_visible_fraction_is_dropped(self):
        points = [[0, 10], [100, 10], [100, 30], [0, 30]]
        self.assertIsNone(clipped_tile_polygon(points, 96, 0, 128, min_visible=.5))

    def test_positive_tile_cap_keeps_samples_per_source_image(self):
        candidates = {"a": ["a1", "a2", "a3"], "b": ["b1", "b2"]}
        selected = sample_positive_tiles(candidates, ["a", "b"], cap=1, seed=4)
        self.assertEqual(len(selected), 2)
        self.assertEqual({value[0] for value in selected}, {"a", "b"})

    def test_yolo_writer_includes_only_panel_instances(self):
        shapes = [
            {"label": "solar_panel", "points": [[0, 0], [10, 0], [10, 10], [0, 10]]},
            {"label": "hotspot", "points": [[20, 20], [30, 20], [30, 30], [20, 30]]},
        ]
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)/"labels.txt"
            count = write_yolo_label(path, shapes, 100, 100)
            self.assertEqual(count, 1)
            self.assertEqual(len(path.read_text().splitlines()), 1)


if __name__ == "__main__":
    unittest.main()
