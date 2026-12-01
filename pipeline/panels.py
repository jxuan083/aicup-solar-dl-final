"""Module 1: box every panel of every test frame.

  1. IR frames rendered through a colormap are inverted back to intensity (the detector was
     trained on grayscale IR only; colormapped val frames drop panel F1 0.867 -> 0.668).
  2. Box the full frame at 960 with polygon NMS, dedupe and edge refinement.
  3. Frames with more than 30 boxes are wide frames: box again at 1600 and 1408 and
     corner-mean the matched pairs; close/mid frames keep the 960 boxes.

Output: {"test/IR/image/test_001.jpg": [{"label": "solar_panel", "points": [[x, y] x4]}], ...}
"""
import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import config as C

sys.path.insert(0, str(C.ROOT / "src"))
sys.path.insert(0, str(C.ROOT / "scripts"))
from ir_contrast import invert_inferno, is_pseudocolor
from rebox_pseudo import boxes_at, fuse, load


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--test-dir", type=Path, required=True, help="folder holding IR/image and EO/image")
    ap.add_argument("--modality", required=True, choices=("IR", "EO"))
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--device", default="0")
    args = ap.parse_args()

    from ultralytics import YOLO
    gp = load("geom_postprocess", C.ROOT / "scripts/geom_postprocess.py")
    er = load("edge_refine", C.ROOT / "scripts/edge_refine.py")
    dedupe_cfg = gp.Config(rectify=False, split=False, dedupe=True, **C.DEDUPE)
    edge_cfg = er.Config(**C.EDGE)
    model = YOLO(str(C.DETECTOR[args.modality]))

    images = sorted((args.test_dir / args.modality / "image").glob("*.jpg"))
    out, wide, pseudo_n = {}, 0, 0
    for n, path in enumerate(images, 1):
        key = f"test/{args.modality}/image/{path.name}"
        image = cv2.imread(str(path))
        if args.modality == "IR" and is_pseudocolor(image):
            image = np.repeat(invert_inferno(image)[:, :, None], 3, axis=2)
            pseudo_n += 1
        boxes = boxes_at(model, image, key, C.NEAR_IMGSZ, args.device, gp, er, dedupe_cfg, edge_cfg)
        if len(boxes) > C.WIDE_PANELS:
            big, other = (boxes_at(model, image, key, s, args.device, gp, er, dedupe_cfg, edge_cfg)
                          for s in C.WIDE_IMGSZ)
            boxes = fuse(big, other)
            wide += 1
        out[key] = boxes
        if n % 100 == 0:
            print(f"  {n}/{len(images)}", flush=True)
    args.out.write_text(json.dumps(out))
    print(f"{args.modality}: {len(out)} frames ({pseudo_n} colormapped, {wide} wide), "
          f"{sum(map(len, out.values()))} panels -> {args.out}")


if __name__ == "__main__":
    main()
