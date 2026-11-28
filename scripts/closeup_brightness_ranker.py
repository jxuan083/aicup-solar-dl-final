"""Rank close-up IR panels by brightness, and score it with the official metric.

The two camera regimes are nearly disjoint in cause as well as in scale: of 444 train
hotspots, close-up frames hold 195 模組板破裂 and 17 電池片裂紋 and almost no 隱裂, while
wide frames hold 190 隱裂或電性異常 and 29 二極體 and zero 模組板破裂. They are different
problems photographed differently, and the deployed ranker has only ever been trained and
validated on the wide one (the 265 images with candidates are wide, and their positives sit
in a single scene group).

In a close-up frame the defect is a hot module among ~7-9 large, well-separated panels, so
brightness alone should rank it -- a hotspot is, literally, the bright one. That needs no
model, no GPU and no upload to check, which matters because every learned alternative is
blocked behind candidate generation for this regime.

Scored with the official soft TIoU so the number is on the same scale as the leaderboard's
TIoU_hotspot (0.48201 deployed).
"""
import argparse
import importlib.util
import json
from pathlib import Path

import cv2
import numpy as np
from shapely.geometry import Polygon

P = Path(__file__).resolve().parent.parent
REASON = "推測旁路二極體發生異常，導致該區電池串被迫旁通而發熱。"


def official():
    spec = importlib.util.spec_from_file_location(
        "aicup_eval", P / "outputs/github-research-1109/aicup_eval.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def poly(points):
    p = Polygon([tuple(x) for x in points])
    return p if p.is_valid else p.buffer(0)


def regime(objects, panel_area, min_panels):
    areas = [a for a in (poly(o["points"]).area for o in objects) if a > 0]
    if not areas:
        return None
    return "close" if (float(np.median(areas)) > panel_area or len(objects) < min_panels) else "wide"


def box_stats(image, points):
    """Brightness statistics inside one candidate quad, relative to the frame."""
    h, w = image.shape[:2]
    mask = np.zeros((h, w), np.uint8)
    cv2.fillPoly(mask, [np.rint(np.asarray(points, np.float32)).astype(np.int32)], 1)
    if not mask.any():
        return None
    gray = image.max(axis=2).astype(np.float32)
    inside = gray[mask.astype(bool)]
    # Relative to the frame's own panels: absolute temperature varies between frames,
    # so only the contrast against the rest of the image carries the defect.
    outside = gray[~mask.astype(bool)]
    return {"mean": float(inside.mean()),
            "p95": float(np.percentile(inside, 95)),
            "contrast": float(inside.mean() - outside.mean()),
            "p95_contrast": float(np.percentile(inside, 95) - np.median(outside))}


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--candidates", type=Path, required=True)
    ap.add_argument("--stat", default="p95_contrast",
                    choices=("mean", "p95", "contrast", "p95_contrast"))
    ap.add_argument("--per-image", type=int, default=1)
    ap.add_argument("--panel-area", type=float, default=8765.0)
    ap.add_argument("--min-panels", type=int, default=14)
    ap.add_argument("--budgets", type=int, nargs="*", default=[70, 140, 220, 300, 440])
    args = ap.parse_args()

    ae = official()
    cand = {k: v for k, v in json.loads(args.candidates.read_text()).items() if v}
    picked, gt, by_key = [], {}, {}
    for key, objects in cand.items():
        if regime(objects, args.panel_area, args.min_panels) != "close":
            continue
        stem = Path(key).stem
        image = cv2.imread(str(P / f"9_16_train_set/train/IR/image/{stem}.jpg"))
        if image is None:
            continue
        gt[key] = json.loads((P / f"9_16_train_set/train/IR/label/{stem}.json").read_text())["shapes"]
        by_key[key] = objects
        scored = []
        for i, obj in enumerate(objects):
            s = box_stats(image, obj["points"])
            if s is not None:
                scored.append((s[args.stat], key, i))
        scored.sort(reverse=True)
        picked.extend(scored[:args.per_image])
    picked.sort(reverse=True)

    n_gt = sum(1 for s in gt.values() for x in s if x.get("label") == "hotspot")
    print(f"近景影像 {len(gt)}  候選 {sum(len(v) for v in by_key.values())}  "
          f"GT hotspot {n_gt}  判準 {args.stat}  每張取 {args.per_image}")
    print(f"\n{'預測框數':>8} {'hotspot TIoU':>14} {'R':>7} {'P':>7}")
    for k in sorted(set(args.budgets) | {n_gt}):
        chosen = {(key, i) for _, key, i in picked[:k]}
        pred = {}
        for key, objects in by_key.items():
            out = []
            for i, obj in enumerate(objects):
                if (key, i) in chosen:
                    out.append({"label": "hotspot", "points": obj["points"], "reason": REASON})
                else:
                    out.append({"label": "solar_panel", "points": obj["points"]})
            pred[key] = out
        _, per = ae.score_tiou(gt, pred, list(gt))
        d = per.get("hotspot", {})
        print(f"{k:>8} {d.get('F1', 0):>14.5f} {d.get('R', 0):>7.4f} {d.get('P', 0):>7.4f}")


if __name__ == "__main__":
    main()
