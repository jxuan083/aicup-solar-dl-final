"""Within-image brightness picks the hot panel at 96.4%; this decides which images to spend on.

Close-up frames hold a defect that is literally the bright module among ~6 large panels, and
the brightest candidate inside a frame is the right one 189 times out of 196 (random: 16.8%).
What a global top-k cannot do is compare frames: p95 brightness is absolute, so ranking all
candidates together sorts frames by how hot they are overall and never reaches the hot panel
in a cooler frame. That is why the deployed submission spends 799 of 809 boxes on wide frames
and 10 on the 329 close-up ones.

So selection has to be two-stage: pick the brightest candidate *within* each frame, then rank
frames by a within-frame margin that is comparable across frames. This sweeps the frame budget
and scores each point with the official soft TIoU, which puts the result on the leaderboard's
scale (TIoU_hotspot 0.48201 deployed).
"""
import argparse
import importlib.util
import json
from pathlib import Path

import cv2
import numpy as np

P = Path(__file__).resolve().parent.parent
REASON = "推測旁路二極體發生異常，導致該區電池串被迫旁通而發熱。"


def official():
    spec = importlib.util.spec_from_file_location(
        "aicup_eval", P / "outputs/github-research-1109/aicup_eval.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def p95_of(image_gray, points):
    h, w = image_gray.shape[:2]
    mask = np.zeros((h, w), np.uint8)
    cv2.fillPoly(mask, [np.rint(np.asarray(points, np.float32)).astype(np.int32)], 1)
    if not mask.any():
        return None
    return float(np.percentile(image_gray[mask.astype(bool)], 95))


def frame_pick(image_dir, stem, objects):
    """(margin, index) for the brightest candidate, margin measured inside the frame.

    The margin is what makes frames comparable: subtracting the frame's own median panel
    brightness removes the frame-to-frame temperature offset that defeats a global ranking.
    """
    image = cv2.imread(str(image_dir / f"{stem}.jpg"))
    if image is None:
        return None
    gray = image.max(axis=2).astype(np.float32)
    vals = [(p95_of(gray, o["points"]), i) for i, o in enumerate(objects)]
    vals = [(v, i) for v, i in vals if v is not None]
    if len(vals) < 2:
        return None
    vals.sort(reverse=True)
    median = float(np.median([v for v, _ in vals]))
    return vals[0][0] - median, vals[0][1]


def regime(objects, panel_area, min_panels):
    from shapely.geometry import Polygon
    areas = []
    for o in objects:
        p = Polygon([tuple(x) for x in o["points"]])
        p = p if p.is_valid else p.buffer(0)
        if p.area > 0:
            areas.append(p.area)
    if not areas:
        return None
    return "close" if (float(np.median(areas)) > panel_area or len(objects) < min_panels) else "wide"


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--candidates", type=Path, required=True)
    ap.add_argument("--image-dir", type=Path,
                    default=P / "9_16_train_set/train/IR/image")
    ap.add_argument("--label-dir", type=Path,
                    default=P / "9_16_train_set/train/IR/label")
    ap.add_argument("--panel-area", type=float, default=8765.0)
    ap.add_argument("--min-panels", type=int, default=14)
    ap.add_argument("--fractions", type=float, nargs="*",
                    default=[0.2, 0.3, 0.4, 0.5, 0.6, 0.8, 1.0])
    args = ap.parse_args()

    ae = official()
    cand = {k: v for k, v in json.loads(args.candidates.read_text()).items() if v}
    picks, by_key, gt = [], {}, {}
    for key, objects in cand.items():
        if regime(objects, args.panel_area, args.min_panels) != "close":
            continue
        stem = Path(key).stem
        got = frame_pick(args.image_dir, stem, objects)
        if got is None:
            continue
        label = args.label_dir / f"{stem}.json"
        if not label.exists():
            continue
        gt[key] = json.loads(label.read_text())["shapes"]
        by_key[key] = objects
        picks.append((got[0], key, got[1]))
    picks.sort(reverse=True)

    n_gt = sum(1 for s in gt.values() for x in s if x.get("label") == "hotspot")
    with_gt = sum(1 for s in gt.values() if any(x.get("label") == "hotspot" for x in s))
    print(f"近景影像 {len(gt)}  其中有 hotspot {with_gt} ({with_gt/max(1,len(gt))*100:.0f}%)  "
          f"GT hotspot {n_gt}")
    print(f"\n{'影像預算':>8} {'佔比':>6} {'hotspot TIoU':>14} {'R':>7} {'P':>7}")
    for frac in sorted(set(args.fractions)):
        k = int(round(frac * len(picks)))
        if not k:
            continue
        chosen = {(key, i) for _, key, i in picks[:k]}
        pred = {}
        for key, objects in by_key.items():
            pred[key] = [
                {"label": "hotspot", "points": o["points"], "reason": REASON}
                if (key, i) in chosen else
                {"label": "solar_panel", "points": o["points"]}
                for i, o in enumerate(objects)]
        _, per = ae.score_tiou(gt, pred, list(gt))
        d = per.get("hotspot", {})
        print(f"{k:>8} {frac:>6.0%} {d.get('F1', 0):>14.5f} {d.get('R', 0):>7.4f} {d.get('P', 0):>7.4f}")


if __name__ == "__main__":
    main()
