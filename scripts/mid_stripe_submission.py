"""Add the bright-stripe hotspots of mid-range IR frames, which the submission almost never predicts.

Mid-range frames (11-30 panel candidates) are 153 of the 696 test IR frames -- 22%, against
8% of train -- and the deployed submission puts 12 of its 809 hotspot boxes there. Their
hotspot is a bright stripe along a panel, the signature of a bypassed cell string, and the
cause annotations agree: 30 of the 31 mid-range train hotspots are 二極體或電池串, while
close-up ones are 模組板破裂 and wide ones 隱裂或電性異常.

Measured on the 83 mid-range train frames:
  * inside a frame that has a hotspot, the brightest panel is it 16 times out of 16; the
    fine-tuned ranker gets 12 of 16 but scores them ~0.0004, far under the global cut,
    so it never spends a box there
  * whether a frame has a hotspot at all is told by the brightness margin (AUC 0.827),
    but the highest margins are mostly not hotspots (1 right of the top 8, likely
    reflections); frames ranked 9-30 by margin are right 13 of 22 times, well above the
    ~30-35% an added box needs to pay for itself

So boxes go to frames whose margin falls inside that band, one per frame, on the brightest
panel. Mid-range test frames are almost all grayscale (148 of 153), the same imagery the
band was measured on. Nothing is demoted, frames that already hold a hotspot are left
alone, and the reason sentence is the most common 二極體 one from the train references,
because F1_TEXT scores each matched box against its cause category.
"""
import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from closeup_frame_detector import frame_row
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / 'src'))
from ir_contrast import normalise

MID_REASON = "推測旁路二極體處於導通狀態，造成該電池串電流繞流而發熱。"


def counts(submission):
    out = {}
    for objects in submission.values():
        for obj in objects:
            out[obj.get("label")] = out.get(obj.get("label"), 0) + 1
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--base", type=Path, required=True)
    ap.add_argument("--candidates", type=Path, required=True, help="IR test candidates")
    ap.add_argument("--images", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--margin-low", type=float, default=52.5)
    ap.add_argument("--margin-high", type=float, default=75.5)
    ap.add_argument("--contrast", type=int, default=0,
                    help="1 = judge on the contrast-normalised frame (stripe AUC 0.852 vs 0.827 raw); "
                         "boxes stay the module-1 quads on the original image")
    args = ap.parse_args()

    submission = json.loads(args.base.read_text())
    cand = {k: v for k, v in json.loads(args.candidates.read_text()).items() if v}
    print("base", args.base.name, counts(submission))

    picked, considered = [], 0
    for key, objects in submission.items():
        if "/IR/" not in key:
            continue
        stem = Path(key).stem
        c = cand.get(key) or cand.get(f"test/IR/image/{stem}.jpg")
        if not c or not (11 <= len(c) <= 30):
            continue
        if any(o.get("label") == "hotspot" for o in objects):
            continue
        considered += 1
        image = cv2.imread(str(args.images / f"{stem}.jpg"))
        row = frame_row(normalise(image) if args.contrast else image, c)
        if row is None or not (args.margin_low <= row["margin"] <= args.margin_high):
            continue
        # The candidate file and the submission index boxes differently (dedupe and
        # edge refinement ran on the submission), so the bright candidate is found in the
        # submission by its centroid.
        target = np.asarray(c[row["index"]]["points"], float).mean(axis=0)
        best = min(((float(np.linalg.norm(np.asarray(o["points"], float).mean(axis=0) - target)), i)
                    for i, o in enumerate(objects) if o.get("label") == "solar_panel"), default=None)
        if best is None or best[0] > 30.0:
            continue
        picked.append((key, best[1], row["margin"], best[0]))

    for key, i, _, _ in picked:
        submission[key][i] = {"label": "hotspot", "points": submission[key][i]["points"],
                              "reason": MID_REASON}
    print(f"中景且尚無熱點的影像 {considered} 張；亮度邊際在 [{args.margin_low}, {args.margin_high}] "
          f"的 {len(picked)} 張各補 1 框（重心殘差最大 {max((p[3] for p in picked), default=0):.1f} px）")
    args.out.write_text(json.dumps(submission, ensure_ascii=False))
    print("wrote", args.out.name, counts(submission))


if __name__ == "__main__":
    main()
