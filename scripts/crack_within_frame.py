"""Does a simple image cue pick the cracked panel inside a frame, the way brightness does for hotspots?

Crack is recall-bound, not precision-bound: inverting the official readings puts the 125
deployed boxes at ~0.85-1.0 precision and ~0.42-0.45 recall. Adding boxes from the learned
rankings past rank 125 made it worse (125 -> 234 took crack from 0.588 to 0.341), because
those rankings are unstable there -- two seeds of the best recipe disagree on 43% of their
own top-125. What crack needs is a signal that is reliable where the learned ranker is not.

For hotspots that signal turned out to be trivial: inside a close-up IR frame the brightest
panel is the hot one 189 times out of 196, with no model at all. A crack in a visible-light
frame is a fracture -- dark thin lines, broken texture -- so morphological and edge cues
measured *relative to the frame's other panels* are the candidates here. Relative, because
absolute appearance varies between frames, which is what defeats a global ranking.

Reports top-1 accuracy within frames that hold a crack, against the random baseline.
"""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np
from shapely.geometry import Polygon

P = Path(__file__).resolve().parent.parent
CUES = ("blackhat", "tophat", "edges", "lap_var", "gray_std", "dark_frac")


def poly(points):
    p = Polygon([tuple(x) for x in points])
    return p if p.is_valid else p.buffer(0)


def cue_maps(image):
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
    return {
        "gray": gray.astype(np.float32),
        "blackhat": cv2.morphologyEx(gray, cv2.MORPH_BLACKHAT, kernel).astype(np.float32),
        "tophat": cv2.morphologyEx(gray, cv2.MORPH_TOPHAT, kernel).astype(np.float32),
        "edges": (cv2.Canny(gray, 50, 150) > 0).astype(np.float32),
        "lap": np.abs(cv2.Laplacian(gray, cv2.CV_32F)),
    }


def box_cues(maps, points):
    h, w = maps["gray"].shape
    mask = np.zeros((h, w), np.uint8)
    cv2.fillPoly(mask, [np.rint(np.asarray(points, np.float32)).astype(np.int32)], 1)
    m = mask.astype(bool)
    if m.sum() < 50:
        return None
    g = maps["gray"][m]
    return {
        "blackhat": float(maps["blackhat"][m].mean()),
        "tophat": float(maps["tophat"][m].mean()),
        "edges": float(maps["edges"][m].mean()),
        "lap_var": float(maps["lap"][m].var()),
        "gray_std": float(g.std()),
        "dark_frac": float((g < np.percentile(maps["gray"], 10)).mean()),
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--candidates", type=Path, required=True)
    args = ap.parse_args()

    cand = {k: v for k, v in json.loads(args.candidates.read_text()).items() if v}
    hits = {c: 0 for c in CUES}
    frames, n_cands, covered = 0, [], 0
    for key, objects in cand.items():
        stem = Path(key).stem
        label = P / f"9_16_train_set/train/EO/label/{stem}.json"
        shapes = json.loads(label.read_text())["shapes"]
        cracks = [poly(s["points"]) for s in shapes if s.get("label") == "crack"]
        if not cracks:
            continue
        panels = [poly(s["points"]) for s in shapes if s.get("label") == "solar_panel"]
        image = cv2.imread(str(P / f"9_16_train_set/train/EO/image/{stem}.jpg"))
        if image is None:
            continue
        maps = cue_maps(image)
        rows = []
        for obj in objects:
            q = poly(obj["points"])
            if q.area <= 0:
                continue
            c = box_cues(maps, obj["points"])
            if c is None:
                continue
            d = max((q.intersection(g).area for g in cracks), default=0.0)
            n = max((q.intersection(g).area for g in panels), default=0.0)
            rows.append((c, 1 if d > n else 0))
        if len(rows) < 2 or not any(y for _, y in rows):
            continue
        frames += 1
        n_cands.append(len(rows))
        for cue in CUES:
            best = max(rows, key=lambda r: r[0][cue])
            hits[cue] += best[1]

    print(f"有裂痕、且候選框能命中的可見光影像 {frames} 張, 每張平均候選框 {np.mean(n_cands):.1f}")
    print(f"隨機挑一個的命中率約 {100/np.mean(n_cands):.1f}%\n")
    for cue in sorted(CUES, key=lambda c: -hits[c]):
        print(f"  {cue:10s} 影像內第一名命中 {hits[cue]:4d}/{frames} = {hits[cue]/frames*100:5.1f}%")


if __name__ == "__main__":
    main()
