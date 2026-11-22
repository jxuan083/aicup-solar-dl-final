"""Add close-up hotspot boxes the way the close-up regime actually works.

Three measured facts drive every choice here.

1. The brightest candidate inside a close-up frame is the hot panel 189 times out of 196
   (random 16.8%), but p95 brightness is absolute, so it cannot rank frames against each
   other. Selection is therefore split: brightness picks the box inside a frame, the
   learned ranker's score for that box decides which frames get a box at all. The previous
   attempt used the ranker's global top-k for both jobs, which picked boxes that were not
   the bright panel -- 140 additions moved TIoU_hotspot by -0.012.

2. Close-up and wide frames carry nearly disjoint causes: of 444 train hotspots the
   close-up frames hold 195 模組板破裂 and 17 電池片裂紋 and almost no 隱裂, while wide
   frames hold 190 隱裂或電性異常 and zero 模組板破裂. F1_TEXT scores each matched box
   against its GT cause's references and takes the HARMONIC mean across causes, rescaled by
   (raw-0.30)/0.40. The deployed generic sentence earns 1.0 on wide matches but dragged
   F1_TEXT to 0.82093 once close-up boxes started matching. Close-up boxes therefore carry
   a 模組板破裂 sentence taken verbatim from the train references for that cause.

3. Additions only land on frames that currently predict no hotspot, and nothing is ever
   demoted: demotions cost F1_TEXT (192 of them took it from 1.0 to 0.91129) and additions
   beside an already-covered GT steal ownership from our own correct box.
"""
import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np
from shapely.geometry import Polygon

sys.path.insert(0, str(Path(__file__).resolve().parent))
from align_submission_rows import build_map, candidate_rows

# Verbatim from the train references for hot_模組板破裂 (13 occurrences, the most common).
CLOSE_REASON = "初步研判模組板破裂造成電流傳導異常，局部電阻升高而過熱。"


def poly(points):
    p = Polygon([tuple(x) for x in points])
    return p if p.is_valid else p.buffer(0)


def regime(objects, panel_area, min_panels):
    areas = [a for a in (poly(o["points"]).area for o in objects) if a > 0]
    if not areas:
        return None
    return "close" if (float(np.median(areas)) > panel_area or len(objects) < min_panels) else "wide"


def brightest(image_dir, stem, objects):
    """Index of the brightest candidate in the frame, by in-box p95 of max-channel."""
    image = cv2.imread(str(image_dir / f"{stem}.jpg"))
    if image is None:
        return None
    gray = image.max(axis=2).astype(np.float32)
    h, w = gray.shape[:2]
    best = None
    for i, obj in enumerate(objects):
        mask = np.zeros((h, w), np.uint8)
        cv2.fillPoly(mask, [np.rint(np.asarray(obj["points"], np.float32)).astype(np.int32)], 1)
        if not mask.any():
            continue
        v = float(np.percentile(gray[mask.astype(bool)], 95))
        if best is None or v > best[0]:
            best = (v, i)
    return None if best is None else best[1]


def score_lookup(path):
    d = np.load(path, allow_pickle=True)
    s = np.asarray(d["scores"], float)
    s = s.max(axis=1) if s.ndim > 1 else s
    return {(str(f), int(i)): float(v) for f, i, v in zip(d["file_ids"], d["indices"], s)}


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
    ap.add_argument("--candidates", type=Path, required=True)
    ap.add_argument("--scores", type=Path, required=True)
    ap.add_argument("--image-dir", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--frames", type=int, default=200,
                    help="close-up frames to spend one box on; the train curve peaks broadly "
                         "between 50% and 80% of close-up frames")
    ap.add_argument("--panel-area", type=float, default=8765.0)
    ap.add_argument("--min-panels", type=int, default=14)
    args = ap.parse_args()

    submission = json.loads(args.base.read_text())
    candidates = {k: v for k, v in json.loads(args.candidates.read_text()).items() if v}
    print("base", args.base.name, counts(submission), "keys", len(submission))

    stratum = {Path(k).stem: regime(v, args.panel_area, args.min_panels)
               for k, v in candidates.items()}
    print("test 分層:", {s: sum(1 for v in stratum.values() if v == s) for s in ("close", "wide")})

    mapping, residual = build_map(submission, candidates, "IR")
    rows = candidate_rows(candidates)
    row_to_cand = {r: k for k, r in rows.items()}
    lookup = score_lookup(args.scores)
    print(f"對齊 {len(mapping)} 個 IR 框, 殘差最大 {residual.max():.2f} px")

    covered = {Path(key).stem for key, objects in submission.items()
               if "/IR/" in key and any(o.get("label") == "hotspot" for o in objects)}

    # Candidate index inside the submission, per close-up frame, chosen by brightness.
    ranked = []
    for key, objects in submission.items():
        if "/IR/" not in key:
            continue
        stem = Path(key).stem
        if stem in covered or stratum.get(stem) != "close":
            continue
        usable = [(i, o) for i, o in enumerate(objects) if o.get("label") == "solar_panel"]
        if not usable:
            continue
        pick = brightest(args.image_dir, stem, [o for _, o in usable])
        if pick is None:
            continue
        idx = usable[pick][0]
        row = mapping.get((stem, idx))
        cand = row_to_cand.get(row) if row is not None else None
        if cand is None or cand not in lookup:
            continue
        ranked.append((lookup[cand], key, idx))
    ranked.sort(reverse=True)
    print(f"近景且尚未預測的影像 {len(ranked)} 張")

    added = 0
    for _, key, i in ranked[:args.frames]:
        submission[key][i] = {"label": "hotspot",
                              "points": submission[key][i]["points"],
                              "reason": CLOSE_REASON}
        added += 1
    print(f"加入 {added} 個近景 hotspot (每張 1 個, 成因句: 模組板破裂)")

    args.out.write_text(json.dumps(submission, ensure_ascii=False))
    print("wrote", args.out.name, counts(submission), "keys", len(submission))


if __name__ == "__main__":
    main()
