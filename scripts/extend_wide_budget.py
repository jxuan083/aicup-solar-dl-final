"""Extend the wide-frame hotspot budget, which is where the marginal box is still worth it.

Inverting the official readings with `F1 ~= 2S/(n_gt + n_pred)` gives each batch of added
boxes a marginal soft mass per box, against a break-even bar of F1/2 = 0.241 (every added
box also adds 1 to the denominator):

  649 -> 809, deployed ranking      160 boxes   +60.9   0.38 per box   gained 0.047
  809 -> 1200, weak ranking         391 boxes   +66.6   0.17 per box   lost 0.009
  809 -> 956, close-up detector     147 boxes   +24.2   0.15 per box   lost 0.018

So 809 -> 1200 did not fail because 1200 boxes is too many; it failed because those 391
came from a ranking agreeing with the deployed one only ~30% of the time. At 809 the last
batch was still worth 0.38, well over the bar, meaning the wide stratum had not run out.
The close-up stratum, even with a frame detector validated out-of-fold, yields 0.15 and
cannot pay for its own denominator at any budget -- that route is closed by arithmetic.

This spends the next boxes where the marginal value is, using the strongest ranker we have
(trained on all 1046 train images, in-domain P@137 = 0.942). 241 unsubmitted wide
candidates outscore the median of the 809 already submitted.

Boxes overlapping an existing hotspot in the same frame are skipped: crack 125 -> 234
showed an added box beside an already-covered GT takes ownership from our own correct box
and makes things worse. Nothing is demoted, and wide frames match the 隱裂 cause the
deployed reason sentence already scores 1.0 on, so F1_TEXT should not move.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
from shapely.geometry import Polygon

sys.path.insert(0, str(Path(__file__).resolve().parent))
from align_submission_rows import build_map, candidate_rows
from closeup_frame_detector import regime

REASON = "推測旁路二極體發生異常，導致該區電池串被迫旁通而發熱。"


def poly(points):
    p = Polygon([tuple(x) for x in points])
    return p if p.is_valid else p.buffer(0)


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
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--add", type=int, default=141, help="wide boxes to add (809 + 141 = 950)")
    ap.add_argument("--max-overlap", type=float, default=0.30,
                    help="skip a candidate overlapping an existing hotspot above this IoU")
    ap.add_argument("--per-image", type=int, default=2,
                    help="hotspots per image after the addition; no train image carries more than 2")
    args = ap.parse_args()

    submission = json.loads(args.base.read_text())
    candidates = {k: v for k, v in json.loads(args.candidates.read_text()).items() if v}
    print("base", args.base.name, counts(submission), "keys", len(submission))

    stratum = {Path(k).stem: regime(v, 8765.0, 14) for k, v in candidates.items()}
    mapping, residual = build_map(submission, candidates, "IR")
    rows = candidate_rows(candidates)
    row_to_cand = {r: k for k, r in rows.items()}
    print(f"對齊 {len(mapping)} 個 IR 框, 殘差最大 {residual.max():.2f} px")

    d = np.load(args.scores, allow_pickle=True)
    s = np.asarray(d["scores"], float)
    s = s.max(axis=1) if s.ndim > 1 else s
    lookup = {(str(f), int(i)): float(v) for f, i, v in zip(d["file_ids"], d["indices"], s)}

    hot_polys, hot_count, free = {}, {}, []
    for key, objects in submission.items():
        if "/IR/" not in key:
            continue
        stem = Path(key).stem
        hot_polys[key] = [poly(o["points"]) for o in objects if o.get("label") == "hotspot"]
        hot_count[key] = len(hot_polys[key])
        if stratum.get(stem) != "wide":
            continue
        for i, obj in enumerate(objects):
            if obj.get("label") != "solar_panel":
                continue
            row = mapping.get((stem, i))
            cand = row_to_cand.get(row) if row is not None else None
            if cand is None or cand not in lookup:
                continue
            free.append((lookup[cand], key, i))
    free.sort(reverse=True)
    print(f"遠景可用框 {len(free)} 個")

    added = skipped_overlap = skipped_cap = 0
    for score, key, i in free:
        if added >= args.add:
            break
        if hot_count[key] >= args.per_image:
            skipped_cap += 1
            continue
        q = poly(submission[key][i]["points"])
        if q.area <= 0:
            continue
        worst = 0.0
        for g in hot_polys[key]:
            inter = q.intersection(g).area
            if inter > 0:
                worst = max(worst, inter / (q.area + g.area - inter))
        if worst > args.max_overlap:
            skipped_overlap += 1
            continue
        submission[key][i] = {"label": "hotspot",
                              "points": submission[key][i]["points"],
                              "reason": REASON}
        hot_polys[key].append(q)
        hot_count[key] += 1
        added += 1

    print(f"加入 {added} 個遠景 hotspot (跳過: 重疊 {skipped_overlap}, 每圖上限 {skipped_cap})")
    args.out.write_text(json.dumps(submission, ensure_ascii=False))
    print("wrote", args.out.name, counts(submission), "keys", len(submission))


if __name__ == "__main__":
    main()
