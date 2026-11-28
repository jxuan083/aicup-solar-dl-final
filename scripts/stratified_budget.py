"""Reallocate the hotspot box budget so every pseudo-colour stratum gets the same rate.

NOTES fact 8: test IR holds 200 pseudo-colour frames out of 696 and train holds
none. The deployed pipeline ranks hotspots globally, and scores are inflated on
the out-of-domain pseudo-colour frames, so the budget piles up there:

    candidates   pseudo 21805 (65.3%)   gray 11572 (34.7%)
    809 boxes    pseudo   720 (89.0%)   gray    89 (11.0%)
    coverage     pseudo 186/200 images  gray    73/496 images

Train says 40.9% of IR images carry a hotspot, so roughly 200 of the 496
grayscale images should have one and we reach 73. The official uploads agree
that the pseudo stratum is saturated: 809 -> 1200 added 389 pseudo boxes and
only 2 grayscale ones, and the score fell 0.7495 -> 0.7405, while 649 -> 809
(+147 pseudo, +13 gray) gained 0.047.

Local validation cannot see any of this -- the val split and all three LGO folds
contain zero pseudo-colour images -- which is why LGO predicted the wrong
direction for 390 -> 649 (-0.011 against an official +0.137). So each variant
here is a single-variable file to be judged by an official upload:

  --add-gray N     keep all deployed boxes, add N grayscale ones  (tests starvation)
  --drop-pseudo N  keep the total, demote the N weakest pseudo ones (tests saturation)
  --fresh-only     add only to images that currently predict no hotspot

`--fresh-only` exists because `submit_strat_ck234` measured what a box added next
to an already-predicted defect costs. Crack went 125 -> 234 boxes and its TIoU
fell 0.58833 -> 0.34072, which inverts to a matched soft mass that *dropped* by
19-40 units depending on n_gt. The additions did not merely fail to match: in the
official scorer each GT takes the pred it intersects most and precision carries a
spill penalty, so a new box overlapping a covered region steals ownership from
the correct box and is charged spill on top. Adding into an uncovered image
cannot do that, which is the only safe direction.

Boxes are chosen through `align_submission_rows`, without which the row lookup
is wrong for 286 of 696 images.
"""
import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np

from align_submission_rows import build_map, load_scores

REASON = {"hotspot": "推測旁路二極體發生異常，導致該區電池串被迫旁通而發熱。", "crack": "表層結構出現破裂，模組完整性受損。"}


def rank_average(paths):
    """Mean of per-file rank percentiles.

    Member scores differ by three orders of magnitude, so averaging the raw
    values lets one member decide everything; averaging ranks does not.
    """
    ranks = []
    for p in paths:
        s = load_scores(p)
        order = np.argsort(np.argsort(s))
        ranks.append(order / (len(s) - 1))
    return np.mean(ranks, axis=0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", type=Path, required=True, help="submission with a known official score")
    ap.add_argument("--candidates", type=Path, required=True)
    ap.add_argument("--strata", type=Path, required=True, help="{stem: pseudo|gray}")
    ap.add_argument("--scores", type=Path, nargs="+", required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--add-gray", type=int, default=0)
    ap.add_argument("--drop-pseudo", type=int, default=0)
    ap.add_argument("--fresh-only", type=int, default=0,
                    help="1 = promote at most one box, and only in images with no hotspot yet")
    args = ap.parse_args()

    submission = json.loads(args.base.read_text())
    candidates = json.loads(args.candidates.read_text())
    strata = json.loads(args.strata.read_text())
    mapping, residual = build_map(submission, candidates, "IR")
    print(f"aligned {len(mapping)} boxes, residual max {residual.max():.2f} px")
    scores = rank_average(args.scores)

    current, free = [], []
    for key, objects in submission.items():
        if "/IR/" not in key:
            continue
        stem = Path(key).stem
        layer = strata.get(stem, "gray")
        for i, obj in enumerate(objects):
            row = mapping.get((stem, i))
            if row is None:
                continue
            if obj.get("label") == "hotspot":
                current.append((scores[row], layer, key, i))
            elif obj.get("label") == "solar_panel":
                free.append((scores[row], layer, key, i))
    print("base hotspot", Counter(l for _, l, _, _ in current))

    if args.add_gray:
        pool = sorted((x for x in free if x[1] == "gray"), key=lambda x: -x[0])
        covered = {key for key, objects in submission.items()
                   if any(o.get("label") == "hotspot" for o in objects)}
        promoted = 0
        for _, _, key, i in pool:
            if promoted >= args.add_gray:
                break
            if args.fresh_only and key in covered:
                continue
            submission[key][i] = {"label": "hotspot",
                                  "points": submission[key][i]["points"],
                                  "reason": REASON["hotspot"]}
            covered.add(key)
            promoted += 1
        print(f"promoted {promoted} grayscale boxes"
              f"{' (fresh images only, one each)' if args.fresh_only else ''}")

    if args.drop_pseudo:
        pool = sorted((x for x in current if x[1] == "pseudo"), key=lambda x: x[0])
        for _, _, key, i in pool[:args.drop_pseudo]:
            submission[key][i] = {"label": "solar_panel",
                                  "points": submission[key][i]["points"]}
        print(f"demoted {min(args.drop_pseudo, len(pool))} pseudo-colour boxes")

    final = Counter()
    layers = Counter()
    for key, objects in submission.items():
        for obj in objects:
            final[obj.get("label")] += 1
            if obj.get("label") == "hotspot":
                layers[strata.get(Path(key).stem, "gray")] += 1
    args.out.write_text(json.dumps(submission, ensure_ascii=False))
    print("wrote", args.out.name, dict(final), "keys", len(submission), "hotspot by layer", dict(layers))


if __name__ == "__main__":
    main()
