"""Compare the val and test candidate sets geometrically, with no labels needed.

The official budget curve and the held-out one are shaped oppositely: in-domain the peak
sits at the true defect count (1.25% of candidates, TIoU 0.850) and falls monotonically
after it, while on test 1.17% is the WORST point (0.298) and the peak sits out at 2.42%
(0.482). A peak that moves right while dropping is what a degraded ranking looks like --
but the INFERNO colormap, the standing explanation, costs only 0.037.

That leaves the candidate boxes themselves. If test carries more near-duplicate boxes per
panel, the official scorer punishes it twice over: each GT is contested by several boxes so
precision pays the spill term, and more boxes are needed before any one of them covers a
GT well, which pushes the optimum right. This measures exactly that, per modality, so the
two sets sit on the same scale:

  boxes per image, box area, pairwise-IoU duplicate rate, and coverage multiplicity
  (how many candidates own a meaningful share of the same region)

A gap here is actionable without touching labels, scores or the upload budget: dedupe is a
geometry operation, and the held-out curve can verify it does not cost in-domain accuracy.
"""
import argparse
import json
from pathlib import Path

import numpy as np
from shapely.geometry import Polygon
from shapely.strtree import STRtree

P = Path(__file__).resolve().parent.parent


def polys(objects):
    out = []
    for o in objects:
        p = Polygon([tuple(x) for x in o["points"]])
        out.append(p if p.is_valid else p.buffer(0))
    return [p for p in out if p.area > 0]


def per_image_stats(objects, dup_iou):
    """Duplicate rate and coverage multiplicity inside one image."""
    ps = polys(objects)
    n = len(ps)
    if n < 2:
        return n, [p.area for p in ps], 0, 0, []
    tree = STRtree(ps)
    dup_pairs = 0
    owners = np.zeros(n)
    for i, p in enumerate(ps):
        for j in tree.query(p):
            j = int(j)
            if j <= i:
                continue
            q = ps[j]
            inter = p.intersection(q).area
            if inter <= 0:
                continue
            iou = inter / (p.area + q.area - inter)
            if iou >= dup_iou:
                dup_pairs += 1
                owners[i] += 1
                owners[j] += 1
    return n, [p.area for p in ps], dup_pairs, int((owners > 0).sum()), owners.tolist()


def describe(name, candidates, dup_iou):
    counts, areas, dups, dup_boxes, mult = [], [], 0, 0, []
    for objects in candidates.values():
        if not objects:
            continue
        n, a, d, db, ow = per_image_stats(objects, dup_iou)
        counts.append(n)
        areas.extend(a)
        dups += d
        dup_boxes += db
        mult.extend(ow)
    counts, areas, mult = np.array(counts), np.array(areas), np.array(mult)
    total = int(counts.sum())
    print(f"\n===== {name} =====")
    print(f"影像 {len(counts)}  候選框 {total}  每張 {counts.mean():.1f} "
          f"(中位 {np.median(counts):.0f}, p90 {np.percentile(counts, 90):.0f})")
    print(f"框面積 中位 {np.median(areas):,.0f} px  p10 {np.percentile(areas, 10):,.0f}  "
          f"p90 {np.percentile(areas, 90):,.0f}")
    print(f"重複對(IoU>={dup_iou}) {dups}  涉及的框 {dup_boxes} "
          f"({dup_boxes/max(1,total)*100:.1f}% 的框至少有一個近重複)")
    print(f"每框的近重複夥伴數 平均 {mult.mean():.2f}  p90 {np.percentile(mult, 90):.0f}  "
          f"最大 {mult.max():.0f}")
    return {"per_image": counts.mean(), "dup_frac": dup_boxes / max(1, total),
            "mult": mult.mean(), "area_med": float(np.median(areas))}


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dup-iou", type=float, default=0.5,
                    help="pairwise IoU at which two candidates count as near-duplicates")
    ap.add_argument("--pairs", nargs="*", default=[
        "IR val:outputs/submission-1109/IR_val_quad.json",
        "IR test:outputs/submission-1109/IR_test_quad.json",
        "EO val:outputs/submission-1109/EO_val_quad.json",
        "EO test:outputs/submission-1109/EO_test_quad.json",
    ], help="NAME:path entries to compare")
    args = ap.parse_args()

    got = {}
    for entry in args.pairs:
        name, path = entry.split(":", 1)
        data = json.loads((P / path).read_text())
        got[name] = describe(name, {k: v for k, v in data.items() if v}, args.dup_iou)

    print("\n===== val 對 test 的比值 =====")
    for mod in ("IR", "EO"):
        v, t = got.get(f"{mod} val"), got.get(f"{mod} test")
        if not v or not t:
            continue
        print(f"{mod}: 每張框數 ×{t['per_image']/v['per_image']:.2f}  "
              f"近重複比例 {v['dup_frac']*100:.1f}% → {t['dup_frac']*100:.1f}%  "
              f"重複夥伴數 ×{t['mult']/max(1e-9, v['mult']):.2f}  "
              f"中位面積 ×{t['area_med']/v['area_med']:.2f}")


if __name__ == "__main__":
    main()
