"""Audit the geometry of the defect boxes actually submitted, against the val yardstick.

The candidate sets diverge sharply: 15.7% of IR test candidates carry a near-duplicate
versus 0.5% on val, and the test area p90 is 4.4x the val one. Both are exactly what the
official soft TIoU punishes -- duplicates contest a GT's ownership and oversized boxes
spill across neighbouring panels. The oracle ceiling (0.887) and the held-out curve
(0.850 at the true count) were both measured on val-shaped boxes, so neither transfers
to boxes of this shape.

This asks how much of the deployed submission is affected, which decides whether a
geometry fix is worth an upload at all:

  * how many submitted defect boxes have a near-duplicate among the submitted set
  * how many exceed the val area p90 (i.e. are larger than anything val ever scored)
  * how much of the budget those two groups consume

A defect box is only worth its slot if it can win a GT's ownership without spilling.
"""
import argparse
import json
from pathlib import Path

import numpy as np
from shapely.geometry import Polygon
from shapely.strtree import STRtree

P = Path(__file__).resolve().parent.parent


def poly(points):
    p = Polygon([tuple(x) for x in points])
    return p if p.is_valid else p.buffer(0)


def val_area_reference(path, pct):
    areas = [poly(o["points"]).area
             for objects in json.loads((P / path).read_text()).values() for o in objects]
    areas = [a for a in areas if a > 0]
    return float(np.percentile(areas, pct)), float(np.median(areas))


def audit(submission, modality, defect, area_cap, dup_iou):
    """Per-image duplicate and oversize counts among the submitted `defect` boxes."""
    n_def = n_dup = n_big = n_both = 0
    areas = []
    for key, objects in submission.items():
        if f"/{modality}/" not in key:
            continue
        picks = [(i, poly(o["points"])) for i, o in enumerate(objects)
                 if o.get("label") == defect]
        picks = [(i, p) for i, p in picks if p.area > 0]
        if not picks:
            continue
        # Duplicates are judged against every submitted box in the image, not just the
        # defect ones: a defect box also loses ownership to a panel box drawn over it.
        allp = [poly(o["points"]) for o in objects]
        allp = [p for p in allp if p.area > 0]
        tree = STRtree(allp)
        for i, p in picks:
            n_def += 1
            areas.append(p.area)
            dup = False
            for j in tree.query(p):
                q = allp[int(j)]
                if q.equals(p):
                    continue
                inter = p.intersection(q).area
                if inter > 0 and inter / (p.area + q.area - inter) >= dup_iou:
                    dup = True
                    break
            big = p.area > area_cap
            n_dup += dup
            n_big += big
            n_both += dup and big
    return n_def, n_dup, n_big, n_both, np.array(areas)


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--submission", type=Path, required=True)
    ap.add_argument("--dup-iou", type=float, default=0.5)
    ap.add_argument("--area-pct", type=float, default=90,
                    help="val percentile used as the 'larger than val ever scored' cap")
    args = ap.parse_args()

    submission = json.loads(args.submission.read_text())
    print(f"提交檔 {args.submission.name}  keys {len(submission)}")
    for modality, defect, ref in (("IR", "hotspot", "outputs/submission-1109/IR_val_quad.json"),
                                  ("EO", "crack", "outputs/submission-1109/EO_val_quad.json")):
        cap, med = val_area_reference(ref, args.area_pct)
        n, dup, big, both, areas = audit(submission, modality, defect, cap, args.dup_iou)
        if not n:
            continue
        print(f"\n===== {modality} / {defect} =====")
        print(f"val 面積 中位 {med:,.0f} px  p{args.area_pct:.0f} 上限 {cap:,.0f} px")
        print(f"提交的 {defect} 框 {n}  面積中位 {np.median(areas):,.0f} px  "
              f"p90 {np.percentile(areas, 90):,.0f} px  最大 {areas.max():,.0f} px")
        print(f"  有近重複(IoU>={args.dup_iou})  {dup:>5} ({dup/n*100:.1f}%)")
        print(f"  超過 val p{args.area_pct:.0f}     {big:>5} ({big/n*100:.1f}%)")
        print(f"  兩者皆是            {both:>5} ({both/n*100:.1f}%)")
        print(f"  受影響的預算合計    {dup+big-both:>5} ({(dup+big-both)/n*100:.1f}%)")


if __name__ == "__main__":
    main()
