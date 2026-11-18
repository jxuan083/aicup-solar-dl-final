"""Panel-localizer fusion under the OFFICIAL soft TIoU scorer (zero GPU).

The retrain comparison concluded "localizer capacity is saturated" from two
SINGLE models (0.91288 vs 0.91344 under the old IoU>=0.5 evaluator). It never
tested fusing them. Under soft TIoU there are two distinct levers:

  precision - every predicted box dilutes precision, so dropping boxes only one
              model sees should pay (EO panel runs at P 0.831 with n_pred 16090
              for 14480 GT, i.e. heavy over-prediction);
  geometry  - the score is area-weighted with no 0.5 cliff, so averaging two
              models' corners on the boxes they agree about raises IoU directly.

Both are measured here against each single model on the same 265 val images.
"""
import importlib.util, json
from pathlib import Path

import cv2
import numpy as np

D = Path("/data/solar-work/outputs/localizer-retrain")
P = Path("/data/solar-inference-1109/project")
spec = importlib.util.spec_from_file_location(
    "ae", "/data/solar-work/outputs/github-research-1109/aicup_eval.py")
ae = importlib.util.module_from_spec(spec); spec.loader.exec_module(ae)

IOU_THRESHOLDS = (0.3, 0.5, 0.7)


def quad(points):
    return np.asarray(points, np.float32).reshape(-1, 2)


def iou(a, b):
    """Convex-polygon IoU via cv2 intersection area."""
    inter, _ = cv2.intersectConvexConvex(a, b)
    if inter <= 0:
        return 0.0
    area_a = abs(cv2.contourArea(a))
    area_b = abs(cv2.contourArea(b))
    union = area_a + area_b - inter
    return float(inter/union) if union > 0 else 0.0


def canonical(q):
    """Corners ordered counter-clockwise starting from the one nearest the origin."""
    centre = q.mean(0)
    order = np.argsort(np.arctan2(*(q - centre).T[::-1]))
    q = q[order]
    start = int(np.argmin((q**2).sum(1)))
    return np.roll(q, -start, axis=0)


def mean_quad(a, b):
    """Corner-wise mean of two quads, after aligning b's cyclic order to a's."""
    a, b = canonical(a), canonical(b)
    best = min((np.abs(np.roll(b, -k, axis=0) - a).sum(), k) for k in range(4))[1]
    return ((a + np.roll(b, -best, axis=0))/2).tolist()


def pair(objects_a, objects_b, threshold):
    """Greedy one-to-one matching between the two models' boxes, highest IoU first."""
    qa = [quad(o["points"]) for o in objects_a]
    qb = [quad(o["points"]) for o in objects_b]
    scored = sorted(((iou(x, y), i, j) for i, x in enumerate(qa) for j, y in enumerate(qb)),
                    reverse=True)
    used_a, used_b, pairs = set(), set(), []
    for value, i, j in scored:
        if value < threshold or i in used_a or j in used_b:
            continue
        used_a.add(i); used_b.add(j); pairs.append((i, j, value))
    return pairs, used_a, used_b, qa, qb


def gt_for(keys):
    out = {}
    for key in keys:
        stem = Path(key).stem
        out[key] = json.loads((P/f"9_16_train_set/train/IR/label/{stem}.json").read_text())["shapes"]
    return out


def score(pred, gt):
    _, per = ae.score_tiou(gt, pred, list(gt))
    return per.get("solar_panel", {})


def main():
    a = json.loads((D/"ir_base_n960/val_candidates.json").read_text())
    b = json.loads((D/"ir_11x_1280/val_candidates.json").read_text())
    keys = sorted(set(a) & set(b))
    gt = gt_for(keys)

    variants = {"A_n960_alone": {k: a[k] for k in keys},
                "B_11x_alone": {k: b[k] for k in keys},
                "union": {k: a[k] + b[k] for k in keys}}
    for t in IOU_THRESHOLDS:
        agree_a, agree_b, fused, fused_keep = {}, {}, {}, {}
        for k in keys:
            pairs, used_a, used_b, qa, qb = pair(a[k], b[k], t)
            agree_a[k] = [a[k][i] for i, _, _ in pairs]
            agree_b[k] = [b[k][j] for _, j, _ in pairs]
            fused[k] = [{"label": "solar_panel", "points": mean_quad(qa[i], qb[j])}
                        for i, j, _ in pairs]
            # Agreed boxes with averaged geometry, plus the higher-precision model's
            # own unmatched boxes (recall insurance).
            fused_keep[k] = fused[k] + [b[k][j] for j in range(len(b[k])) if j not in used_b]
        variants[f"agree_A@{t}"] = agree_a
        variants[f"agree_B@{t}"] = agree_b
        variants[f"fused_mean@{t}"] = fused
        variants[f"fused_mean_plusB@{t}"] = fused_keep

    print(f"{'variant':>24} {'F1':>8} {'R':>8} {'P':>8} {'n_pred':>7}  delta_vs_best_single")
    rows = {}
    for name, pred in variants.items():
        s = score(pred, gt)
        rows[name] = s
        print(f"{name:>24} {s.get('F1', float('nan')):8.5f} {s.get('R', float('nan')):8.5f} "
              f"{s.get('P', float('nan')):8.5f} {s.get('n_pred', 0):7d}", end="")
        if name in ("A_n960_alone", "B_11x_alone"):
            print()
        else:
            best = max(rows["A_n960_alone"].get("F1", 0), rows["B_11x_alone"].get("F1", 0))
            print(f"  {s.get('F1', 0)-best:+.5f}")


if __name__ == "__main__":
    main()
