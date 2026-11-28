"""Decide which close-up frames deserve a hotspot box, scored out-of-fold by scene group.

The close-up stratum is precision-bound, not recall-bound. Within a frame the brightest
candidate is the hot panel 189 times out of 196, and recall already sits at 0.647 against
an oracle ceiling of 0.634 for this candidate set -- there is nothing left to find. What is
missing is knowing whether a frame contains a hotspot at all: 272 of 787 close-up frames do,
and ranking frames by brightness margin gives precision 0.287, barely above the 0.35 base
rate. The oracle reaches 0.930.

So this fits a frame-level detector on the brightest candidate's own statistics. Everything
is relative to the frame, because absolute IR brightness varies between frames and that is
exactly what defeated a global ranking.

Validation is GroupKFold over scene groups. The project's earlier local measurements were
taken on 265 images whose 137 hotspot positives all belong to ONE scene, which is how a
leaked and single-scene estimate passed for a clean one for weeks; group-wise folds are the
minimum needed for the number below to mean anything.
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
# Raw brightness margins do not survive the train->test candidate-pipeline difference
# (top_mean_margin's median shifts 1.7x), so the mean-brightness signal is carried in a
# frame-standardised form instead.
FEATURES = ("top_p95", "margin", "z", "ratio21", "spread", "n_cand",
            "area_rel", "frame_p95", "frame_mean", "mean_z", "margin_rel")


def official():
    spec = importlib.util.spec_from_file_location(
        "aicup_eval", P / "outputs/github-research-1109/aicup_eval.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def poly(points):
    p = Polygon([tuple(x) for x in points])
    return p if p.is_valid else p.buffer(0)


def frame_row(image, objects):
    """Brightest candidate plus frame-relative statistics, or None if unusable."""
    gray = image.max(axis=2).astype(np.float32)
    h, w = gray.shape[:2]
    stats = []
    for i, obj in enumerate(objects):
        mask = np.zeros((h, w), np.uint8)
        cv2.fillPoly(mask, [np.rint(np.asarray(obj["points"], np.float32)).astype(np.int32)], 1)
        if not mask.any():
            continue
        vals = gray[mask.astype(bool)]
        area = poly(obj["points"]).area
        if area <= 0:
            continue
        stats.append((float(np.percentile(vals, 95)), float(vals.mean()), area, i))
    if len(stats) < 2:
        return None
    stats.sort(reverse=True)
    p95s = np.array([s[0] for s in stats])
    means = np.array([s[1] for s in stats])
    areas = np.array([s[2] for s in stats])
    top = stats[0]
    return {
        "index": top[3],
        "top_p95": top[0],
        "margin": top[0] - float(np.median(p95s)),
        "z": (top[0] - float(p95s.mean())) / (float(p95s.std()) + 1e-6),
        "ratio21": top[0] / (stats[1][0] + 1e-6),
        "spread": float(p95s.max() - p95s.min()),
        "n_cand": float(len(stats)),
        "area_rel": top[2] / (float(np.median(areas)) + 1e-6),
        "frame_p95": float(np.percentile(gray, 95)),
        "frame_mean": float(gray.mean()),
        "mean_z": (top[1] - float(means.mean())) / (float(means.std()) + 1e-6),
        "margin_rel": (top[0] - float(np.median(p95s))) / (float(p95s.std()) + 1e-6),
    }


def regime(objects, panel_area, min_panels):
    areas = [a for a in (poly(o["points"]).area for o in objects) if a > 0]
    if not areas:
        return None
    return "close" if (float(np.median(areas)) > panel_area or len(objects) < min_panels) else "wide"


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--candidates", type=Path, required=True)
    ap.add_argument("--groups", type=Path, default=P / "data/lgo/fold_B.json")
    ap.add_argument("--panel-area", type=float, default=8765.0)
    ap.add_argument("--min-panels", type=int, default=14)
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--exclude", nargs="*", default=[],
                    help="features to drop, for ones whose distribution does not survive the "
                         "train->test candidate-pipeline difference (top_mean_margin shifts 1.7x)")
    ap.add_argument("--fractions", type=float, nargs="*",
                    default=[0.2, 0.3, 0.4, 0.5, 0.6, 0.8, 1.0])
    args = ap.parse_args()

    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import GroupKFold
    from sklearn.preprocessing import StandardScaler
    from sklearn.pipeline import make_pipeline

    used = [f for f in FEATURES if f not in set(args.exclude)]
    print("使用特徵:", ", ".join(used))
    ae = official()
    groups_map = json.loads(args.groups.read_text())["groups"]
    cand = {k: v for k, v in json.loads(args.candidates.read_text()).items() if v}

    rows, keys, gt, by_key, y, grp = [], [], {}, {}, [], []
    for key, objects in cand.items():
        if regime(objects, args.panel_area, args.min_panels) != "close":
            continue
        stem = Path(key).stem
        image = cv2.imread(str(P / f"9_16_train_set/train/IR/image/{stem}.jpg"))
        label = P / f"9_16_train_set/train/IR/label/{stem}.json"
        if image is None or not label.exists() or stem not in groups_map:
            continue
        row = frame_row(image, objects)
        if row is None:
            continue
        shapes = json.loads(label.read_text())["shapes"]
        hot = [poly(s["points"]) for s in shapes if s.get("label") == "hotspot"]
        pan = [poly(s["points"]) for s in shapes if s.get("label") == "solar_panel"]
        q = poly(objects[row["index"]]["points"])
        d = max((q.intersection(g).area for g in hot), default=0.0)
        n = max((q.intersection(g).area for g in pan), default=0.0)
        # The target is whether the box we would actually submit is a true positive, not
        # merely whether the frame holds a hotspot somewhere.
        y.append(1 if d > n else 0)
        rows.append([row[f] for f in used])
        keys.append((key, row["index"]))
        gt[key] = shapes
        by_key[key] = objects
        grp.append(groups_map[stem])

    X = np.asarray(rows, float)
    y = np.asarray(y)
    grp = np.asarray(grp)
    print(f"近景影像 {len(y)}  其中最亮框為真陽性 {int(y.sum())} ({y.mean()*100:.1f}%)  "
          f"場景群組 {len(set(grp))}")

    n_splits = min(args.folds, len(set(grp)))
    oof = np.zeros(len(y))
    for tr, te in GroupKFold(n_splits=n_splits).split(X, y, grp):
        model = make_pipeline(StandardScaler(),
                              LogisticRegression(max_iter=2000, class_weight="balanced"))
        model.fit(X[tr], y[tr])
        oof[te] = model.predict_proba(X[te])[:, 1]

    def auc(label, score):
        r = np.argsort(np.argsort(score)) + 1
        npos, nneg = int(label.sum()), int((~label.astype(bool)).sum())
        return (r[label.astype(bool)].sum() - npos * (npos + 1) / 2) / (npos * nneg)

    margin_col = used.index("margin") if "margin" in used else 1
    print(f"out-of-fold AUC {auc(y, oof):.4f}  (亮度邊際單獨 {auc(y, X[:, margin_col]):.4f})")

    order = np.argsort(-oof)
    n_gt = sum(1 for s in gt.values() for x in s if x.get("label") == "hotspot")
    print(f"\n{'影像預算':>8} {'佔比':>6} {'hotspot TIoU':>14} {'R':>7} {'P':>7} {'命中率':>7}")
    for frac in sorted(set(args.fractions)):
        k = int(round(frac * len(order)))
        if not k:
            continue
        chosen = {keys[j] for j in order[:k]}
        pred = {}
        for key, objects in by_key.items():
            pred[key] = [
                {"label": "hotspot", "points": o["points"], "reason": REASON}
                if (key, i) in chosen else
                {"label": "solar_panel", "points": o["points"]}
                for i, o in enumerate(objects)]
        _, per = ae.score_tiou(gt, pred, list(gt))
        d = per.get("hotspot", {})
        hit = y[order[:k]].mean()
        print(f"{k:>8} {frac:>6.0%} {d.get('F1', 0):>14.5f} {d.get('R', 0):>7.4f} "
              f"{d.get('P', 0):>7.4f} {hit:>7.3f}")


if __name__ == "__main__":
    main()
