"""Learn how to combine frame-relative image cues into a within-frame crack ranker.

No single cue picks the cracked panel the way brightness picks the hot one: edge density
is right 42.8% of the time and bright/dark thin-line responses 41.5% and 30.1%, against a
13.1% random baseline. Each carries part of the signal, so this fits their weights.

Every cue is z-scored across the candidates of its own frame before fitting. Lighting,
exposure and texture vary far more between frames than between panels inside one frame,
and comparing a panel to its own neighbours is what made the hotspot cue work.

Validation is GroupKFold over scene groups, so no scene is ever scored by a model that
saw it -- the project's earlier local numbers came from one scene and misled for weeks.
"""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np

import sys
sys.path.insert(0, str(Path(__file__).resolve().parent))
from crack_within_frame import CUES, box_cues, cue_maps, poly

P = Path(__file__).resolve().parent.parent


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--candidates", type=Path, required=True)
    ap.add_argument("--groups", type=Path, default=P / "data/lgo/fold_B.json")
    ap.add_argument("--folds", type=int, default=5)
    args = ap.parse_args()

    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import GroupKFold

    groups_map = json.loads(args.groups.read_text())["groups"]
    cand = {k: v for k, v in json.loads(args.candidates.read_text()).items() if v}

    X, y, frame_of, grp = [], [], [], []
    frame_ids = []
    for key, objects in cand.items():
        stem = Path(key).stem
        if stem not in groups_map:
            continue
        shapes = json.loads((P / f"9_16_train_set/train/EO/label/{stem}.json").read_text())["shapes"]
        cracks = [poly(s["points"]) for s in shapes if s.get("label") == "crack"]
        if not cracks:
            continue
        panels = [poly(s["points"]) for s in shapes if s.get("label") == "solar_panel"]
        image = cv2.imread(str(P / f"9_16_train_set/train/EO/image/{stem}.jpg"))
        if image is None:
            continue
        maps = cue_maps(image)
        rows, labels = [], []
        for obj in objects:
            q = poly(obj["points"])
            if q.area <= 0:
                continue
            c = box_cues(maps, obj["points"])
            if c is None:
                continue
            d = max((q.intersection(g).area for g in cracks), default=0.0)
            n = max((q.intersection(g).area for g in panels), default=0.0)
            rows.append([c[k] for k in CUES])
            labels.append(1 if d > n else 0)
        if len(rows) < 2 or not any(labels):
            continue
        R = np.asarray(rows, float)
        Z = (R - R.mean(axis=0)) / (R.std(axis=0) + 1e-6)  # relative to this frame's panels
        fid = len(frame_ids)
        frame_ids.append(stem)
        X.extend(Z.tolist())
        y.extend(labels)
        frame_of.extend([fid] * len(labels))
        grp.extend([groups_map[stem]] * len(labels))

    X, y = np.asarray(X), np.asarray(y)
    frame_of, grp = np.asarray(frame_of), np.asarray(grp)
    print(f"影像 {len(frame_ids)} 張  候選框 {len(y)}  正例 {int(y.sum())}  場景群組 {len(set(grp))}")

    oof = np.zeros(len(y))
    for tr, te in GroupKFold(n_splits=min(args.folds, len(set(grp)))).split(X, y, grp):
        model = LogisticRegression(max_iter=2000, class_weight="balanced")
        model.fit(X[tr], y[tr])
        oof[te] = model.decision_function(X[te])

    hit1 = hit2 = 0
    for f in range(len(frame_ids)):
        idx = np.where(frame_of == f)[0]
        order = idx[np.argsort(-oof[idx])]
        hit1 += y[order[0]]
        hit2 += int(y[order[:2]].any())
    n = len(frame_ids)
    print(f"\n組合訊號（out-of-fold）影像內第一名命中 {hit1}/{n} = {hit1/n*100:.1f}%")
    print(f"                       前兩名命中     {hit2}/{n} = {hit2/n*100:.1f}%")
    model = LogisticRegression(max_iter=2000, class_weight="balanced").fit(X, y)
    print("\n各訊號權重（全資料擬合，正=越高越像裂痕）:")
    for k, w in sorted(zip(CUES, model.coef_[0]), key=lambda t: -abs(t[1])):
        print(f"  {k:10s} {w:+.3f}")


if __name__ == "__main__":
    main()
