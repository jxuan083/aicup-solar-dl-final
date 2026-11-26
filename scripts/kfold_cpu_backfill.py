"""Re-run the model-free experiments under the same 4 scene-held-out folds as everything else.

These were first measured on candidates from a simplified generator (7.6 per crack frame
against ~21 on test) and on ad-hoc splits. They are redone here on candidates rebuilt by
the pipeline the test set used (EO reproduces 99.6% of the test boxes, IR 97.5%) and on
the per-module folds, so their numbers sit beside the fine-tuned models' in one table.

  hotspot-bright   close-up IR frames: is the brightest candidate the hot panel?
                   needs no training; reported per fold and per image type
  hotspot-frame    which close-up frames get a box: a logistic model over frame-relative
                   brightness statistics, trained on 3 folds and scored on the 4th with
                   the official metric
  crack-cues       a within-frame crack ranker over frame-standardised image cues
                   (edges, thin-line responses, texture), trained on 3 folds, top-1 on the 4th
"""
import argparse
import importlib.util
import json
import sys
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
from shapely.geometry import Polygon

sys.path.insert(0, str(Path(__file__).resolve().parent))
from closeup_frame_detector import FEATURES as HS_FEATURES, frame_row
from crack_within_frame import CUES, box_cues, cue_maps

P = Path(__file__).resolve().parent.parent
TYPES = ((0, 10, "≤10 框"), (11, 30, "11–30 框"), (31, 10**6, ">30 框"))


def poly(points):
    p = Polygon([tuple(x) for x in points])
    return p if p.is_valid else p.buffer(0)


def type_of(n):
    for lo, hi, name in TYPES:
        if lo <= n <= hi:
            return name
    return "?"


def folds(kfold_dir, tag):
    out = {}
    for k in range(4):
        split = json.loads((kfold_dir / f"{tag}_fold{k}.json").read_text())["split"]
        for i, v in split.items():
            if v == "val":
                out[i] = k
    return out


def is_close(objects):
    areas = [a for a in (poly(o["points"]).area for o in objects) if a > 0]
    return bool(areas) and (float(np.median(areas)) > 8765 or len(objects) < 14)


def positive(objects, i, shapes, defect):
    q = poly(objects[i]["points"])
    gts = [poly(s["points"]) for s in shapes if s.get("label") == defect]
    pans = [poly(s["points"]) for s in shapes if s.get("label") == "solar_panel"]
    d = max((q.intersection(g).area for g in gts), default=0.0)
    n = max((q.intersection(g).area for g in pans), default=0.0)
    return d > n


def report(title, per_fold, per_type):
    print(f"\n{title}")
    print(f"  {'折':>4} {'張數':>6} {'命中':>6} {'命中率':>8}")
    rates = []
    for k in range(4):
        n, h = per_fold.get(k, (0, 0))
        if n:
            rates.append(h / n)
            print(f"  {k:>4} {n:>6} {h:>6} {h/n*100:>7.1f}%")
        else:
            print(f"  {k:>4}  （該折沒有樣本）")
    if rates:
        print(f"  {'平均':>4} {'':>6} {'':>6} {np.mean(rates)*100:>7.1f}%")
    if per_type:
        print("  依圖片類型: " + "  ".join(
            f"{name} {h}/{n}={h/n*100:.1f}%" for _, _, name in TYPES
            for n, h in [per_type.get(name, (0, 0))] if n))


def hotspot_bright(cand, fold_of):
    per_fold, per_type = defaultdict(lambda: [0, 0]), defaultdict(lambda: [0, 0])
    for key, objects in cand.items():
        stem = Path(key).stem
        if stem not in fold_of or not objects or not is_close(objects):
            continue
        shapes = json.loads((P / f"9_16_train_set/train/IR/label/{stem}.json").read_text())["shapes"]
        if not any(s.get("label") == "hotspot" for s in shapes):
            continue
        if not any(positive(objects, i, shapes, "hotspot") for i in range(len(objects))):
            continue
        image = cv2.imread(str(P / f"9_16_train_set/train/IR/image/{stem}.jpg"))
        row = frame_row(image, objects)
        if row is None:
            continue
        hit = int(positive(objects, row["index"], shapes, "hotspot"))
        for acc, key2 in ((per_fold, fold_of[stem]), (per_type, type_of(len(objects)))):
            acc[key2][0] += 1
            acc[key2][1] += hit
    report("【熱點｜近景最亮面板】影像內最亮的候選框是熱點（不需訓練）",
           {k: tuple(v) for k, v in per_fold.items()}, {k: tuple(v) for k, v in per_type.items()})


def hotspot_frame(cand, fold_of, ae):
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    rows = []  # (fold, features, label, key, index, gt shapes, objects)
    for key, objects in cand.items():
        stem = Path(key).stem
        if stem not in fold_of or not objects or not is_close(objects):
            continue
        image = cv2.imread(str(P / f"9_16_train_set/train/IR/image/{stem}.jpg"))
        row = frame_row(image, objects)
        if row is None:
            continue
        shapes = json.loads((P / f"9_16_train_set/train/IR/label/{stem}.json").read_text())["shapes"]
        rows.append((fold_of[stem], [row[f] for f in HS_FEATURES],
                     int(positive(objects, row["index"], shapes, "hotspot")),
                     key, row["index"], shapes, objects))
    print("\n【熱點｜近景影像偵測器】3 折訓練、第 4 折用官方算法評分（近景影像）")
    print(f"  {'折':>4} {'近景影像':>8} {'GT':>5} {'最佳預算':>8} {'熱點分數':>10} {'全部都交':>10}")
    best_scores = []
    for k in range(4):
        tr = [r for r in rows if r[0] != k]
        te = [r for r in rows if r[0] == k]
        if not te or not any(r[2] for r in tr):
            print(f"  {k:>4}  （樣本不足）")
            continue
        model = make_pipeline(StandardScaler(),
                              LogisticRegression(max_iter=2000, class_weight="balanced"))
        model.fit(np.asarray([r[1] for r in tr]), np.asarray([r[2] for r in tr]))
        prob = model.predict_proba(np.asarray([r[1] for r in te]))[:, 1]
        order = np.argsort(-prob)
        gt = {r[3]: r[5] for r in te}
        n_gt = sum(1 for v in gt.values() for x in v if x.get("label") == "hotspot")
        if not n_gt:
            print(f"  {k:>4} {len(te):>8} {0:>5}  （該折近景沒有熱點）")
            continue

        def score_at(m):
            chosen = {(te[j][3], te[j][4]) for j in order[:m]}
            pred = {r[3]: [{"label": "hotspot", "points": o["points"], "reason": "熱點"}
                           if (r[3], i) in chosen else {"label": "solar_panel", "points": o["points"]}
                           for i, o in enumerate(r[6])] for r in te}
            _, per = ae.score_tiou(gt, pred, list(gt))
            return per.get("hotspot", {}).get("F1", 0.0)

        sweep = sorted({max(1, int(len(te) * f)) for f in (0.2, 0.3, 0.4, 0.45, 0.5, 0.6, 0.8)})
        best = max((score_at(m), m) for m in sweep)
        every = score_at(len(te))
        best_scores.append(best[0])
        print(f"  {k:>4} {len(te):>8} {n_gt:>5} {best[1]:>8} {best[0]:>10.4f} {every:>10.4f}")
    if best_scores:
        print(f"  {'平均':>4} {'':>8} {'':>5} {'':>8} {np.mean(best_scores):>10.4f}")


def crack_cues(cand, fold_of):
    from sklearn.linear_model import LogisticRegression
    frames = []  # (fold, Z, labels, n_candidates)
    for key, objects in cand.items():
        stem = Path(key).stem
        if stem not in fold_of or not objects:
            continue
        shapes = json.loads((P / f"9_16_train_set/train/EO/label/{stem}.json").read_text())["shapes"]
        if not any(s.get("label") == "crack" for s in shapes):
            continue
        image = cv2.imread(str(P / f"9_16_train_set/train/EO/image/{stem}.jpg"))
        maps = cue_maps(image)
        R, labels = [], []
        for i, o in enumerate(objects):
            if poly(o["points"]).area <= 0:
                continue
            c = box_cues(maps, o["points"])
            if c is None:
                continue
            R.append([c[x] for x in CUES])
            labels.append(int(positive(objects, i, shapes, "crack")))
        if len(R) < 2 or not any(labels):
            continue
        R = np.asarray(R, float)
        frames.append((fold_of[stem], (R - R.mean(0)) / (R.std(0) + 1e-6), np.asarray(labels), len(objects)))
    per_fold, per_type, rnd = defaultdict(lambda: [0, 0]), defaultdict(lambda: [0, 0]), []
    for k in range(4):
        tr = [f for f in frames if f[0] != k]
        te = [f for f in frames if f[0] == k]
        if not te or not tr:
            continue
        model = LogisticRegression(max_iter=2000, class_weight="balanced").fit(
            np.concatenate([f[1] for f in tr]), np.concatenate([f[2] for f in tr]))
        for _, Z, lab, n in te:
            hit = int(lab[int(np.argmax(model.decision_function(Z)))])
            per_fold[k][0] += 1
            per_fold[k][1] += hit
            per_type[type_of(n)][0] += 1
            per_type[type_of(n)][1] += hit
            rnd.append(lab.mean())
    report("【裂痕｜影像訊號排序器】3 折訓練、第 4 折影像內第一名是裂痕",
           {k: tuple(v) for k, v in per_fold.items()}, {k: tuple(v) for k, v in per_type.items()})
    print(f"  隨機基準 {np.mean(rnd)*100:.1f}%")


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--kfold", type=Path, required=True)
    ap.add_argument("--ir-candidates", type=Path, required=True)
    ap.add_argument("--eo-candidates", type=Path, required=True)
    args = ap.parse_args()
    spec = importlib.util.spec_from_file_location(
        "aicup_eval", P / "outputs/github-research-1109/aicup_eval.py")
    ae = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(ae)

    ir = json.loads(args.ir_candidates.read_text())
    eo = json.loads(args.eo_candidates.read_text())
    hs_fold, ck_fold = folds(args.kfold, "hs"), folds(args.kfold, "ck")
    hotspot_bright(ir, hs_fold)
    hotspot_frame(ir, hs_fold, ae)
    crack_cues(eo, ck_fold)


if __name__ == "__main__":
    main()
