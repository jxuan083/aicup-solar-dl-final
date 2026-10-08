"""Local re-implementation of the localisation score (F1 over TIoU).

The official evaluation kit is not released yet; this follows Liu et al., "Tightness-aware Evaluation
Protocol for Scene Text Detection" (CVPR 2019):

    TIoU_recall    = |G ∩ D| * (1 - Ct) / |G ∪ D|,  Ct = |G \\ D| / |G|            (GT cut by the detection)
    TIoU_precision = |G ∩ D| * (1 - Ot) / |G ∪ D|,  Ot = |D ∩ other GTs| / |D|   (detection spilling onto other GTs)
    Recall    = Σ TIoU_recall / #GT,   Precision = Σ TIoU_precision / #DT,   pairs with IoU < 0.5 score 0.

Matching is one-to-one, greedy by IoU, and requires the same label. Because the class aggregation is unknown
we report several variants:
    micro          all classes pooled
    macro          mean F1 over {solar_panel, crack, hotspot} (classes absent from both GT and DT are skipped)
    per-modality   the above restricted to EO or IR

Prediction / GT format: {image_key: [{"label": str, "points": [[x, y], ...]}, ...]}
"""
import json
import os
from collections import defaultdict

import numpy as np
from shapely.geometry import Polygon
from shapely.strtree import STRtree
from shapely.validation import make_valid

CLASSES = ("solar_panel", "crack", "hotspot")
IOU_THR = 0.5


def to_poly(points):
    pts = np.asarray(points, dtype=float)
    if len(pts) == 2:  # 兩點視為對角矩形（官方說明）
        (x0, y0), (x1, y1) = pts
        pts = np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1]])
    p = Polygon(pts)
    if not p.is_valid:
        p = make_valid(p)
        if p.geom_type != "Polygon":  # 取最大的一塊
            parts = [g for g in getattr(p, "geoms", []) if g.geom_type == "Polygon"]
            p = max(parts, key=lambda g: g.area) if parts else Polygon()
    return p


def score_image(gt, dt):
    """Returns per-class lists of (tiou_recall per GT) and (tiou_precision per DT)."""
    G = [(o["label"], to_poly(o["points"])) for o in gt]
    D = [(o["label"], to_poly(o["points"])) for o in dt]
    rec = defaultdict(list); prec = defaultdict(list)
    if not G:
        for l, _ in D: prec[l].append(0.0)
        return rec, prec
    gpolys = [g for _, g in G]
    tree = STRtree(gpolys)
    cand = []  # (iou, gi, di, inter, union)
    for di, (dl, d) in enumerate(D):
        if d.is_empty or d.area <= 0:
            continue
        for gi in tree.query(d):
            gl, g = G[gi]
            if gl != dl:
                continue
            inter = g.intersection(d).area
            if inter <= 0:
                continue
            union = g.area + d.area - inter
            iou = inter / union
            if iou >= IOU_THR:
                cand.append((iou, gi, di, inter, union))
    cand.sort(reverse=True)
    g_used, d_used = {}, {}
    for iou, gi, di, inter, union in cand:
        if gi in g_used or di in d_used:
            continue
        g = gpolys[gi]; d = D[di][1]
        ct = max(g.area - inter, 0) / g.area
        others = [gpolys[k] for k in tree.query(d) if k != gi]
        ot = sum(d.intersection(o).area for o in others) / d.area if others else 0.0
        g_used[gi] = inter * (1 - ct) / union
        d_used[di] = inter * (1 - min(ot, 1)) / union
    for gi, (gl, _) in enumerate(G):
        rec[gl].append(g_used.get(gi, 0.0))
    for di, (dl, _) in enumerate(D):
        prec[dl].append(d_used.get(di, 0.0))
    return rec, prec


def f1(r, p):
    return 0.0 if r + p == 0 else 2 * r * p / (r + p)


def aggregate(rec, prec):
    """rec/prec: class -> list of scores. Returns dict with micro, macro and per-class numbers."""
    out = {"per_class": {}}
    for c in CLASSES:
        nr, np_ = len(rec.get(c, [])), len(prec.get(c, []))
        if nr == 0 and np_ == 0:
            continue
        R = sum(rec.get(c, [])) / nr if nr else 0.0
        P = sum(prec.get(c, [])) / np_ if np_ else 0.0
        out["per_class"][c] = {"R": R, "P": P, "F1": f1(R, P), "n_gt": nr, "n_dt": np_}
    allr = [v for c in rec for v in rec[c]]; allp = [v for c in prec for v in prec[c]]
    R = sum(allr) / len(allr) if allr else 0.0; P = sum(allp) / len(allp) if allp else 0.0
    out["micro"] = {"R": R, "P": P, "F1": f1(R, P)}
    out["macro_F1"] = float(np.mean([v["F1"] for v in out["per_class"].values()])) if out["per_class"] else 0.0
    return out


def evaluate(gt_all, dt_all, keys=None):
    keys = keys if keys is not None else list(gt_all)
    buckets = {"all": (defaultdict(list), defaultdict(list)), "EO": (defaultdict(list), defaultdict(list)),
               "IR": (defaultdict(list), defaultdict(list))}
    for k in keys:
        rec, prec = score_image(gt_all.get(k, []), dt_all.get(k, []))
        mod = "EO" if "/EO/" in k else "IR"
        for b in ("all", mod):
            for c, v in rec.items(): buckets[b][0][c].extend(v)
            for c, v in prec.items(): buckets[b][1][c].extend(v)
    res = {b: aggregate(*buckets[b]) for b in buckets}
    res["summary"] = {
        "micro": res["all"]["micro"]["F1"],
        "macro": res["all"]["macro_F1"],
        "mean_of_modality_micro": np.mean([res[m]["micro"]["F1"] for m in ("EO", "IR")]),
        "mean_of_modality_macro": np.mean([res[m]["macro_F1"] for m in ("EO", "IR")]),
    }
    return res


def load_train_gt(train_dir, modalities=("EO", "IR")):
    gt = {}
    for mod in modalities:
        ldir = os.path.join(train_dir, mod, "label")
        for f in sorted(os.listdir(ldir)):
            if f.endswith(".json"):
                d = json.load(open(os.path.join(ldir, f)))
                gt[f"train/{mod}/image/{f[:-5]}.jpg"] = [{"label": s["label"], "points": s["points"]} for s in d["shapes"]]
    return gt


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("pred"); ap.add_argument("--train-dir", default="9_16_train_set/train")
    a = ap.parse_args()
    gt = load_train_gt(a.train_dir); dt = json.load(open(a.pred))
    keys = [k for k in gt if k in dt] or list(gt)
    r = evaluate(gt, dt, keys)
    print(json.dumps({k: r[k] for k in ("summary",)}, indent=1))
    for b in ("EO", "IR"):
        print(b, {c: {k: round(v, 4) if isinstance(v, float) else v for k, v in d.items()} for c, d in r[b]["per_class"].items()})
