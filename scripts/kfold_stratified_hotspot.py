"""Distance-stratified hotspot pipeline versus one global ranking, at the same box budget.

The flow, per frame:
  1. camera distance from module 1's panel count (<=10 near, 11-30 mid, >30 wide; agrees
     with the GT panel count on 1045 of 1046 train IR frames)
  2. near and mid frames: stretch the frame's contrast (INFERNO undone first), and take its
     brightest panel -- inside a frame that has a hotspot that panel is it 91% (near) and
     16/16 (mid) of the time -- but only in frames whose brightness margin clears a
     threshold, since most frames hold no hotspot at all
  3. wide frames: the fine-tuned ranker, because a wide-frame hotspot is a DARK cell (191
     train hotspots, 99% darker than their frame's median), which a brightest rule would miss
  4. boxes are the module-1 quads on the original image; contrast is only used to decide

The global ranking puts 791 of the deployed 809 hotspot boxes in wide frames: near and mid
scores are on a different scale and never reach the cut. This asks whether reallocating the
same number of boxes by distance beats that, on the same 4 scene-held-out folds the
baseline was validated on (fixed share 0.5130 against an official 0.48201).

The near/mid margin thresholds are chosen on the other three folds and applied to the
fourth, so no fold is scored with a threshold fitted to it.
"""
import argparse
import importlib.util
import json
import sys
from pathlib import Path

import cv2
import numpy as np
from shapely.geometry import Polygon

P = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(P / "src"))
sys.path.insert(0, str(P / "scripts"))
from ir_contrast import normalise
from closeup_frame_detector import frame_row

REASON = "推測旁路二極體發生異常，導致該區電池串被迫旁通而發熱。"
RATE = 809 / 33377


def official():
    spec = importlib.util.spec_from_file_location(
        "aicup_eval", P / "outputs/github-research-1109/aicup_eval.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def poly(points):
    p = Polygon([tuple(x) for x in points])
    return p if p.is_valid else p.buffer(0)


def distance(n):
    return "near" if n <= 10 else ("mid" if n <= 30 else "wide")


def load_fold(run, k):
    D = run / f"fold{k}"
    cand = json.loads((D / "val_quad.json").read_text())
    d = np.load(D / "scores.npz", allow_pickle=True)
    s = np.asarray(d["scores"], float)
    s = s.max(axis=1) if s.ndim > 1 else s
    keys = [(str(f), int(i)) for f, i in zip(d["file_ids"], d["indices"])]
    gt = {key: json.loads((P / f"9_16_train_set/train/IR/label/{Path(key).stem}.json")
                          .read_text())["shapes"] for key in cand}
    frames = {}
    for key, objects in cand.items():
        if not objects:
            continue
        stem = Path(key).stem
        dist = distance(len(objects))
        row = None
        if dist in ("near", "mid"):
            row = frame_row(normalise(cv2.imread(str(P / f"9_16_train_set/train/IR/image/{stem}.jpg"))), objects)
        hot = [poly(x["points"]) for x in gt[key] if x.get("label") == "hotspot"]
        pan = [poly(x["points"]) for x in gt[key] if x.get("label") == "solar_panel"]
        hit = False
        if row is not None:
            q = poly(objects[row["index"]]["points"])
            d_ = max((q.intersection(g).area for g in hot), default=0.0)
            n_ = max((q.intersection(g).area for g in pan), default=0.0)
            hit = d_ > n_
        frames[key] = {"dist": dist, "row": row, "hit": hit}
    return cand, keys, s, gt, frames


def score(ae, cand, gt, chosen):
    pred = {}
    for key, objects in cand.items():
        stem = Path(key).stem
        pred[key] = [{"label": "hotspot", "points": o["points"], "reason": REASON}
                     if (stem, i) in chosen else {"label": "solar_panel", "points": o["points"]}
                     for i, o in enumerate(objects)]
    _, per = ae.score_tiou(gt, pred, list(gt))
    return per.get("hotspot", {}).get("F1", 0.0)


def fit_threshold(folds, dist, exclude):
    """Lowest margin threshold whose brightest-panel picks are right at least half the time."""
    rows = [(f["row"]["margin"], f["hit"]) for k, fold in enumerate(folds) if k != exclude
            for f in fold[4].values() if f["dist"] == dist and f["row"] is not None]
    if not rows:
        return None
    rows.sort(reverse=True)
    best = None
    for i in range(1, len(rows) + 1):
        prec = sum(h for _, h in rows[:i]) / i
        if prec >= 0.5 and i >= 3:
            best = rows[i - 1][0]
    return best


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", type=Path, required=True, help="K-fold run holding fold0..fold3")
    args = ap.parse_args()
    ae = official()
    folds = [load_fold(args.run, k) for k in range(4)]

    print(f"{'折':>3} {'總框數':>6} {'全域排名':>9} {'分距離':>9}   近景補 / 中景補 / 遠景模型   門檻(近/中)")
    glob, strat = [], []
    for k, (cand, keys, s, gt, frames) in enumerate(folds):
        budget = max(1, round(RATE * len(s)))
        g = score(ae, cand, gt, {keys[j] for j in np.argsort(-s)[:budget]})
        thr = {d: fit_threshold(folds, d, k) for d in ("near", "mid")}
        chosen, used = set(), {"near": 0, "mid": 0}
        for key, f in frames.items():
            t = thr[f["dist"]] if f["dist"] in thr else None
            if t is not None and f["row"] is not None and f["row"]["margin"] >= t:
                chosen.add((Path(key).stem, f["row"]["index"]))
                used[f["dist"]] += 1
        wide_left = max(0, budget - len(chosen))
        wide_idx = [j for j in np.argsort(-s) if frames.get(f"train/IR/image/{keys[j][0]}.jpg", {}).get("dist") == "wide"]
        for j in wide_idx[:wide_left]:
            chosen.add(keys[j])
        st = score(ae, cand, gt, chosen)
        glob.append(g)
        strat.append(st)
        t_txt = "/".join("—" if thr[d] is None else f"{thr[d]:.0f}" for d in ("near", "mid"))
        print(f"{k:>3} {budget:>6} {g:>9.4f} {st:>9.4f}   {used['near']:>6} / {used['mid']:>6} / {min(wide_left, len(wide_idx)):>8}   {t_txt}")
    print(f"{'平均':>3} {'':>6} {np.mean(glob):>9.4f} {np.mean(strat):>9.4f}")
    print("官方（現役，全域排名）0.48201")


if __name__ == "__main__":
    main()
