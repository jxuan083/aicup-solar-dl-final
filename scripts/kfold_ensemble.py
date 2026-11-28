"""Do rank-averaged ensembles of the K-fold models rank defects better than any single one?

The ranking (module 2) is the part of the pipeline the 4-fold validation can judge and that
should carry over to test: at the deployed share of candidates the folds give hotspot 0.513
against an official 0.482 and crack 0.605 against 0.588. The budget cannot be judged this
way -- the test set's score scale differs from train's -- so this isolates the ranking by
scoring every combination at exactly the fold's true count, and also at the fixed share.

Members are combined by rank, not by score, because the backbones put their scores on
different scales (DINOv2's best threshold is 0.5, C-RADIO's 0.99) and a rank average is
indifferent to that.
"""
import argparse
import importlib.util
import itertools
import json
from pathlib import Path

import numpy as np

P = Path(__file__).resolve().parent.parent
REASON = {"hotspot": "推測旁路二極體發生異常，導致該區電池串被迫旁通而發熱。", "crack": "表層結構出現破裂，模組完整性受損。"}
RATE = {"hotspot": 809 / 33377, "crack": 125 / 37054}


def official():
    spec = importlib.util.spec_from_file_location(
        "aicup_eval", P / "outputs/github-research-1109/aicup_eval.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def scores_of(path, keys_ref):
    d = np.load(path, allow_pickle=True)
    s = np.asarray(d["scores"], float)
    s = s.max(axis=1) if s.ndim > 1 else s
    lookup = {(str(f), int(i)): v for f, i, v in zip(d["file_ids"], d["indices"], s)}
    return np.asarray([lookup[k] for k in keys_ref])


def rank01(s):
    return np.argsort(np.argsort(s)) / max(1, len(s) - 1)


def tiou_at(ae, candidates, gt, keys, s, k, defect):
    top = {keys[j] for j in np.argsort(-s)[:k]}
    pred = {}
    for key, objects in candidates.items():
        stem = Path(key).stem
        pred[key] = [{"label": defect, "points": o["points"], "reason": REASON[defect]}
                     if (stem, i) in top else {"label": "solar_panel", "points": o["points"]}
                     for i, o in enumerate(objects)]
    _, per = ae.score_tiou(gt, pred, list(gt))
    return per.get(defect, {}).get("F1", 0.0)


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--kf", type=Path, required=True, help="directory holding one folder per run")
    ap.add_argument("--modality", required=True, choices=("IR", "EO"))
    ap.add_argument("--members", nargs="+", required=True, help="run folder names")
    args = ap.parse_args()
    defect = "hotspot" if args.modality == "IR" else "crack"
    ae = official()

    folds = []
    for k in range(4):
        base = args.kf / args.members[0] / f"fold{k}"
        candidates = json.loads((base / "val_quad.json").read_text())
        d = np.load(base / "scores.npz", allow_pickle=True)
        keys = [(str(f), int(i)) for f, i in zip(d["file_ids"], d["indices"])]
        member_scores = {m: scores_of(args.kf / m / f"fold{k}" / "scores.npz", keys) for m in args.members}
        gt = {key: json.loads((P / f"9_16_train_set/train/{args.modality}/label/{Path(key).stem}.json")
                              .read_text())["shapes"] for key in candidates}
        n_gt = sum(1 for v in gt.values() for x in v if x.get("label") == defect)
        folds.append((candidates, gt, keys, member_scores, n_gt))

    combos = [c for r in range(1, len(args.members) + 1) for c in itertools.combinations(args.members, r)]
    print(f"\n===== {defect}：排序品質（剛好真實數量）與固定比例，4 折平均 =====")
    print(f"{'組合':40s} {'剛好真實數量':>12} {'固定比例':>10}   各折（真實數量）")
    rows = []
    for combo in combos:
        true_s, rate_s = [], []
        for candidates, gt, keys, ms, n_gt in folds:
            s = np.mean([rank01(ms[m]) for m in combo], axis=0) if len(combo) > 1 else ms[combo[0]]
            if n_gt:
                true_s.append(tiou_at(ae, candidates, gt, keys, s, n_gt, defect))
            rate_s.append(tiou_at(ae, candidates, gt, keys, s, max(1, round(RATE[defect] * len(s))), defect))
        rows.append((np.mean(true_s), np.mean(rate_s), " + ".join(combo), true_s))
    for t, r, name, per in sorted(rows, reverse=True):
        print(f"{name:40s} {t:>12.4f} {r:>10.4f}   " + " ".join(f"{v:.3f}" for v in per))


if __name__ == "__main__":
    main()
