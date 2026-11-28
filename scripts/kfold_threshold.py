"""Module 3 (how many boxes): a fixed share of candidates versus a score threshold, by K-fold.

The 4-fold scene-held-out validation now tracks the leaderboard -- at the deployed share of
candidates it gives hotspot 0.5130 against an official 0.48201 and crack 0.6049 against
0.58833 -- so it can decide this without spending an upload.

It also shows the budget is where the score is: with exactly as many boxes as each fold has
GT, the same rankings reach 0.76 (hotspot) and 0.92 (crack). A fixed share cannot get
there, because the share that is right depends on how many defects the fold holds, and a
dense fold gets far too few boxes. A score threshold adapts by itself: where defects are
plentiful, more candidates clear it.

For a threshold to be usable on test it has to be stable across folds -- the per-fold best
threshold is reported so that is visible, not assumed.
"""
import argparse
import importlib.util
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


def load_fold(fold_dir, modality):
    sp = fold_dir / "scores.npz"
    cp = fold_dir / "val_quad.json"
    if not sp.exists() or not cp.exists():
        return None
    candidates = json.loads(cp.read_text())
    d = np.load(sp, allow_pickle=True)
    s = np.asarray(d["scores"], float)
    s = s.max(axis=1) if s.ndim > 1 else s
    keys = [(str(f), int(i)) for f, i in zip(d["file_ids"], d["indices"])]
    gt = {k: json.loads((P / f"9_16_train_set/train/{modality}/label/{Path(k).stem}.json")
                        .read_text())["shapes"] for k in candidates}
    return candidates, keys, s, gt


def score_chosen(ae, fold, chosen, defect):
    candidates, keys, s, gt = fold
    pred = {}
    for key, objects in candidates.items():
        stem = Path(key).stem
        pred[key] = [{"label": defect, "points": o["points"], "reason": REASON[defect]}
                     if (stem, i) in chosen else {"label": "solar_panel", "points": o["points"]}
                     for i, o in enumerate(objects)]
    _, per = ae.score_tiou(gt, pred, list(gt))
    return per.get(defect, {}).get("F1", 0.0)


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", type=Path, required=True)
    ap.add_argument("--modality", required=True, choices=("IR", "EO"))
    ap.add_argument("--name", default=None)
    args = ap.parse_args()
    defect = "hotspot" if args.modality == "IR" else "crack"
    ae = official()
    folds = [load_fold(args.run / f"fold{k}", args.modality) for k in range(4)]
    folds = [f for f in folds if f is not None]

    grid = [0.5, 0.7, 0.8, 0.9, 0.95, 0.97, 0.98, 0.99, 0.995, 0.998, 0.999]
    rate_scores, table = [], {t: [] for t in grid}
    per_fold_best = []
    for f in folds:
        _, keys, s, _ = f
        k = max(1, round(RATE[defect] * len(s)))
        rate_scores.append(score_chosen(ae, f, {keys[j] for j in np.argsort(-s)[:k]}, defect))
        best = (-1, None)
        for t in grid:
            v = score_chosen(ae, f, {keys[j] for j in np.where(s >= t)[0]}, defect)
            table[t].append(v)
            best = max(best, (v, t))
        per_fold_best.append(best)

    print(f"\n===== {args.name or args.run.name}（{defect}）固定比例 vs 分數門檻，{len(folds)} 折 =====")
    print(f"{'門檻':>7} " + " ".join(f"{'折'+str(i):>7}" for i in range(len(folds))) + f" {'平均':>8}")
    for t in grid:
        print(f"{t:>7} " + " ".join(f"{v:>7.4f}" for v in table[t]) + f" {np.mean(table[t]):>8.4f}")
    print(f"{'固定比例':>7} " + " ".join(f"{v:>7.4f}" for v in rate_scores) + f" {np.mean(rate_scores):>8.4f}")
    best_t = max(grid, key=lambda t: np.mean(table[t]))
    print(f"\n單一門檻最佳: {best_t}  平均 {np.mean(table[best_t]):.4f}  "
          f"（固定比例 {np.mean(rate_scores):.4f}，差 {np.mean(table[best_t]) - np.mean(rate_scores):+.4f}）")
    print("各折自己的最佳門檻: " + ", ".join(f"折{i} {t}（{v:.4f}）" for i, (v, t) in enumerate(per_fold_best)))


if __name__ == "__main__":
    main()
