"""One table per experiment: every fold, the mean, the official score, split by image type.

Every experiment in this project is now validated the same way: 4 folds that each hold out
whole scene groups (so no scene is ever scored by a model that saw it), scored with the
official soft TIoU, and compared with what the leaderboard said.

Three budgets are reported, because the budget turned out to matter more than the model:

  rate      the deployed share of candidates (hotspot 809/33377, crack 125/37054) -- the
            number to set beside the official score, since that is what was submitted
  true      exactly as many boxes as the fold has GT -- what a perfectly calibrated budget
            would get, i.e. how good the ranking itself is
  best      the best point of a sweep -- the ceiling of budget tuning on this fold

Image type is the candidate count of the frame (close-up frames hold a few large panels,
wide frames dozens of small ones), the axis along which train and test turned out to differ.
"""
import argparse
import importlib.util
import json
from pathlib import Path

import numpy as np

P = Path(__file__).resolve().parent.parent
REASON = {"hotspot": "推測旁路二極體發生異常，導致該區電池串被迫旁通而發熱。", "crack": "表層結構出現破裂，模組完整性受損。"}
RATE = {"hotspot": 809 / 33377, "crack": 125 / 37054}
OFFICIAL = {"hotspot": 0.48201, "crack": 0.58833}
TYPES = ((0, 10, "≤10 框"), (11, 30, "11–30 框"), (31, 10**6, ">30 框"))


def official():
    spec = importlib.util.spec_from_file_location(
        "aicup_eval", P / "outputs/github-research-1109/aicup_eval.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def type_of(n):
    for lo, hi, name in TYPES:
        if lo <= n <= hi:
            return name
    return "?"


def predict(candidates, keys, scores, k, defect):
    top = {keys[j] for j in np.argsort(-scores)[:k]}
    out = {}
    for key, objects in candidates.items():
        stem = Path(key).stem
        out[key] = [{"label": defect, "points": o["points"], "reason": REASON[defect]}
                    if (stem, i) in top else {"label": "solar_panel", "points": o["points"]}
                    for i, o in enumerate(objects)]
    return out


def tiou(ae, gt, pred, keys, defect):
    _, per = ae.score_tiou(gt, pred, keys)
    return per.get(defect, {}).get("F1", 0.0), per.get("solar_panel", {}).get("F1", 0.0)


def fold_result(ae, fold_dir, modality, defect):
    scores_path = fold_dir / "model/applied/scores.npz"
    if not scores_path.exists():
        scores_path = fold_dir / "scores.npz"
    cand_path = fold_dir / "val_quad.json"
    if not scores_path.exists() or not cand_path.exists():
        return None
    candidates = {k: v for k, v in json.loads(cand_path.read_text()).items()}
    d = np.load(scores_path, allow_pickle=True)
    s = np.asarray(d["scores"], float)
    s = s.max(axis=1) if s.ndim > 1 else s
    keys = [(str(f), int(i)) for f, i in zip(d["file_ids"], d["indices"])]
    gt = {k: json.loads((P / f"9_16_train_set/train/{modality}/label/{Path(k).stem}.json")
                        .read_text())["shapes"] for k in candidates}
    n_gt = sum(1 for v in gt.values() for x in v if x.get("label") == defect)
    n_cand = len(s)
    k_rate = max(1, round(RATE[defect] * n_cand))
    res = {"n_gt": n_gt, "n_cand": n_cand, "k_rate": k_rate}
    allkeys = list(gt)
    res["rate"], res["panel"] = tiou(ae, gt, predict(candidates, keys, s, k_rate, defect),
                                     allkeys, defect)
    if n_gt:
        res["true"], _ = tiou(ae, gt, predict(candidates, keys, s, n_gt, defect), allkeys, defect)
        sweep = sorted({max(1, int(n_gt * f)) for f in (0.5, 0.75, 1.0, 1.25, 1.5, 2.0)})
        best = max(((tiou(ae, gt, predict(candidates, keys, s, k, defect), allkeys, defect)[0], k)
                    for k in sweep))
        res["best"], res["best_k"] = best
        # Per image type, scored at the true-count budget.
        pred = predict(candidates, keys, s, n_gt, defect)
        res["types"] = {}
        for _, _, name in TYPES:
            sub = [k for k in allkeys if type_of(len(candidates[k])) == name]
            g = sum(1 for k in sub for x in gt[k] if x.get("label") == defect)
            if sub and g:
                res["types"][name] = (len(sub), g, tiou(ae, gt, pred, sub, defect)[0])
    return res


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", type=Path, required=True, help="directory holding fold0..fold3")
    ap.add_argument("--modality", required=True, choices=("IR", "EO"))
    ap.add_argument("--name", default=None)
    args = ap.parse_args()
    defect = "hotspot" if args.modality == "IR" else "crack"
    ae = official()

    rows = []
    print(f"\n===== {args.name or args.run.name}（{defect}）=====")
    print(f"{'折':>4} {'GT':>5} {'候選':>6} {'依現役比例':>10} {'剛好真實數量':>12} {'最佳':>8} {'面板':>8}")
    for k in range(4):
        r = fold_result(ae, args.run / f"fold{k}", args.modality, defect)
        if r is None:
            print(f"{k:>4}  （尚未完成）")
            continue
        rows.append(r)
        true = f"{r['true']:.4f}" if r["n_gt"] else "—"
        best = f"{r['best']:.4f}" if r["n_gt"] else "—"
        print(f"{k:>4} {r['n_gt']:>5} {r['n_cand']:>6} {r['rate']:>10.4f} {true:>12} {best:>8} {r['panel']:>8.4f}")
    if not rows:
        return
    have = [r for r in rows if r["n_gt"]]
    print(f"{'平均':>4} {'':>5} {'':>6} {np.mean([r['rate'] for r in rows]):>10.4f} "
          f"{np.mean([r['true'] for r in have]):>12.4f} {np.mean([r['best'] for r in have]):>8.4f} "
          f"{np.mean([r['panel'] for r in rows]):>8.4f}")
    print(f"官方（現役 {defect}）: {OFFICIAL[defect]:.5f}   完成 {len(rows)}/4 折")

    agg = {}
    for r in have:
        for name, (n, g, v) in r.get("types", {}).items():
            agg.setdefault(name, []).append((n, g, v))
    if agg:
        print("\n依圖片類型（剛好真實數量時的分數，各折平均）:")
        for _, _, name in TYPES:
            if name in agg:
                vals = agg[name]
                print(f"  {name:10s} 影像 {sum(v[0] for v in vals):4d}  GT {sum(v[1] for v in vals):4d}  "
                      f"分數 {np.mean([v[2] for v in vals]):.4f}")


if __name__ == "__main__":
    main()
