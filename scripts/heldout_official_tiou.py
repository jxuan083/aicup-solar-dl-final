"""Score a held-out ranking with the OFFICIAL metric, to compare against the leaderboard.

P@k said the held-out ranker is near-perfect (0.949 at the true hotspot count) while the
official hotspot TIoU is 0.48201. Those two numbers are not comparable: P@k asks "is this
box a defect", the official metric asks "how much of each GT polygon did you cover, minus
spill". This sweeps the submitted-box budget on the 196 held-out images and reports the
official per-class TIoU, so the in-domain number sits on the same scale as the 0.48201.

If the in-domain official TIoU is also ~0.5, the ranking was never the bottleneck and P@k
was the wrong instrument. If it is high, the loss really is train->test transfer -- but
measurement showed the INFERNO colormap costs only 0.037, so it would have to be something
else about the test frames.
"""
import argparse
import importlib.util
import json
from pathlib import Path

import numpy as np

P = Path(__file__).resolve().parent.parent
REASON = {"hotspot": "推測旁路二極體發生異常，導致該區電池串被迫旁通而發熱。", "crack": "表層結構出現破裂，模組完整性受損。"}


def official():
    spec = importlib.util.spec_from_file_location(
        "aicup_eval", P / "outputs/github-research-1109/aicup_eval.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def load_scores(path):
    d = np.load(path, allow_pickle=True)
    s = np.asarray(d["scores"], float)
    s = s.max(axis=1) if s.ndim > 1 else s
    return s, [(str(f), int(i)) for f, i in zip(d["file_ids"], d["indices"])]


def build(candidates, keys, scores, k, defect):
    """Label the top-k scored candidates as `defect`, everything else solar_panel."""
    top = {keys[j] for j in np.argsort(-scores)[:k]}
    pred = {}
    for key, objects in candidates.items():
        stem = Path(key).stem
        out = []
        for i, obj in enumerate(objects):
            if (stem, i) in top:
                out.append({"label": defect, "points": obj["points"], "reason": REASON[defect]})
            else:
                out.append({"label": "solar_panel", "points": obj["points"]})
        pred[key] = out
    return pred


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--modality", default="IR")
    ap.add_argument("--defect", default="hotspot")
    ap.add_argument("--scores", type=Path, required=True)
    ap.add_argument("--candidates", type=Path, required=True)
    ap.add_argument("--budgets", type=int, nargs="*", default=[100, 137, 200, 300, 500])
    args = ap.parse_args()

    ae = official()
    candidates = {k: v for k, v in json.loads(args.candidates.read_text()).items() if v}
    scores, keys = load_scores(args.scores)

    gt = {}
    for key in candidates:
        stem = Path(key).stem
        label = P / f"9_16_train_set/train/{args.modality}/label/{stem}.json"
        gt[key] = json.loads(label.read_text())["shapes"]
    n_gt = sum(1 for s in gt.values() for x in s if x.get("label") == args.defect)
    print(f"影像 {len(gt)}  候選 {len(scores)}  真實 {args.defect} {n_gt}")

    print(f"\n{'預測框數':>8} {args.defect+' TIoU':>14} {'R':>7} {'P':>7} {'panel TIoU':>11}")
    for k in sorted(set(args.budgets) | {n_gt}):
        if k > len(scores):
            continue
        pred = build(candidates, keys, scores, k, args.defect)
        _, per = ae.score_tiou(gt, pred, list(gt))
        d, pan = per.get(args.defect, {}), per.get("solar_panel", {})
        print(f"{k:>8} {d.get('F1', 0):>14.5f} {d.get('R', 0):>7.4f} {d.get('P', 0):>7.4f}"
              f" {pan.get('F1', 0):>11.5f}")


if __name__ == "__main__":
    main()
