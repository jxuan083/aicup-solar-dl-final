"""How far a ranking sits from the oracle, on the same candidate boxes.

The oracle ceiling (scripts/oracle_ceiling.py) says the boxes are fine -- hotspot F1
0.887 and crack 0.972 are available on the exact candidates we submit -- so the loss is
in which boxes get picked. This labels every candidate by the oracle rule and asks, at
each budget k, how many of the top-k are actually defects.

Reading the two numbers together diagnoses the failure:
  P@k high                  -> ranking works, the loss is budget/calibration
  P@k low but AUC high      -> the signal is in the tail, not the head: panel-level
                               features dilute a small blob, so the fix is to crop the
                               candidate itself before embedding
  AUC == 1.0                -> the model saw these labels; the measurement is void

That last case is not hypothetical. `outputs/submission-1109/IR_val/scores.npz` scores
AUC 1.0000 / P@144 0.986 because the val ids are `train_XXXX` and the file came from a
`--deploy 1` model trained on ALL train ids. Every local measurement taken on val before
2026-11-22 has that defect. Only scores from a model whose split held these images out
mean anything here, which is what `--scores` plus a fold's `--candidates` provides.
"""
import argparse
import json
from pathlib import Path

import numpy as np
from shapely.geometry import Polygon

P = Path(__file__).resolve().parent.parent
DEFECT = {"IR": "hotspot", "EO": "crack"}


def poly(points):
    p = Polygon([tuple(x) for x in points])
    return p if p.is_valid else p.buffer(0)


def oracle(candidates, modality, defect):
    """{(stem, index): is_defect}, by which GT owns most of the candidate's area.

    Mirrors how the official scorer pairs boxes, so this is the best honest labelling
    of these exact candidates rather than an IoU threshold picked by hand.
    """
    out = {}
    for key, objects in candidates.items():
        stem = Path(key).stem
        label = P / f"9_16_train_set/train/{modality}/label/{stem}.json"
        shapes = json.loads(label.read_text())["shapes"]
        defects = [poly(s["points"]) for s in shapes if s.get("label") == defect]
        panels = [poly(s["points"]) for s in shapes if s.get("label") == "solar_panel"]
        for i, obj in enumerate(objects):
            q = poly(obj["points"])
            if q.area <= 0:
                out[(stem, i)] = False
                continue
            d = max((q.intersection(g).area for g in defects), default=0.0)
            n = max((q.intersection(g).area for g in panels), default=0.0)
            out[(stem, i)] = d > n
    return out


def auc(y, s):
    """Rank-based AUC: the chance a random positive outranks a random negative."""
    r = np.argsort(np.argsort(s)) + 1
    npos, nneg = int(y.sum()), int((~y).sum())
    if not npos or not nneg:
        return float("nan")
    return (r[y].sum() - npos * (npos + 1) / 2) / (npos * nneg)


def load(scores_npz):
    """Scores with their (file_id, index) keys. Any per-view axis collapses by max."""
    d = np.load(scores_npz, allow_pickle=True)
    s = np.asarray(d["scores"], float)
    s = s.max(axis=1) if s.ndim > 1 else s
    keys = [(str(f), int(i)) for f, i in zip(d["file_ids"], d["indices"])]
    return s, keys


def run(modality, scores_npz, candidates_json, budgets):
    defect = DEFECT[modality]
    candidates = {k: v for k, v in json.loads(Path(candidates_json).read_text()).items() if v}
    lab = oracle(candidates, modality, defect)
    s, keys = load(scores_npz)

    # Score rows outside the candidate file are not part of this measurement.
    inside = [j for j, k in enumerate(keys) if k in lab]
    if len(inside) != len(keys):
        print(f"  忽略 {len(keys)-len(inside)} 列不在候選檔內的分數")
    s = s[inside]
    y = np.array([lab[keys[j]] for j in inside])

    npos = int(y.sum())
    print(f"\n===== {modality} / {defect} =====")
    print(f"影像 {len(candidates)}  候選 {len(y)}  真實正例 {npos} "
          f"({npos/max(1,len(y))*100:.2f}%)  AUC {auc(y, s):.4f}")
    if auc(y, s) > 0.999:
        print("  AUC 幾乎是 1.0 -- 這個模型很可能看過這些標籤，數字不可信")
    order = np.argsort(-s)
    print(f"{'k':>6} {'命中':>5} {'P@k':>7} {'R@k':>7}  {'隨機 P@k':>8}")
    for k in sorted({*budgets, npos}):
        if not k or k > len(y):
            continue
        hit = int(y[order[:k]].sum())
        print(f"{k:>6} {hit:>5} {hit/k:>7.3f} {hit/max(1,npos):>7.3f}  {npos/len(y):>8.3f}")


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--modality", default="IR", choices=sorted(DEFECT))
    ap.add_argument("--scores", type=Path, required=True,
                    help="applied/scores.npz from a model that held these images out")
    ap.add_argument("--candidates", type=Path, required=True,
                    help="the candidate file those scores were produced on")
    ap.add_argument("--budgets", type=int, nargs="*",
                    default=[50, 100, 150, 250, 500, 1000, 2000])
    args = ap.parse_args()
    run(args.modality, args.scores, args.candidates, args.budgets)


if __name__ == "__main__":
    main()
