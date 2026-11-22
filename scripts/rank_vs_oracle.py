"""How far our hotspot ranking sits from the oracle, on the same candidate boxes.

The oracle ceiling says the boxes are fine (hotspot F1 0.887 available), so the loss
has to be in which boxes we pick. This labels every val candidate by the oracle rule
and then asks, at each budget k, how many of our top-k are actually defects.

Separating the two diagnoses the failure:
  precision@k high  -> ranking works, the loss is budget/calibration
  precision@k low but AUC high -> the signal is in the tail, not the head: panel-level
                                  features dilute a small blob, so the fix is to crop
                                  the candidate itself before embedding
"""
import json
from pathlib import Path

import numpy as np
from shapely.geometry import Polygon

P = Path("/Users/pl/Library/Mobile Documents/com~apple~CloudDocs/課業/四上/Deep Learning/Final")


def poly(points):
    p = Polygon([tuple(x) for x in points])
    return p if p.is_valid else p.buffer(0)


def oracle(modality, defect):
    """True/False per candidate, in the (file_id, index) order the score file uses."""
    cand = json.loads((P / f"outputs/submission-1109/{modality}_val_quad.json").read_text())
    cand = {k: v for k, v in cand.items() if v}
    out = {}
    for key, objects in cand.items():
        stem = Path(key).stem
        shapes = json.loads((P / f"9_16_train_set/train/{modality}/label/{stem}.json").read_text())["shapes"]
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
    return (r[y].sum() - npos * (npos + 1) / 2) / (npos * nneg)


def run(modality, defect, scores_npz):
    lab = oracle(modality, defect)
    d = np.load(P / scores_npz, allow_pickle=True)
    s = np.asarray(d["scores"], float)
    y = np.array([lab[(f, int(i))] for f, i in zip(d["file_ids"], d["indices"])])

    npos = int(y.sum())
    print(f"\n===== {modality} / {defect} =====")
    print(f"候選 {len(y)}  真實正例 {npos} ({npos/len(y)*100:.2f}%)  AUC {auc(y, s):.4f}")
    order = np.argsort(-s)
    print(f"{'k':>6} {'命中':>5} {'P@k':>7} {'R@k':>7}  隨機 P@k")
    for k in (50, 100, 144, 250, 500, 1000, 2000):
        hit = int(y[order[:k]].sum())
        print(f"{k:>6} {hit:>5} {hit/k:>7.3f} {hit/npos:>7.3f}  {npos/len(y):>7.3f}")


if __name__ == "__main__":
    run("IR", "hotspot", "outputs/submission-1109/IR_val/scores.npz")
    run("EO", "crack", "outputs/submission-1109/EO_val/scores.npz")
