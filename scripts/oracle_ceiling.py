"""Oracle ceiling: the best hotspot/crack F1 any classifier could reach on our geometry.

Twelve classifier attempts have failed to move hotspot past ~0.435 official. That is
only evidence about classifiers if a PERFECT classifier would score much higher on the
same candidate boxes. This labels each candidate by its true class -- the oracle -- and
scores it with the official soft TIoU scorer. The result splits the remaining headroom
into "classifier can still win this" versus "geometry already capped it".

Also reported: the oracle restricted to the true defect count, which separates the cost
of over-predicting from the cost of bad geometry.
"""
import importlib.util
import json
from pathlib import Path

P = Path("/Users/pl/Library/Mobile Documents/com~apple~CloudDocs/課業/四上/Deep Learning/Final")
spec = importlib.util.spec_from_file_location("ae", P/"outputs/github-research-1109/aicup_eval.py")
ae = importlib.util.module_from_spec(spec); spec.loader.exec_module(ae)
from shapely.geometry import Polygon

REASON = {"hotspot": "推測旁路二極體發生異常，導致該區電池串被迫旁通而發熱。", "crack": "表層結構出現破裂，模組完整性受損。"}


def poly(points):
    p = Polygon([tuple(x) for x in points])
    return p if p.is_valid else p.buffer(0)


def oracle_labels(candidates, gt_shapes, defect):
    """Label a candidate `defect` when a true defect GT overlaps it more than any panel GT.

    Mirrors how the scorer pairs boxes: the candidate is judged by which GT owns most of
    its area, so the oracle is the best honest labelling of these exact boxes.
    """
    defects = [poly(s["points"]) for s in gt_shapes if s.get("label") == defect]
    panels = [poly(s["points"]) for s in gt_shapes if s.get("label") == "solar_panel"]
    out = []
    for obj in candidates:
        q = poly(obj["points"])
        if q.area <= 0:
            out.append(("solar_panel", 0.0)); continue
        d = max((q.intersection(g).area for g in defects), default=0.0)
        n = max((q.intersection(g).area for g in panels), default=0.0)
        out.append(("hotspot" if defect == "hotspot" and d > n else
                    "crack" if defect == "crack" and d > n else "solar_panel",
                    d/q.area))
    return out


def build(candidates, labels, keep=None):
    """Emit predictions; `keep` caps how many defect boxes survive, highest overlap first."""
    if keep is not None:
        ranked = sorted((v, k, i) for k, rows in labels.items()
                        for i, (lab, v) in enumerate(rows) if lab != "solar_panel")
        chosen = {(k, i) for _, k, i in ranked[-keep:]} if keep else set()
    pred = {}
    for key, rows in labels.items():
        objects = []
        for i, (lab, _) in enumerate(rows):
            final = lab
            if keep is not None and lab != "solar_panel" and (key, i) not in chosen:
                final = "solar_panel"
            obj = {"label": final, "points": candidates[key][i]["points"]}
            if final != "solar_panel":
                obj["reason"] = REASON[final]
            objects.append(obj)
        pred[key] = objects
    return pred


def run(modality, defect):
    cand = json.loads((P/f"outputs/submission-1109/{modality}_val_quad.json").read_text())
    cand = {k: v for k, v in cand.items() if v}
    gt, labels = {}, {}
    for key in sorted(cand):
        stem = Path(key).stem
        shapes = json.loads((P/f"9_16_train_set/train/{modality}/label/{stem}.json").read_text())["shapes"]
        gt[key] = shapes
        labels[key] = oracle_labels(cand[key], shapes, defect)
    n_gt = sum(1 for s in gt.values() for x in s if x.get("label") == defect)
    n_oracle = sum(1 for rows in labels.values() for lab, _ in rows if lab != "solar_panel")

    print(f"\n===== {modality} / {defect} =====")
    print(f"val 影像 {len(cand)}  候選框 {sum(len(v) for v in cand.values())}  "
          f"真實 {defect} {n_gt}  oracle 標成 {defect} {n_oracle}")
    for name, keep in (("oracle 全部", None), (f"oracle 限 {n_gt} 個", n_gt), ("全判 panel", 0)):
        pred = build(cand, labels, keep)
        _, per = ae.score_tiou(gt, pred, list(gt))
        d = per.get(defect, {})
        p = per.get("solar_panel", {})
        print(f"  {name:16s} {defect} F1={d.get('F1', 0):.5f} R={d.get('R', 0):.5f} "
              f"P={d.get('P', 0):.5f} n_pred={d.get('n_pred', 0):5d} | panel F1={p.get('F1', 0):.5f}")


if __name__ == "__main__":
    run("IR", "hotspot")
    run("EO", "crack")
