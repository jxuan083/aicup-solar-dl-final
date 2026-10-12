"""Render frozen validation predictions with identical solid polygon strokes.

Cases illustrate gains, regressions, and density differences, not a random
performance estimate. No inference, fitting, or threshold selection here.
"""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--results", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    arms = ["A_full640_quad", "B_tile320_quad", "C_geometry_recovery",
            "D_tile320_geometry_recovery", "B_tile256_quad"]
    predictions = {arm: read(args.results/f"{arm}.json") for arm in arms}
    diagnostics = {arm: read(args.results/f"{arm}_diagnostics.json")["images"] for arm in arms}
    a = diagnostics[arms[0]]
    keys = sorted(a)
    selection = {}

    def add(key, reason):
        selection.setdefault(key, []).append(reason)

    fixed = "train/IR/image/train_0005.jpg"
    if fixed in a:
        add(fixed, "Fixed previously discussed train_0005 held-out example")
    add(max(keys, key=lambda k: diagnostics[arms[3]][k]["tiou"]-a[k]["tiou"]), "Largest D-versus-A gain")
    add(min(keys, key=lambda k: diagnostics[arms[3]][k]["tiou"]-a[k]["tiou"]), "Largest D-versus-A regression")
    add(max(keys, key=lambda k: diagnostics[arms[2]][k]["tiou"]-a[k]["tiou"]), "Largest geometry-recovery gain")
    dense = [k for k in keys if a[k]["density"] == "dense_50plus"]
    if dense:
        add(min(dense, key=lambda k: a[k]["tiou"]), "Lowest A score among dense images")
    sparse = [k for k in keys if a[k]["density"] == "sparse_under20"]
    if sparse:
        add(min(sparse, key=lambda k: diagnostics[arms[1]][k]["tiou"]-a[k]["tiou"]), "Largest B-versus-A regression among sparse images")
    exported = []
    color = (255, 190, 70)  # BGR; identical GT / prediction stroke.
    for key, reasons in selection.items():
        file_id = Path(key).stem
        root = Path("9_16_train_set/train/IR")
        image = cv2.imread(str(root/"image"/Path(key).name))
        if image is None:
            raise FileNotFoundError(key)
        gt = read(root/"label"/f"{file_id}.json")["shapes"]
        caption_height, footer_height = 60, 32
        height, width = image.shape[:2]
        panels = []
        display = [("GT: all labels collapsed to panel", gt, None)]
        display.extend((arm, predictions[arm][key], diagnostics[arm][key]) for arm in arms)
        for title, objects, metrics in display:
            canvas = np.full((height+caption_height+footer_height, width, 3), 22, np.uint8)
            canvas[caption_height:caption_height+height] = image
            cv2.putText(canvas, file_id+f"  scene {a[key]['scene']}", (10, 22), cv2.FONT_HERSHEY_SIMPLEX, .55, (235, 235, 235), 1, cv2.LINE_AA)
            cv2.putText(canvas, title, (10, 47), cv2.FONT_HERSHEY_SIMPLEX, .52, (235, 235, 235), 1, cv2.LINE_AA)
            for obj in objects:
                points = np.rint(obj["points"]).astype(np.int32)
                points[:, 1] += caption_height
                cv2.polylines(canvas, [points], True, color, 1, cv2.LINE_AA)
            summary = f"n={len(objects)}"
            if metrics is not None:
                summary += f"  TP={metrics['tp']} FP={metrics['fp']} FN={metrics['fn']}  local TIoU={metrics['tiou']:.3f}"
            cv2.putText(canvas, summary, (10, height+caption_height+22), cv2.FONT_HERSHEY_SIMPLEX, .45, (235, 235, 235), 1, cv2.LINE_AA)
            panels.append(canvas)
        grid = np.vstack([np.hstack(panels[:3]), np.hstack(panels[3:])])
        destination = args.out/f"{file_id}.png"
        if not cv2.imwrite(str(destination), grid):
            raise RuntimeError(f"Could not write {destination}")
        exported.append({"key": key, "scene": a[key]["scene"], "selection_reasons": reasons,
                         "figure": destination.name, "n_gt": len(gt),
                         "arms": {arm: diagnostics[arm][key] for arm in arms}})
    (args.out/"manifest.json").write_text(json.dumps({
        "scope": "Illustrative held-out validation cases, selected to include gains and regressions; not an independent performance estimate",
        "style": "Same solid color, same one-pixel stroke and antialiasing for GT and prediction polygons; exact predicted vertices",
        "layout": "Top row GT/A/B320; bottom row C/D320/B256", "cases": exported}, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"cases": len(exported), "files": [c["figure"] for c in exported]}), flush=True)


if __name__ == "__main__":
    main()
