"""Module 1 (panel boxes) under the same 4 scene-held-out folds, with its post-processing.

Compares, on each fold's held-out images and with the official soft TIoU for the
solar_panel class:

  deployed   the detector used for every submission, trained on 781 of the 1046 train
             images -- so on most of these images it is scoring frames it was trained on
  per-fold   the same recipe retrained per fold without that fold's images: the honest
             number, and the one to set beside the official panel score (0.85597)
  + dedupe   duplicate-box removal on top of per-fold (t_iou 0.75, t_contain 0.9, the
             recorded best)
  + edge     edge-gradient refinement on top of that (recorded best configuration)

The gap between `deployed` and `per-fold` is the in-sample optimism the old panel numbers
carried.
"""
import argparse
import importlib.util
import json
import sys
from pathlib import Path

import cv2
import numpy as np

P = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(P / "scripts"))


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def panel_f1(ae, gt, pred):
    _, per = ae.score_tiou(gt, pred, list(gt))
    return per.get("solar_panel", {}).get("F1", 0.0)


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--modality", required=True, choices=("EO", "IR"))
    ap.add_argument("--perfold", type=Path, required=True,
                    help="directory with f0..f3/val_candidates.json from m1_kfold")
    ap.add_argument("--deployed", type=Path, required=True,
                    help="deployed-detector candidates for all train images")
    args = ap.parse_args()

    ae = load("aicup_eval", P / "outputs/github-research-1109/aicup_eval.py")
    gp = load("geom_postprocess", P / "scripts/geom_postprocess.py")
    er = load("edge_refine", P / "scripts/edge_refine.py")
    deployed = json.loads(args.deployed.read_text())

    print(f"\n===== 模組一 面板框（{args.modality}）官方面板分數 =====")
    print(f"{'折':>4} {'影像':>5} {'原偵測模型':>10} {'每折重訓':>10} {'+去重複':>9} {'+邊緣精修':>10}")
    cols = {c: [] for c in ("dep", "fold", "dedupe", "edge")}
    for k in range(4):
        path = args.perfold / f"f{k}" / "val_candidates.json"
        if not path.exists():
            print(f"{k:>4}  （尚未完成）")
            continue
        fold = json.loads(path.read_text())
        gt = {key: json.loads((P / f"9_16_train_set/train/{args.modality}/label/{Path(key).stem}.json")
                              .read_text())["shapes"] for key in fold}
        dep = {key: deployed.get(key, []) for key in fold}
        # Dedupe only, as recorded on 11/12: rectify and split gave nothing.
        dd, _ = gp.postprocess(fold, gp.Config(rectify=False, split=False, dedupe=True,
                                               t_iou=.75, t_contain=.9))
        edge_cfg = er.Config(w=.04, penalty=.05, rotation=True, black=True)
        refined = {}
        for key, objects in dd.items():
            image = cv2.imread(str(P / f"9_16_train_set/train/{args.modality}/image/{Path(key).name}"))
            # refine_objects returns (objects, change counts), like geom_postprocess.postprocess.
            refined[key] = er.refine_objects(objects, image, edge_cfg)[0] if image is not None else objects
        row = {"dep": panel_f1(ae, gt, dep), "fold": panel_f1(ae, gt, fold),
               "dedupe": panel_f1(ae, gt, dd), "edge": panel_f1(ae, gt, refined)}
        for c, v in row.items():
            cols[c].append(v)
        print(f"{k:>4} {len(fold):>5} {row['dep']:>10.4f} {row['fold']:>10.4f} "
              f"{row['dedupe']:>9.4f} {row['edge']:>10.4f}")
    if cols["fold"]:
        print(f"{'平均':>4} {'':>5} {np.mean(cols['dep']):>10.4f} {np.mean(cols['fold']):>10.4f} "
              f"{np.mean(cols['dedupe']):>9.4f} {np.mean(cols['edge']):>10.4f}")
        print("官方面板分數（兩種影像合計）: 0.85597")


if __name__ == "__main__":
    main()
