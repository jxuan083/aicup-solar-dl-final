"""Do the panel detector's inference settings (module 1) leave panel F1 on the table?

Panel boxes are a third of F1_TIoU on their own and every defect rides on one. The test boxes
come from the deployed detector at imgsz 960, conf 0.25, NMS iou 0.7, then dedupe and edge
refinement. None of those inference settings was ever swept. This scores each setting on the
265 train frames the detector never trained on (its own val split), through the same
post-processing as the deployed boxes (rebox_pseudo.py), with the official soft TIoU for the
solar_panel class, split by camera distance. (augment=True was tried: the seg model returns
identical boxes, so test-time augmentation is not in the sweep.)
"""
import argparse
import importlib.util
import json
import sys
from pathlib import Path

import cv2
import numpy as np

P = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(P / "src"))
sys.path.insert(0, str(P / "scripts"))  # edge_refine imports geom_postprocess by name

SETTINGS = {
    "base960":   dict(imgsz=960, conf=.25, iou=.7, augment=False),
    "s1280":     dict(imgsz=1280, conf=.25, iou=.7, augment=False),
    "s1408":     dict(imgsz=1408, conf=.25, iou=.7, augment=False),
    "s1600":     dict(imgsz=1600, conf=.25, iou=.7, augment=False),
    "s1088":     dict(imgsz=1088, conf=.25, iou=.7, augment=False),
    "conf15":    dict(imgsz=960, conf=.15, iou=.7, augment=False),
    "conf40":    dict(imgsz=960, conf=.40, iou=.7, augment=False),
    "iou50":     dict(imgsz=960, conf=.25, iou=.5, augment=False),
}


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def distance(n):
    return "near" if n <= 10 else ("mid" if n <= 30 else "wide")


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--modality", default="IR", choices=("IR", "EO"))
    ap.add_argument("--settings", default=",".join(SETTINGS))
    ap.add_argument("--device", default="mps")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--out", type=Path, default=None, help="json dump of per-setting predictions")
    args = ap.parse_args()
    names = args.settings.split(",")

    from ultralytics import YOLO
    from localization_ablation import localization_source_arms, object_from_contour
    ae = load("aicup_eval", P / "outputs/github-research-1109/aicup_eval.py")
    gp = load("geom_postprocess", P / "scripts/geom_postprocess.py")
    er = load("edge_refine", P / "scripts/edge_refine.py")
    dedupe_cfg = gp.Config(rectify=False, split=False, dedupe=True, t_iou=.75, t_contain=.9)
    edge_cfg = er.Config(w=.04, penalty=.05, rotation=True, black=True)
    model = YOLO(str(P / f"outputs/full-loc-{args.modality.lower()}-1022/last.pt"))

    split = json.loads((P / "data/split.json").read_text())["split"]
    ids = sorted(k for k, v in split.items() if v == "val")
    if args.limit:
        ids = ids[:args.limit]

    preds, raw, gts, dist_of = {n: {} for n in names}, {n: {} for n in names}, {}, {}
    for c, stem in enumerate(ids, 1):
        image = cv2.imread(str(P / f"9_16_train_set/train/{args.modality}/image/{stem}.jpg"))
        shapes = json.loads((P / f"9_16_train_set/train/{args.modality}/label/{stem}.json").read_text())["shapes"]
        key = f"train/{args.modality}/image/{stem}.jpg"
        gts[key] = shapes
        dist_of[key] = distance(sum(1 for s in shapes if s.get("label") == "solar_panel"))
        h, w = image.shape[:2]
        for name in names:
            r = model.predict(image, device=args.device, max_det=500, retina_masks=True,
                              verbose=False, **SETTINGS[name])[0]
            objs = []
            for contour in (r.masks.xy if r.masks is not None else []):
                o = object_from_contour(np.asarray(contour, np.float32), w, h)
                if o is not None:
                    objs.append(o)
            boxes = [{"label": "solar_panel", "points": o["points"]}
                     for o in localization_source_arms(objs, [])["full_plus_tiles"]]
            raw[name][key] = [dict(b) for b in boxes]
            boxes = gp.postprocess({key: boxes}, dedupe_cfg)[0][key]
            boxes = er.refine_objects(boxes, image, edge_cfg)[0]
            preds[name][key] = [{"label": "solar_panel", "points": np.asarray(b["points"], float).tolist()}
                                for b in boxes]
        if c % 25 == 0:
            print(f"  {c}/{len(ids)}", flush=True)

    print(f"\n===== {args.modality} 面板框推論設定，{len(ids)} 張驗證圖，官方面板分數 =====")
    print(f"{'設定':12s} {'階段':6s} {'全部':>8} {'近景':>8} {'中景':>8} {'遠景':>8}")
    for name in names:
        for stage, src in (("原始", raw), ("後處理", preds)):
            row = []
            for sub in (None, "near", "mid", "wide"):
                keys = [k for k in gts if sub is None or dist_of[k] == sub]
                if not keys:
                    row.append(float("nan"))
                    continue
                _, per = ae.score_tiou({k: gts[k] for k in keys}, {k: src[name][k] for k in keys}, keys)
                row.append(per["solar_panel"]["F1"])
            print(f"{name:12s} {stage:6s} " + " ".join(f"{v:>8.4f}" for v in row), flush=True)
    if args.out:
        args.out.write_text(json.dumps(preds))


if __name__ == "__main__":
    main()
