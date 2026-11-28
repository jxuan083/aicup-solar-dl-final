"""Does adjusting the image before panel detection (module 1) change how well panels are boxed?

The IR panel detector was trained on grayscale IR, but 200 of the 696 test IR frames are
rendered through an INFERNO colormap. Panel boxes are a third of F1_TIoU on their own, and
every hotspot candidate is one of them, so a detector that degrades on pseudo-colour frames
costs twice. Wide frames are already the weakest panel stratum (F1 0.864, recall 0.835).

Measured on the 265 train frames the deployed detector never trained on (its own val split),
under four inputs, with the official soft TIoU for the solar_panel class:
  gray         the frame as is (baseline)
  stretched    per-frame contrast stretch
  inferno      the frame rendered through INFERNO, as the test pseudo frames are
  recovered    that INFERNO frame inverted back to intensity, then stretched
Box generation is the validated test recipe: full frame at imgsz 960, polygon NMS.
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
from ir_contrast import invert_inferno, normalise
from eo_texture import enhance


def official():
    spec = importlib.util.spec_from_file_location(
        "aicup_eval", P / "outputs/github-research-1109/aicup_eval.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


VARIANT_SET = "pseudo"


def variants(image, modality):
    if modality == "IR":
        gray = image.max(axis=2)
        inferno = cv2.applyColorMap(gray, cv2.COLORMAP_INFERNO)
        inv = invert_inferno(inferno)
        if VARIANT_SET == "gray":
            # Gray frames only: does any adjustment beat the raw input the detector learned on?
            clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(gray)
            return {"gray": image, "gamma2": normalise(image, low_pct=10.0, high_pct=99.9, gamma=2.0),
                    "clahe": np.repeat(clahe[:, :, None], 3, axis=2)}
        return {"gray": image, "inferno": inferno,
                "inverted": np.repeat(inv[:, :, None], 3, axis=2),
                "recovered": normalise(inferno)}
    lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
    lab[:, :, 0] = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(lab[:, :, 0])
    return {"rgb": image, "texture": enhance(image), "clahe": cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)}


def distance(n):
    return "near" if n <= 10 else ("mid" if n <= 30 else "wide")


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--modality", default="IR", choices=("IR", "EO"))
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--set", default="pseudo", choices=("pseudo", "gray"))
    args = ap.parse_args()
    global VARIANT_SET
    VARIANT_SET = args.set

    from ultralytics import YOLO
    sys.path.insert(0, str(P / "src"))
    from localization_ablation import localization_source_arms, object_from_contour

    weights = P / f"outputs/full-loc-{args.modality.lower()}-1022/last.pt"
    model = YOLO(str(weights))
    split = json.loads((P / "data/split.json").read_text())["split"]
    ids = sorted(k for k, v in split.items() if v == "val")
    if args.limit:
        ids = ids[:args.limit]
    ae = official()

    preds, gts, dist_of = {}, {}, {}
    for n, stem in enumerate(ids, 1):
        image = cv2.imread(str(P / f"9_16_train_set/train/{args.modality}/image/{stem}.jpg"))
        shapes = json.loads((P / f"9_16_train_set/train/{args.modality}/label/{stem}.json").read_text())["shapes"]
        key = f"train/{args.modality}/image/{stem}.jpg"
        gts[key] = shapes
        dist_of[key] = distance(sum(1 for s in shapes if s.get("label") == "solar_panel"))
        h, w = image.shape[:2]
        for name, im in variants(image, args.modality).items():
            r = model.predict(im, device="cpu", imgsz=960, conf=.25, iou=.7, max_det=500,
                              retina_masks=True, verbose=False)[0]
            objs = []
            for contour in (r.masks.xy if r.masks is not None else []):
                o = object_from_contour(np.asarray(contour, np.float32), w, h)
                if o is not None:
                    objs.append(o)
            merged = localization_source_arms(objs, [])["full_plus_tiles"]
            preds.setdefault(name, {})[key] = [{"label": "solar_panel", "points": o["points"]} for o in merged]
        if n % 50 == 0:
            print(f"  {n}/{len(ids)}", flush=True)

    print(f"\n===== {args.modality} 面板框，{len(ids)} 張（偵測模型沒訓練過的驗證圖），官方面板分數 =====")
    names = list(preds)
    print(f"{'輸入':12s} {'全部':>8} {'近景':>8} {'中景':>8} {'遠景':>8}")
    for name in names:
        row = []
        for sub in (None, "near", "mid", "wide"):
            keys = [k for k in gts if sub is None or dist_of[k] == sub]
            if not keys:
                row.append(float("nan"))
                continue
            _, per = ae.score_tiou({k: gts[k] for k in keys}, {k: preds[name][k] for k in keys}, keys)
            row.append(per["solar_panel"]["F1"])
        print(f"{name:12s} " + " ".join(f"{v:>8.4f}" for v in row))


if __name__ == "__main__":
    main()
