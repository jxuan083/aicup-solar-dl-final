"""Re-box the panels of the test's pseudo-colour IR frames from their recovered intensity.

The IR panel detector was trained on grayscale IR only. Rendered through INFERNO -- as 200
of the 696 test IR frames are -- the same 265 held-out train frames drop from panel F1 0.867
to 0.668; inverting the colormap back to intensity recovers it. Every panel box and every
hotspot candidate in those frames was produced on the colour image, and they are all wide
frames, the panel-densest kind.

This changes one thing: the panel geometry of pseudo-colour IR frames.
  1. invert INFERNO to intensity and re-run the deployed detector the validated way
     (full frame, imgsz 960, polygon NMS)
  2. post-process as the deployed submission was: dedupe (t_iou 0.75, t_contain 0.9) and
     edge refinement (w 0.04, penalty 0.05, rotation, black mask), on the recovered image
  3. carry each existing hotspot over to the new box it overlaps most (IoU >= min_iou),
     keeping its reason sentence verbatim -- the hotspot decisions are not re-made here
Grayscale IR frames and every EO frame are left byte-identical.

Generalised 2026-11-30 (--modality, --frames, --imgsz): a 265-frame val sweep of inference
settings (scripts/panel_settings_sweep.py) found imgsz 1600 lifts wide-frame panel F1 after
post-processing (IR 0.926 -> 0.935, EO 0.940 -> 0.946) and hurts close-ups, so wide frames
(> --min-panels boxes) can be re-boxed at 1600 while close/mid frames stay as they are.
Every defect label (hotspot or crack) is carried over the same way.
"""
import argparse
import importlib.util
import json
import sys
from pathlib import Path

import cv2
import numpy as np
from shapely.geometry import Polygon

P = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(P / "src"))
sys.path.insert(0, str(P / "scripts"))  # edge_refine imports geom_postprocess by name
from ir_contrast import invert_inferno, is_pseudocolor


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def poly(points):
    p = Polygon([tuple(x) for x in points])
    return p if p.is_valid else p.buffer(0)


def iou(a, b):
    inter = a.intersection(b).area
    return inter / (a.area + b.area - inter) if inter > 0 else 0.0


def boxes_at(model, image, key, imgsz, device, gp, er, dedupe_cfg, edge_cfg):
    """The deployed panel recipe at one inference size: full frame, polygon NMS, dedupe, edge refine."""
    from localization_ablation import localization_source_arms, object_from_contour
    h, w = image.shape[:2]
    r = model.predict(image, device=device, imgsz=imgsz, conf=.25, iou=.7, max_det=500,
                      retina_masks=True, verbose=False)[0]
    objs = []
    for contour in (r.masks.xy if r.masks is not None else []):
        o = object_from_contour(np.asarray(contour, np.float32), w, h)
        if o is not None:
            objs.append(o)
    boxes = [{"label": "solar_panel", "points": o["points"]}
             for o in localization_source_arms(objs, [])["full_plus_tiles"]]
    boxes = gp.postprocess({key: boxes}, dedupe_cfg)[0][key]
    boxes = er.refine_objects(boxes, image, edge_cfg)[0]
    return [{"label": "solar_panel", "points": np.asarray(b["points"], float).tolist()} for b in boxes]


def canonical(q):
    """Corners ordered counter-clockwise starting from the one nearest the origin."""
    centre = q.mean(axis=0)
    q = q[np.argsort(np.arctan2(*(q - centre).T[::-1]))]
    start = int(np.argmin((q ** 2).sum(axis=1)))
    return np.roll(q, -start, axis=0)


def fuse(primary, other, threshold=0.3):
    """Corner-mean every primary box with its greedy one-to-one match (IoU >= threshold) among
    the other size's boxes; unmatched primary boxes are kept as they are (scripts/panel_fuse.py).
    On the 265-frame val wide frames, 1600 fused with 1408 beat 1600 alone (IR 0.9346 -> 0.9362,
    EO 0.9463 -> 0.9484)."""
    qa = [np.asarray(o["points"], float) for o in primary]
    qb = [np.asarray(o["points"], float) for o in other]
    pa, pb = [poly(q) for q in qa], [poly(q) for q in qb]
    scored = sorted(((iou(x, y), i, j) for i, x in enumerate(pa) for j, y in enumerate(pb)), reverse=True)
    used_a, used_b, out = set(), set(), list(primary)
    for value, i, j in scored:
        if value < threshold or i in used_a or j in used_b:
            continue
        used_a.add(i); used_b.add(j)
        a, b = canonical(qa[i]), canonical(qb[j])
        k = min((np.abs(np.roll(b, -k, axis=0) - a).sum(), k) for k in range(4))[1]
        out[i] = {"label": "solar_panel", "points": ((a + np.roll(b, -k, axis=0)) / 2).tolist()}
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--base", type=Path, required=True)
    ap.add_argument("--modality", default="IR", choices=("IR", "EO"))
    ap.add_argument("--frames", default="pseudo", choices=("pseudo", "wide"),
                    help="pseudo: IR pseudo-colour frames; wide: frames with > --min-panels boxes")
    ap.add_argument("--min-panels", type=int, default=30)
    ap.add_argument("--imgsz", type=int, default=960)
    ap.add_argument("--fuse-imgsz", type=int, default=0, help="also box at this size and corner-mean matches")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--min-iou", type=float, default=0.3)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--device", default="cpu")
    args = ap.parse_args()

    from ultralytics import YOLO
    gp = load("geom_postprocess", P / "scripts/geom_postprocess.py")
    er = load("edge_refine", P / "scripts/edge_refine.py")
    dedupe_cfg = gp.Config(rectify=False, split=False, dedupe=True, t_iou=.75, t_contain=.9)
    edge_cfg = er.Config(w=.04, penalty=.05, rotation=True, black=True)
    model = YOLO(str(P / f"outputs/full-loc-{args.modality.lower()}-1022/last.pt"))
    images = P / f"9_30_test_set/test/{args.modality}/image"

    submission = json.loads(args.base.read_text())
    keys = [k for k in sorted(submission) if f"/{args.modality}/" in k]
    done = old_panels = new_panels = carried = lost = 0
    for key in keys:
        image = cv2.imread(str(images / Path(key).name))
        if image is None:
            continue
        pseudo = args.modality == "IR" and is_pseudocolor(image)
        if args.frames == "pseudo" and not pseudo:
            continue
        if args.frames == "wide" and len(submission[key]) <= args.min_panels:
            continue
        recovered = np.repeat(invert_inferno(image)[:, :, None], 3, axis=2) if pseudo else image
        boxes = boxes_at(model, recovered, key, args.imgsz, args.device, gp, er, dedupe_cfg, edge_cfg)
        if args.fuse_imgsz:
            other = boxes_at(model, recovered, key, args.fuse_imgsz, args.device, gp, er, dedupe_cfg, edge_cfg)
            boxes = fuse(boxes, other)

        new_polys = [poly(b["points"]) for b in boxes]
        for old in submission[key]:
            if old.get("label") == "solar_panel":
                continue
            q = poly(old["points"])
            best = max(((iou(q, p), j) for j, p in enumerate(new_polys)), default=(0.0, None))
            if best[1] is not None and best[0] >= args.min_iou and boxes[best[1]]["label"] == "solar_panel":
                boxes[best[1]] = {"label": old["label"], "points": boxes[best[1]]["points"],
                                  "reason": old["reason"]}
                carried += 1
            else:
                lost += 1
        old_panels += len(submission[key])
        new_panels += len(boxes)
        submission[key] = boxes
        done += 1
        if args.limit and done >= args.limit:
            break
        if done % 25 == 0:
            print(f"  {done} 張完成", flush=True)

    print(f"重新框面板的影像 {done} 張：框數 {old_panels} → {new_panels}")
    print(f"缺陷框轉移到新框 {carried} 個，找不到對應（IoU < {args.min_iou}）{lost} 個")
    args.out.write_text(json.dumps(submission, ensure_ascii=False))
    print("wrote", args.out.name)


if __name__ == "__main__":
    main()
