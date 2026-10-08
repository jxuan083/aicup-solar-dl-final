"""Panel polygons = YOLO-seg instances snapped to the non-black mask.

For every connected non-black region:
  * if the model finds at most one panel in it, the whole region is one panel -> fit a quad to the region;
  * otherwise each predicted instance is intersected with the region (outer edges come from the exact mask,
    the edges between touching panels come from the model) and fitted with a quad.

    python src/infer_seg.py --weights <best.pt> --split train --only-val   # score on the held-out fold
    python src/infer_seg.py --weights <best.pt> --split test
"""
import argparse
import json
import os
import sys

import cv2
import numpy as np
from ultralytics import YOLO

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from mask_baseline import FG_THR, MIN_AREA, ROOT, SPLIT_DIR, fit_quad, keys_for  # noqa: E402


def to_gray3(im):
    """Pseudocolor IR (test only) -> grayscale, so it looks like the grayscale IR the model was trained on."""
    g = cv2.cvtColor(im, cv2.COLOR_BGR2GRAY)
    return cv2.cvtColor(g, cv2.COLOR_GRAY2BGR)


def is_pseudocolor(im):
    fg = im[im.max(2) > FG_THR]
    return len(fg) > 0 and float((fg.max(1).astype(int) - fg.min(1)).mean()) > 30


def quad_from_mask(m, shape):
    cs, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not cs:
        return None
    cnt = max(cs, key=cv2.contourArea)[:, 0, :]
    if len(cnt) < 4 or cv2.contourArea(cnt) < MIN_AREA:
        return None
    q = fit_quad(cnt)
    cen = q.mean(0); v = q - cen; q = q + 0.5 * v / (np.linalg.norm(v, axis=1, keepdims=True) + 1e-9)
    q[:, 0] = q[:, 0].clip(0, shape[1]); q[:, 1] = q[:, 1].clip(0, shape[0])
    return q


def predict_image(model, path, imgsz, conf):
    im = cv2.imread(path)
    inp = to_gray3(im) if ("/IR/" in path and is_pseudocolor(im)) else im
    r = model.predict(inp, imgsz=imgsz, conf=conf, retina_masks=True, max_det=300, verbose=False)[0]
    inst = r.masks.data.cpu().numpy().astype(bool) if r.masks is not None else np.zeros((0,) + im.shape[:2], bool)
    fg = (im.max(2) > FG_THR).astype(np.uint8)
    n, lab, st, _ = cv2.connectedComponentsWithStats(fg, connectivity=4)
    # 每個 instance 歸給它重疊最多的連通塊
    owner = {}
    for i, m in enumerate(inst):
        ids, cnt = np.unique(lab[m], return_counts=True)
        keep = ids > 0
        if keep.any():
            owner.setdefault(int(ids[keep][cnt[keep].argmax()]), []).append(i)
    objs = []
    for c in range(1, n):
        if st[c, cv2.CC_STAT_AREA] < MIN_AREA:
            continue
        region = lab == c
        mine = owner.get(c, [])
        if len(mine) <= 1:
            qs = [quad_from_mask(region.astype(np.uint8), im.shape)]
        else:
            qs = [quad_from_mask((inst[i] & region).astype(np.uint8), im.shape) for i in mine]
        objs += [{"label": "solar_panel", "points": q.round(2).tolist()} for q in qs if q is not None]
    return objs


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", required=True); ap.add_argument("--split", default="train")
    ap.add_argument("--only-val", action="store_true"); ap.add_argument("--imgsz", type=int, default=1024)
    ap.add_argument("--conf", type=float, default=0.25); ap.add_argument("--out")
    a = ap.parse_args()
    keys = keys_for(a.split)
    if a.only_val:
        sp = json.load(open(os.path.join(ROOT, "data/split.json")))["split"]
        keys = [k for k in keys if sp[os.path.basename(k)[:-4]] == "val"]
    model = YOLO(a.weights)
    pred = {}
    for i, k in enumerate(keys):
        pred[k] = predict_image(model, os.path.join(ROOT, SPLIT_DIR[a.split], k), a.imgsz, a.conf)
        if i % 100 == 0: print(i, len(keys), flush=True)
    out = a.out or os.path.join(ROOT, "outputs", f"seg_{a.split}{'_val' if a.only_val else ''}.json")
    json.dump(pred, open(out, "w")); print("saved", out)
