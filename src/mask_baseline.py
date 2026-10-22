"""Model-free baseline: the organiser blacked out everything outside the GT polygons, so each connected
non-black region is one panel or several touching panels. Every region is fitted with a quadrilateral and
labelled solar_panel.

    python src/mask_baseline.py --split train   # predictions for train (to score locally)
    python src/mask_baseline.py --split test    # predictions for test (submission)
"""
import argparse
import json
import os
from multiprocessing import Pool

import cv2
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SPLIT_DIR = {"train": "9_16_train_set", "test": "9_30_test_set"}
FG_THR = 10
MIN_AREA = 30


def fit_quad(contour):
    """Fit 4 corners to a closed contour: approxPolyDP with a growing epsilon, then refine each side with a
    least-squares line through the contour points assigned to it and intersect neighbouring sides."""
    c = contour.astype(np.float32)
    peri = cv2.arcLength(c, True)
    quad = None
    for eps in np.linspace(0.005, 0.08, 40):
        a = cv2.approxPolyDP(c, eps * peri, True)
        if len(a) == 4:
            quad = a[:, 0, :].astype(np.float64); break
        if len(a) < 4:
            break
    if quad is None:
        quad = cv2.boxPoints(cv2.minAreaRect(c)).astype(np.float64)
    pts = contour.astype(np.float64)
    # 把每個輪廓點分配給最近的邊，用最小平方法重新擬合每條邊
    lines = []
    for i in range(4):
        p0, p1 = quad[i], quad[(i + 1) % 4]
        d = p1 - p0; L = np.linalg.norm(d) + 1e-9; u = d / L; n = np.array([-u[1], u[0]])
        t = (pts - p0) @ u; dist = np.abs((pts - p0) @ n)
        sel = pts[(t > 0.1 * L) & (t < 0.9 * L) & (dist < max(2.0, 0.05 * L))]
        if len(sel) >= 3:
            # Only the 2-D right singular vectors are needed; a full NxN U
            # matrix wastes quadratic work for long high-resolution edges.
            m = sel.mean(0); _, _, vt = np.linalg.svd(sel - m, full_matrices=False); u2 = vt[0]
            lines.append((m, u2))
        else:
            lines.append((p0, u))
    out = []
    for i in range(4):
        (m1, u1), (m2, u2) = lines[i - 1], lines[i]
        A = np.array([u1, -u2]).T
        if abs(np.linalg.det(A)) < 1e-6:
            out.append(quad[i]); continue
        s = np.linalg.solve(A, m2 - m1); out.append(m1 + s[0] * u1)
    out = np.array(out)
    # 近乎平行的邊求交會飛出去：修正後的角離原本的近似角太遠就退回
    max_shift = max(3.0, 0.05 * np.sqrt(cv2.contourArea(c) + 1))
    bad = ~np.isfinite(out).all(1) | (np.linalg.norm(out - quad, axis=1) > max_shift)
    out[bad] = quad[bad]
    if cv2.contourArea(out.astype(np.float32)) < 0.5 * cv2.contourArea(c):
        return quad
    return out


def predict_image(path):
    im = cv2.imread(path)
    fg = (im.max(2) > FG_THR).astype(np.uint8)
    n, lab, st, _ = cv2.connectedComponentsWithStats(fg, connectivity=4)
    objs = []
    for c in range(1, n):
        if st[c, cv2.CC_STAT_AREA] < MIN_AREA:
            continue
        m = (lab == c).astype(np.uint8)
        cs, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        cnt = max(cs, key=cv2.contourArea)[:, 0, :]
        if len(cnt) < 4:
            continue
        q = fit_quad(cnt)
        # 輪廓是像素中心；往外推半個像素，貼近原始多邊形的邊
        cen = q.mean(0); v = q - cen; q = q + 0.5 * v / (np.linalg.norm(v, axis=1, keepdims=True) + 1e-9)
        q[:, 0] = q[:, 0].clip(0, im.shape[1]); q[:, 1] = q[:, 1].clip(0, im.shape[0])
        objs.append({"label": "solar_panel", "points": q.round(2).tolist()})
    return objs


def keys_for(split):
    base = os.path.join(ROOT, SPLIT_DIR[split], split)
    return [f"{split}/{m}/image/{f}" for m in ("EO", "IR") for f in sorted(os.listdir(os.path.join(base, m, "image"))) if f.endswith(".jpg")]


def run(split, workers=8):
    keys = keys_for(split)
    paths = [os.path.join(ROOT, SPLIT_DIR[split], k) for k in keys]
    with Pool(workers) as p:
        preds = p.map(predict_image, paths, chunksize=8)
    return dict(zip(keys, preds))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--split", default="train"); ap.add_argument("--out")
    a = ap.parse_args()
    pred = run(a.split)
    out = a.out or os.path.join(ROOT, "outputs", f"mask_baseline_{a.split}.json")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    json.dump(pred, open(out, "w"))
    print("saved", out, sum(len(v) for v in pred.values()), "objects")
