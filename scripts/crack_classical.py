"""Classical crackiness score for EO panel candidates (no deep features).

Rationale: cracks are thin, irregular dark lines inside a panel; the panel's own
busbars and cell edges are regular near-horizontal/near-vertical lines. Black-hat
morphology lifts all thin dark structures; subtracting the long axis-aligned grid
leaves the irregular residual that cracks produce. The box score is the strength of
that residual. Pure OpenCV, orthogonal to the C-RADIO backbone classifier.
"""
import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from defect_linear_probe import rectify


def crackiness(gray):
    g = gray.astype(np.float32)
    panel = gray.max() if gray.ndim == 2 else gray
    mask = gray >= 12  # drop the pure-black artifact outside the panel
    if mask.sum() < 50:
        return 0.0
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
    bh = cv2.morphologyEx(gray, cv2.MORPH_BLACKHAT, k).astype(np.float32)
    # Regular grid = long axis-aligned dark lines; isolate and remove them.
    hor = cv2.morphologyEx(bh, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (31, 1)))
    ver = cv2.morphologyEx(bh, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (1, 31)))
    residual = np.clip(bh - np.maximum(hor, ver), 0, None)
    residual[~mask] = 0
    vals = residual[mask]
    if vals.size == 0:
        return 0.0
    thr = max(np.percentile(vals, 99.0), 8.0)
    strong = residual > thr
    # score = strength x spatial extent of the strongest irregular residual lines
    q = float(np.percentile(vals, 99.8))
    density = float(strong.sum()) / float(mask.sum())
    return q * (density ** 0.5)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--candidates', type=Path, required=True)
    ap.add_argument('--image-dir', type=Path, required=True)
    ap.add_argument('--out', type=Path, required=True)
    ap.add_argument('--size', default='192x384')
    args = ap.parse_args()
    w, h = map(int, args.size.lower().split('x'))
    cand = json.loads(args.candidates.read_text(encoding='utf-8-sig'))
    fids, idxs, scores = [], [], []
    cache = {}
    for key in sorted(cand):
        stem = Path(key).stem
        if stem not in cache:
            img = cv2.imread(str(args.image_dir / f'{stem}.jpg'))
            if img is None:
                raise FileNotFoundError(args.image_dir / f'{stem}.jpg')
            cache = {stem: img}
        img = cache[stem]
        for i, o in enumerate(cand[key]):
            pts = np.asarray(o['points'], np.float32)
            try:
                crop = rectify(img, pts, size=(w, h))
                gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
                s = crackiness(gray)
            except Exception:
                s = 0.0
            fids.append(stem); idxs.append(i); scores.append(s)
    args.out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.out / 'scores.npz', scores=np.asarray(scores, np.float32),
                        file_ids=np.asarray(fids), indices=np.asarray(idxs, np.int64))
    print('DONE', len(scores), 'nonzero', int((np.asarray(scores) > 0).sum()), flush=True)


if __name__ == '__main__':
    main()
