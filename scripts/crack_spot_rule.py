"""White-spot score per EO panel: per-panel contrast, grid lines removed, bright blobs left."""
import json, sys
from pathlib import Path
import cv2, numpy as np
def rectify(img, pts, long_side=192):
    rect = cv2.minAreaRect(np.asarray(pts, np.float32)); (cx, cy), (w, h), a = rect
    if w < 4 or h < 4: return None
    box = cv2.boxPoints(rect).astype(np.float32)
    W, H = (long_side, max(8, round(long_side * h / w))) if w >= h else (max(8, round(long_side * w / h)), long_side)
    src = box if w >= h else np.roll(box, 1, axis=0)
    M = cv2.getPerspectiveTransform(src, np.float32([[0, H - 1], [0, 0], [W - 1, 0], [W - 1, H - 1]]))
    return cv2.warpPerspective(img, M, (W, H))
def spot(gray):
    g = gray.astype(np.float32); m = 3; g = g[m:-m, m:-m]
    if g.size < 400: return 0.0, 0.0
    med = np.median(g); mad = np.median(np.abs(g - med)) + 1.0
    z = (g - med) / mad
    zu = np.clip(z * 16 + 128, 0, 255).astype(np.uint8)
    L = max(9, min(g.shape) // 4)
    lines = np.maximum(cv2.morphologyEx(zu, cv2.MORPH_OPEN, np.ones((1, L), np.uint8)),
                       cv2.morphologyEx(zu, cv2.MORPH_OPEN, np.ones((L, 1), np.uint8)))
    bg = np.maximum(lines, cv2.morphologyEx(zu, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))))
    s = (zu.astype(np.float32) - bg) / 16.0  # in MAD units above background
    return float(np.percentile(s, 99.9)), float((s > 6).mean() * 1000)
if __name__ == "__main__":
    P, S, run = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3]
    for k in range(4):
        cand = json.loads((S / f"kf/EO/fold{k}/val_quad.json").read_text())
        fids, idxs, s1, s2 = [], [], [], []
        for key, objs in cand.items():
            img = cv2.imread(str(P / f"9_16_train_set/train/EO/image/{Path(key).stem}.jpg"))
            lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)[:, :, 0]
            for i, o in enumerate(objs):
                c = rectify(lab, o["points"]); a, b = spot(c) if c is not None else (0.0, 0.0)
                fids.append(Path(key).stem); idxs.append(i); s1.append(a); s2.append(b)
        for name, s in (("spot_p999", s1), ("spot_area", s2)):
            D = S / f"kf/{name}/fold{k}"; D.mkdir(parents=True, exist_ok=True)
            (D / "val_quad.json").write_text(json.dumps(cand))
            np.savez(D / "scores.npz", scores=np.asarray(s, float), file_ids=np.asarray(fids), indices=np.asarray(idxs))
        print("fold", k, len(fids), flush=True)
