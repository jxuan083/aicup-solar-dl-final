"""Panel-level "slices" in the spirit of AttributionScanner's Attribution Mosaic (data-only version):
DINOv2 features of rectified panel crops -> KMeans slices -> per-slice defect rate + representative crops.
When a defect classifier exists, swap defect rate for model error rate.

    python eda/slices.py      # writes eda/embeddings/slices.json and eda/embeddings/panel_feats.npy
"""
import base64
import glob
import io
import json
import os

import cv2
import numpy as np
import torch
from PIL import Image
from sklearn.cluster import KMeans
from transformers import AutoImageProcessor, AutoModel

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TRAIN = os.path.join(ROOT, "9_16_train_set/train")
OUT = os.path.join(ROOT, "eda/embeddings")
K = {"EO": 24, "IR": 24}
N_NORMAL = 3000  # 每個模態抽樣的正常面板數；瑕疵全取
rng = np.random.default_rng(0)


def rectify(im, p, size=(96, 160)):
    """Perspective-warp a quad to an upright crop (long side vertical)."""
    p = np.asarray(p, np.float32)
    if len(p) != 4:
        r = cv2.minAreaRect(p); p = cv2.boxPoints(r).astype(np.float32)
    s = p.sum(1); d = np.diff(p, axis=1).ravel()
    q = np.array([p[s.argmin()], p[d.argmin()], p[s.argmax()], p[d.argmax()]], np.float32)  # tl, tr, br, bl
    w = np.linalg.norm(q[1] - q[0]); h = np.linalg.norm(q[3] - q[0])
    W, H = (size if h >= w else size[::-1])
    M = cv2.getPerspectiveTransform(q, np.float32([[0, 0], [W, 0], [W, H], [0, H]]))
    c = cv2.warpPerspective(im, M, (W, H))
    return c if h >= w else cv2.rotate(c, cv2.ROTATE_90_CLOCKWISE)


def b64(arr, q=80):
    buf = io.BytesIO(); Image.fromarray(arr[..., ::-1]).save(buf, "JPEG", quality=q)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode()


items = []
for mod in ("EO", "IR"):
    allp = []
    for f in sorted(glob.glob(f"{TRAIN}/{mod}/label/*.json")):
        d = json.load(open(f)); stem = os.path.basename(f)[:-5]
        for k, s in enumerate(d["shapes"]):
            allp.append((mod, stem, k, s["label"], s["points"], d["imageWidth"] * d["imageHeight"]))
    normal = [x for x in allp if x[3] == "solar_panel"]; bad = [x for x in allp if x[3] != "solar_panel"]
    pick = [normal[i] for i in rng.choice(len(normal), N_NORMAL, replace=False)] + bad
    items += pick

dev = "mps" if torch.backends.mps.is_available() else "cpu"
proc = AutoImageProcessor.from_pretrained("facebook/dinov2-small")
model = AutoModel.from_pretrained("facebook/dinov2-small").to(dev).eval()
crops, feats, cache = [], [], {}
for i in range(0, len(items), 64):
    batch = items[i:i + 64]; ims = []
    for mod, stem, k, lab, pts, area in batch:
        key = (mod, stem)
        if key not in cache:
            cache.clear(); cache[key] = cv2.imread(f"{TRAIN}/{mod}/image/{stem}.jpg")
        c = rectify(cache[key], pts); crops.append(c); ims.append(Image.fromarray(c[..., ::-1]))
    with torch.no_grad():
        o = model(**proc(images=ims, return_tensors="pt").to(dev)).last_hidden_state
    f = torch.cat([o[:, 0], o[:, 1:].mean(1)], 1)
    feats.append(torch.nn.functional.normalize(f, dim=1).cpu().numpy())
    if i % 1280 == 0: print(i, len(items), flush=True)
X = np.concatenate(feats); np.save(f"{OUT}/panel_feats.npy", X)

slices = []
for mod in ("EO", "IR"):
    idx = np.array([i for i, it in enumerate(items) if it[0] == mod])
    km = KMeans(K[mod], n_init=10, random_state=0).fit(X[idx])
    for c in range(K[mod]):
        mem = idx[km.labels_ == c]
        dist = np.linalg.norm(X[mem] - km.cluster_centers_[c], axis=1)
        rep = mem[np.argsort(dist)[:9]]
        n_bad = sum(items[i][3] != "solar_panel" for i in mem)
        bad_rep = [i for i in mem[np.argsort(dist)] if items[i][3] != "solar_panel"][:3]
        slices.append(dict(
            id=f"{mod}-{c}", modality=mod, n=int(len(mem)), n_defect=int(n_bad),
            # 正常面板是抽樣，換算回全體的估計瑕疵率
            defect_rate_sample=n_bad / len(mem),
            files=sorted({items[i][1] for i in mem}),
            area_median=float(np.median([cv2.contourArea(np.float32(items[i][4])) / items[i][5] for i in mem])),
            mosaic=[b64(crops[i]) for i in rep], defect_examples=[b64(crops[i]) for i in bad_rep],
        ))
json.dump({"n_normal_sampled": N_NORMAL, "slices": slices}, open(f"{OUT}/slices.json", "w"))
print("slices", len(slices), "items", len(items))
