"""Build eda/solarlens.html: an image map in the style of Embedding Atlas (density contours, cluster labels,
hover thumbnails, brushing) linked to a slice mosaic in the style of AttributionScanner's Attribution Mosaic.

    python eda/build_solarlens.py      (needs eda/embeddings/{meta.csv, thumbs/, slices.json} and data/split.json)
"""
import base64
import io
import json
import os

import numpy as np
import pandas as pd
from PIL import Image
from sklearn.cluster import DBSCAN

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
E = os.path.join(ROOT, "eda/embeddings")
TRAIN = os.path.join(ROOT, "9_16_train_set/train")

meta = pd.read_csv(f"{E}/meta.csv")
slices = json.load(open(f"{E}/slices.json"))
split = json.load(open(os.path.join(ROOT, "data/split.json")))


def thumb(r, size=72):
    im = Image.open(f"{E}/thumbs/{r.split}_{r.modality}_{r.file}.jpg"); im.thumbnail((size, size))
    b = io.BytesIO(); im.save(b, "JPEG", quality=70); return "data:image/jpeg;base64," + base64.b64encode(b.getvalue()).decode()


# 每個模態各自正規化 UMAP 座標到 [0,1]
meta["u"], meta["v"] = np.nan, np.nan
for mod in ("EO", "IR"):
    m = meta.modality == mod
    for c, o in (("x", "u"), ("y", "v")):
        a = meta.loc[m, c]; meta.loc[m, o] = (a - a.min()) / (a.max() - a.min())

# 密度分群＋自動標籤（Embedding Atlas 的 density clustering / auto-labeling 的簡化版）
labels = []
for mod in ("EO", "IR"):
    m = meta[meta.modality == mod]
    cl = DBSCAN(eps=0.025, min_samples=12).fit_predict(m[["u", "v"]].values)
    meta.loc[m.index, "cluster"] = cl
    for c in sorted(set(cl) - {-1}):
        g = m[cl == c]
        if len(g) < 25: continue
        tr = g[g.split == "train"]
        test_share = (g.split == "test").mean()
        bad = (tr.defect == "defect").mean() if len(tr) else float("nan")
        parts = [f"{len(g)} 張"]
        parts.append("全為 test" if test_share > 0.95 else ("全為 train" if test_share < 0.05 else f"test {test_share:.0%}"))
        if len(tr): parts.append(f"瑕疵 {bad:.0%}")
        if mod == "IR" and g.pseudocolor.mean() > 0.5: parts.append("偽色")
        labels.append(dict(modality=mod, u=float(g.u.median()), v=float(g.v.median()), text=" · ".join(parts),
                           test_only=bool(test_share > 0.95)))

imgs = []
for r in meta.itertuples():
    imgs.append(dict(id=r.id, m=r.modality, s=r.split, f=r.file, u=round(r.u, 4), v=round(r.v, 4),
                     d=(r.defect if r.split == "train" else "unknown"), p=bool(r.pseudocolor),
                     sim=round(float(r.nn_sim), 3), n=(None if pd.isna(r.n_panels) else int(r.n_panels)),
                     sc=(split["groups"].get(r.file) if r.split == "train" else None), t=thumb(r)))

for s in slices["slices"]:
    s["rate"] = s.pop("defect_rate_sample")

data = json.dumps({"images": imgs, "labels": labels, "slices": slices["slices"],
                   "n_normal_sampled": slices["n_normal_sampled"]}, ensure_ascii=False)
tpl = open(os.path.join(ROOT, "eda/solarlens_template.html"), encoding="utf-8").read()
open(os.path.join(ROOT, "eda/solarlens.html"), "w", encoding="utf-8").write(tpl.replace("/*__DATA__*/null", data))
print("written eda/solarlens.html", len(imgs), "images", len(labels), "labels", len(slices["slices"]), "slices")
