"""Show nearest-neighbour pairs: train->train vs test->train (EO), to make the near-duplicate gap concrete."""
import os, numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
E = os.path.join(ROOT, "eda/embeddings")
df = pd.read_csv(f"{E}/meta.csv"); X = np.load(f"{E}/dinov2_small.npy")
plt.rcParams.update({"font.family": ["Heiti TC", "PingFang TC", "sans-serif"], "figure.facecolor": "#fcfcfb", "savefig.dpi": 130, "savefig.bbox": "tight"})
rng = np.random.default_rng(1)
mod = "EO"
tr = df[(df.split == "train") & (df.modality == mod)].reset_index(); te = df[(df.split == "test") & (df.modality == mod)].reset_index()
Xtr, Xte = X[tr["index"]], X[te["index"]]
S = Xtr @ Xtr.T; np.fill_diagonal(S, -9)
img = lambda r: Image.open(f"{E}/thumbs/{r.split}_{r.modality}_{r.file}.jpg")
rows = []
def typical(M, kind, src):
    nn = M.max(1)
    for q in (25, 50, 75):  # 取相似度位於第 q 百分位的影像，避免隨機抽到極端值
        i = int(np.argmin(np.abs(nn - np.percentile(nn, q)))); j = M[i].argmax()
        rows.append((f"{kind}（第 {q} 百分位）", src.iloc[i], tr.iloc[j], M[i, j]))
typical(S, "train", tr)
typical(Xte @ Xtr.T, "test", te)
fig, axes = plt.subplots(len(rows), 2, figsize=(9, 2.6 * len(rows)))
for k, (kind, a, b, s) in enumerate(rows):
    axes[k, 0].imshow(img(a)); axes[k, 1].imshow(img(b))
    axes[k, 0].set_title(f"{a.file}　{kind}", fontsize=9); axes[k, 1].set_title(f"最像它的 train：{b.file}（相似度 {s:.3f}）", fontsize=9)
    for ax in axes[k]: ax.axis("off")
fig.text(0.5, 1.0, "上 3 列：train 影像 → 在 train 裡找最像的　|　下 3 列：test 影像 → 在 train 裡找最像的", ha="center", fontsize=11)
fig.tight_layout(); fig.savefig(f"{ROOT}/eda/figures/11_nn_examples.png")
