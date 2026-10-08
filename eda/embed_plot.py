"""Static UMAP overview + train/test coverage from eda/embeddings (run after embed.py)."""
import os, numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
E = os.path.join(ROOT, "eda/embeddings")
df = pd.read_csv(f"{E}/meta.csv"); X = np.load(f"{E}/dinov2_small.npy")
plt.rcParams.update({"font.family": ["Heiti TC", "PingFang TC", "sans-serif"], "figure.facecolor": "#fcfcfb",
                     "axes.facecolor": "#fcfcfb", "savefig.dpi": 150, "savefig.bbox": "tight"})
BLUE, ORANGE, RED, GRAY, VIOLET = "#2a78d6", "#eb6834", "#e34948", "#c9c8c3", "#4a3aa7"

# 每張 test 影像到最近 train 影像（同模態）的 cosine 相似度
for mod in ("EO", "IR"):
    tr = X[(df.split == "train") & (df.modality == mod)]; te_m = (df.split == "test") & (df.modality == mod)
    df.loc[te_m, "nn_sim"] = (X[te_m] @ tr.T).max(1)
    tr_self = tr @ tr.T; np.fill_diagonal(tr_self, -9)
    df.loc[(df.split == "train") & (df.modality == mod), "nn_sim"] = tr_self.max(1)
fig, axes = plt.subplots(1, 3, figsize=(19, 6))
def sc(ax, mask, c, label, s=7, z=1):
    ax.scatter(df.x[mask], df.y[mask], s=s, c=c, label=label, alpha=0.75, linewidths=0, zorder=z)
ax = axes[0]
sc(ax, df.split == "train", BLUE, f"train（{(df.split=='train').sum()}）"); sc(ax, df.split == "test", ORANGE, f"test（{(df.split=='test').sum()}）")
ax.set_title("train vs test")
ax = axes[1]
sc(ax, df.split == "test", GRAY, "test（無標註）"); sc(ax, df.defect == "normal", BLUE, "train 無瑕疵")
sc(ax, df.defect == "defect", RED, "train 有瑕疵", s=9, z=2); ax.set_title("瑕疵影像的分布")
ax = axes[2]
sc(ax, df.split == "train", GRAY, "train")
t = df[df.split == "test"]
h = ax.scatter(t.x, t.y, s=9, c=t.nn_sim, cmap="Oranges_r", vmin=0.75, vmax=1.0, linewidths=0, zorder=2)
fig.colorbar(h, ax=ax, shrink=0.7, label="與最近 train 影像的相似度（越深越陌生）")
ax.set_title("test 離 train 多遠")
for ax in axes:
    ax.set_xticks([]); ax.set_yticks([]); [s.set_visible(False) for s in ax.spines.values()]
    ax.legend(frameon=False, loc="lower center", bbox_to_anchor=(0.5, -0.14), ncol=2, markerscale=2.5)
    ax.text(0.22, 1.0, "EO", transform=ax.transAxes, color="#52514e"); ax.text(0.75, 1.0, "IR", transform=ax.transAxes, color="#52514e")
fig.suptitle("DINOv2 影像 embedding（UMAP，EO 與 IR 分開投影）", x=0.01, ha="left", fontsize=14)
fig.savefig(f"{ROOT}/eda/figures/09_embedding_umap.png"); plt.close(fig)

fig, axes = plt.subplots(1, 2, figsize=(13, 4))
for ax, mod in zip(axes, ("EO", "IR")):
    for sp, c, lab in (("train", BLUE, "train → 其他 train"), ("test", ORANGE, "test → train")):
        v = df[(df.split == sp) & (df.modality == mod)].nn_sim
        ax.hist(v, bins=np.linspace(0.6, 1, 60), color=c, alpha=0.7, density=True, label=f"{lab}（中位 {v.median():.3f}）")
    ax.set_title(f"{mod}：最近鄰相似度"); ax.set_xlabel("cosine 相似度"); ax.legend(frameon=False, loc="upper left")
    ax.spines[["top", "right"]].set_visible(False)
fig.suptitle("train 內部幾乎都有近重複影像，test 沒有 → 隨機切 validation 會嚴重高估", x=0.01, ha="left", fontsize=13)
fig.tight_layout(rect=(0, 0, 1, 0.93)); fig.savefig(f"{ROOT}/eda/figures/10_nn_similarity_gap.png"); plt.close(fig)

for mod in ("EO", "IR"):
    tr = df[(df.split == "train") & (df.modality == mod)].nn_sim; te = df[(df.split == "test") & (df.modality == mod)].nn_sim
    print(mod, "train 有 >0.95 近重複:", f"{(tr > 0.95).mean():.0%}", "| test 在 train 有 >0.95 近重複:", f"{(te > 0.95).mean():.0%}")

df.to_csv(f"{E}/meta.csv", index=False)
