"""Compare ways to turn the 200 pseudocolor test IR images into train-like grayscale:
(a) luminance gray, (b) palette inversion (nearest colour on the best-fit inferno LUT -> index 0..255),
(c) (b) + histogram matching of the foreground to train IR, (d) (a) + 2-98% linear stretch to train IR. Writes eda/figures/17_pseudocolor_convert.png.
"""
import os
import cv2
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import colormaps

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FG = 10
LUT = (colormaps["inferno"](np.linspace(0, 1, 256))[:, :3] * 255).astype(np.float32)


def luminance(im_rgb):
    return cv2.cvtColor(im_rgb, cv2.COLOR_RGB2GRAY)


def invert_palette(im_rgb):
    """Map every pixel to the index of the nearest LUT colour (relative temperature rank 0..255)."""
    flat = im_rgb.reshape(-1, 3).astype(np.float32)
    uniq, inv = np.unique(flat, axis=0, return_inverse=True)
    d = ((uniq[:, None, :] - LUT[None, :, :]) ** 2).sum(2)
    return d.argmin(1).astype(np.uint8)[inv.ravel()].reshape(im_rgb.shape[:2])


def stretch_fg(gray, ref_cdf, fg_mask, lo=0.02, hi=0.98):
    """Gentle alternative: linearly map the 2%-98% range of panel pixels onto train IR's 2%-98% range."""
    v = gray[fg_mask].astype(np.float32); a, b = np.quantile(v, [lo, hi])
    ra, rb = np.searchsorted(ref_cdf, lo), np.searchsorted(ref_cdf, hi)
    out = np.zeros_like(gray); out[fg_mask] = np.clip((v - a) / max(b - a, 1) * (rb - ra) + ra, 1, 255).astype(np.uint8)
    return out


def train_ir_cdf(n=150, seed=0):
    meta = pd.read_csv(os.path.join(ROOT, "eda/embeddings/meta.csv"))
    files = meta[(meta.split == "train") & (meta.modality == "IR")].file.sample(n, random_state=seed)
    vals = []
    for f in files:
        g = cv2.imread(f"{ROOT}/9_16_train_set/train/IR/image/{f}.jpg", 0); vals.append(g[g > FG])
    v = np.concatenate(vals); hist = np.bincount(v, minlength=256).astype(float)
    return np.cumsum(hist) / hist.sum()


def match_fg(gray, ref_cdf, fg_mask):
    """Histogram-match only the panel pixels to train IR; background stays black."""
    v = gray[fg_mask]; hist = np.bincount(v, minlength=256).astype(float); cdf = np.cumsum(hist) / hist.sum()
    mapping = np.searchsorted(ref_cdf, cdf).clip(0, 255).astype(np.uint8)
    out = np.zeros_like(gray); out[fg_mask] = mapping[v]; return out


if __name__ == "__main__":
    meta = pd.read_csv(os.path.join(ROOT, "eda/embeddings/meta.csv"))
    pseudo = meta[(meta.split == "test") & (meta.modality == "IR") & meta.pseudocolor].file.sample(3, random_state=7).tolist()
    ref = meta[(meta.split == "train") & (meta.modality == "IR") & (meta.defect == "defect")].file.sample(1, random_state=1).tolist()[0]
    cdf = train_ir_cdf()
    plt.rcParams.update({"font.family": ["Heiti TC", "PingFang TC", "sans-serif"], "figure.facecolor": "#fcfcfb", "savefig.dpi": 120, "savefig.bbox": "tight"})
    cols = ["原始偽色", "(a) 一般轉灰階（亮度）", "(b) 色表反查", "(c) 色表反查＋對齊 train 亮度分布", "(d) 一般轉灰階＋線性拉伸到 train 範圍"]
    fig, axes = plt.subplots(len(pseudo) + 1, 5, figsize=(21, 3.6 * (len(pseudo) + 1)))
    for r, f in enumerate(pseudo):
        rgb = cv2.imread(f"{ROOT}/9_30_test_set/test/IR/image/{f}.jpg")[..., ::-1].copy()
        fg = rgb.max(2) > FG
        a = luminance(rgb); a[~fg] = 0
        b = invert_palette(rgb); b[~fg] = 0
        c = match_fg(b, cdf, fg)
        d = stretch_fg(a, cdf, fg)
        for k, im in enumerate([rgb, a, b, c, d]):
            axes[r, k].imshow(im, cmap=None if k == 0 else "gray", vmin=0, vmax=255); axes[r, k].axis("off")
            if r == 0: axes[r, k].set_title(cols[k], fontsize=12)
        axes[r, 0].text(0, -8, f"test {f}", fontsize=9)
    g = cv2.imread(f"{ROOT}/9_16_train_set/train/IR/image/{ref}.jpg", 0)
    axes[-1, 0].imshow(g, cmap="gray", vmin=0, vmax=255); axes[-1, 0].set_title(f"參考：train 的灰階熱影像 {ref}", fontsize=11)
    for k in range(5): axes[-1, k].axis("off")
    ax = axes[-1, 1]; ax.axis("on")
    rgb = cv2.imread(f"{ROOT}/9_30_test_set/test/IR/image/{pseudo[0]}.jpg")[..., ::-1].copy(); fg = rgb.max(2) > FG
    for im, lab, col in ((luminance(rgb), "(a) 一般轉灰階", "#8a8984"), (invert_palette(rgb), "(b) 色表反查", "#eb6834"), (match_fg(invert_palette(rgb), cdf, fg), "(c) 對齊後", "#2a78d6"), (stretch_fg(luminance(rgb), cdf, fg), "(d) 線性拉伸", "#4a3aa7")):
        ax.hist(im[fg], bins=64, range=(0, 255), histtype="step", lw=2, density=True, color=col, label=lab)
    tv = np.diff(np.concatenate([[0], cdf])); ax.plot(np.arange(256), tv, color="#1baf7a", lw=2, label="train IR")
    ax.set_title("面板像素的亮度分布", fontsize=11); ax.legend(frameon=False, fontsize=8); ax.set_yticks([])
    fig.tight_layout(); out = os.path.join(ROOT, "eda/figures/17_pseudocolor_convert.png"); fig.savefig(out); print("saved", out)
