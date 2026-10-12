"""Zoomed side-by-side of one pseudocolor test IR region under each conversion (eda/figures/19_pseudocolor_zoom.png)."""
import os, sys
import cv2
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from pseudocolor_convert import FG, invert_palette, luminance, match_fg, stretch_fg, train_ir_cdf  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
f, (y0, y1, x0, x1) = "test_088", (60, 300, 150, 470)
rgb = cv2.imread(f"{ROOT}/9_30_test_set/test/IR/image/{f}.jpg")[..., ::-1].copy(); fg = rgb.max(2) > FG; cdf = train_ir_cdf()
a = luminance(rgb); a[~fg] = 0; b = invert_palette(rgb); b[~fg] = 0
views = [("原始彩色（test 原圖）", rgb), ("(a) 一般轉灰階", a), ("(b) 色表反查", b), ("(c) 直方圖對齊（會有白斑）", match_fg(b, cdf, fg)), ("(d) 一般灰階＋線性拉伸", stretch_fg(a, cdf, fg))]
plt.rcParams.update({"font.family": ["Heiti TC", "PingFang TC", "sans-serif"], "figure.facecolor": "#fcfcfb", "savefig.dpi": 130, "savefig.bbox": "tight"})
fig, axes = plt.subplots(1, 5, figsize=(24, 4.8))
for ax, (t, im) in zip(axes, views):
    ax.imshow(im[y0:y1, x0:x1], cmap=None if im.ndim == 3 else "gray", vmin=0, vmax=255, interpolation="nearest")
    ax.set_title(t, fontsize=13); ax.axis("off")
fig.suptitle(f"{f} 局部放大（同一塊區域）", x=0.01, ha="left", fontsize=14)
fig.tight_layout(); fig.savefig(f"{ROOT}/eda/figures/19_pseudocolor_zoom.png"); print("saved")
