"""Show what conversion (c) gets right and wrong on simulated pseudocolor train IR: top-scored true hotspots,
top-scored normal panels (false alarms), and lowest-scored hotspots (misses). Each tile = (a) | (c) | (d).
Writes eda/figures/18_pseudocolor_cases.png.
"""
import glob, json, os, sys
import cv2
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import pseudocolor_sim as S  # noqa: E402
from pseudocolor_convert import FG, invert_palette, luminance, match_fg, stretch_fg, train_ir_cdf  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
cdf = train_ir_cdf(); rng = np.random.default_rng(0)
files = [os.path.basename(p)[:-5] for p in glob.glob(f"{ROOT}/9_16_train_set/train/IR/label/*.json")]
hot = [f for f in files if any(s["label"] == "hotspot" for s in json.load(open(f"{ROOT}/9_16_train_set/train/IR/label/{f}.json"))["shapes"])]
items = []
for f in rng.choice(hot, 160, replace=False):
    d = json.load(open(f"{ROOT}/9_16_train_set/train/IR/label/{f}.json")); g = cv2.imread(f"{ROOT}/9_16_train_set/train/IR/image/{f}.jpg", 0)
    rgb = S.to_pseudo(g, g > FG); fg = rgb.max(2) > FG
    a = luminance(rgb); a[~fg] = 0; b = invert_palette(rgb); b[~fg] = 0; c = match_fg(b, cdf, fg); dd = stretch_fg(a, cdf, fg)
    for s in d["shapes"]:
        p = np.round(np.array(s["points"])).astype(np.int32)
        m = np.zeros(g.shape, np.uint8); cv2.fillPoly(m, [p], 1); v = c[m.astype(bool)]
        if len(v) < 20: continue
        x0, y0 = p.min(0); x1, y1 = p.max(0)
        items.append(dict(hot=s["label"] == "hotspot", score=float(np.percentile(v, 99) - np.median(v)),
                          a=a[y0:y1, x0:x1].copy(), c=c[y0:y1, x0:x1].copy(), d=dd[y0:y1, x0:x1].copy(), f=f))
hs = sorted([i for i in items if i["hot"]], key=lambda i: -i["score"])
ns = sorted([i for i in items if not i["hot"]], key=lambda i: -i["score"])
rows = [("正確抓到：分數最高的熱點面板", hs[:6], "#1baf7a"), ("誤抓：分數最高的『正常』面板", ns[:6], "#e34948"), ("漏掉：分數最低的熱點面板", hs[-6:], "#eda100")]
plt.rcParams.update({"font.family": ["Heiti TC", "PingFang TC", "sans-serif"], "figure.facecolor": "#fcfcfb", "savefig.dpi": 130, "savefig.bbox": "tight"})
TH, GAP = 170, 6


def tile(it):
    """Three versions of one panel side by side: (a) | (c) | (d), each resized to height TH."""
    parts = []
    for key in ("a", "c", "d"):
        im = it[key]; h, w = im.shape; nw = max(1, int(w * TH / h))
        parts += [cv2.resize(im, (nw, TH), interpolation=cv2.INTER_NEAREST), np.full((TH, 3), 255, np.uint8)]
    return np.hstack(parts[:-1])


fig, axes = plt.subplots(len(rows), 1, figsize=(22, 4.2 * len(rows)))
for ax, (title, L, col) in zip(axes, rows):
    tiles = [tile(it) for it in L]
    row = np.hstack(sum([[t, np.full((TH, 30), 252, np.uint8)] for t in tiles], [])[:-1])
    ax.imshow(row, cmap="gray", vmin=0, vmax=255); ax.set_xticks([]); ax.set_yticks([])
    for sp in ax.spines.values(): sp.set_visible(False)
    ax.set_title(title, loc="left", fontsize=14, color=col, pad=22)
    x = 0
    for it, t in zip(L, tiles):
        ax.text(x + t.shape[1] / 2, -6, f"分數 {it['score']:.0f}", ha="center", fontsize=10)
        x += t.shape[1] + 30
fig.text(0.01, 0.995, "模擬偽色後轉回黑白：每組三張依序為 (a) 一般灰階｜(c) 直方圖對齊｜(d) 線性拉伸；分數＝(c) 的面板內局部亮點對比", fontsize=13, va="top")
fig.tight_layout(rect=(0, 0, 1, 0.97))
fig.savefig(os.path.join(ROOT, "eda/figures/18_pseudocolor_cases.png")); print("saved")
