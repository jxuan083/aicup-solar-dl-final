"""Show one EO/IR pair with every label polygon numbered in JSON order. Usage: python eda/show_one.py train_0001"""
import json, os, sys, numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon
from PIL import Image
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
stem = sys.argv[1] if len(sys.argv) > 1 else "train_0001"
plt.rcParams.update({"font.family": ["Heiti TC", "PingFang TC", "sans-serif"], "figure.facecolor": "#fcfcfb", "savefig.dpi": 140, "savefig.bbox": "tight"})
C = {"solar_panel": "#1baf7a", "crack": "#e34948", "hotspot": "#e34948"}
fig, axes = plt.subplots(1, 2, figsize=(17, 5.2), gridspec_kw={"width_ratios": [1920 / 1080, 640 / 512]})
for ax, mod in zip(axes, ("EO", "IR")):
    d = json.load(open(f"{ROOT}/9_16_train_set/train/{mod}/label/{stem}.json"))
    ax.imshow(Image.open(f"{ROOT}/9_16_train_set/train/{mod}/image/{stem}.jpg")); ax.axis("off")
    print(f"\n===== {mod}/label/{stem}.json（影像 {d['imageWidth']}x{d['imageHeight']}，共 {len(d['shapes'])} 個物件）=====")
    for k, s in enumerate(d["shapes"], 1):
        p = np.array(s["points"]); bad = s["label"] != "solar_panel"
        ax.add_patch(Polygon(p, closed=True, fill=bad, facecolor=C[s["label"]] + "40", edgecolor=C[s["label"]], lw=2.2 if bad else 1.2))
        cx, cy = p.mean(0)
        ax.text(cx, cy, str(k), color="white", fontsize=11 if bad else 9, ha="center", va="center", weight="bold",
                bbox=dict(boxstyle="circle,pad=0.25", fc=C[s["label"]], ec="none"))
        corners = " ".join(f"({x:.0f},{y:.0f})" for x, y in p)
        print(f"#{k:<2} {s['label']:<11} 角座標 {corners}" + (f"\n    reason：{s['reason']}" if s.get("reason") else ""))
    n_bad = sum(s["label"] != "solar_panel" for s in d["shapes"])
    ax.set_title(f"{mod}（{'彩色相機' if mod == 'EO' else '熱像儀'}）：{len(d['shapes'])} 片面板，其中 {n_bad} 片{'crack' if mod == 'EO' else 'hotspot'}（紅）", fontsize=12)
fig.suptitle(f"{stem}：圖上的編號 = json 裡 shapes 的順序", x=0.01, ha="left", fontsize=13)
fig.tight_layout(); fig.savefig(f"{ROOT}/eda/figures/12_{stem}_explained.png")
