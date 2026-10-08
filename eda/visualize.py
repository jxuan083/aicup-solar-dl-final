"""Train / Test EDA for the EO + IR solar panel dataset.
Run: uv run --with matplotlib --with pillow --with numpy python eda/visualize.py
"""
import json, glob, os, collections, random
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon
from PIL import Image

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TRAIN = os.path.join(ROOT, "9_16_train_set/train")
TEST = os.path.join(ROOT, "9_30_test_set/test")
OUT = os.path.join(ROOT, "eda/figures")
os.makedirs(OUT, exist_ok=True)

plt.rcParams.update({
    "font.family": ["Heiti TC", "PingFang TC", "Arial Unicode MS", "sans-serif"],
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.edgecolor": "#8a8984", "axes.labelcolor": "#52514e",
    "xtick.color": "#52514e", "ytick.color": "#52514e",
    "axes.grid": True, "grid.color": "#e6e5e1", "grid.linewidth": 0.6,
    "axes.axisbelow": True, "figure.facecolor": "#fcfcfb", "axes.facecolor": "#fcfcfb",
    "savefig.dpi": 150, "savefig.bbox": "tight",
})
BLUE, ORANGE, AQUA, RED, GRAY = "#2a78d6", "#eb6834", "#1baf7a", "#e34948", "#8a8984"
SPLIT_C = {"train": BLUE, "test": ORANGE}
CLS_C = {"solar_panel": AQUA, "crack": RED, "hotspot": RED}
DEFECT = {"EO": "crack", "IR": "hotspot"}
random.seed(0)


def load_labels(mod):
    rows = []
    for f in sorted(glob.glob(f"{TRAIN}/{mod}/label/*.json")):
        d = json.load(open(f))
        rows.append((os.path.basename(f)[:-5], d))
    return rows


def poly_area(p):
    x, y = p[:, 0], p[:, 1]
    return 0.5 * abs(np.dot(x, np.roll(y, 1)) - np.dot(y, np.roll(x, 1)))


labels = {m: load_labels(m) for m in ("EO", "IR")}

# ---------- 1. class counts + defect-image ratio ----------
fig, axes = plt.subplots(1, 3, figsize=(15, 4.2))
for ax, m in zip(axes[:2], ("EO", "IR")):
    c = collections.Counter(s["label"] for _, d in labels[m] for s in d["shapes"])
    names = list(c)
    bars = ax.bar(names, [c[n] for n in names], color=[CLS_C[n] for n in names], width=0.5)
    ax.set_yscale("log")
    for b, n in zip(bars, names):
        ax.text(b.get_x() + b.get_width() / 2, b.get_height() * 1.1, f"{c[n]:,}", ha="center", color="#0b0b0b")
    ax.set_title(f"{m} 標註實例數（log scale）")
    ax.set_ylim(top=max(c.values()) * 4)
ax = axes[2]
defect_imgs = {m: {k for k, d in labels[m] if any(s["label"] == DEFECT[m] for s in d["shapes"])} for m in ("EO", "IR")}
n = len(labels["EO"])
both = defect_imgs["EO"] & defect_imgs["IR"]
cats = ["EO 有 crack", "IR 有 hotspot", "兩者皆有", "皆無"]
vals = [len(defect_imgs["EO"]), len(defect_imgs["IR"]), len(both), n - len(defect_imgs["EO"] | defect_imgs["IR"])]
bars = ax.barh(cats[::-1], vals[::-1], color=[RED, RED, RED, GRAY][::-1], height=0.5)
for b, v in zip(bars, vals[::-1]):
    ax.text(v + 10, b.get_y() + b.get_height() / 2, f"{v}（{v/n:.0%}）", va="center", color="#0b0b0b")
ax.set_xlim(0, n * 1.25)
ax.set_title(f"含瑕疵影像數（共 {n} 組 EO/IR 對）")
fig.suptitle("Train：類別極度不平衡，瑕疵實例 < 2%", x=0.01, ha="left", fontsize=13)
fig.savefig(f"{OUT}/01_class_balance.png"); plt.close(fig)

# ---------- 2. instances per image ----------
fig, axes = plt.subplots(1, 2, figsize=(12, 4))
for ax, m in zip(axes, ("EO", "IR")):
    panels = [sum(s["label"] == "solar_panel" for s in d["shapes"]) for _, d in labels[m]]
    defects = [sum(s["label"] == DEFECT[m] for s in d["shapes"]) for _, d in labels[m]]
    ax.hist(panels, bins=40, color=AQUA, edgecolor="#fcfcfb", linewidth=1)
    ax.set_title(f"{m}：每張影像 solar_panel 數（中位數 {int(np.median(panels))}）")
    ax.set_xlabel("solar_panel 數量"); ax.set_ylabel("影像數")
    dc = collections.Counter(defects)
    txt = "  ".join(f"{k}個:{dc[k]}" for k in sorted(dc))
    ax.text(0.98, 0.95, f"{DEFECT[m]} 每張分布\n{txt}", transform=ax.transAxes, ha="right", va="top",
            fontsize=8.5, color="#52514e", wrap=True)
fig.savefig(f"{OUT}/02_instances_per_image.png"); plt.close(fig)

# ---------- 3. polygon size (normalized area) ----------
fig, axes = plt.subplots(1, 2, figsize=(12, 4))
for ax, m in zip(axes, ("EO", "IR")):
    for cls, col in (("solar_panel", AQUA), (DEFECT[m], RED)):
        a = [poly_area(np.array(s["points"])) / (d["imageWidth"] * d["imageHeight"])
             for _, d in labels[m] for s in d["shapes"] if s["label"] == cls]
        ax.hist(np.log10(np.clip(a, 1e-6, None)), bins=50, alpha=0.65, color=col, density=True,
                label=f"{cls}（n={len(a)}，中位 {np.median(a):.2%}）")
    ax.set_xlabel("log10（polygon 面積 / 影像面積）"); ax.set_ylabel("密度")
    ax.set_title(f"{m} 物件大小分布"); ax.legend(frameon=False, fontsize=9)
fig.savefig(f"{OUT}/03_object_size.png"); plt.close(fig)

# ---------- 4. spatial heatmap of defect centers ----------
fig, axes = plt.subplots(1, 2, figsize=(12, 3.8))
for ax, m in zip(axes, ("EO", "IR")):
    xs, ys = [], []
    for _, d in labels[m]:
        for s in d["shapes"]:
            if s["label"] == DEFECT[m]:
                p = np.array(s["points"]).mean(0)
                xs.append(p[0] / d["imageWidth"]); ys.append(p[1] / d["imageHeight"])
    h = ax.hist2d(xs, ys, bins=[16, 9 if m == "EO" else 12], range=[[0, 1], [0, 1]], cmap="Blues")
    ax.invert_yaxis(); ax.set_aspect(9 / 16 if m == "EO" else 512 / 640); ax.grid(False)
    ax.set_title(f"{m} {DEFECT[m]} 中心點位置（n={len(xs)}）")
    ax.set_xlabel("x（正規化）"); ax.set_ylabel("y（正規化）")
    fig.colorbar(h[3], ax=ax, shrink=0.8, label="數量")
fig.savefig(f"{OUT}/04_defect_location.png"); plt.close(fig)

# ---------- 5. train vs test image statistics ----------
def img_stats(paths, mod, k=250):
    sizes, mean, std, black, hist = collections.Counter(), [], [], [], np.zeros(64)
    for p in random.sample(paths, min(k, len(paths))):
        im = Image.open(p); sizes[im.size] += 1
        g = np.asarray(im.convert("L").resize((320, 180 if mod == "EO" else 256)), dtype=np.float32)
        fg = g[g > 8]  # 背景已被遮成黑色，只統計面板像素
        mean.append(fg.mean()); std.append(fg.std()); black.append(1 - fg.size / g.size)
        hist += np.histogram(fg, bins=64, range=(0, 255))[0]
    return sizes, np.array(mean), np.array(std), hist / hist.sum(), np.array(black)

paths = {(s, m): sorted(glob.glob(f"{base}/{m}/image/*.jpg"))
         for s, base in (("train", TRAIN), ("test", TEST)) for m in ("EO", "IR")}
stats = {k: img_stats(v, k[1]) for k, v in paths.items()}
size_summary = {f"{k[0]}-{k[1]}": {f"{w}x{h}": c for (w, h), c in st[0].items()} for k, st in stats.items()}

fig, axes = plt.subplots(2, 2, figsize=(13, 8))
for row, m in enumerate(("EO", "IR")):
    ax = axes[row, 0]
    centers = np.linspace(0, 255, 64)
    for s in ("train", "test"):
        ax.plot(centers, stats[(s, m)][3], color=SPLIT_C[s], lw=2, label=f"{s}（n={len(paths[(s, m)])}）")
    ax.set_title(f"{m} 面板區域灰階分布（排除黑色背景）"); ax.set_xlabel("灰階值"); ax.set_ylabel("比例"); ax.legend(frameon=False)
    ax = axes[row, 1]
    for s in ("train", "test"):
        ax.scatter(stats[(s, m)][1], stats[(s, m)][2], s=12, alpha=0.5, color=SPLIT_C[s], label=s,
                   edgecolors="#fcfcfb", linewidths=0.5)
    ax.set_title(f"{m} 每張影像面板亮度 vs 對比"); ax.set_xlabel("平均亮度"); ax.set_ylabel("亮度標準差")
    ax.legend(frameon=False)
fig.suptitle("Train vs Test 影像分布比較（各隨機抽 250 張）", x=0.01, ha="left", fontsize=13)
fig.tight_layout(); fig.savefig(f"{OUT}/05_train_vs_test_pixels.png"); plt.close(fig)

# ---------- 6. sample grids ----------
def draw(ax, path, shapes=None):
    ax.imshow(Image.open(path)); ax.axis("off")
    for s in shapes or []:
        c = CLS_C[s["label"]]
        is_def = s["label"] != "solar_panel"
        ax.add_patch(Polygon(s["points"], closed=True, fill=is_def, facecolor=c + "55" if is_def else "none",
                             edgecolor=c, lw=1.8 if is_def else 0.7))

eo_lbl = dict(labels["EO"]); ir_lbl = dict(labels["IR"])
picks = random.sample(sorted(both), 3) + random.sample(sorted(set(eo_lbl) - defect_imgs["EO"] - defect_imgs["IR"]), 1)
fig, axes = plt.subplots(len(picks), 2, figsize=(12, 3.4 * len(picks)))
for r, k in enumerate(picks):
    draw(axes[r, 0], f"{TRAIN}/EO/image/{k}.jpg", eo_lbl[k]["shapes"])
    draw(axes[r, 1], f"{TRAIN}/IR/image/{k}.jpg", ir_lbl[k]["shapes"])
    axes[r, 0].set_title(f"{k} EO（紅=crack，綠框=solar_panel）", fontsize=10)
    axes[r, 1].set_title(f"{k} IR（紅=hotspot）", fontsize=10)
fig.tight_layout(); fig.savefig(f"{OUT}/06_train_samples.png"); plt.close(fig)

tp = random.sample(range(len(paths[("test", "EO")])), 4)
fig, axes = plt.subplots(4, 2, figsize=(12, 13.6))
for r, i in enumerate(tp):
    draw(axes[r, 0], paths[("test", "EO")][i]); draw(axes[r, 1], paths[("test", "IR")][i])
    axes[r, 0].set_title(os.path.basename(paths[("test", "EO")][i]) + " EO", fontsize=10)
    axes[r, 1].set_title(os.path.basename(paths[("test", "IR")][i]) + " IR", fontsize=10)
fig.tight_layout(); fig.savefig(f"{OUT}/07_test_samples.png"); plt.close(fig)

# ---------- summary ----------
summary = {
    "image_sizes_sampled": size_summary,
    "n_pairs": {"train": n, "test": len(paths[("test", "EO")])},
    "defect_images": {"EO_crack": len(defect_imgs["EO"]), "IR_hotspot": len(defect_imgs["IR"]), "both": len(both)},
    "mean_brightness": {f"{k[0]}-{k[1]}": round(float(v[1].mean()), 1) for k, v in stats.items()},
    "black_bg_ratio": {f"{k[0]}-{k[1]}": round(float(v[4].mean()), 3) for k, v in stats.items()},
    "panel_level_defect_rate": {m: round(sum(s["label"] == DEFECT[m] for _, d in labels[m] for s in d["shapes"]) / sum(len(d["shapes"]) for _, d in labels[m]), 4) for m in ("EO", "IR")},
    "mean_contrast": {f"{k[0]}-{k[1]}": round(float(v[2].mean()), 1) for k, v in stats.items()},
}
json.dump(summary, open(f"{OUT}/summary.json", "w"), ensure_ascii=False, indent=2)
print(json.dumps(summary, ensure_ascii=False, indent=2))

# ---------- 8. IR color mode: grayscale vs pseudocolor (domain shift) ----------
def ir_saturation(p):
    a = np.asarray(Image.open(p).convert("RGB").resize((160, 128)), dtype=np.int16)
    fg = a[a.max(-1) > 8]
    return float((fg.max(-1) - fg.min(-1)).mean()) if len(fg) else 0.0

ir_sat = {s: np.array([ir_saturation(p) for p in paths[(s, "IR")]]) for s in ("train", "test")}
pseudo = {s: [p for p, v in zip(paths[(s, "IR")], ir_sat[s]) if v > 30] for s in ("train", "test")}
fig = plt.figure(figsize=(14, 7))
ax = fig.add_subplot(2, 4, (1, 5))
for s in ("train", "test"):
    ax.hist(ir_sat[s], bins=40, color=SPLIT_C[s], alpha=0.7, label=f"{s}：偽色 {len(pseudo[s])}/{len(paths[(s, 'IR')])}")
ax.axvline(30, color=GRAY, ls="--", lw=1); ax.set_yscale("log")
ax.set_xlabel("前景平均飽和度（max-min of RGB）"); ax.set_ylabel("影像數（log）")
ax.set_title("IR 色彩模式：train 全灰階，test 有偽色熱像"); ax.legend(frameon=False)
for i, p in enumerate(random.sample(pseudo["test"], min(6, len(pseudo["test"])))):
    a = fig.add_subplot(2, 4, [2, 3, 4, 6, 7, 8][i]); a.imshow(Image.open(p)); a.axis("off")
    a.set_title(os.path.basename(p), fontsize=9)
fig.tight_layout(); fig.savefig(f"{OUT}/08_ir_pseudocolor_shift.png"); plt.close(fig)
summary["ir_pseudocolor"] = {s: len(pseudo[s]) for s in pseudo}
summary["ir_pseudocolor_test_files"] = [os.path.basename(p) for p in pseudo["test"]]
json.dump(summary, open(f"{OUT}/summary.json", "w"), ensure_ascii=False, indent=2)
