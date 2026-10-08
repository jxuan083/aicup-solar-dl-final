"""Per-polygon statistics of train labels: vertex count, spatial distribution, area; plus an Embedding Atlas
dataset where each point is one labelled panel placed at its position in the image.
Run: uv run --with matplotlib --with numpy --with pandas --with pyarrow --with pillow python eda/polygon_stats.py
"""
import glob, io, json, os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image, ImageDraw

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TRAIN = os.path.join(ROOT, "9_16_train_set/train")
FIG = os.path.join(ROOT, "eda/figures")
EMB = os.path.join(ROOT, "eda/embeddings")
plt.rcParams.update({
    "font.family": ["Heiti TC", "PingFang TC", "sans-serif"],
    "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": "#8a8984",
    "axes.labelcolor": "#52514e", "xtick.color": "#52514e", "ytick.color": "#52514e",
    "axes.grid": True, "grid.color": "#e6e5e1", "grid.linewidth": 0.6, "axes.axisbelow": True,
    "figure.facecolor": "#fcfcfb", "axes.facecolor": "#fcfcfb", "savefig.dpi": 150, "savefig.bbox": "tight",
})
AQUA, RED, BLUE, GRAY = "#1baf7a", "#e34948", "#2a78d6", "#8a8984"
DEFECT = {"EO": "crack", "IR": "hotspot"}


def area(p):
    x, y = p[:, 0], p[:, 1]
    return 0.5 * abs(np.dot(x, np.roll(y, 1)) - np.dot(y, np.roll(x, 1)))


rows = []
for mod in ("EO", "IR"):
    for f in sorted(glob.glob(f"{TRAIN}/{mod}/label/*.json")):
        d = json.load(open(f)); W, H = d["imageWidth"], d["imageHeight"]; stem = os.path.basename(f)[:-5]
        for k, s in enumerate(d["shapes"]):
            p = np.array(s["points"], dtype=float)
            x0, y0 = p.min(0); x1, y1 = p.max(0)
            # 最小外接旋轉矩形近似：用最長邊的方向當面板傾角
            edges = np.roll(p, -1, 0) - p
            e = edges[np.argmax(np.hypot(*edges.T))]
            angle = (np.degrees(np.arctan2(e[1], e[0])) + 180) % 180
            rows.append(dict(
                modality=mod, file=stem, idx=k, label=s["label"],
                cls="defect" if s["label"] != "solar_panel" else "normal",
                n_vertices=len(p), area_ratio=area(p) / (W * H),
                cx=p[:, 0].mean() / W, cy=p[:, 1].mean() / H,
                bbox_w=(x1 - x0) / W, bbox_h=(y1 - y0) / H,
                aspect=max(x1 - x0, y1 - y0) / max(min(x1 - x0, y1 - y0), 1e-6),
                angle=angle,
                touches_border=bool((p[:, 0] <= 3).any() or (p[:, 1] <= 3).any() or (p[:, 0] >= W - 4).any() or (p[:, 1] >= H - 4).any()),
                reason=s.get("reason") or "", points=json.dumps(p.round(1).tolist()), W=W, H=H,
            ))
df = pd.DataFrame(rows)
img_n = df.groupby(["modality", "file"]).agg(n=("idx", "size"), cover=("area_ratio", "sum")).reset_index()
df = df.merge(img_n.rename(columns={"n": "panels_in_image", "cover": "image_coverage"}), on=["modality", "file"])

# ---------- 文字摘要 ----------
summary = {}
for mod in ("EO", "IR"):
    m = df[df.modality == mod]
    summary[mod] = {
        "polygons": len(m),
        "vertex_counts": m.n_vertices.value_counts().sort_index().to_dict(),
        "area_ratio_median": {c: float(m[m.cls == c].area_ratio.median()) for c in ("normal", "defect")},
        "area_ratio_p5_p95": {c: [float(m[m.cls == c].area_ratio.quantile(q)) for q in (0.05, 0.95)] for c in ("normal", "defect")},
        "touches_border": float(m.touches_border.mean()),
        "defect_touches_border": float(m[m.cls == "defect"].touches_border.mean()),
        "image_coverage_median": float(img_n[img_n.modality == mod].cover.median()),
        "cx_mean": {c: float(m[m.cls == c].cx.mean()) for c in ("normal", "defect")},
        "cy_mean": {c: float(m[m.cls == c].cy.mean()) for c in ("normal", "defect")},
        "angle_median": float(m.angle.median()),
    }
print(json.dumps(summary, ensure_ascii=False, indent=1))
json.dump(summary, open(f"{FIG}/polygon_summary.json", "w"), ensure_ascii=False, indent=1)

# ---------- 圖 13：頂點數 + 非四邊形範例 ----------
fig = plt.figure(figsize=(15, 7.5))
for i, mod in enumerate(("EO", "IR")):
    ax = fig.add_subplot(2, 4, 1 + 4 * i)
    vc = df[df.modality == mod].n_vertices.value_counts().sort_index()
    bars = ax.bar([str(v) for v in vc.index], vc.values, color=[AQUA if v == 4 else GRAY for v in vc.index], width=0.6)
    ax.set_yscale("log"); ax.set_ylim(top=vc.max() * 5)
    for b, v in zip(bars, vc.values):
        ax.text(b.get_x() + b.get_width() / 2, v * 1.15, f"{v:,}\n({v / vc.sum():.1%})", ha="center", fontsize=8)
    ax.set_title(f"{mod}：每個框有幾個點"); ax.set_xlabel("頂點數")
    odd = df[(df.modality == mod) & (df.n_vertices != 4)].sample(3, random_state=0)
    for j, r in enumerate(odd.itertuples()):
        a = fig.add_subplot(2, 4, 2 + j + 4 * i)
        im = Image.open(f"{TRAIN}/{mod}/image/{r.file}.jpg").convert("RGB")
        p = np.array(json.loads(r.points)); x0, y0 = p.min(0) - 30; x1, y1 = p.max(0) + 30
        a.imshow(im.crop((max(x0, 0), max(y0, 0), min(x1, r.W), min(y1, r.H))))
        q = p - [max(x0, 0), max(y0, 0)]
        a.plot(*np.vstack([q, q[:1]]).T, color=RED, lw=1.5); a.scatter(*q.T, s=18, color=RED, zorder=3)
        a.set_title(f"{r.file} #{r.idx + 1}：{r.n_vertices} 點（{r.label}）", fontsize=9); a.axis("off")
fig.suptitle("99% 的框是 4 個點；其餘多為貼邊或被切掉一角的面板", x=0.01, ha="left", fontsize=13)
fig.tight_layout(); fig.savefig(f"{FIG}/13_vertex_count.png"); plt.close(fig)

# ---------- 圖 14：位置分布 ----------
fig, axes = plt.subplots(2, 3, figsize=(16, 8.5))
for i, mod in enumerate(("EO", "IR")):
    m = df[df.modality == mod]
    for j, (c, title) in enumerate((("normal", "正常面板"), ("defect", DEFECT[mod]))):
        ax = axes[i, j]; s = m[m.cls == c]
        h = ax.hist2d(s.cx, s.cy, bins=[16, 9 if mod == "EO" else 12], range=[[0, 1], [0, 1]], cmap="Blues", density=True)
        ax.invert_yaxis(); ax.grid(False); ax.set_aspect(1080 / 1920 if mod == "EO" else 512 / 640)
        ax.set_title(f"{mod} {title} 中心點（n={len(s):,}）"); ax.set_xlabel("x（左 → 右）"); ax.set_ylabel("y（上 → 下）")
        fig.colorbar(h[3], ax=ax, shrink=0.75, label="密度")
    ax = axes[i, 2]
    for c, col, lab in (("normal", AQUA, "正常"), ("defect", RED, DEFECT[mod])):
        s = m[m.cls == c]
        ax.hist(s.cx, bins=20, range=(0, 1), histtype="step", lw=2, color=col, density=True, label=f"{lab} x")
        ax.hist(s.cy, bins=20, range=(0, 1), histtype="step", lw=2, ls="--", color=col, density=True, label=f"{lab} y")
    ax.axhline(1, color=GRAY, lw=1, ls=":"); ax.text(0.01, 1.03, "均勻分布基準", color=GRAY, fontsize=8)
    ax.set_title(f"{mod} x / y 邊際分布（實線 x，虛線 y）"); ax.set_xlabel("正規化座標"); ax.legend(frameon=False, fontsize=8, ncol=2)
fig.suptitle("面板在畫面中的位置：是否偏向某一側", x=0.01, ha="left", fontsize=13)
fig.tight_layout(); fig.savefig(f"{FIG}/14_spatial_distribution.png"); plt.close(fig)

# ---------- 圖 15：面積 ----------
fig, axes = plt.subplots(2, 3, figsize=(16, 8))
for i, mod in enumerate(("EO", "IR")):
    m = df[df.modality == mod]
    ax = axes[i, 0]
    for c, col, lab in (("normal", AQUA, "正常"), ("defect", RED, DEFECT[mod])):
        v = m[m.cls == c].area_ratio * 100
        ax.hist(v, bins=np.logspace(-2, 1.5, 50), color=col, alpha=0.65, weights=np.full(len(v), 100 / len(v)),
                label=f"{lab}（n={len(v):,}，中位 {v.median():.2f}%）")
    ax.set_xscale("log"); ax.set_xlabel("單片面板面積 / 整張影像（%，log 軸）"); ax.set_ylabel("佔該類別的 %")
    ax.set_title(f"{mod} 單片面板大小"); ax.legend(frameon=False)
    ax = axes[i, 1]
    sub = m.drop_duplicates("file")
    sc = ax.scatter(sub.panels_in_image, sub.image_coverage * 100, s=10, alpha=0.5, color=BLUE, linewidths=0)
    ax.set_xlabel("該影像的面板數"); ax.set_ylabel("面板覆蓋整張影像的比例（%）")
    ax.set_title(f"{mod} 每張影像：面板數 vs 覆蓋率")
    ax = axes[i, 2]
    upright = (m.angle > 45) & (m.angle < 135)
    tilt = np.minimum.reduce([m.angle, (m.angle - 90).abs(), 180 - m.angle])
    for msk, col, lab in ((upright, BLUE, "直立（長邊垂直）"), (~upright, "#eb6834", "橫躺（長邊水平）")):
        ax.hist(tilt[msk], bins=30, range=(0, 15), color=col, alpha=0.7, label=f"{lab} {msk.mean():.0%}")
    ax.set_xlabel("偏離水平／垂直的角度（度）"); ax.set_ylabel("面板數"); ax.set_title(f"{mod} 面板方向與傾斜"); ax.legend(frameon=False)
fig.suptitle("面積：一張影像裡面板很多時，每片就很小", x=0.01, ha="left", fontsize=13)
fig.tight_layout(); fig.savefig(f"{FIG}/15_area_distribution.png"); plt.close(fig)

# ---------- Embedding Atlas 資料：一個點＝一片面板，放在它在影像裡的位置 ----------
keep = pd.concat([
    df[df.cls == "defect"],
    df[df.n_vertices != 4],
    df[(df.cls == "normal") & (df.n_vertices == 4)].groupby("modality").sample(4000, random_state=0),
]).drop_duplicates(["modality", "file", "idx"]).reset_index(drop=True)

cache = {}
def crop(r):
    key = (r.modality, r.file)
    if key not in cache:
        cache.clear(); cache[key] = Image.open(f"{TRAIN}/{r.modality}/image/{r.file}.jpg").convert("RGB")
    im = cache[key]; p = np.array(json.loads(r.points)); pad = 0.15 * max(np.ptp(p[:, 0]), np.ptp(p[:, 1]))
    x0, y0 = np.maximum(p.min(0) - pad, 0); x1, y1 = np.minimum(p.max(0) + pad, [r.W, r.H])
    c = im.crop((int(x0), int(y0), int(x1), int(y1))).copy(); dr = ImageDraw.Draw(c)
    dr.line([tuple(q) for q in (np.vstack([p, p[:1]]) - [x0, y0])], fill=(227, 73, 72) if r.cls == "defect" else (27, 175, 122), width=3)
    c.thumbnail((192, 192)); b = io.BytesIO(); c.save(b, "JPEG", quality=80)
    return {"bytes": b.getvalue()}

keep = keep.sort_values(["modality", "file"]).reset_index(drop=True)
keep["image"] = [crop(r) for r in keep.itertuples()]
keep["x"] = keep.cx + np.where(keep.modality == "IR", 1.25, 0)
keep["y"] = -keep.cy
keep["area_pct"] = (keep.area_ratio * 100).round(3)
keep["shape"] = np.where(keep.n_vertices == 4, "4 點", keep.n_vertices.astype(str) + " 點")
cols = ["modality", "file", "idx", "label", "cls", "shape", "n_vertices", "area_pct", "cx", "cy", "aspect", "angle",
        "touches_border", "panels_in_image", "image_coverage", "reason", "x", "y", "image"]
keep[cols].to_parquet(f"{EMB}/panels_atlas.parquet", index=False)
print("atlas points:", len(keep), keep.groupby(["modality", "cls"]).size().to_dict())
