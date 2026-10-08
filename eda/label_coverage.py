"""Are partial / faint panels labelled? Measures border-touching labels and foreground pixels not covered by any label."""
import glob, json, os, numpy as np
from PIL import Image, ImageDraw
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
res = {}
for mod in ("EO", "IR"):
    rows = []
    for f in sorted(glob.glob(f"{ROOT}/9_16_train_set/train/{mod}/label/*.json")):
        d = json.load(open(f)); W, H = d["imageWidth"], d["imageHeight"]; stem = os.path.basename(f)[:-5]
        g = np.asarray(Image.open(f"{ROOT}/9_16_train_set/train/{mod}/image/{stem}.jpg").convert("L"))
        mask = Image.new("L", (W, H), 0); dr = ImageDraw.Draw(mask)
        border = 0
        for s in d["shapes"]:
            p = np.array(s["points"]); dr.polygon([tuple(q) for q in p], fill=1)
            if (p[:, 0] <= 3).any() or (p[:, 1] <= 3).any() or (p[:, 0] >= W - 4).any() or (p[:, 1] >= H - 4).any(): border += 1
        m = np.asarray(mask).astype(bool); fg = g > 15
        uncovered = (fg & ~m).sum() / max(fg.sum(), 1)
        rows.append((stem, len(d["shapes"]), border, uncovered))
    res[mod] = rows
    b = np.array([r[2] for r in rows]); n = np.array([r[1] for r in rows]); u = np.array([r[3] for r in rows])
    print(f"{mod}: 碰到影像邊緣的標註 {b.sum()}/{n.sum()}（{b.sum()/n.sum():.0%}）")
    print(f"    前景像素沒被任何框蓋到的比例：中位 {np.median(u):.1%}，>10% 的影像 {(u>0.1).sum()} 張，>25% 的 {(u>0.25).sum()} 張")
    worst = sorted(rows, key=lambda r: -r[3])[:5]
    print("    最多未標前景的影像:", [(w[0], f"{w[3]:.0%}") for w in worst])
json.dump({m: [(r[0], r[3]) for r in v] for m, v in res.items()}, open(f"{ROOT}/eda/embeddings/uncovered.json", "w"))
