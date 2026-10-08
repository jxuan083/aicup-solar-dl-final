"""DINOv2 image embeddings for train + test (EO / IR) -> UMAP -> parquet for Embedding Atlas.
Run: uv run --with embedding-atlas --with transformers --with torch --with umap-learn --with pandas --with pyarrow --with pillow python eda/embed.py
Then: embedding-atlas eda/embeddings/atlas.parquet --x x --y y --text label_text
"""
import glob, json, os
import numpy as np
import pandas as pd
import torch
from PIL import Image
from transformers import AutoImageProcessor, AutoModel
import umap

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "eda/embeddings")
os.makedirs(OUT, exist_ok=True)
SPLITS = {"train": os.path.join(ROOT, "9_16_train_set/train"), "test": os.path.join(ROOT, "9_30_test_set/test")}
DEFECT = {"EO": "crack", "IR": "hotspot"}

device = "mps" if torch.backends.mps.is_available() else "cpu"
proc = AutoImageProcessor.from_pretrained("facebook/dinov2-small")
model = AutoModel.from_pretrained("facebook/dinov2-small").to(device).eval()


def saturation(im):
    a = np.asarray(im.convert("RGB").resize((160, 128)), dtype=np.int16)
    fg = a[a.max(-1) > 8]
    return float((fg.max(-1) - fg.min(-1)).mean()) if len(fg) else 0.0, 1 - len(fg) / (160 * 128), float(fg.mean()) if len(fg) else 0.0


rows, feats = [], []
for split, base in SPLITS.items():
    for mod in ("EO", "IR"):
        paths = sorted(glob.glob(f"{base}/{mod}/image/*.jpg"))
        for i in range(0, len(paths), 32):
            batch = paths[i:i + 32]
            ims = [Image.open(p).convert("RGB") for p in batch]
            with torch.no_grad():
                out = model(**proc(images=ims, return_tensors="pt").to(device))
            f = torch.cat([out.last_hidden_state[:, 0], out.last_hidden_state[:, 1:].mean(1)], 1)
            feats.append(torch.nn.functional.normalize(f, dim=1).cpu().numpy())
            for p, im in zip(batch, ims):
                stem = os.path.basename(p)[:-4]
                sat, black, bright = saturation(im)
                r = dict(id=f"{split}/{mod}/{stem}", split=split, modality=mod, file=stem,
                         group=f"{split}-{mod}", pseudocolor=bool(mod == "IR" and sat > 30),
                         black_ratio=round(black, 3), brightness=round(bright, 1),
                         n_panels=None, n_defects=None, defect="unknown")
                lbl = f"{base}/{mod}/label/{stem}.json"
                if os.path.exists(lbl):
                    shapes = json.load(open(lbl))["shapes"]
                    r["n_panels"] = len(shapes)
                    r["n_defects"] = sum(s["label"] == DEFECT[mod] for s in shapes)
                    r["defect"] = "defect" if r["n_defects"] else "normal"
                r["label_text"] = f"{r['id']} | {r['defect']} | panels={r['n_panels']} | pseudo={r['pseudocolor']}"
                thumb = im.copy(); thumb.thumbnail((256, 256))
                tp = os.path.join(OUT, "thumbs", f"{split}_{mod}_{stem}.jpg")
                os.makedirs(os.path.dirname(tp), exist_ok=True); thumb.save(tp, quality=80)
                r["thumb"] = tp
                rows.append(r)
        print(split, mod, len(paths), flush=True)

X = np.concatenate(feats)
df = pd.DataFrame(rows)
np.save(os.path.join(OUT, "dinov2_small.npy"), X)

# 每個模態各自做 UMAP（EO 與 IR 本來就分很開，一起做會只看到兩坨）
df["x"], df["y"] = np.nan, np.nan
for mod in ("EO", "IR"):
    m = (df.modality == mod).values
    xy = umap.UMAP(n_neighbors=15, min_dist=0.1, metric="cosine", random_state=0).fit_transform(X[m])
    df.loc[m, "x"], df.loc[m, "y"] = xy[:, 0] + (0 if mod == "EO" else np.ptp(xy[:, 0]) * 1.3), xy[:, 1]

# 影像 bytes 給 Embedding Atlas 顯示縮圖
df["image"] = [{"bytes": open(p, "rb").read()} for p in df.thumb]
df.to_parquet(os.path.join(OUT, "atlas.parquet"), index=False)
df.drop(columns=["image"]).to_csv(os.path.join(OUT, "meta.csv"), index=False)
print("saved", len(df))
