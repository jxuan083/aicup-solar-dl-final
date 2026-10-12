"""Does contrast enhancement help on the ordinary grayscale IR (train + 496 gray test images)?
Same 160 hotspot images / features as pseudocolor_sim.py, no pseudocolor step."""
import glob, json, os, sys
import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import pseudocolor_sim as S  # noqa: E402
from pseudocolor_convert import FG  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
rng = np.random.default_rng(0)


def equalize_fg(g, fg):
    """Global histogram equalisation computed on panel pixels only."""
    v = g[fg]; hist = np.bincount(v, minlength=256).astype(float); cdf = np.cumsum(hist) / hist.sum()
    out = np.zeros_like(g); out[fg] = (cdf[v] * 254 + 1).astype(np.uint8); return out


def clahe(g, fg):
    out = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8)).apply(g); out[~fg] = 0; return out


files = [os.path.basename(p)[:-5] for p in glob.glob(f"{ROOT}/9_16_train_set/train/IR/label/*.json")]
hot = [f for f in files if any(s["label"] == "hotspot" for s in json.load(open(f"{ROOT}/9_16_train_set/train/IR/label/{f}.json"))["shapes"])]
M = {"原始黑白": [], "全域直方圖等化": [], "CLAHE（局部等化）": []}
for f in rng.choice(hot, 160, replace=False):
    d = json.load(open(f"{ROOT}/9_16_train_set/train/IR/label/{f}.json"))
    g = cv2.imread(f"{ROOT}/9_16_train_set/train/IR/image/{f}.jpg", 0); fg = g > FG
    for k, im in zip(M, [g, equalize_fg(g, fg), clahe(g, fg)]): M[k] += S.features(im, d["shapes"])
res = {}
print(f"{'方法':<16}{'AUC':>8}{'保留80%熱點需留':>16}{'保留95%熱點需留':>16}")
for k, F in M.items():
    F = np.array(F, float); h = F[:, 0] == 1; sc = F[:, 1]; o = np.argsort(-sc); hh = h[o]; tp = np.cumsum(hh); n = len(sc)
    keep = {r: (np.searchsorted(tp, r * h.sum()) + 1) / n for r in (0.8, 0.95)}
    res[k] = dict(auc=float(S.auc(sc[h], sc[~h])), keep80=keep[0.8], keep95=keep[0.95])
    print(f"{k:<16}{res[k]['auc']:>8.3f}{keep[0.8]:>15.1%}{keep[0.95]:>15.1%}")
json.dump(res, open(f"{ROOT}/eda/embeddings/gray_enhance_sim.json", "w"), ensure_ascii=False, indent=1)
