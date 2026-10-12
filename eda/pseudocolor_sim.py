"""Does a conversion make hotspots easier to separate? Simulate the test pseudocolor on labelled train IR:
gray -> level/span compression with ~10% saturation -> inferno RGB (+JPEG) -> convert back with each method ->
per-panel hotspot features -> AUC(hotspot vs normal). Model-free proxy; the real check is the downstream model.
"""
import glob, json, os, sys
import cv2
import numpy as np
from matplotlib import colormaps

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from pseudocolor_convert import FG, invert_palette, luminance, match_fg, stretch_fg, train_ir_cdf  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
LUT8 = (colormaps["inferno"](np.linspace(0, 1, 256))[:, :3] * 255).astype(np.uint8)
rng = np.random.default_rng(0)


def to_pseudo(g, fg):
    """Mimic the test images: foreground 5th pct -> palette ~100, 90th pct -> 255 (top ~10% saturated)."""
    v = g[fg].astype(np.float32); lo, hi = np.quantile(v, [0.05, 0.90])
    idx = np.clip(100 + (g.astype(np.float32) - lo) / max(hi - lo, 1) * 155, 0, 255).astype(np.uint8)
    rgb = LUT8[idx]; rgb[~fg] = 0
    ok, enc = cv2.imencode(".jpg", rgb[..., ::-1], [cv2.IMWRITE_JPEG_QUALITY, 90])
    return cv2.imdecode(enc, 1)[..., ::-1]


def auc(pos, neg):
    s = np.concatenate([pos, neg]); r = s.argsort().argsort() + 1
    return (r[:len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg))


def features(gray, shapes):
    """Per panel: hot contrast = p99 - median inside panel; relative heat = panel median - median of all panels."""
    meds, rows = [], []
    for s in shapes:
        m = np.zeros(gray.shape, np.uint8); cv2.fillPoly(m, [np.round(np.array(s["points"])).astype(np.int32)], 1)
        v = gray[m.astype(bool)]
        if len(v) < 20: continue
        med = np.median(v); meds.append(med); rows.append((s["label"] == "hotspot", np.percentile(v, 99) - med, med))
    allmed = np.median(meds) if meds else 0
    return [(h, c, m - allmed) for h, c, m in rows]


if __name__ == "__main__":
    cdf = train_ir_cdf()
    files = [os.path.basename(p)[:-5] for p in glob.glob(f"{ROOT}/9_16_train_set/train/IR/label/*.json")]
    hot = [f for f in files if any(s["label"] == "hotspot" for s in json.load(open(f"{ROOT}/9_16_train_set/train/IR/label/{f}.json"))["shapes"])]
    sel = rng.choice(hot, 160, replace=False)
    methods = ["原始 train 灰階（上限參考）", "(a) 一般轉灰階", "(b) 色表反查", "(c) 反查＋強制對齊（白斑）", "(d) 一般轉灰階＋線性拉伸"]
    feats = {k: [] for k in methods}
    for f in sel:
        d = json.load(open(f"{ROOT}/9_16_train_set/train/IR/label/{f}.json"))
        g = cv2.imread(f"{ROOT}/9_16_train_set/train/IR/image/{f}.jpg", 0); fg = g > FG
        rgb = to_pseudo(g, fg); fg2 = rgb.max(2) > FG
        a = luminance(rgb); a[~fg2] = 0; b = invert_palette(rgb); b[~fg2] = 0
        outs = [g, a, b, match_fg(b, cdf, fg2), stretch_fg(a, cdf, fg2)]
        for k, im in zip(methods, outs): feats[k] += features(im, d["shapes"])
    print(f"{len(sel)} 張有 hotspot 的 train IR，模擬偽色後轉回；AUC：熱點面板 vs 正常面板")
    print(f"{'方法':<22}{'局部熱點對比':>10}{'比鄰板熱':>10}{'兩者相加':>10}")
    for k in methods:
        F = np.array(feats[k], dtype=float); h = F[:, 0] == 1
        z = lambda x: (x - x.mean()) / (x.std() + 1e-9)
        comb = z(F[:, 1]) + z(F[:, 2])
        print(f"{k:<22}{auc(F[h, 1], F[~h, 1]):>10.3f}{auc(F[h, 2], F[~h, 2]):>10.3f}{auc(comb[h], comb[~h]):>10.3f}")
    print("hotspot 面板數", int(np.sum(np.array(feats[methods[0]])[:, 0])), "正常面板數", int(np.sum(1 - np.array(feats[methods[0]])[:, 0])))
    # 存給儀表板：每種方法的 AUC 與固定召回率下「每抓到 1 片熱點誤抓幾片正常面板」
    out = {}
    for k in methods:
        F = np.array(feats[k], dtype=float); h = F[:, 0] == 1; sc = F[:, 1]; o = np.argsort(-sc); hh = h[o]
        tp, fp = np.cumsum(hh), np.cumsum(~hh)
        fpr = {str(r): float(fp[np.searchsorted(tp, r * h.sum())] / tp[np.searchsorted(tp, r * h.sum())]) for r in (0.5, 0.8, 0.95)}
        out[k] = dict(auc=float(auc(sc[h], sc[~h])), fp_per_tp=fpr)
    json.dump(dict(n_hot=int(h.sum()), n_ok=int((~h).sum()), methods=out), open(f"{ROOT}/eda/embeddings/pseudo_sim.json", "w"), ensure_ascii=False, indent=1)
