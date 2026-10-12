"""One-page overview of the training data (eda/overview.html): what a sample is, what kinds of photos exist,
what the answers look like (boxes, classes, reasons), where panels/defects sit, how near-duplicates arise,
and how test differs. Every section opens with its takeaway.

    python eda/overview.py   (needs eda/embeddings/{meta.csv, dinov2_small.npy, dup_groups.json})
"""
import base64
import collections
import glob
import io
import json
import os

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TR = os.path.join(ROOT, "9_16_train_set/train")
TE = os.path.join(ROOT, "9_30_test_set/test")
E = os.path.join(ROOT, "eda/embeddings")
FAR = 40
OK, BAD = (27, 175, 122), (227, 73, 72)


def b64(im, q=80):
    b = io.BytesIO(); im.convert("RGB").save(b, "JPEG", quality=q)
    return "data:image/jpeg;base64," + base64.b64encode(b.getvalue()).decode()


def load(mod, f):
    return json.load(open(f"{TR}/{mod}/label/{f}.json"))


def drawn(mod, f, w=520, crop=True, base=TR):
    im = Image.open(f"{base}/{mod}/image/{f}.jpg").convert("RGB")
    lp = f"{base}/{mod}/label/{f}.json"
    if os.path.exists(lp):
        d = json.load(open(lp)); dr = ImageDraw.Draw(im); lw = max(2, im.width // 400)
        for s in d["shapes"]:
            bad = s["label"] != "solar_panel"
            dr.line([tuple(p) for p in s["points"] + s["points"][:1]], fill=BAD if bad else OK, width=lw * (3 if bad else 1))
        if crop:
            P = np.vstack([np.array(s["points"]) for s in d["shapes"]]); pad = 0.03 * im.width
            x0, y0 = np.maximum(P.min(0) - pad, 0); x1, y1 = np.minimum(P.max(0) + pad, im.size)
            im = im.crop((int(x0), int(y0), int(x1), int(y1)))
    im.thumbnail((w, w)); return b64(im)


def panel_crop(mod, f, pts, size=150):
    im = Image.open(f"{TR}/{mod}/image/{f}.jpg").convert("RGB"); p = np.array(pts)
    pad = 0.1 * max(np.ptp(p[:, 0]), np.ptp(p[:, 1])) + 4
    x0, y0 = np.maximum(p.min(0) - pad, 0); x1, y1 = np.minimum(p.max(0) + pad, im.size)
    c = im.crop((int(x0), int(y0), int(x1), int(y1))); c.thumbnail((size, size)); return b64(c)


# ---------------- 統計 ----------------
rows = []
for mod in ("EO", "IR"):
    for fp in sorted(glob.glob(f"{TR}/{mod}/label/*.json")):
        d = json.load(open(fp)); f = os.path.basename(fp)[:-5]; W, H = d["imageWidth"], d["imageHeight"]
        for s in d["shapes"]:
            p = np.array(s["points"]); x, y = p[:, 0], p[:, 1]
            rows.append(dict(mod=mod, f=f, label=s["label"], nv=len(p), cx=x.mean() / W, cy=y.mean() / H,
                             area=0.5 * abs(np.dot(x, np.roll(y, 1)) - np.dot(y, np.roll(x, 1))) / (W * H),
                             reason=s.get("reason") or "", pts=s["points"]))
df = pd.DataFrame(rows)
df["n_img"] = df.groupby(["mod", "f"]).f.transform("size")
df["far"] = df.n_img > FAR
imgs = df.groupby(["mod", "f"]).agg(n=("label", "size"), bad=("label", lambda s: (s != "solar_panel").sum())).reset_index()
imgs["far"] = imgs.n > FAR

S = {}
for mod in ("EO", "IR"):
    m = df[df["mod"] == mod]; im = imgs[imgs["mod"] == mod]
    S[mod] = dict(panels=len(m), bad=int((m.label != "solar_panel").sum()), quad=(m.nv == 4).mean(),
                  near=int((~im.far).sum()), far=int(im.far.sum()), bad_imgs=int((im.bad > 0).sum()),
                  near_bad=int(m[~m.far & (m.label != "solar_panel")].shape[0]), far_bad=int(m[m.far & (m.label != "solar_panel")].shape[0]),
                  near_area=m[~m.far].area.median() * 100, far_area=m[m.far].area.median() * 100,
                  per_img_near=float(im[~im.far].n.median()), per_img_far=float(im[im.far].n.median()))
DEF = {"EO": "crack", "IR": "hotspot"}


# 位置熱圖（12×8 格）
def grid(sel, nx=12, ny=8):
    g = np.zeros((ny, nx))
    for r in sel.itertuples(): g[min(int(r.cy * ny), ny - 1), min(int(r.cx * nx), nx - 1)] += 1
    return (g / g.sum() * 100)


heat = {(mod, c): grid(df[(df["mod"] == mod) & ((df.label != "solar_panel") == (c == "bad"))]) for mod in ("EO", "IR") for c in ("ok", "bad")}


def heat_html(g, rgb, title, n):
    mx = g.max(); cells = "".join(
        f'<div title="{v:.1f}%" style="background:rgba({rgb},{0.06 + 0.9 * v / mx:.2f})"></div>' for v in g.ravel())
    return f'<figure class="heat"><figcaption>{title}<span>n={n:,}</span></figcaption><div class="hg">{cells}</div></figure>'


# 原因文字
reasons = {}
for mod in ("EO", "IR"):
    R = df[(df["mod"] == mod) & (df.label != "solar_panel")].reason.tolist()
    reasons[mod] = dict(n=len(R), kinds=len(set(R)), top=collections.Counter(R).most_common(5),
                        lens=(min(map(len, R)), int(np.median(list(map(len, R)))), max(map(len, R))))
ir = df[(df["mod"] == "IR") & (df.label == "hotspot")]
diode = ir.reason.str.contains("二極體|電池串|整串")
latent = ~diode & ir.reason.str.contains("隱裂|電性異常")
crack_ = ~diode & ~latent & ir.reason.str.contains("破裂|破損")
ir_types = [("破裂／破損 → 電阻上升 → 發熱", crack_), ("隱裂或電性異常", latent), ("旁路二極體／整串電池異常", diode)]  # 互斥，與 dashboard.py 相同
ir_types = [(t, int(m.sum()), ir[m].reason.value_counts().index[0] if m.sum() else "") for t, m in ir_types]
other = len(ir) - sum(n for _, n, _ in ir_types)

# 近重複
meta = pd.read_csv(f"{E}/meta.csv"); X = np.load(f"{E}/dinov2_small.npy")
dup = json.load(open(f"{E}/dup_groups.json"))["groups"]
eo = meta[(meta.split == "train") & (meta.modality == "EO")].sort_values("file")
A = X[eo.index]; Sim = A @ A.T; np.fill_diagonal(Sim, -1); nn = pd.Series(Sim.max(1), index=eo.file.values)
eo_img = imgs[imgs["mod"] == "EO"].set_index("f")
dup_rate = {
    "全部": (nn > 0.98).mean(), "近拍": (nn[~eo_img.loc[nn.index].far.values] > 0.98).mean(),
    "遠拍": (nn[eo_img.loc[nn.index].far.values] > 0.98).mean(),
    "有 crack": (nn[eo_img.loc[nn.index].bad.values > 0] > 0.98).mean(), "無 crack": (nn[eo_img.loc[nn.index].bad.values == 0] > 0.98).mean(),
}
gs = pd.Series(dup); gsize = gs.map(gs.value_counts())
# 示範：一張有 crack 的近拍照片＋它在 train 裡最相似的 5 張（同一片壞面板被重複拍）
files = list(eo.file.values); seed = "train_0146"; i0 = files.index(seed)
order = [i0] + [int(j) for j in np.argsort(-Sim[i0])[:5]]
dup_strip = [(files[j], drawn("EO", files[j], 380), float(Sim[i0, j]) if j != i0 else 1.0) for j in order]
nn_test = []
for mod in ("EO", "IR"):
    tm = meta[(meta.split == "test") & (meta.modality == mod)]; tr = meta[(meta.split == "train") & (meta.modality == mod)]
    nn_test.append((mod, float(np.median((X[tm.index] @ X[tr.index].T).max(1)))))
nn_train = {"EO": float(np.median(nn)), "IR": None}
iri = meta[(meta.split == "train") & (meta.modality == "IR")]; B = X[iri.index]; SB = B @ B.T; np.fill_diagonal(SB, -1)
nn_train["IR"] = float(np.median(SB.max(1)))

# 範例
near_f = "train_0001"
far_f = imgs[(imgs["mod"] == "EO") & imgs.far].f.sample(1, random_state=4).iloc[0]
ir_far_bad = imgs[(imgs["mod"] == "IR") & imgs.far & (imgs.bad > 0)].f.sample(1, random_state=5).iloc[0]
pseudo = meta[(meta.split == "test") & (meta.modality == "IR") & meta.pseudocolor].file.sample(2, random_state=1).tolist()
gray_te = meta[(meta.split == "test") & (meta.modality == "IR") & ~meta.pseudocolor].file.sample(1, random_state=1).tolist()
eo_te = meta[(meta.split == "test") & (meta.modality == "EO")].file.sample(2, random_state=2).tolist()
ex = {k: [panel_crop(r.mod, r.f, r.pts) for r in v.itertuples()] for k, v in {
    "ok_eo": df[(df["mod"] == "EO") & (df.label == "solar_panel") & ~df.far].sample(5, random_state=1),
    "crack": df[df.label == "crack"].sample(5, random_state=2),
    "ok_ir": df[(df["mod"] == "IR") & (df.label == "solar_panel") & ~df.far].sample(5, random_state=3),
    "hot": df[df.label == "hotspot"].sample(5, random_state=4),
}.items()}
ans = load("EO", near_f)["shapes"][0]
ans_json = json.dumps({"label": ans["label"], "points": [[round(v) for v in p] for p in ans["points"]], "reason": ans["reason"]}, ensure_ascii=False)


def bar(label, v, total, color, unit="", fmt="{:,}"):
    return (f'<div class="bar"><span class="bl">{label}</span><span class="tr"><span style="width:{100 * v / total:.1f}%;background:{color}"></span></span>'
            f'<span class="bv">{fmt.format(v)}{unit}</span></div>')


imgs_html = lambda L, cls="": "".join(f'<img class="{cls}" src="{s}" alt="">' for s in L)
E_, I_ = S["EO"], S["IR"]
total_bad = E_["bad"] + I_["bad"]
html = f"""<!doctype html><html lang="zh-Hant"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>訓練資料總覽</title><style>
:root{{--bg:#f4f3ef;--card:#fcfcfb;--ink:#0b0b0b;--ink2:#52514e;--ink3:#8a8984;--line:#e3e2dc;--ok:#1baf7a;--bad:#e34948;--blue:#2a78d6;--test:#eb6834;--code:#f0efe9}}
@media (prefers-color-scheme:dark){{:root:not([data-theme="light"]){{--bg:#121211;--card:#1a1a19;--ink:#fff;--ink2:#c3c2b7;--ink3:#8a8984;--line:#33332f;--blue:#3987e5;--test:#d95926;--code:#242422}}}}
*{{box-sizing:border-box}}body{{margin:0;background:var(--bg);color:var(--ink);font:15px/1.65 -apple-system,"PingFang TC","Heiti TC",sans-serif}}
main{{max-width:1120px;margin:0 auto;padding:32px 16px 80px}}
h1{{font-size:28px;margin:0}}.lead{{color:var(--ink2);margin:6px 0 20px}}
.kpis{{display:grid;grid-template-columns:repeat(auto-fit,minmax(170px,1fr));gap:10px;margin-bottom:22px}}
.kpi{{background:var(--card);border:1px solid var(--line);border-radius:12px;padding:14px 16px}}.kpi b{{font-size:28px;display:block;line-height:1.15}}.kpi span{{color:var(--ink2);font-size:13px}}
nav{{display:flex;gap:8px;flex-wrap:wrap;margin-bottom:22px}}nav a{{color:var(--ink2);text-decoration:none;border:1px solid var(--line);border-radius:999px;padding:3px 12px;font-size:13px;background:var(--card)}}
section{{background:var(--card);border:1px solid var(--line);border-radius:14px;padding:26px;margin-bottom:20px}}
h2{{font-size:12.5px;letter-spacing:.08em;color:var(--ink2);margin:0 0 4px;font-weight:600}}
.claim{{font-size:21px;font-weight:650;margin:0 0 16px;line-height:1.45}}.claim em{{font-style:normal;color:var(--bad)}}
h3{{font-size:15px;margin:22px 0 8px}}p{{color:var(--ink2);margin:6px 0}}
.two{{display:grid;grid-template-columns:1fr 1fr;gap:18px}}.three{{display:grid;grid-template-columns:repeat(3,1fr);gap:14px}}
figure{{margin:0}}figure img{{width:100%;border-radius:8px;display:block;background:#000}}figcaption{{font-size:13px;color:var(--ink2);margin-top:5px}}
.row{{display:flex;gap:8px;flex-wrap:wrap}}.row img{{height:120px;border-radius:7px;border:1px solid var(--line);background:#000}}
.bar{{display:grid;grid-template-columns:150px 1fr 90px;gap:10px;align-items:center;margin:7px 0;font-size:14px}}.bl{{color:var(--ink2)}}
.tr{{height:12px;background:var(--line);border-radius:6px;overflow:hidden}}.tr span{{display:block;height:100%;border-radius:6px}}.bv{{text-align:right;font-variant-numeric:tabular-nums}}
pre{{background:var(--code);border-radius:10px;padding:12px 14px;font-size:13px;overflow:auto;white-space:pre-wrap;word-break:break-all}}
table{{border-collapse:collapse;width:100%;font-size:14px}}td,th{{border-bottom:1px solid var(--line);padding:7px 8px;text-align:left;vertical-align:top}}th{{color:var(--ink2);font-weight:600;font-size:13px}}td.n{{text-align:right;font-variant-numeric:tabular-nums;white-space:nowrap}}
.heats{{display:grid;grid-template-columns:repeat(4,1fr);gap:14px}}.heat figcaption{{display:flex;justify-content:space-between;margin:0 0 6px}}.heat figcaption span{{color:var(--ink3)}}
.hg{{display:grid;grid-template-columns:repeat(12,1fr);gap:2px;aspect-ratio:12/8;border:1px solid var(--line);border-radius:6px;padding:2px}}.hg div{{border-radius:2px}}
.strip{{display:grid;grid-template-columns:repeat(3,1fr);gap:10px}}
.take{{border-left:3px solid var(--blue);padding:4px 0 4px 14px;margin-top:18px}}.take b{{color:var(--ink)}}
.legend{{font-size:13px;color:var(--ink2)}}.dot{{display:inline-block;width:10px;height:10px;border-radius:2px;margin:0 4px 0 10px;vertical-align:-1px}}
@media(max-width:760px){{.two,.three,.heats{{grid-template-columns:1fr 1fr}}.strip{{grid-template-columns:repeat(3,1fr)}}.bar{{grid-template-columns:100px 1fr 70px}}}}
</style></head><body><main>
<h1>訓練資料總覽</h1>
<p class="lead">AI CUP 2026 太陽能板瑕疵檢測｜train 1,046 組（EO 可見光＋IR 熱影像）。<span class="legend">框的顏色：<span class="dot" style="background:var(--ok)"></span>正常面板<span class="dot" style="background:var(--bad)"></span>瑕疵</span></p>
<div class="kpis">
<div class="kpi"><b>1,046</b><span>組照片（每組 EO＋IR 各一張）</span></div>
<div class="kpi"><b>{E_['panels'] + I_['panels']:,}</b><span>片面板被框出來</span></div>
<div class="kpi"><b>{total_bad}</b><span>片有瑕疵（crack {E_['bad']}、hotspot {I_['bad']}）</span></div>
<div class="kpi"><b>{(E_['bad'] + I_['bad']) / (E_['panels'] + I_['panels']):.1%}</b><span>瑕疵佔所有面板</span></div>
<div class="kpi"><b>696</b><span>組 test 照片（沒有答案）</span></div>
</div>
<nav><a href="#s1">一組資料</a><a href="#s2">照片種類</a><a href="#s3">答案：框與類別</a><a href="#s4">答案：原因文字</a><a href="#s5">位置</a><a href="#s6">重複照片</a><a href="#s7">test 差在哪</a></nav>

<section id="s1"><h2>1　一組資料長什麼樣</h2>
<div class="claim">同一個位置用兩台相機各拍一張；答案是「每片面板的 4 個角＋類別＋（瑕疵才有的）原因」</div>
<div class="two"><figure><img src="{drawn('EO', near_f, 560)}"><figcaption>EO 可見光（1920×1080）：找裂痕 crack</figcaption></figure>
<figure><img src="{drawn('IR', near_f, 560)}"><figcaption>IR 熱影像（640×512）：找熱點 hotspot，越亮越熱</figcaption></figure></div>
<h3>答案檔裡的一筆（上圖紅框）</h3><pre>{ans_json}</pre>
<div class="take">兩台相機<b>拍到的範圍不一樣</b>（上圖 EO 只有一排、IR 有兩排），所以 EO 和 IR 的框要分開預測。背景已被主辦方塗黑，只留下面板。</div></section>

<section id="s2"><h2>2　照片有哪幾種</h2>
<div class="claim">兩種：近拍（每張 {E_['per_img_near']:.0f} 片左右的大面板）和遠拍（每張約 {E_['per_img_far']:.0f} 片的小面板）</div>
<div class="two"><figure><img src="{drawn('EO', near_f, 560)}"><figcaption>近拍｜每片約佔整張 {E_['near_area']:.1f}%</figcaption></figure>
<figure><img src="{drawn('EO', far_f, 560)}"><figcaption>遠拍｜每片只佔 {E_['far_area']:.2f}%（已裁掉黑邊放大）</figcaption></figure></div>
<div class="two" style="margin-top:16px"><div><h3>EO</h3>{bar('近拍照片', E_['near'], 1046, 'var(--blue)', ' 張')}{bar('遠拍照片', E_['far'], 1046, 'var(--blue)', ' 張')}{bar('近拍的 crack', E_['near_bad'], E_['bad'], 'var(--bad)', ' 片')}{bar('遠拍的 crack', E_['far_bad'], E_['bad'], 'var(--bad)', ' 片')}</div>
<div><h3>IR</h3>{bar('近拍照片', I_['near'], 1046, 'var(--blue)', ' 張')}{bar('遠拍照片', I_['far'], 1046, 'var(--blue)', ' 張')}{bar('近拍的 hotspot', I_['near_bad'], I_['bad'], 'var(--bad)', ' 片')}{bar('遠拍的 hotspot', I_['far_bad'], I_['bad'], 'var(--bad)', ' 片')}</div></div>
<div class="take"><b>EO 的 crack 全部在近拍照片</b>，遠拍 {E_['far']} 張照片裡一個都沒有；IR 的 hotspot 兩種照片都有。</div></section>

<section id="s3"><h2>3　答案：框與類別</h2>
<div class="claim">框幾乎都是 4 個點（{E_['quad']:.1%}）、框的是<em>整片面板</em>；瑕疵只佔 1–2%</div>
<h3>正常面板 vs 瑕疵面板（從答案框裁出來）</h3>
<table><tr><th style="width:120px">類別</th><th>例子</th></tr>
<tr><td>EO 正常</td><td class="row">{imgs_html(ex['ok_eo'])}</td></tr>
<tr><td>EO crack<br><span style="color:var(--ink3);font-size:12px">裂痕常是細線或局部破損，不明顯</span></td><td class="row">{imgs_html(ex['crack'])}</td></tr>
<tr><td>IR 正常</td><td class="row">{imgs_html(ex['ok_ir'])}</td></tr>
<tr><td>IR hotspot<br><span style="color:var(--ink3);font-size:12px">面板內一塊塊特別亮＝特別熱</span></td><td class="row">{imgs_html(ex['hot'])}</td></tr></table>
<h3>每類有多少</h3>
{bar('EO 正常', E_['panels'] - E_['bad'], E_['panels'], 'var(--ok)', ' 片')}{bar('EO crack', E_['bad'], E_['panels'], 'var(--bad)', ' 片')}
{bar('IR 正常', I_['panels'] - I_['bad'], I_['panels'], 'var(--ok)', ' 片')}{bar('IR hotspot', I_['bad'], I_['panels'], 'var(--bad)', ' 片')}
<div class="take">瑕疵框跟正常面板一樣大，代表<b>任務是「把每片面板框出來，再判斷好壞」</b>，不是找裂痕線條本身。所有看得到的面板都要框，包括被照片邊緣切掉一半的。</div></section>

<section id="s4"><h2>4　答案：原因文字（只有瑕疵才有）</h2>
<div class="claim">原因都是同幾種意思換句話說：EO {reasons['EO']['kinds']} 種寫法、IR {reasons['IR']['kinds']} 種寫法</div>
<div class="two"><div><h3>EO crack（{reasons['EO']['n']} 筆，每句 {reasons['EO']['lens'][0]}–{reasons['EO']['lens'][2]} 字）</h3>
<p>主旨：<b style="color:var(--ink)">模組板破裂 → 傷到內部導電結構</b></p>
<table>{''.join(f'<tr><td class="n">{n}×</td><td>{t}</td></tr>' for t, n in reasons['EO']['top'])}</table></div>
<div><h3>IR hotspot（{reasons['IR']['n']} 筆，每句 {reasons['IR']['lens'][0]}–{reasons['IR']['lens'][2]} 字）</h3>
<p>主旨：<b style="color:var(--ink)">破裂／隱裂 → 電阻上升 → 局部發熱</b>，可再分三種成因：</p>
<table>{''.join(f'<tr><td>{t}</td><td class="n">{n} 筆</td></tr><tr><td colspan="2" style="color:var(--ink2);font-size:13px">例：{e}</td></tr>' for t, n, e in ir_types)}<tr><td>其他</td><td class="n">{other} 筆</td></tr></table></div></div>
<div class="take">評分用 BERTScore 比語意相似度，<b>每類交一句「最像所有答案的句子」就能拿到大部分文字分</b>；IR 若能判斷成因，可以交對應那一類的句子。</div></section>

<section id="s5"><h2>5　位置通常在哪</h2>
<div class="claim">正常面板集中在畫面中間；瑕疵<em>擠在幾個固定位置</em></div>
<p>把畫面切成 12×8 格，顏色越深＝越多面板的中心落在該格（滑鼠移到格子上看百分比）。</p>
<div class="heats">
{heat_html(heat[('EO', 'ok')], '27,175,122', 'EO 正常', E_['panels'] - E_['bad'])}{heat_html(heat[('EO', 'bad')], '227,73,72', 'EO crack', E_['bad'])}
{heat_html(heat[('IR', 'ok')], '27,175,122', 'IR 正常', I_['panels'] - I_['bad'])}{heat_html(heat[('IR', 'bad')], '227,73,72', 'IR hotspot', I_['bad'])}</div>
<div class="take">瑕疵集中是因為<b>同一片壞面板被重複拍了很多次</b>（見下一段），不是瑕疵真的偏好某個位置。模型可能偷學位置，訓練時要做翻轉、平移。</div></section>

<section id="s6"><h2>6　重複照片：什麼情況會出現</h2>
<div class="claim">無人機在同一處懸停或緩慢移動時連續拍了很多張，檔名再被打散</div>
<h3>例：train_0146（有 crack）和它在 train 裡最相似的 5 張</h3>
<div class="strip">{''.join(f'<figure><img src="{s}"><figcaption>{f}{"（基準）" if v == 1.0 else f"　相似度 {v:.3f}"}</figcaption></figure>' for f, s, v in dup_strip)}</div>
<p>檔名編號差很遠，但其實是同一排面板、同一片紅框壞面板，只是無人機位置稍微不同。</p>
<div class="three" style="margin-top:18px">
<div class="kpi"><b>{(nn > 0.97).mean():.0%}</b><span>EO 照片在 train 裡有相似度 &gt;0.97 的近重複</span></div>
<div class="kpi"><b>{int(gsize.median())} 張</b><span>每張照片所屬重複群的中位大小（最大 {int(gsize.max())}）</span></div>
<div class="kpi"><b>約 4%</b><span>近重複照片之間的畫面平移（中位 82 px／1920 px）</span></div></div>
<h3>哪種照片最常重複（EO，相似度 &gt;0.98 的比例）</h3>
{''.join(bar(k, v, 1, 'var(--bad)' if 'crack' in k else 'var(--blue)', '', '{:.0%}') for k, v in dup_rate.items())}
<p style="margin-top:10px">近重複的兩張照片：面板數相同的佔 70%、crack 標註不同的只有 3%、亮度幾乎一樣；檔名編號差距中位 256（被打散了）。</p>
<div class="take"><b>有瑕疵的照片比沒瑕疵的更常被重複拍</b>（{dup_rate['有 crack']:.0%} vs {dup_rate['無 crack']:.0%}），遠拍比近拍更常重複。所以：①隨機切驗證集會讓模型「背答案」、分數虛高，必須依場景分組；②352 個 crack 實際上只來自少數幾片真實的壞面板。</div></section>

<section id="s7"><h2>7　test 跟 train 差在哪</h2>
<div class="claim">test 大多是 train 沒拍過的地方；而且有 200 張熱影像是 train 沒有的彩色偽色</div>
<div class="two"><div>{bar('EO：train 對 train', round(nn_train['EO'], 3), 1, 'var(--blue)', '', '{:.3f}')}{bar('EO：test 對 train', round(nn_test[0][1], 3), 1, 'var(--test)', '', '{:.3f}')}{bar('IR：train 對 train', round(nn_train['IR'], 3), 1, 'var(--blue)', '', '{:.3f}')}{bar('IR：test 對 train', round(nn_test[1][1], 3), 1, 'var(--test)', '', '{:.3f}')}
<p>數值＝與最相似 train 照片的相似度（中位數）。train 內部幾乎都有近重複，test 沒有。</p></div>
<div class="three">{''.join(f'<figure><img src="{drawn("IR", f, 260, False, TE)}"><figcaption>test {f}｜偽色</figcaption></figure>' for f in pseudo)}<figure><img src="{drawn('IR', gray_te[0], 260, False, TE)}"><figcaption>test {gray_te[0]}｜灰階</figcaption></figure></div></div>
<div class="take">test 共 696 組，<b>EO 和 IR 兩張都要交預測</b>。偽色熱影像（200/696 張）要先處理，否則模型沒看過。</div></section>
</main></body></html>"""
open(os.path.join(ROOT, "eda/overview.html"), "w", encoding="utf-8").write(html)
print("written eda/overview.html", round(len(html) / 1e6, 1), "MB")
