"""One-page plain-language label report (eda/report.html): vertex count, location, size, examples.
Run: uv run --with numpy --with pandas --with pillow python eda/report.py
"""
import base64, glob, io, json, os
import numpy as np
import pandas as pd
from PIL import Image, ImageDraw

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TRAIN = os.path.join(ROOT, "9_16_train_set/train")
DEFECT = {"EO": "crack", "IR": "hotspot"}
FAR = 40  # 一張影像超過 40 片面板視為遠拍
rng = np.random.default_rng(3)

rows = []
for mod in ("EO", "IR"):
    for f in sorted(glob.glob(f"{TRAIN}/{mod}/label/*.json")):
        d = json.load(open(f)); W, H = d["imageWidth"], d["imageHeight"]; stem = os.path.basename(f)[:-5]
        for k, s in enumerate(d["shapes"]):
            p = np.array(s["points"], float)
            x, y = p[:, 0], p[:, 1]
            a = 0.5 * abs(np.dot(x, np.roll(y, 1)) - np.dot(y, np.roll(x, 1)))
            rows.append(dict(mod=mod, file=stem, idx=k, label=s["label"], bad=s["label"] != "solar_panel",
                             nv=len(p), area=a / (W * H), cx=x.mean() / W, cy=y.mean() / H, pts=p, W=W, H=H))
df = pd.DataFrame(rows)
df["n_in_img"] = df.groupby(["mod", "file"]).idx.transform("size")
df["shot"] = np.where(df.n_in_img > FAR, "far", "near")


def b64(im, q=82):
    buf = io.BytesIO(); im.save(buf, "JPEG", quality=q); return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode()


def draw_full(mod, stem, max_w=640):
    im = Image.open(f"{TRAIN}/{mod}/image/{stem}.jpg").convert("RGB"); dr = ImageDraw.Draw(im)
    for r in df[(df["mod"] == mod) & (df.file == stem)].itertuples():
        dr.line([tuple(q) for q in np.vstack([r.pts, r.pts[:1]])], fill=(227, 73, 72) if r.bad else (27, 175, 122),
                width=6 if r.bad else max(2, int(im.width / 500)))
    m = df[(df["mod"] == mod) & (df.file == stem)]
    allp = np.vstack(m.pts.values); pad = 0.04 * im.width
    x0, y0 = np.maximum(allp.min(0) - pad, 0); x1, y1 = np.minimum(allp.max(0) + pad, [im.width, im.height])
    im = im.crop((int(x0), int(y0), int(x1), int(y1)))  # 只留有面板的區域，遠拍才看得清楚
    im.thumbnail((max_w * 2, max_w)); return b64(im)


def crop(r, size=200, mark_vertices=False):
    im = Image.open(f"{TRAIN}/{r.mod}/image/{r.file}.jpg").convert("RGB")
    p = r.pts; pad = 0.12 * max(np.ptp(p[:, 0]), np.ptp(p[:, 1])) + 6
    x0, y0 = np.maximum(p.min(0) - pad, 0); x1, y1 = np.minimum(p.max(0) + pad, [r.W, r.H])
    c = im.crop((int(x0), int(y0), int(x1), int(y1))); s = size / max(c.size); c = c.resize((max(1, int(c.width * s)), max(1, int(c.height * s))))
    dr = ImageDraw.Draw(c); q = (p - [int(x0), int(y0)]) * s
    dr.line([tuple(v) for v in np.vstack([q, q[:1]])], fill=(227, 73, 72) if r.bad else (27, 175, 122), width=3)
    if mark_vertices:
        for v in q: dr.ellipse([v[0] - 5, v[1] - 5, v[0] + 5, v[1] + 5], fill=(255, 200, 0), outline=(0, 0, 0))
    return b64(c)


# ---------- 數字 ----------
S = {}
for mod in ("EO", "IR"):
    m = df[df["mod"] == mod]; imgs = m.drop_duplicates("file")
    S[mod] = dict(
        n=len(m), quad=(m.nv == 4).mean(), bad=int(m.bad.sum()),
        near_imgs=int((imgs.shot == "near").sum()), far_imgs=int((imgs.shot == "far").sum()),
        near_panels=int((m.shot == "near").sum()), far_panels=int((m.shot == "far").sum()),
        near_bad=int(m[m.shot == "near"].bad.sum()), far_bad=int(m[m.shot == "far"].bad.sum()),
        near_area=m[m.shot == "near"].area.median() * 100, far_area=m[m.shot == "far"].area.median() * 100,
    )
    # 九宮格：面板中心落在哪一格
    for cls, mask in (("ok", ~m.bad), ("bad", m.bad)):
        g = np.zeros((3, 3))
        for r in m[mask].itertuples(): g[min(int(r.cy * 3), 2), min(int(r.cx * 3), 2)] += 1
        S[mod][f"grid_{cls}"] = (g / g.sum() * 100).round(0).astype(int).tolist()


def grid_html(g, hue):
    mx = max(max(r) for r in g)
    cells = "".join(f'<div class="cell" style="background:rgba({hue},{0.08 + 0.85 * v / mx:.2f});color:{"#fff" if v / mx > 0.55 else "var(--ink)"}">{v}%</div>'
                    for row in g for v in row)
    return f'<div class="grid9">{cells}</div>'


def bar(label, value, total, color, note=""):
    w = 100 * value / total if total else 0
    return (f'<div class="bar"><span class="bl">{label}</span><span class="track"><span class="fill" style="width:{w:.1f}%;background:{color}"></span></span>'
            f'<span class="bv">{value:,}{note}</span></div>')


# ---------- 範例圖 ----------
odd = [crop(r, mark_vertices=True) for r in df[df.nv != 4].sample(4, random_state=1).itertuples()]
quad = [crop(r, mark_vertices=True) for r in df[(df.nv == 4) & (df.shot == "near")].sample(2, random_state=2).itertuples()]
near_eo = df[(df["mod"] == "EO") & (df.shot == "near") & df.bad].file.iloc[0]
far_eo = df[(df["mod"] == "EO") & (df.shot == "far")].file.drop_duplicates().sample(1, random_state=4).iloc[0]
far_ir_bad = df[(df["mod"] == "IR") & (df.shot == "far") & df.bad].file.drop_duplicates().sample(1, random_state=5).iloc[0]
gal = {k: [crop(r) for r in v.itertuples()] for k, v in {
    "crack": df[(df["mod"] == "EO") & df.bad].sample(6, random_state=6),
    "eo_ok": df[(df["mod"] == "EO") & ~df.bad & (df.shot == "near")].sample(6, random_state=7),
    "hot": df[(df["mod"] == "IR") & df.bad].sample(6, random_state=8),
    "ir_ok": df[(df["mod"] == "IR") & ~df.bad & (df.shot == "near")].sample(6, random_state=9),
}.items()}
imgs = lambda L: "".join(f'<img src="{s}">' for s in L)

E, I = S["EO"], S["IR"]
html = f"""<!doctype html><html lang="zh-Hant"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>標註資料報告</title>
<style>
:root{{--bg:#fcfcfb;--card:#fff;--ink:#0b0b0b;--ink2:#52514e;--line:#e6e5e1;--ok:#1baf7a;--bad:#e34948;--blue:#2a78d6}}
@media (prefers-color-scheme:dark){{:root{{--bg:#1a1a19;--card:#242422;--ink:#fff;--ink2:#c3c2b7;--line:#383835}}}}
*{{box-sizing:border-box}} body{{margin:0;background:var(--bg);color:var(--ink);font:16px/1.65 -apple-system,"PingFang TC","Heiti TC",sans-serif}}
main{{max-width:1080px;margin:0 auto;padding:40px 16px 80px}}
h1{{font-size:28px;margin:0 0 6px}} .sub{{color:var(--ink2);margin:0 0 36px}}
section{{background:var(--card);border:1px solid var(--line);border-radius:14px;padding:28px;margin:0 0 24px}}
h2{{font-size:13px;letter-spacing:.08em;color:var(--ink2);margin:0 0 6px;font-weight:600}}
.claim{{font-size:22px;font-weight:600;margin:0 0 18px;line-height:1.45}}
.claim b{{color:var(--bad)}} p{{color:var(--ink2);margin:8px 0}}
.row{{display:flex;gap:28px;flex-wrap:wrap}} .col{{flex:1;min-width:280px}}
.stat{{font-size:44px;font-weight:700;line-height:1.1}} .stat small{{font-size:15px;color:var(--ink2);font-weight:400;display:block;margin-top:4px}}
.bar{{display:grid;grid-template-columns:120px 1fr 88px;align-items:center;gap:10px;margin:8px 0;font-size:14px}}
.track{{height:14px;background:var(--line);border-radius:7px;overflow:hidden}} .fill{{display:block;height:100%;border-radius:7px}}
.bv{{text-align:right;font-variant-numeric:tabular-nums}} .bl{{color:var(--ink2)}}
.grid9{{display:grid;grid-template-columns:repeat(3,1fr);gap:4px;width:210px;aspect-ratio:16/10}}
.cell{{display:flex;align-items:center;justify-content:center;border-radius:6px;font-weight:600;font-size:15px}}
.gl{{font-size:14px;color:var(--ink2);margin:0 0 8px}}
.thumbs{{display:flex;flex-wrap:wrap;gap:8px}} .thumbs img{{height:140px;border-radius:8px;border:1px solid var(--line)}}
.pair{{display:grid;grid-template-columns:1fr 1fr;gap:16px}} .pair img{{width:100%;max-height:420px;object-fit:contain;background:#000;border-radius:8px}}
.cap{{font-size:14px;color:var(--ink2);margin-top:6px}}
.legend{{font-size:14px;color:var(--ink2)}} .dot{{display:inline-block;width:10px;height:10px;border-radius:2px;margin:0 4px 0 12px;vertical-align:middle}}
.take{{border-left:3px solid var(--blue);padding:4px 0 4px 14px;margin-top:18px;color:var(--ink)}}
@media (max-width:640px){{.pair{{grid-template-columns:1fr}} .bar{{grid-template-columns:90px 1fr 70px}}}}
</style></head><body><main>
<h1>train 標註資料長什麼樣</h1>
<p class="sub">1,046 組照片（彩色 EO＋熱像 IR）。框的顏色：<span class="dot" style="background:var(--ok)"></span>正常面板 <span class="dot" style="background:var(--bad)"></span>有瑕疵</p>

<section><h2>問題 1　每個框有幾個點</h2>
<div class="claim">幾乎都是 4 個點，一片面板一個四邊形</div>
<div class="row"><div class="col"><div class="stat">{E['quad']:.1%}<small>EO 的框是 4 點（共 {E['n']:,} 個框）</small></div></div>
<div class="col"><div class="stat">{I['quad']:.1%}<small>IR 的框是 4 點（共 {I['n']:,} 個框）</small></div></div></div>
<p class="gl" style="margin-top:20px">一般的 4 點框（黃點＝標註的點）</p><div class="thumbs">{imgs(quad)}</div>
<p class="gl" style="margin-top:16px">少數不是 4 點的框：多半是邊上多點了一下，或面板被照片邊緣切掉</p><div class="thumbs">{imgs(odd)}</div>
<div class="take">預測時一律輸出 4 個角就好。</div></section>

<section><h2>問題 2　面板在照片的哪裡</h2>
<div class="claim">正常面板在中間；瑕疵<b>擠在少數幾個位置</b></div>
<p>把照片切成九宮格，數字＝面板中心落在該格的比例。</p>
<div class="row" style="margin-top:14px">
<div><p class="gl">EO 正常</p>{grid_html(E['grid_ok'], '27,175,122')}</div>
<div><p class="gl">EO crack</p>{grid_html(E['grid_bad'], '227,73,72')}</div>
<div><p class="gl">IR 正常</p>{grid_html(I['grid_ok'], '27,175,122')}</div>
<div><p class="gl">IR hotspot</p>{grid_html(I['grid_bad'], '227,73,72')}</div></div>
<div class="take">瑕疵集中是因為同一片壞面板被重複拍了很多次。模型可能偷學「那個位置常有壞的」，訓練時要做翻轉、平移。</div></section>

<section><h2>問題 3　面板多大</h2>
<div class="claim">照片分兩種：近拍（每張 5–10 片大面板）與遠拍（每張約 90 片小面板）</div>
<div class="pair">
<div><img src="{draw_full('EO', near_eo)}"><div class="cap">近拍｜{near_eo}：每片約佔整張 {E['near_area']:.1f}%</div></div>
<div><img src="{draw_full('EO', far_eo)}"><div class="cap">遠拍｜{far_eo}：每片只佔 {E['far_area']:.2f}%（已裁掉黑邊放大）</div></div></div>
<div class="row" style="margin-top:24px">
<div class="col"><p class="gl">EO（彩色）</p>
{bar('近拍 照片', E['near_imgs'], E['near_imgs'] + E['far_imgs'], 'var(--blue)', ' 張')}
{bar('遠拍 照片', E['far_imgs'], E['near_imgs'] + E['far_imgs'], 'var(--blue)', ' 張')}
{bar('近拍 crack', E['near_bad'], E['bad'], 'var(--bad)', ' 片')}
{bar('遠拍 crack', E['far_bad'], E['bad'], 'var(--bad)', ' 片')}</div>
<div class="col"><p class="gl">IR（熱像）</p>
{bar('近拍 照片', I['near_imgs'], I['near_imgs'] + I['far_imgs'], 'var(--blue)', ' 張')}
{bar('遠拍 照片', I['far_imgs'], I['near_imgs'] + I['far_imgs'], 'var(--blue)', ' 張')}
{bar('近拍 hotspot', I['near_bad'], I['bad'], 'var(--bad)', ' 片')}
{bar('遠拍 hotspot', I['far_bad'], I['bad'], 'var(--bad)', ' 片')}</div></div>
<div class="claim" style="font-size:18px;margin-top:18px">EO 遠拍照片有 {E['far_panels']:,} 片面板，<b>一個 crack 都沒有</b>；IR 遠拍照片則有 {I['far_bad']} 個 hotspot</div>
<div class="pair"><div><img src="{draw_full('IR', far_ir_bad)}"><div class="cap">IR 遠拍也找得到 hotspot｜{far_ir_bad}</div></div><div></div></div>
<div class="take">遠拍面板很小，偵測要用高解析度或切塊。EO 的遠拍照片幾乎可以直接判「沒有 crack」（要在驗證集上確認）。</div></section>

<section><h2>範例　瑕疵 vs 正常長什麼樣</h2>
<p class="gl">EO crack（裂痕通常是細線或局部破損，不明顯）</p><div class="thumbs">{imgs(gal['crack'])}</div>
<p class="gl" style="margin-top:14px">EO 正常</p><div class="thumbs">{imgs(gal['eo_ok'])}</div>
<p class="gl" style="margin-top:22px">IR hotspot（面板內有一塊塊特別亮＝特別熱）</p><div class="thumbs">{imgs(gal['hot'])}</div>
<p class="gl" style="margin-top:14px">IR 正常</p><div class="thumbs">{imgs(gal['ir_ok'])}</div></section>
</main></body></html>"""
open(os.path.join(ROOT, "eda/report.html"), "w").write(html)
print(json.dumps({m: {k: v for k, v in S[m].items() if not k.startswith("grid")} for m in S}, indent=1, default=float))
print("grids", {m: (S[m]["grid_ok"], S[m]["grid_bad"]) for m in S})
