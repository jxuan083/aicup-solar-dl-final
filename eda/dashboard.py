"""Decision dashboard (eda/dashboard.html): a few titled charts showing where the score mass is and what to
work on first. Localisation numbers assume micro aggregation (to be confirmed by the probe submissions).

    python eda/dashboard.py   (needs eda/embeddings/score_breakdown.json from the score breakdown step)
"""
import collections
import glob
import json
import os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
B = json.load(open(os.path.join(ROOT, "eda/embeddings/score_breakdown.json")))
seg = B["segments"]

# IR localization validation set: image-count and GT-panel composition by density.
loc = json.load(open(os.path.join(ROOT, "outputs/localization-ablation-1012-summary/report.json")))
loc_density = loc["arms"]["B_tile256_quad"]["by_image_density"]
split = json.load(open(os.path.join(ROOT, "data/split.json")))
density_names = {"sparse_under20": "低密度（<20 片／圖）",
                 "medium_20to49": "中密度（20–49 片／圖）",
                 "dense_50plus": "高密度（≥50 片／圖）"}
density_order = ["sparse_under20", "medium_20to49", "dense_50plus"]
group_counts = {key: {"images": 0, "panels": 0} for key in density_order}
for file_id, partition in split["split"].items():
    if partition != "val":
        continue
    shapes = json.load(open(os.path.join(ROOT, f"9_16_train_set/train/IR/label/{file_id}.json")))["shapes"]
    count = len(shapes)
    key = "sparse_under20" if count < 20 else "medium_20to49" if count < 50 else "dense_50plus"
    group_counts[key]["images"] += 1
    group_counts[key]["panels"] += count
n_images = sum(group_counts[k]["images"] for k in density_order)
n_panels = sum(group_counts[k]["panels"] for k in density_order)
density = {"n_images": n_images, "n_panels": n_panels,
           "rows": [dict(key=k, name=density_names[k], images=group_counts[k]["images"],
                         panels=group_counts[k]["panels"],
                         image_share=group_counts[k]["images"]/n_images,
                         panel_share=group_counts[k]["panels"]/n_panels,
                         recall=loc_density[k]["recall"])
                    for k in density_order]}

# 圖 1：滿分 1.0 拆成哪幾塊（micro 假設）
budget = [dict(k=f"定位｜{name}", v=0.7 * s["share"], grp="loc") for name, s in seg.items()] + [dict(k="文字（只算抓到的瑕疵）", v=0.3, grp="text")]
# 圖 2：目前 baseline 還沒拿到的分數（定位：0.7 × 漏掉的 recall 比重；文字：還沒交任何瑕疵）
gap = [dict(k=name, got=0.7 * s["share"] * s["recall"], lost=0.7 * s["lost_recall_pts"], recall=s["recall"], prec=s["precision"]) for name, s in seg.items()]
gap.append(dict(k="文字", got=0.0, lost=0.3, recall=0.0, prec=0.0))
# 圖 3：角點誤差 → 分數
sens = [dict(px=float(k), f1=v) for k, v in B["sensitivity"].items()]
# 圖 4：瑕疵分布（文字分只來自這些）
# 每類照片／面板的總數與其中含瑕疵的數量（背景透明條＝總數，實心條＝瑕疵）
cnt = {k: dict(imgs=0, bad_imgs=0, panels=0, bad=0) for k in seg}
for mod in ("EO", "IR"):
    for fp in glob.glob(os.path.join(ROOT, f"9_16_train_set/train/{mod}/label/*.json")):
        sh = json.load(open(fp))["shapes"]; k = f"{mod} {'遠拍' if len(sh) > 40 else '近拍'}"
        b = sum(x["label"] != "solar_panel" for x in sh)
        c = cnt[k]; c["imgs"] += 1; c["bad_imgs"] += b > 0; c["panels"] += len(sh); c["bad"] += b
defects = [dict(k=k, **v) for k, v in cnt.items()]
# 圖 5：原因文字的組成
rs = collections.Counter()
for fp in glob.glob(os.path.join(ROOT, "9_16_train_set/train/*/label/*.json")):
    for s in json.load(open(fp))["shapes"]:
        r = s.get("reason") or ""
        if s["label"] == "crack": rs["EO crack｜破裂傷及導電結構"] += 1
        elif s["label"] == "hotspot":
            if any(w in r for w in ("二極體", "電池串", "整串")): rs["IR｜旁路二極體／整串"] += 1
            elif any(w in r for w in ("隱裂", "電性異常")): rs["IR｜隱裂或電性異常"] += 1
            elif any(w in r for w in ("破裂", "破損")): rs["IR｜破裂破損→電阻→發熱"] += 1
            else: rs["IR｜其他"] += 1
reasons = [dict(k=k, v=v) for k, v in rs.most_common()]

# 圖 6：test 的 200 張偽色熱影像該怎麼轉黑白（在 train 上模擬偽色後比較）
ps = json.load(open(os.path.join(ROOT, "eda/embeddings/pseudo_sim.json")))
pseudo = dict(n_hot=ps["n_hot"], n_ok=ps["n_ok"], methods=[dict(k=k, **v) for k, v in ps["methods"].items() if not k.startswith("原始")],
              ref_auc=next(v["auc"] for k, v in ps["methods"].items() if k.startswith("原始")))
import base64
pseudo["zoom"] = "data:image/png;base64," + base64.b64encode(open(os.path.join(ROOT, "eda/figures/19_pseudocolor_zoom.png"), "rb").read()).decode()
# 圖 7–8：原因文字（Word Tree 與候選句 BERTScore 排行）
import numpy as np
rt = json.load(open(os.path.join(ROOT, "eda/embeddings/reason_text.json")))
text = dict(model=rt["model"], sentences=rt["sentences"], classes={})
for cls, v in rt["classes"].items():
    rows = []
    for r in v["candidates"]:
        q = np.percentile(r["dist"], [10, 25, 50, 75, 90]).round(4).tolist()
        rows.append(dict(text=r["text"], count=r["count"], group=r["group"], mean=round(r["mean"], 4), q=q))
    text["classes"][cls] = dict(n=v["n"], n_unique=v["n_unique"], rows=rows, strategies=v["strategies"])
data = json.dumps(dict(budget=budget, gap=gap, sens=sens, defects=defects, reasons=reasons, pseudo=pseudo, text=text, density=density), ensure_ascii=False)
html = open(os.path.join(ROOT, "eda/dashboard_template.html"), encoding="utf-8").read().replace("/*__DATA__*/null", data)
open(os.path.join(ROOT, "eda/dashboard.html"), "w", encoding="utf-8").write(html)
print("written eda/dashboard.html")
