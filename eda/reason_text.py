"""Reason-text analysis for the dashboard:
1. BERTScore of every distinct training reason (candidate) against all training reasons of its class (references,
   weighted by how often each wording occurs) -> which single sentence to submit; also per IR cause sub-group.
2. Word-segmented sentences (jieba) with counts for the Word Tree view.

Model: bert-base-chinese (BERTScore default for zh), layer 8, raw F1 (no baseline rescale; the official kit has
not published its settings). Writes eda/embeddings/reason_text.json.
"""
import collections
import glob
import json
import os
import warnings

import jieba
import numpy as np
from bert_score import BERTScorer

warnings.filterwarnings("ignore")
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def ir_cause(r):
    if any(w in r for w in ("二極體", "電池串", "整串")): return "旁路二極體／整串"
    if any(w in r for w in ("隱裂", "電性異常")): return "隱裂或電性異常"
    if any(w in r for w in ("破裂", "破損")): return "破裂破損→電阻→發熱"
    return "其他"


reasons = {"crack": collections.Counter(), "hotspot": collections.Counter()}
for fp in glob.glob(os.path.join(ROOT, "9_16_train_set/train/*/label/*.json")):
    for s in json.load(open(fp))["shapes"]:
        if s["label"] in reasons and s.get("reason"):
            reasons[s["label"]][s["reason"].strip()] += 1

from huggingface_hub import snapshot_download
MODEL = snapshot_download("google-bert/bert-base-chinese", allow_patterns=["*.json", "*.txt", "*.safetensors"])
scorer = BERTScorer(model_type=MODEL, num_layers=8, lang="zh", rescale_with_baseline=False,
                    device="mps" if __import__("torch").backends.mps.is_available() else "cpu", batch_size=64)
out = {"model": "bert-base-chinese / layer 8 / raw F1", "classes": {}}
for cls, cnt in reasons.items():
    uniq = list(cnt); w = np.array([cnt[u] for u in uniq], float)
    cands = [c for c in uniq for _ in uniq]; refs = [r for _ in uniq for r in uniq]
    _, _, F = scorer.score(cands, refs)
    M = F.numpy().reshape(len(uniq), len(uniq))  # M[i, j] = BERTScore-F1(candidate i, reference j)
    # leave-one-out：候選句若本身就是某筆答案，扣掉和自己那一筆（否則出現次數多的寫法會被灌高）
    mean_all = ((M * w).sum(1) - np.diag(M)) / (w.sum() - 1)
    groups = {u: (ir_cause(u) if cls == "hotspot" else "破裂傷及導電結構") for u in uniq}
    cand_rows = []
    for i, u in enumerate(uniq):
        dist = [round(float(v), 4) for j, (v, ww) in enumerate(zip(M[i], w)) for _ in range(int(ww) - (1 if j == i else 0))]
        row = dict(text=u, count=int(cnt[u]), group=groups[u], mean=float(mean_all[i]), dist=dist)
        cand_rows.append(row)
    cand_rows.sort(key=lambda r: -r["mean"])
    # 策略比較：固定一句（全類最佳）、依成因子群挑句（假設成因判對）、隨機挑一句（訓練集寫法的平均）
    strat = {"固定交最佳一句": float(mean_all.max()), "隨機交一句（平均水準）": float((mean_all * w).sum() / w.sum())}
    out.setdefault("note", "leave-one-out：候選句不和自己那一筆答案比")
    if cls == "hotspot":
        gsum = 0.0
        for g in set(groups.values()):
            idx = [i for i, u in enumerate(uniq) if groups[u] == g]
            gw = w[idx]; sub = M[np.ix_(idx, idx)]
            best_in_group = (((sub * gw).sum(1) - np.diag(sub)) / max(gw.sum() - 1, 1)).max()
            gsum += best_in_group * gw.sum()
        strat["依成因挑句（成因判對時）"] = float(gsum / w.sum())
    out["classes"][cls] = dict(n=int(w.sum()), n_unique=len(uniq), candidates=cand_rows, strategies=strat)
    print(cls, "最佳句:", cand_rows[0]["text"], round(cand_rows[0]["mean"], 4), "| 策略:", {k: round(v, 4) for k, v in strat.items()})

# Word Tree 用的斷詞句子
jieba.setLogLevel(60)
out["sentences"] = {cls: [dict(t=[x for x in jieba.lcut(u) if x.strip()], c=int(n)) for u, n in cnt.items()] for cls, cnt in reasons.items()}
json.dump(out, open(os.path.join(ROOT, "eda/embeddings/reason_text.json"), "w"), ensure_ascii=False)
print("saved")
