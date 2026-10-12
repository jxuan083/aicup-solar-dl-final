"""Is there root-cause information in the image? For every defect panel, retrieve the reason of the most similar
defect panel (DINOv2 on rectified crops) from a DIFFERENT scene group, and compare with submitting one fixed
best sentence. Reports BERTScore vs the true reason and cause-group accuracy (IR).
"""
import glob, json, os, sys, warnings
import cv2
import numpy as np
import torch
from PIL import Image
from transformers import AutoImageProcessor, AutoModel
from bert_score import BERTScorer
from huggingface_hub import snapshot_download

warnings.filterwarnings("ignore")


def rectify(im, p, size=(96, 160)):
    """Perspective-warp a panel quad to an upright crop (same as eda/slices.py)."""
    p = np.asarray(p, np.float32)
    if len(p) != 4: p = cv2.boxPoints(cv2.minAreaRect(p)).astype(np.float32)
    s_, d_ = p.sum(1), np.diff(p, axis=1).ravel()
    q = np.array([p[s_.argmin()], p[d_.argmin()], p[s_.argmax()], p[d_.argmax()]], np.float32)
    w, h = np.linalg.norm(q[1] - q[0]), np.linalg.norm(q[3] - q[0]); W, H = (size if h >= w else size[::-1])
    c = cv2.warpPerspective(im, cv2.getPerspectiveTransform(q, np.float32([[0, 0], [W, 0], [W, H], [0, H]])), (W, H))
    return c if h >= w else cv2.rotate(c, cv2.ROTATE_90_CLOCKWISE)


def ir_cause(r):
    """Same mutually exclusive rule as eda/reason_text.py."""
    if any(w in r for w in ("二極體", "電池串", "整串")): return "旁路二極體／整串"
    if any(w in r for w in ("隱裂", "電性異常")): return "隱裂或電性異常"
    if any(w in r for w in ("破裂", "破損")): return "破裂破損→電阻→發熱"
    return "其他"

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
groups = json.load(open(os.path.join(ROOT, "data/split.json")))["groups"]
dev = "mps" if torch.backends.mps.is_available() else "cpu"
proc = AutoImageProcessor.from_pretrained("facebook/dinov2-small"); model = AutoModel.from_pretrained("facebook/dinov2-small").to(dev).eval()
scorer = BERTScorer(model_type=snapshot_download("google-bert/bert-base-chinese", allow_patterns=["*.json", "*.txt", "*.safetensors"]),
                    num_layers=8, lang="zh", device=dev, batch_size=64)
best = {"crack": "該模組板破損，裂縫波及內部導電結構。", "hotspot": "研判為模組內部隱裂或電性異常，使局部電阻上升而產生異常發熱。"}

for mod, lab in (("EO", "crack"), ("IR", "hotspot")):
    items = []
    for fp in sorted(glob.glob(f"{ROOT}/9_16_train_set/train/{mod}/label/*.json")):
        f = os.path.basename(fp)[:-5]; d = json.load(open(fp)); im = None
        for s in d["shapes"]:
            if s["label"] == lab and s.get("reason"):
                im = im if im is not None else cv2.imread(f"{ROOT}/9_16_train_set/train/{mod}/image/{f}.jpg")
                items.append((f, s["reason"].strip(), rectify(im, s["points"])))
    feats = []
    for i in range(0, len(items), 64):
        ims = [Image.fromarray(c[..., ::-1]) for _, _, c in items[i:i + 64]]
        with torch.no_grad(): o = model(**proc(images=ims, return_tensors="pt").to(dev)).last_hidden_state
        feats.append(torch.nn.functional.normalize(torch.cat([o[:, 0], o[:, 1:].mean(1)], 1), dim=1).cpu().numpy())
    X = np.concatenate(feats); S = X @ X.T
    g = np.array([groups[f] for f, _, _ in items])
    S[g[:, None] == g[None, :]] = -9  # 只能從別的場景借
    nn = S.argmax(1); valid = S.max(1) > -9
    true = [r for _, r, _ in items]; retr = [items[j][1] for j in nn]
    _, _, F_r = scorer.score([retr[i] for i in range(len(items)) if valid[i]], [true[i] for i in range(len(items)) if valid[i]])
    _, _, F_b = scorer.score([best[lab]] * int(valid.sum()), [true[i] for i in range(len(items)) if valid[i]])
    print(f"\n{lab}: {len(items)} 片（可跨場景配對 {int(valid.sum())}）｜場景群數 {len(set(g))}")
    print(f"  固定交最佳一句 BERTScore {F_b.mean():.4f}｜借最像面板的原因 {F_r.mean():.4f}")
    if lab == "hotspot":
        tc = np.array([ir_cause(true[i]) for i in range(len(items))]); rc = np.array([ir_cause(retr[i]) for i in range(len(items))])
        v = valid
        base = max(np.mean(tc[v] == c) for c in set(tc))
        print(f"  成因命中率：借最像面板 {np.mean(tc[v] == rc[v]):.1%}｜一律猜最多的成因 {base:.1%}")
        # 用影像判斷成因 → 交該成因的最佳句（各成因最佳句取自 reason_text.json，依子群內平均 BERTScore）
        rt = json.load(open(os.path.join(ROOT, "eda/embeddings/reason_text.json")))["classes"]["hotspot"]["candidates"]
        best_by_cause = {}
        for r in rt:
            best_by_cause.setdefault(r["group"], r["text"])  # candidates 已依全類平均排序；取各成因中排名最高者
        sent = [best_by_cause.get(rc[i], best[lab]) for i in range(len(items)) if v[i]]
        _, _, F_c = scorer.score(sent, [true[i] for i in range(len(items)) if v[i]])
        oracle = [best_by_cause.get(tc[i], best[lab]) for i in range(len(items)) if v[i]]
        _, _, F_o = scorer.score(oracle, [true[i] for i in range(len(items)) if v[i]])
        print(f"  影像判斷成因→交該成因最佳句 {F_c.mean():.4f}｜成因全對時（上限）{F_o.mean():.4f}")
        for c in sorted(set(tc)):
            m = v & (tc == c); print(f"    真實成因 {c:<14} n={m.sum():>3}  被借對 {np.mean(rc[m] == c):.0%}")
