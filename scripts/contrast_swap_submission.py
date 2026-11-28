"""Re-rank the hotspot boxes with the contrast-normalised model, keeping the deployed count.

Per-frame contrast stretching (INFERNO frames inverted to intensity first) lifted the 4-fold
scene-held-out hotspot score at the deployed share of candidates from 0.513 to 0.572, with
no fold worse; mid-range frames went from 0.090 to 0.744. That column tracked the
leaderboard within 0.03 for the baseline (0.513 vs an official 0.48201), so the share is
kept exactly -- 809 hotspot boxes, as deployed -- and only the ranking changes.

Reasons follow camera distance, because each distance carries one cause almost exclusively
(train: close-up 模組板破裂 194/222, mid 二極體或電池串 30/31, wide 隱裂或電性異常
190/191) and F1_TEXT scores each matched box against its GT's cause. Wide boxes keep the
deployed sentence, which already scores 1.0 on what it matches; close-up and mid boxes get
the most frequent train sentence of their cause verbatim. Crack and panel boxes are untouched.
"""
import argparse
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from align_submission_rows import build_map, candidate_rows

REASON = {
    "near": "初步研判模組板破裂造成電流傳導異常，局部電阻升高而過熱。",
    "mid": "推測旁路二極體處於導通狀態，造成該電池串電流繞流而發熱。",
    "wide": "推測旁路二極體發生異常，導致該區電池串被迫旁通而發熱。",
}


def distance(n):
    return "near" if n <= 10 else ("mid" if n <= 30 else "wide")


def counts(submission):
    out = Counter()
    for objects in submission.values():
        for obj in objects:
            out[obj.get("label")] += 1
    return dict(out)


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--base", type=Path, required=True)
    ap.add_argument("--candidates", type=Path, required=True)
    ap.add_argument("--scores", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--count", type=int, default=809)
    args = ap.parse_args()

    submission = json.loads(args.base.read_text())
    candidates = {k: v for k, v in json.loads(args.candidates.read_text()).items() if v}
    print("base", args.base.name, counts(submission))

    mapping, residual = build_map(submission, candidates, "IR")
    rows = candidate_rows(candidates)
    row_to_cand = {r: k for k, r in rows.items()}
    d = np.load(args.scores, allow_pickle=True)
    s = np.asarray(d["scores"], float)
    s = s.max(axis=1) if s.ndim > 1 else s
    lookup = {(str(f), int(i)): float(v) for f, i, v in zip(d["file_ids"], d["indices"], s)}
    n_cand = {Path(k).stem: len(v) for k, v in candidates.items()}
    print(f"對齊 {len(mapping)} 個 IR 框, 殘差最大 {residual.max():.2f} px")

    scored, old = [], set()
    for key, objects in submission.items():
        if "/IR/" not in key:
            continue
        stem = Path(key).stem
        for i, obj in enumerate(objects):
            if obj.get("label") == "hotspot":
                old.add((key, i))
            if obj.get("label") not in ("hotspot", "solar_panel"):
                continue
            cand = row_to_cand.get(mapping.get((stem, i)))
            if cand is not None and cand in lookup:
                scored.append((lookup[cand], key, i))
    scored.sort(reverse=True)
    new = {(key, i) for _, key, i in scored[:args.count]}

    dist_count = Counter()
    for key, objects in submission.items():
        if "/IR/" not in key:
            continue
        stem = Path(key).stem
        for i, obj in enumerate(objects):
            if (key, i) in new:
                dist = distance(n_cand.get(stem, 99))
                dist_count[dist] += 1
                submission[key][i] = {"label": "hotspot", "points": obj["points"], "reason": REASON[dist]}
            elif obj.get("label") == "hotspot":
                submission[key][i] = {"label": "solar_panel", "points": obj["points"]}

    print(f"新排序前 {args.count} 框：與現役重疊 {len(new & old)}，新增 {len(new - old)}，移除 {len(old - new)}")
    print("依距離分布：", {k: dist_count[k] for k in ("near", "mid", "wide")},
          "（現役：近 6、中 12、遠 791）")
    args.out.write_text(json.dumps(submission, ensure_ascii=False))
    print("wrote", args.out.name, counts(submission))


if __name__ == "__main__":
    main()
