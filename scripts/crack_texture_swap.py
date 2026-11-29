"""Re-rank the crack boxes with the texture-enhanced crack model, nothing else changed.

4-fold, fixed-rate crack F1: baseline 0.6049 -> texture (CLAHE clip 3, tiles 8, unsharp
sigma 3, amount 0.8) 0.6331. The crack count stays at the base file's (125): the top-N EO
panel rows by the texture model become crack, the rest solar_panel. Boxes keep their
geometry; new crack boxes get the deployed crack sentence; kept crack boxes are untouched.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

P = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(P / "scripts"))
from align_submission_rows import build_map, candidate_rows

CRACK = "表層結構出現破裂，模組完整性受損。"


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--base", type=Path, required=True)
    ap.add_argument("--scores", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--min-panels", type=int, default=0,
                    help="only re-rank inside frames with more panels than this (30 = wide frames only)")
    args = ap.parse_args()
    base = json.loads(args.base.read_text())
    out = json.loads(args.base.read_text())
    cand = {k: v for k, v in json.loads((P / "outputs/submission-1109/EO_test_quad.json").read_text()).items() if v}
    d = np.load(args.scores, allow_pickle=True)
    look = {(str(f), int(i)): float(s) for f, i, s in zip(d["file_ids"], d["indices"], d["scores"])}
    mp, _ = build_map(base, cand, "EO")
    r2c = {r: k for k, r in candidate_rows(cand).items()}
    old, scored, miss = set(), [], 0
    for k, v in base.items():
        if "/EO/" not in k or len(v) <= args.min_panels:
            continue
        for i, o in enumerate(v):
            if o.get("label") == "crack":
                old.add((k, i))
            if o.get("label") in ("crack", "solar_panel"):
                c = r2c.get(mp.get((Path(k).stem, i)))
                if c in look:
                    scored.append((look[c], k, i))
                else:
                    miss += 1
    scored.sort(reverse=True)
    new = {(k, i) for _, k, i in scored[:len(old)]}
    for k, i in new - old:
        out[k][i] = {"label": "crack", "points": base[k][i]["points"], "reason": CRACK}
    for k, i in old - new:
        out[k][i] = {"label": "solar_panel", "points": base[k][i]["points"]}
    print(f"裂痕 {len(old)} 框：保留 {len(old & new)}、換入 {len(new - old)}、換出 {len(old - new)}；對不到分數的列 {miss}")
    args.out.write_text(json.dumps(out, ensure_ascii=False))


if __name__ == "__main__":
    main()
