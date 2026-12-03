"""Module 4 + output: turn panel boxes and defect probabilities into the submission file.

For each defect class the seeds' probabilities are averaged per panel; a panel at or above
the class threshold (config.DEFECTS, chosen by 4-fold on train) is labelled with that defect
and its cause sentence, every other panel stays solar_panel. The file is then checked.
"""
import argparse
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import config as C


def probabilities(paths):
    """Mean probability per (file stem, panel index) over the seed runs."""
    runs = []
    for p in paths:
        d = np.load(p)
        runs.append({(str(f), int(i)): float(s) for f, i, s in zip(d["file_ids"], d["indices"], d["scores"])})
    keys = set(runs[0])
    if any(set(r) != keys for r in runs):
        raise SystemExit("seed runs scored different panel sets: " + ", ".join(map(str, paths)))
    return {k: float(np.mean([r[k] for r in runs])) for k in keys}


def check(sub, test_dir):
    expected = {f"test/{m}/image/{p.name}" for m in ("IR", "EO") for p in (test_dir / m / "image").glob("*.jpg")}
    assert set(sub) == expected, f"frames: {len(sub)} vs {len(expected)} expected"
    for key, objects in sub.items():
        for o in objects:
            assert o["label"] in ("solar_panel", "hotspot", "crack"), o["label"]
            assert len(o["points"]) == 4 and all(len(p) == 2 for p in o["points"]), key
            if o["label"] != "solar_panel":
                assert o.get("reason") == C.REASON[o["label"]], key
            assert o["label"] != "hotspot" or "/IR/" in key
            assert o["label"] != "crack" or "/EO/" in key


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--test-dir", type=Path, required=True)
    ap.add_argument("--panels-ir", type=Path, required=True)
    ap.add_argument("--panels-eo", type=Path, required=True)
    ap.add_argument("--scores-dir", type=Path, required=True, help="holds <defect>_s<seed>.npz")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--extra-member", action="store_true", help="also average <defect>_x.npz (config.EXTRA_MEMBER)")
    args = ap.parse_args()

    panels = {"IR": json.loads(args.panels_ir.read_text()), "EO": json.loads(args.panels_eo.read_text())}
    sub, counts = {}, Counter()
    for defect, cfg in C.DEFECTS.items():
        paths = [args.scores_dir / f"{defect}_s{s}.npz" for s in cfg["seeds"]]
        if args.extra_member and defect == C.EXTRA_MEMBER["defect"]:
            paths.append(args.scores_dir / f"{defect}_x.npz")
        prob = probabilities(paths)
        for key, boxes in panels[cfg["modality"]].items():
            stem = Path(key).stem
            out = []
            for i, b in enumerate(boxes):
                if prob.get((stem, i), 0.0) >= cfg["threshold"]:
                    out.append({"label": defect, "points": b["points"], "reason": C.REASON[defect]})
                    counts[defect] += 1
                else:
                    out.append({"label": "solar_panel", "points": b["points"]})
                    counts["solar_panel"] += 1
            sub[key] = out
    check(sub, args.test_dir)
    args.out.write_text(json.dumps(sub, ensure_ascii=False))
    print(f"{len(sub)} frames, {dict(counts)} -> {args.out}")


if __name__ == "__main__":
    main()
