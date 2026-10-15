"""Scene-held-out diagnostics for the existing IR hotspot rule baseline.

Uses previously extracted panel features only; it does not open competition test
images, select a final submission, or change the hotspot rule.
"""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path

from hotspot_rules import calibrate, metrics


def grouped_oof(rows, rules=("M0", "M1", "M2", "M3")):
    groups = sorted({row["group"] for row in rows})
    result = {}
    for rule in rules:
        counts = Counter()
        per_scene = {}
        thresholds = []
        for group in groups:
            train = [row for row in rows if row["group"] != group]
            test = [row for row in rows if row["group"] == group]
            labels = [row["hotspot"] for row in train]
            scores = [row["scores"][rule] for row in train]
            if not any(labels) or all(labels):
                continue
            threshold = calibrate(labels, scores)
            thresholds.append(threshold)
            scene = metrics([row["hotspot"] for row in test],
                            [row["scores"][rule] for row in test], threshold)
            per_scene[str(group)] = scene
            counts.update({key: scene[key] for key in ("tp", "fp", "fn", "tn")})
        tp, fp, fn, tn = (counts[key] for key in ("tp", "fp", "fn", "tn"))
        result[rule] = {
            "threshold_min_median_max": ([min(thresholds), sorted(thresholds)[len(thresholds)//2], max(thresholds)]
                                          if thresholds else None),
            "grouped_oof": {**counts,
                            "precision": tp / (tp + fp) if tp + fp else 0,
                            "recall": tp / (tp + fn) if tp + fn else 0,
                            "f1": 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else 0,
                            "fp_per_1000_normal": 1000 * fp / (fp + tn) if fp + tn else 0},
            "per_scene": per_scene,
        }
    return {"scope": "IR hotspot rule diagnostics; leave-one-scene-out within the original training partition",
            "n_scenes": len(groups), "n_instances": len(rows),
            "n_hotspots": sum(row["hotspot"] for row in rows), "rules": result,
            "warning": "Development-only grouped OOF. Feature family and rule list were already explored; not an untouched estimate."}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--features", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    rows = json.loads(args.features.read_text(encoding="utf-8-sig"))
    rows = [row for row in rows if row["partition"] == "train"]
    result = grouped_oof(rows)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({rule: value["grouped_oof"] for rule, value in result["rules"].items()}, ensure_ascii=False))


if __name__ == "__main__":
    main()
