"""Check a frozen IR candidate alongside unchanged EO predictions on all val keys.

Only validation scoring is performed. This is an approximate TIoU proxy, not
the official evaluator, and is never used to select classification thresholds.
"""
import argparse
import hashlib
import json
from pathlib import Path

from evaluate import evaluate
from hotspot_baseline import proxy_macro_three


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--train-dir", type=Path, required=True)
    parser.add_argument("--split-file", type=Path, required=True)
    parser.add_argument("--baseline-train", type=Path, required=True)
    parser.add_argument("--candidate-ir-val", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    split = read(args.split_file)
    files = sorted(f for f, partition in split["split"].items() if partition == "val")
    reference = read(args.baseline_train)
    ir = read(args.candidate_ir_val)
    expected_ir = {f"train/IR/image/{f}.jpg" for f in files}
    if set(ir) != expected_ir:
        raise ValueError("IR candidate must include every held-out image and no others")
    gt, baseline, candidate = {}, {}, {}
    for file_id in files:
        for modality in ("EO", "IR"):
            key = f"train/{modality}/image/{file_id}.jpg"
            shapes = read(args.train_dir / modality / "label" / f"{file_id}.json")["shapes"]
            gt[key] = [{"label": s["label"], "points": s["points"]} for s in shapes]
            if modality == "EO":
                if key not in reference:
                    raise ValueError(f"Missing EO baseline image: {key}")
                baseline[key] = candidate[key] = reference[key]
            else:
                # Same current polygons in both arms: isolate classification gain.
                candidate[key] = ir[key]
                baseline[key] = [{"label": "solar_panel", "points": o["points"]} for o in ir[key]]
    keys = list(gt)
    scores = {"baseline": evaluate(gt, baseline, keys), "candidate": evaluate(gt, candidate, keys)}
    a, b = (proxy_macro_three(scores[k]) for k in ("baseline", "candidate"))
    report = {"metric": "Approximate class-aware TIoU, not official score; text not measured",
              "val_images": len(keys), "unchanged_EO": True, "unchanged_IR_geometry": True,
              "frozen_model_only": True, "baseline_macro3": a, "candidate_macro3": b,
              "localization_weighted_gain_proxy": 0.7 * (b - a), "gate_passed": b > a,
              "scores": scores,
              "input_sha256": {str(p): hashlib.sha256(p.read_bytes()).hexdigest()
                               for p in (args.split_file, args.baseline_train, args.candidate_ir_val)}}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in report.items() if k not in ("scores", "input_sha256")},
                     ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
