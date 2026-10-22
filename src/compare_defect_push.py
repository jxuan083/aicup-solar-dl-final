"""Compare frozen EO/IR defect predictions on every fixed validation image."""
import argparse
from datetime import datetime, timezone
from pathlib import Path

from defect_linear_probe import geometric_label_oracle, read, sha, validate_candidates, validate_split, write
from evaluate import evaluate


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-date", default=datetime.now(timezone.utc).date().isoformat())
    parser.add_argument("--eo", type=Path, required=True)
    parser.add_argument("--ir", type=Path, required=True)
    parser.add_argument("--split", type=Path, default=Path("data/split.json"))
    parser.add_argument("--train-dir", type=Path, default=Path("9_16_train_set/train"))
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    split = read(args.split)
    _, val_ids = validate_split(split)
    eo, ir = read(args.eo), read(args.ir)
    validate_candidates(eo, val_ids, "EO")
    validate_candidates(ir, val_ids, "IR")
    candidate = {**eo, **ir}
    gt = {key: read(args.train_dir/modality/"label"/f"{file_id}.json")["shapes"]
          for modality in ("EO", "IR") for file_id in val_ids
          for key in [f"train/{modality}/image/{file_id}.jpg"]}
    normal = {k: [{"label": "solar_panel", "points": obj["points"]} for obj in rows]
              for k, rows in candidate.items()}
    arms = {"same_geometry_all_normal": normal,
            "IR_classifier_only": {**{k: normal[k] for k in eo}, **ir},
            "EO_and_IR_classifiers": candidate,
            "GT_assisted_geometry_diagnostic_ONLY": geometric_label_oracle(gt, normal)}
    results = {name: evaluate(gt, predictions, list(gt)) for name, predictions in arms.items()}
    report = {"date": args.run_date, "scope": "All 530 fixed scene-val images; identical polygons in all arms",
              "metric": "Approximate class-aware TIoU; not official competition score; text not measured",
              "n_images": len(gt), "n_scene_groups": len({split["groups"][k] for k in val_ids}),
              "input_sha256": {str(p): sha(p) for p in (args.eo, args.ir, args.split)},
              "warnings": ["Development validation has been inspected historically.",
                           "GT-assisted labels are diagnostics only, not inference outputs or a proven mathematical bound.",
                           "Thresholds were fixed by train-scene OOF; no test images were used."],
              "arms": results}
    write(args.out, report)
    import json
    print(json.dumps({k: v["all"] for k, v in results.items()}, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
