"""CPU-only ablation of train-calibrated geometry validation on cached predictions.

The input is the existing full-frame + fixed-128px tile prediction cache. This
script does not retrain, rerun detector inference, route by validation labels,
or use the competition test set. Geometry limits come only from train labels.
"""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path

import numpy as np

from evaluate import evaluate
from localization_ablation import (calibrated_geometry, flags, geometry,
                                   matching_diagnostics, read, write)


ABSOLUTE_FLAGS = {
    "invalid_geometry", "size_outside_train_range",
    "aspect_outside_train_range", "nonrectangular",
}


def scene_bootstrap(diagnostics, groups, baseline, candidate, seed=20261015,
                    iterations=10000):
    """Paired bootstrap with scene as the resampling unit."""
    scenes = sorted({str(groups[Path(key).stem]) for key in diagnostics[baseline]["images"]})
    scene_scores = {}
    for arm in (baseline, candidate):
        by_scene = {scene: [] for scene in scenes}
        for key, result in diagnostics[arm]["images"].items():
            by_scene[str(groups[Path(key).stem])].append(float(result["tiou"]))
        scene_scores[arm] = {scene: float(np.mean(values)) for scene, values in by_scene.items()}
    deltas = np.array([scene_scores[candidate][s]-scene_scores[baseline][s]
                       for s in scenes], dtype=float)
    rng = np.random.default_rng(seed)
    draws = rng.integers(0, len(scenes), size=(iterations, len(scenes)))
    boot = deltas[draws].mean(axis=1)
    return {
        "unit": "scene",
        "n_scenes": len(scenes),
        "iterations": iterations,
        "seed": seed,
        "mean_scene_delta": float(deltas.mean()),
        "ci95_percentile": [float(np.quantile(boot, .025)), float(np.quantile(boot, .975))],
        "probability_delta_positive": float(np.mean(boot > 0)),
        "scenes_positive_tie_negative": {
            "positive": int(np.sum(deltas > 0)),
            "tie": int(np.sum(deltas == 0)),
            "negative": int(np.sum(deltas < 0)),
        },
        "per_scene_delta": {scene: float(delta) for scene, delta in zip(scenes, deltas)},
    }


def apply_geometry_filters(predictions, calibration):
    shape_only, shape_and_local, rejection_counts = {}, {}, Counter()
    for key, objects in predictions.items():
        measurements = [geometry(obj) for obj in objects]
        anchors = [measurement for obj, measurement in zip(objects, measurements)
                   if float(obj.get("confidence", 1)) >= .5]
        if len(anchors) < 3:
            anchors = measurements
        no_shape_reject, no_local_reject = [], []
        for index, (obj, measurement) in enumerate(zip(objects, measurements)):
            # The anchor list can be a fallback copy of measurements; use identity
            # to avoid comparing a candidate against itself in either path.
            neighbors = [other for other in anchors if other is not measurement]
            reasons = flags(measurement, neighbors, calibration)
            for reason in reasons:
                rejection_counts[reason] += 1
            hard_shape_fail = any(reason in ABSOLUTE_FLAGS for reason in reasons)
            low_conf_local_fail = (float(obj.get("confidence", 1)) < .5
                                   and any(reason.startswith("local_") for reason in reasons))
            if not hard_shape_fail:
                no_shape_reject.append(obj)
            if not hard_shape_fail and not low_conf_local_fail:
                no_local_reject.append(obj)
        shape_only[key] = no_shape_reject
        shape_and_local[key] = no_local_reject
    return shape_only, shape_and_local, dict(rejection_counts)


def arm_metrics(gt, predictions, keys, groups):
    metrics = evaluate(gt, predictions, keys)["IR"]
    diagnostics = matching_diagnostics(gt, predictions, groups)
    per_image = [row["tiou"] for row in diagnostics["images"].values()]
    per_scene = {}
    for key, row in diagnostics["images"].items():
        per_scene.setdefault(str(groups[Path(key).stem]), []).append(float(row["tiou"]))
    return {
        "image_macro_tiou_f1": float(np.mean(per_image)),
        "scene_equal_image_macro_tiou_f1": float(np.mean([np.mean(values)
                                                           for values in per_scene.values()])),
        "image_median_tiou_f1": float(np.median(per_image)),
        "image_p10_tiou_f1": float(np.percentile(per_image, 10)),
        "scene_macro_tiou_f1": diagnostics["scene_macro_tiou"],
        "pooled_tiou": metrics["micro"],
        "count_metrics": diagnostics["count_metrics"],
        "by_image_density": diagnostics["by_image_density"],
        "n_predictions": int(sum(len(predictions[key]) for key in keys)),
    }, diagnostics


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--predictions", type=Path,
                        default=Path("outputs/localization-zoom-sweep-1013/B_tile128_quad.json"))
    parser.add_argument("--split", type=Path, default=Path("data/split.json"))
    parser.add_argument("--labels", type=Path, default=Path("9_16_train_set/train/IR/label"))
    parser.add_argument("--out", type=Path,
                        default=Path("artifacts/experiments/localization-geometry-ablation-1015"))
    parser.add_argument("--limit", type=int, default=0, help="Smoke test only")
    parser.add_argument("--bootstrap", type=int, default=10000)
    parser.add_argument("--seed", type=int, default=20261015)
    args = parser.parse_args()

    split = read(args.split)
    val_ids = sorted(file_id for file_id, part in split["split"].items() if part == "val")
    if args.limit:
        val_ids = val_ids[:args.limit]
    keys = [f"train/IR/image/{file_id}.jpg" for file_id in val_ids]
    source_predictions = read(args.predictions)
    if any(key not in source_predictions for key in keys):
        raise ValueError("Prediction cache is missing validation images")
    predictions = {key: source_predictions[key] for key in keys}
    gt = {
        # Existing localization ablations collapse normal/defect annotations
        # into one panel class for the geometry-only task.
        key: [{"label": "solar_panel", "points": shape["points"]}
              for shape in read(args.labels/f"{Path(key).stem}.json")["shapes"]]
        for key in keys
    }
    groups = split["groups"]
    calibration = calibrated_geometry(split, args.labels)
    shape_only, shape_and_local, rejection_counts = apply_geometry_filters(predictions, calibration)
    arms = {
        "existing_global_plus_tile128": predictions,
        "train_shape_gate": shape_only,
        "train_shape_plus_low_conf_local_gate": shape_and_local,
    }
    args.out.mkdir(parents=True, exist_ok=True)
    report = {
        "manifest": {
            "date": "2026-10-15",
            "scope": "Cached full-frame + fixed 128px tile predictions with train-only geometry validation ablation",
            "n_val_images": len(keys),
            "n_val_scenes": len({groups[Path(key).stem] for key in keys}),
            "prediction_sha256": hashlib.sha256(args.predictions.read_bytes()).hexdigest(),
            "prediction_snapshot": "input_predictions.json",
            "split_sha256": hashlib.sha256(args.split.read_bytes()).hexdigest(),
            "calibration_partition": "train labels only",
            "arms": list(arms),
            "filters": {
                "train_shape_gate": "reject invalid polygon, train-quantile implausible normalized area/aspect, or low rectangularity",
                "train_shape_plus_low_conf_local_gate": "shape gate plus neighborhood size/direction disagreement only when prediction confidence < 0.5",
                "recovery": "disabled; no oracle/GT-seeded recovery candidates",
            },
            "warning": "Previously inspected development validation; diagnostic proxy, not official competition score or independent generalization estimate",
        },
        "metric": "Local geometry TIoU F1 proxy plus ordinary IoU count precision/recall/F1; not official score",
        "calibration": calibration,
        "flag_counts_before_filter": rejection_counts,
        "arms": {},
        "paired_scene_bootstrap": {},
    }
    write(args.out/"input_predictions.json", predictions)
    diagnostics = {}
    for name, arm_predictions in arms.items():
        metrics, detail = arm_metrics(gt, arm_predictions, keys, groups)
        report["arms"][name] = metrics
        diagnostics[name] = detail
        write(args.out/f"{name}_diagnostics.json", detail)
    for arm in ("train_shape_gate", "train_shape_plus_low_conf_local_gate"):
        report["paired_scene_bootstrap"][arm] = scene_bootstrap(
            diagnostics, groups, "existing_global_plus_tile128", arm,
            seed=args.seed, iterations=args.bootstrap)
    write(args.out/"manifest.json", report["manifest"])
    write(args.out/"geometry_calibration.json", calibration)
    write(args.out/"report.json", report)
    write(args.out/"progress.json", {"status": "SUCCEEDED", "n_val_images": len(keys),
                                       "n_val_scenes": len({groups[Path(key).stem] for key in keys})})
    print(json.dumps(report["arms"], ensure_ascii=False, indent=2))
    print(json.dumps(report["paired_scene_bootstrap"], ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
