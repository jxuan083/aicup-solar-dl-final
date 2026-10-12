"""Exploratory CPU-only postprocessing comparisons of frozen phase-one outputs.

This follow-up was planned after observing tile256 win and hard filtering hurt
tile320. It is not an independently predeclared final test.
"""
import argparse
from collections import Counter
import json
from pathlib import Path
import time

import cv2

from evaluate import evaluate
from localization_ablation import (foreground_variant, geometry_layer,
                                   matching_diagnostics, read, write)


def signature(obj):
    return tuple(tuple(point) for point in obj["points"])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--parent", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if read(args.parent/"progress.json")["status"] != "SUCCEEDED":
        raise ValueError("Parent evaluation must have completed")
    cv2.setNumThreads(1)
    args.out.mkdir(parents=True, exist_ok=True)
    split = read("data/split.json")
    parent = read(args.parent/"manifest.json")
    ids = sorted(k for k, side in split["split"].items() if side == "val")
    if sorted(parent["val_ids"]) != ids:
        raise ValueError("Follow-up requires the complete fixed validation set")
    source = Path("9_16_train_set/train/IR")
    gt = {f"train/IR/image/{f}.jpg": [{"label": "solar_panel", "points": s["points"]}
           for s in read(source/"label"/f"{f}.json")["shapes"]] for f in ids}
    baseline = read(args.parent/"baseline_mask.json")
    calibration = read(args.parent/"geometry_calibration.json")
    tiles = {size: read(args.parent/f"B_tile{size}_quad.json") for size in (256, 320, 384)}
    parent_actions = read(args.parent/"geometry_actions.json")
    arms = {name: {} for name in ["F_tile256_geometry_filter", "F_tile256_geometry_recovery",
           "F_tile384_geometry_filter", "F_tile384_geometry_recovery", "F_tile256_foreground_quad",
           "F_tile256_foreground_geometry_filter", "F_tile256_foreground_geometry_recovery",
           "G_tile320_absolute_filter_only", "G_tile320_local_filter_only"]}
    actions = {}; start = time.perf_counter()
    for index, key in enumerate(gt):
        image = cv2.imread(str(source/"image"/Path(key).name))
        if image is None:
            raise FileNotFoundError(key)
        height, width = image.shape[:2]
        actions[key] = {}
        for size in (256, 384):
            filtered, recovered, detail = geometry_layer(tiles[size][key], baseline[key], calibration, width, height)
            arms[f"F_tile{size}_geometry_filter"][key] = filtered
            arms[f"F_tile{size}_geometry_recovery"][key] = recovered
            actions[key][f"tile{size}"] = detail
        foreground = foreground_variant(tiles[256][key], image)
        arms["F_tile256_foreground_quad"][key] = foreground
        filtered, recovered, detail = geometry_layer(foreground, baseline[key], calibration, width, height)
        arms["F_tile256_foreground_geometry_filter"][key] = filtered
        arms["F_tile256_foreground_geometry_recovery"][key] = recovered
        actions[key]["tile256_foreground"] = detail
        flag_map = {signature(item["object"]): item["flags"] for item in parent_actions[key]["D_tile320"]["flagged_objects"]}
        for category in ("absolute", "local"):
            accepted = []
            for obj in tiles[320][key]:
                reasons = flag_map.get(signature(obj), [])
                remove = (any(not reason.startswith("local_") for reason in reasons) if category == "absolute"
                          else obj.get("confidence", 1) < .5 and any(reason.startswith("local_") for reason in reasons))
                if not remove:
                    accepted.append(obj)
            arms[f"G_tile320_{category}_filter_only"][key] = accepted
        if (index+1) % 50 == 0:
            print(f"postprocessing {index+1}/{len(gt)}", flush=True)
    write(args.out/"geometry_actions.json", actions)
    report = {"scope": "Exploratory follow-up on the same 265 IR validation images; no new inference or training",
              "parent_weight_sha256": parent["weight_sha256"], "parent_split_sha256": parent["split_sha256"],
              "selection_timing": "After phase-one results; not an untouched final test",
              "all_thresholds": "Same train-only geometry calibration and rules as parent; no threshold tuning",
              "arms": {}, "postprocessing_seconds": time.perf_counter()-start}
    for name, predictions in arms.items():
        assert set(predictions) == set(gt)
        write(args.out/f"{name}.json", predictions)
        metric = evaluate(gt, predictions, list(gt))["all"]
        diagnostics = matching_diagnostics(gt, predictions, split["groups"])
        write(args.out/f"{name}_diagnostics.json", diagnostics)
        report["arms"][name] = {"tiou": metric["micro"], "n_gt": metric["per_class"]["solar_panel"]["n_gt"],
             "n_pred": metric["per_class"]["solar_panel"]["n_dt"], "count_metrics": diagnostics["count_metrics"],
             "scene_macro_tiou": diagnostics["scene_macro_tiou"], "recall_by_gt_short_side": diagnostics["recall_by_gt_short_side"],
             "by_image_density": diagnostics["by_image_density"]}
        write(args.out/"report.json", report)
        print(name, metric["micro"]["F1"], flush=True)
    report["total_wall_seconds"] = time.perf_counter()-start
    write(args.out/"report.json", report)
    write(args.out/"progress.json", {"status": "SUCCEEDED", "n_images": len(gt), "elapsed_seconds": report["total_wall_seconds"]})


if __name__ == "__main__":
    main()
