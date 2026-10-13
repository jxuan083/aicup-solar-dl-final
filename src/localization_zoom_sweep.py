"""Evaluate smaller, more strongly upscaled tiles with a frozen checkpoint.

Each arm retains the exact parent full-frame candidates and adds overlapping
tile proposals. It runs on all fixed IR validation images; GT density is used
only after inference to report diagnostic strata, never to route predictions.
"""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import time

import cv2
import numpy as np
import torch

from evaluate import evaluate
from localization_ablation import matching_diagnostics, polygon_nms, predict, read, tile_starts, write


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--parent", type=Path, default=Path("outputs/localization-ablation-1012"))
    parser.add_argument("--out", type=Path, default=Path("outputs/localization-zoom-sweep-1013"))
    parser.add_argument("--weight", type=Path, default=Path("outputs/pilot-1012/runs/ir_30_5ep/weights/last.pt"))
    parser.add_argument("--tiles", nargs="+", type=int, default=[192, 128])
    parser.add_argument("--overlap", type=float, default=.25)
    parser.add_argument("--limit", type=int, default=0, help="Smoke test only; default evaluates all 265 val images")
    args = parser.parse_args()
    if any(tile <= 0 or tile >= 256 for tile in args.tiles):
        raise ValueError("This follow-up is only for tile sizes smaller than the prior 256px minimum")
    if not 0 <= args.overlap < 1:
        raise ValueError("Overlap must be in [0, 1)")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required; refusing to silently fall back to CPU")
    torch.set_num_threads(4)
    cv2.setNumThreads(1)
    free, _ = torch.cuda.mem_get_info()
    if free < 5 * 2**30:
        raise RuntimeError("Less than 5 GiB free GPU memory; defer evaluation")

    parent_manifest = read(args.parent/"manifest.json")
    parent_report = read(args.parent/"report.json")
    parent_state = read(args.parent/"progress.json")
    if parent_state.get("status") != "SUCCEEDED":
        raise ValueError("Parent full-validation ablation must have succeeded")
    weight_hash = hashlib.sha256(args.weight.read_bytes()).hexdigest()
    split_path = Path("data/split.json")
    split_hash = hashlib.sha256(split_path.read_bytes()).hexdigest()
    if weight_hash != parent_manifest["weight_sha256"]:
        raise ValueError("Checkpoint differs from the parent ablation")
    if split_hash != parent_manifest["split_sha256"]:
        raise ValueError("Validation split differs from the parent ablation")

    split = read(split_path)
    source = Path("9_16_train_set/train/IR")
    val_ids = sorted(k for k, partition in split["split"].items() if partition == "val")
    if sorted(parent_manifest["val_ids"]) != val_ids:
        raise ValueError("Parent run does not cover the complete fixed validation split")
    if args.limit:
        val_ids = val_ids[:args.limit]
    keys = [f"train/IR/image/{file_id}.jpg" for file_id in val_ids]
    gt = {key: [{"label": "solar_panel", "points": shape["points"]}
                for shape in read(source/"label"/(Path(key).stem+".json"))["shapes"]]
          for key in keys}
    full_frame = read(args.parent/"A_full640_quad.json")
    if any(key not in full_frame for key in keys):
        raise ValueError("Parent full-frame predictions are missing validation images")

    from ultralytics import YOLO, settings
    settings.update({key: False for key in ("sync", "wandb", "mlflow") if key in settings})
    model = YOLO(str(args.weight))
    if model.task != "segment":
        raise ValueError("The frozen checkpoint must be an instance-segmentation model")
    model.predict(np.zeros((512, 640, 3), np.uint8), device=0, imgsz=640, verbose=False)
    args.out.mkdir(parents=True, exist_ok=True)
    manifest = {
        "date": "2026-10-13",
        "scope": "Full fixed scene-held-out IR validation; smaller tile-size follow-up",
        "parent": str(args.parent),
        "weight_sha256": weight_hash,
        "split_sha256": split_hash,
        "n_val_images": len(keys),
        "n_val_scenes": len({split["groups"][file_id] for file_id in val_ids}),
        "tiles": args.tiles,
        "overlap": args.overlap,
        "inference": "Retain parent A_full640 proposals; add each tile-size arm proposals at imgsz=640, conf=.25; reject tile-edge cuts; polygon NMS",
        "validation_density": "Not used for inference routing; diagnostic reporting only",
        "parent_comparison": {arm: parent_report["arms"][arm] for arm in
                              ("A_full640_quad", "B_tile256_quad", "B_tile320_quad", "B_tile384_quad")},
        "warning": "Same historically inspected validation set; exploratory development evidence, not an independent final estimate or competition score",
    }
    write(args.out/"manifest.json", manifest)
    report = {"manifest": manifest, "metric": "Local geometry TIoU proxy and ordinary IoU count metrics; not official score",
              "arms": {}, "gpu": {"name": torch.cuda.get_device_name(0), "torch": torch.__version__,
                                  "cuda": torch.version.cuda}}
    started = time.perf_counter()
    for tile in args.tiles:
        arm_started = time.perf_counter()
        arm = f"B_tile{tile}_quad"
        predictions = {}
        tile_diagnostics = {}
        for index, key in enumerate(keys):
            image = cv2.imread(str(source/"image"/Path(key).name))
            if image is None:
                raise FileNotFoundError(key)
            height, width = image.shape[:2]
            candidates = list(full_frame[key])
            stats = Counter()
            for y in tile_starts(height, tile, args.overlap):
                for x in tile_starts(width, tile, args.overlap):
                    crop = image[y:min(y+tile, height), x:min(x+tile, width)]
                    objects, detail = predict(model, crop, offset=(x, y),
                                              full_shape=(height, width), reject_cut=True)
                    candidates.extend(objects)
                    stats.update(detail)
                    stats["n_tiles"] += 1
            predictions[key] = polygon_nms(candidates)
            tile_diagnostics[key] = {"n_tiles": stats["n_tiles"],
                                     "raw_candidates": stats["raw"],
                                     "rejected_internal_edge": stats["rejected_internal_edge"],
                                     "before_dedup": len(candidates),
                                     "after_dedup": len(predictions[key])}
            if (index + 1) % 20 == 0 or index + 1 == len(keys):
                write(args.out/"progress.json", {"status": "RUNNING", "tile": tile,
                    "completed_images": index+1, "total_images": len(keys),
                    "elapsed_seconds": time.perf_counter()-started})
                print(f"tile={tile} images={index+1}/{len(keys)} elapsed={time.perf_counter()-started:.1f}s", flush=True)
        torch.cuda.synchronize()
        write(args.out/f"{arm}.json", predictions)
        metrics = evaluate(gt, predictions, list(gt))["all"]
        diagnostics = matching_diagnostics(gt, predictions, split["groups"])
        # The leaderboard may average per-image scores rather than pool all
        # objects. Keep this image-weighted view alongside pooled diagnostics.
        image_scores = diagnostics["images"]
        by_density_scores = {}
        for density in ("sparse_under20", "medium_20to49", "dense_50plus"):
            values = [row["tiou"] for row in image_scores.values() if row["density"] == density]
            by_density_scores[density] = {
                "n_images": len(values),
                "mean_image_tiou_f1": float(np.mean(values)) if values else 0.0,
                "median_image_tiou_f1": float(np.median(values)) if values else 0.0,
                "p10_image_tiou_f1": float(np.percentile(values, 10)) if values else 0.0,
                "p90_image_tiou_f1": float(np.percentile(values, 90)) if values else 0.0,
            }
        write(args.out/f"{arm}_diagnostics.json", diagnostics)
        write(args.out/f"{arm}_tile_counts.json", tile_diagnostics)
        report["arms"][arm] = {
            "tiou": metrics["micro"],
            "image_macro_tiou_f1": float(np.mean([row["tiou"] for row in image_scores.values()])),
            "by_image_density_tiou_f1": by_density_scores,
            "n_gt": metrics["per_class"]["solar_panel"]["n_gt"],
            "n_pred": metrics["per_class"]["solar_panel"]["n_dt"],
            "count_metrics": diagnostics["count_metrics"],
            "scene_macro_tiou": diagnostics["scene_macro_tiou"],
            "recall_by_gt_short_side": diagnostics["recall_by_gt_short_side"],
            "by_image_density": diagnostics["by_image_density"],
            "by_scene": diagnostics["by_scene"],
            "tile_inference_seconds": time.perf_counter()-arm_started,
        }
        write(args.out/"report.json", report)
        print(arm, json.dumps(report["arms"][arm], ensure_ascii=False), flush=True)
    report["elapsed_seconds"] = time.perf_counter()-started
    report["peak_allocated_MiB"] = torch.cuda.max_memory_allocated()/2**20
    write(args.out/"report.json", report)
    write(args.out/"progress.json", {"status": "SUCCEEDED", "n_val_images": len(keys),
                                      "tiles": args.tiles, "elapsed_seconds": report["elapsed_seconds"]})


if __name__ == "__main__":
    main()
