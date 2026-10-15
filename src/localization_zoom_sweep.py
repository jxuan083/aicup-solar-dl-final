"""Evaluate smaller, more strongly upscaled tiles with a frozen checkpoint.

For each tile size, compare tile-only proposals with full-frame + tile
proposals from the same frozen checkpoint. It runs on the fixed IR validation
images; GT density is diagnostic only and never routes predictions.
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
from localization_ablation import localization_source_arms, matching_diagnostics, predict, read, tile_starts, write


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--parent", type=Path, default=Path("outputs/localization-ablation-1012"))
    parser.add_argument("--out", type=Path, default=Path("outputs/localization-zoom-sweep-1013"))
    parser.add_argument("--weight", type=Path, default=Path("outputs/pilot-1012/runs/ir_30_5ep/weights/last.pt"))
    parser.add_argument("--tiles", nargs="+", type=int, default=[192, 128])
    parser.add_argument("--overlap", type=float, default=.25)
    parser.add_argument("--limit", type=int, default=0, help="Smoke test only; default evaluates all 265 val images")
    parser.add_argument("--infer-full", action="store_true",
                        help="Infer full-frame candidates with this checkpoint instead of loading the parent full-frame cache")
    parser.add_argument("--full-cache", type=Path,
                        help="Load full-frame candidates from an existing arm JSON (for paired tile-weight ablations)")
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

    if args.infer_full or args.full_cache:
        parent_manifest, parent_report = {}, {}
    else:
        parent_manifest = read(args.parent/"manifest.json")
        parent_report = read(args.parent/"report.json")
        parent_state = read(args.parent/"progress.json")
        if parent_state.get("status") != "SUCCEEDED":
            raise ValueError("Parent full-validation ablation must have succeeded")
    weight_hash = hashlib.sha256(args.weight.read_bytes()).hexdigest()
    split_path = Path("data/split.json")
    split_hash = hashlib.sha256(split_path.read_bytes()).hexdigest()
    if not (args.infer_full or args.full_cache) and weight_hash != parent_manifest["weight_sha256"]:
        raise ValueError("Checkpoint differs from the parent ablation")
    if not (args.infer_full or args.full_cache) and split_hash != parent_manifest["split_sha256"]:
        raise ValueError("Validation split differs from the parent ablation")

    split = read(split_path)
    source = Path("9_16_train_set/train/IR")
    val_ids = sorted(k for k, partition in split["split"].items() if partition == "val")
    if not (args.infer_full or args.full_cache) and sorted(parent_manifest["val_ids"]) != val_ids:
        raise ValueError("Parent run does not cover the complete fixed validation split")
    if args.limit:
        val_ids = val_ids[:args.limit]
    keys = [f"train/IR/image/{file_id}.jpg" for file_id in val_ids]
    gt = {key: [{"label": "solar_panel", "points": shape["points"]}
                for shape in read(source/"label"/(Path(key).stem+".json"))["shapes"]]
          for key in keys}
    full_frame = ({} if args.infer_full else
                  read(args.full_cache) if args.full_cache else
                  read(args.parent/"A_full640_quad.json"))
    if args.full_cache and sorted(full_frame) != sorted(keys):
        raise ValueError("External full-frame cache does not cover the selected validation images")
    if not args.infer_full and any(key not in full_frame for key in keys):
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
        "full_frame_source": ("same-checkpoint inference" if args.infer_full else
                              f"external arm cache: {args.full_cache}" if args.full_cache else "frozen parent cache"),
        "weight_sha256": weight_hash,
        "split_sha256": split_hash,
        "n_val_images": len(keys),
        "n_val_scenes": len({split["groups"][file_id] for file_id in val_ids}),
        "tiles": args.tiles,
        "overlap": args.overlap,
        "inference": "For each tile size, score tile-only and parent full640 + tile proposals from identical tile predictions; imgsz=640, conf=.25; reject tile-edge cuts; polygon NMS",
        "validation_density": "Not used for inference routing; diagnostic reporting only",
        "parent_comparison": ({arm: parent_report["arms"][arm] for arm in
                              ("A_full640_quad", "B_tile256_quad", "B_tile320_quad", "B_tile384_quad")}
                              if not (args.infer_full or args.full_cache) else {}),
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
        tile_only_predictions = {}
        full_predictions = {}
        tile_diagnostics = {}
        for index, key in enumerate(keys):
            image = cv2.imread(str(source/"image"/Path(key).name))
            if image is None:
                raise FileNotFoundError(key)
            height, width = image.shape[:2]
            if args.infer_full:
                full_frame[key], _ = predict(model, image)
                full_predictions[key] = full_frame[key]
            candidates = []
            stats = Counter()
            for y in tile_starts(height, tile, args.overlap):
                for x in tile_starts(width, tile, args.overlap):
                    crop = image[y:min(y+tile, height), x:min(x+tile, width)]
                    objects, detail = predict(model, crop, offset=(x, y),
                                              full_shape=(height, width), reject_cut=True)
                    candidates.extend(objects)
                    stats.update(detail)
                    stats["n_tiles"] += 1
            source_predictions = localization_source_arms(full_frame[key], candidates)
            tile_only_predictions[key] = source_predictions["tile_only"]
            predictions[key] = source_predictions["full_plus_tiles"]
            tile_diagnostics[key] = {"n_tiles": stats["n_tiles"],
                                     "raw_candidates": stats["raw"],
                                     "rejected_internal_edge": stats["rejected_internal_edge"],
                                     "tile_candidates_before_dedup": len(candidates),
                                     "tile_only_after_dedup": len(tile_only_predictions[key]),
                                     "combined_before_dedup": len(full_frame[key]) + len(candidates),
                                     "after_dedup": len(predictions[key])}
            if (index + 1) % 20 == 0 or index + 1 == len(keys):
                write(args.out/"progress.json", {"status": "RUNNING", "tile": tile,
                    "completed_images": index+1, "total_images": len(keys),
                    "elapsed_seconds": time.perf_counter()-started})
                print(f"tile={tile} images={index+1}/{len(keys)} elapsed={time.perf_counter()-started:.1f}s", flush=True)
        torch.cuda.synchronize()
        tile_arm = f"T_tile{tile}_only"
        write(args.out/f"{tile_arm}.json", tile_only_predictions)
        tile_metrics = evaluate(gt, tile_only_predictions, list(gt))["all"]
        tile_diagnostics_result = matching_diagnostics(gt, tile_only_predictions, split["groups"])
        tile_image_scores = tile_diagnostics_result["images"]
        tile_report = {
            "tiou": tile_metrics["micro"],
            "image_macro_tiou_f1": float(np.mean([row["tiou"] for row in tile_image_scores.values()])),
            "n_gt": tile_metrics["per_class"]["solar_panel"]["n_gt"],
            "n_pred": tile_metrics["per_class"]["solar_panel"]["n_dt"],
            "count_metrics": tile_diagnostics_result["count_metrics"],
            "scene_macro_tiou": tile_diagnostics_result["scene_macro_tiou"],
            "recall_by_gt_short_side": tile_diagnostics_result["recall_by_gt_short_side"],
            "by_image_density": tile_diagnostics_result["by_image_density"],
            "by_scene": tile_diagnostics_result["by_scene"],
            "tile_inference_seconds": time.perf_counter()-arm_started,
        }
        write(args.out/f"{tile_arm}_diagnostics.json", tile_diagnostics_result)
        report["arms"][tile_arm] = tile_report
        print(tile_arm, json.dumps(tile_report, ensure_ascii=False), flush=True)
        if args.infer_full:
            full_arm = "A_full640_quad"
            write(args.out/f"{full_arm}.json", full_predictions)
            full_metrics = evaluate(gt, full_predictions, list(gt))["all"]
            full_diagnostics = matching_diagnostics(gt, full_predictions, split["groups"])
            full_images = full_diagnostics["images"]
            report["arms"][full_arm] = {
                "tiou": full_metrics["micro"],
                "image_macro_tiou_f1": float(np.mean([row["tiou"] for row in full_images.values()])),
                "n_gt": full_metrics["per_class"]["solar_panel"]["n_gt"],
                "n_pred": full_metrics["per_class"]["solar_panel"]["n_dt"],
                "count_metrics": full_diagnostics["count_metrics"],
                "scene_macro_tiou": full_diagnostics["scene_macro_tiou"],
                "recall_by_gt_short_side": full_diagnostics["recall_by_gt_short_side"],
                "by_image_density": full_diagnostics["by_image_density"],
                "by_scene": full_diagnostics["by_scene"],
            }
            write(args.out/f"{full_arm}_diagnostics.json", full_diagnostics)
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
