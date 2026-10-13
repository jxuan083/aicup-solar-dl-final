"""Compare fixed per-image crop counts with a fixed global crop budget."""
import argparse
from pathlib import Path
import hashlib
import json
import time

import cv2
import numpy as np
import torch

from localization_ablation import polygon_nms, read, write
from localization_adaptive_crop import score_arm, evaluate_windows
from localization_coarse_roi import (allocate_global_budget, grid_windows,
                                     paired_scene_bootstrap, roi_scores,
                                     select_uniform)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--parent", type=Path, default=Path("outputs/localization-ablation-1012"))
    parser.add_argument("--zoom", type=Path, default=Path("outputs/localization-zoom-sweep-1013"))
    parser.add_argument("--weight", type=Path, default=Path("outputs/pilot-1012/runs/ir_30_5ep/weights/last.pt"))
    parser.add_argument("--out", type=Path, default=Path("outputs/localization-global-budget-1014"))
    parser.add_argument("--limit", type=int, default=0, help="Smoke test only")
    parser.add_argument("--budgets", nargs="+", type=int, default=[8, 16],
                        help="Matched mean crops per image for global and uniform arms")
    parser.add_argument("--minimum", type=int, default=4)
    parser.add_argument("--tile", type=int, default=128)
    parser.add_argument("--overlap", type=float, default=.25)
    parser.add_argument("--max-multiplier", type=float, default=2.0)
    args = parser.parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA required; refusing CPU fallback")
    if any(k < args.minimum for k in args.budgets) or args.tile <= 0:
        raise ValueError("budgets must be >= minimum and tile size must be positive")
    torch.set_num_threads(4); cv2.setNumThreads(1)
    free, _ = torch.cuda.mem_get_info()
    if free < 5*2**30:
        raise RuntimeError("Less than 5 GiB free GPU memory")

    parent_manifest = read(args.parent/"manifest.json")
    if read(args.parent/"progress.json").get("status") != "SUCCEEDED":
        raise ValueError("Full validation parent must have succeeded")
    if read(args.zoom/"progress.json").get("status") != "SUCCEEDED":
        raise ValueError("Full validation fixed-128 zoom run must have succeeded")
    weight_hash = hashlib.sha256(args.weight.read_bytes()).hexdigest()
    if weight_hash != parent_manifest["weight_sha256"]:
        raise ValueError("Checkpoint differs from existing run")
    split_path = Path("data/split.json")
    split_hash = hashlib.sha256(split_path.read_bytes()).hexdigest()
    if split_hash != parent_manifest["split_sha256"]:
        raise ValueError("Validation split differs from existing run")

    split = read(split_path); source = Path("9_16_train_set/train/IR")
    val_ids = sorted(k for k, part in split["split"].items() if part == "val")
    if args.limit:
        val_ids = val_ids[:args.limit]
    keys = [f"train/IR/image/{fid}.jpg" for fid in val_ids]
    gt = {key: [{"label": "solar_panel", "points": sh["points"]}
                for sh in read(source/"label"/(Path(key).stem+".json"))["shapes"]] for key in keys}
    coarse = read(args.parent/"A_full640_quad.json")
    fixed128 = read(args.zoom/"B_tile128_quad.json")
    if any(key not in coarse or key not in fixed128 for key in keys):
        raise ValueError("Existing full-frame or fixed-128 predictions are incomplete")

    from ultralytics import YOLO, settings
    settings.update({k: False for k in ("sync", "wandb", "mlflow") if k in settings})
    model = YOLO(str(args.weight))
    model.predict(np.zeros((512, 640, 3), np.uint8), device=0, imgsz=640, verbose=False)
    args.out.mkdir(parents=True, exist_ok=True)
    groups = {fid: split["groups"][fid] for fid in val_ids}
    base = {"full640": {k: coarse[k] for k in keys},
            "fixed_tile128": {k: fixed128[k] for k in keys}}
    report = {"manifest": {"date": "2026-10-14",
                  "scope": "Fixed global crop-budget allocation vs fixed per-image crop counts",
                  "weight_sha256": weight_hash, "split_sha256": split_hash,
                  "n_val_images": len(keys), "n_val_scenes": len(set(groups.values())),
                  "tile": args.tile, "overlap": args.overlap, "mean_budgets": args.budgets,
                  "minimum_coverage_crops_per_image": args.minimum,
                  "max_crops_per_image": "2x mean budget",
                  "selector": "global greedy ranking by coarse proposal-center density + uncertainty; first reserve farthest-point coverage",
                  "gt_policy": "GT used only for scoring, never for crop selection or routing",
                  "warning": "Previously inspected development validation; local geometry proxy, not official score"},
              "metric": "Local geometry-only TIoU F1; not official score",
              "gpu": {"name": torch.cuda.get_device_name(0), "torch": torch.__version__, "cuda": torch.version.cuda},
              "arms": {}}
    write(args.out/"manifest.json", report["manifest"])
    diagnostics = {}
    for name, predictions in base.items():
        metrics, detail = score_arm(gt, predictions, groups)
        report["arms"][name] = dict(metrics, crops=0, crop_inference_seconds=0.0)
        diagnostics[name] = detail
        write(args.out/f"{name}_diagnostics.json", detail)

    started = time.perf_counter()
    windows_by_image, scores_by_image, image_arrays = [], [], []
    for index, key in enumerate(keys):
        image = cv2.imread(str(source/"image"/Path(key).name))
        if image is None:
            raise FileNotFoundError(key)
        windows = grid_windows(image.shape, args.tile, args.overlap)
        windows_by_image.append(windows)
        scores_by_image.append(roi_scores(coarse[key], windows))
        image_arrays.append(image)

    for mean_budget in args.budgets:
        max_per_image = max(args.minimum, int(round(mean_budget*args.max_multiplier)))
        total_budget = mean_budget*len(keys)
        allocations = allocate_global_budget(scores_by_image, windows_by_image, total_budget,
                                             min_per_image=args.minimum,
                                             max_per_image=max_per_image, signal="hybrid")
        uniform_predictions, global_predictions = {}, {}
        crop_details = {}
        for index, key in enumerate(keys):
            uniform_indices = select_uniform(windows_by_image[index], mean_budget)
            arms_for_image = {}
            for arm, indices in ((f"uniform_k{mean_budget}", uniform_indices),
                                 (f"global_budget_k{mean_budget}", allocations[index])):
                chosen = [windows_by_image[index][i] for i in indices]
                crops, stats = evaluate_windows(model, image_arrays[index], chosen)
                preds = polygon_nms(list(coarse[key])+crops)
                (uniform_predictions if arm.startswith("uniform") else global_predictions)[key] = preds
                arms_for_image[arm] = {"n_crops": stats["n_crops"],
                                       "raw_candidates": stats["raw_candidates"],
                                       "crop_seconds": stats["seconds"],
                                       "selected_grid_indices": indices,
                                       "selected_scores": [scores_by_image[index][i] for i in indices]}
            crop_details[key] = arms_for_image
            if (index+1) % 20 == 0 or index+1 == len(keys):
                write(args.out/"progress.json", {"status": "RUNNING", "budget": mean_budget,
                      "completed_images": index+1, "total_images": len(keys),
                      "elapsed_seconds": time.perf_counter()-started})
                print(f"mean K={mean_budget}: {index+1}/{len(keys)}", flush=True)
        for arm, predictions in ((f"uniform_k{mean_budget}", uniform_predictions),
                                 (f"global_budget_k{mean_budget}", global_predictions)):
            metrics, detail = score_arm(gt, predictions, groups)
            seconds = sum(crop_details[k][arm]["crop_seconds"] for k in keys)
            counts = [crop_details[k][arm]["n_crops"] for k in keys]
            report["arms"][arm] = dict(metrics, crops=sum(counts),
                crop_inference_seconds=seconds,
                crop_stats={"mean_crops_per_image": float(np.mean(counts)),
                            "min_crops_per_image": min(counts),
                            "max_crops_per_image": max(counts),
                            "images_with_crops": sum(n > 0 for n in counts)})
            diagnostics[arm] = detail
            write(args.out/f"{arm}_predictions.json", predictions)
            write(args.out/f"{arm}_diagnostics.json", detail)
        write(args.out/f"crop_selection_k{mean_budget}.json", crop_details)
        paired = paired_scene_bootstrap(diagnostics, f"uniform_k{mean_budget}",
                                        [f"global_budget_k{mean_budget}"])
        write(args.out/f"paired_k{mean_budget}.json", paired)
        write(args.out/"report.json", report)
    report["elapsed_seconds"] = time.perf_counter()-started
    report["peak_allocated_MiB"] = torch.cuda.max_memory_allocated()/2**20
    write(args.out/"report.json", report)
    write(args.out/"progress.json", {"status": "SUCCEEDED", "n_val_images": len(keys),
                                       "elapsed_seconds": report["elapsed_seconds"]})
    print(json.dumps(report["arms"], ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
