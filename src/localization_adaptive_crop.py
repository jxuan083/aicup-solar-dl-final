"""Frozen-checkpoint proposal-guided crop refinement for solar-panel IR.

Compares coarse-frame proposals refined from original-resolution crops against
matched-count uniform crops. Ground truth is read only by the evaluator.
"""
import argparse
from pathlib import Path
import hashlib
import json
import time

import cv2
import numpy as np
import torch

from evaluate import evaluate
from localization_ablation import matching_diagnostics, polygon_nms, predict, read, write


def expanded_box_crop(image, obj, scale=2.0, min_side=64):
    """Crop a padded axis-aligned window around a polygon from the original image."""
    if scale <= 0:
        raise ValueError("scale must be positive")
    height, width = image.shape[:2]
    points = np.asarray(obj["points"], dtype=np.float32)
    if points.ndim != 2 or points.shape[1] != 2 or len(points) < 3:
        return None
    x0, y0 = points.min(axis=0)
    x1, y1 = points.max(axis=0)
    cx, cy = (x0+x1)/2, (y0+y1)/2
    crop_w = max((x1-x0)*scale, min_side)
    crop_h = max((y1-y0)*scale, min_side)
    left = max(0, int(np.floor(cx-crop_w/2)))
    top = max(0, int(np.floor(cy-crop_h/2)))
    right = min(width, int(np.ceil(cx+crop_w/2)))
    bottom = min(height, int(np.ceil(cy+crop_h/2)))
    if right-left < 8 or bottom-top < 8:
        return None
    return left, top, right, bottom


def choose_proposals(objects, limit):
    """Prefer low-confidence proposals; preserve all when under the crop budget."""
    ordered = sorted(objects, key=lambda o: (o.get("confidence", 1.0), -_area(o)))
    return ordered[:limit] if limit > 0 else ordered


def _area(obj):
    points = np.asarray(obj["points"], dtype=np.float32)
    if len(points) < 3:
        return 0.0
    return float(cv2.contourArea(points))


def uniform_windows(shape, templates):
    """Place same-sized crops on a deterministic grid, independent of proposals."""
    height, width = shape[:2]
    if not templates:
        return []
    n = len(templates)
    # Distribute centers over the frame, then use each proposal crop's dimensions.
    cols = int(np.ceil(np.sqrt(n*width/max(height, 1))))
    rows = int(np.ceil(n/cols))
    centers = []
    for row in range(rows):
        for col in range(cols):
            centers.append(((col+.5)*width/cols, (row+.5)*height/rows))
    windows = []
    for (left, top, right, bottom), (cx, cy) in zip(templates, centers):
        crop_w, crop_h = right-left, bottom-top
        x0 = int(round(cx-crop_w/2)); y0 = int(round(cy-crop_h/2))
        x0 = min(max(x0, 0), max(0, width-crop_w))
        y0 = min(max(y0, 0), max(0, height-crop_h))
        x1, y1 = min(width, x0+crop_w), min(height, y0+crop_h)
        if x1-x0 >= 8 and y1-y0 >= 8:
            windows.append((x0, y0, x1, y1))
    return windows


def evaluate_windows(model, image, windows):
    height, width = image.shape[:2]
    candidates, raw, rejected = [], 0, 0
    started = time.perf_counter()
    for left, top, right, bottom in windows:
        crop = image[top:bottom, left:right]
        objects, detail = predict(model, crop, offset=(left, top),
                                  full_shape=(height, width), reject_cut=True)
        candidates.extend(objects)
        raw += detail["raw"]
        rejected += detail["rejected_internal_edge"]
    return candidates, {"n_crops": len(windows), "seconds": time.perf_counter()-started,
                        "raw_candidates": raw,
                        "rejected_internal_edge": rejected}


def score_arm(gt, predictions, groups):
    metrics = evaluate(gt, predictions, list(gt))["all"]
    diagnostics = matching_diagnostics(gt, predictions, groups)
    images = diagnostics["images"]
    density = {}
    for label in ("sparse_under20", "medium_20to49", "dense_50plus"):
        values = [row["tiou"] for row in images.values() if row["density"] == label]
        density[label] = {"images": len(values),
                          "image_macro_tiou_f1": float(np.mean(values)) if values else 0.0}
    return {"pooled_tiou_f1": metrics["micro"],
            "image_macro_tiou_f1": float(np.mean([x["tiou"] for x in images.values()])),
            "n_gt": metrics["per_class"]["solar_panel"]["n_gt"],
            "n_pred": metrics["per_class"]["solar_panel"]["n_dt"],
            "count_metrics": diagnostics["count_metrics"],
            "scene_macro_tiou": diagnostics["scene_macro_tiou"],
            "by_image_density": density}, diagnostics


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--parent", type=Path, default=Path("outputs/localization-ablation-1012"))
    parser.add_argument("--zoom", type=Path, default=Path("outputs/localization-zoom-sweep-1013"))
    parser.add_argument("--out", type=Path, default=Path("outputs/localization-adaptive-crop-1013"))
    parser.add_argument("--weight", type=Path, default=Path("outputs/pilot-1012/runs/ir_30_5ep/weights/last.pt"))
    parser.add_argument("--limit", type=int, default=0, help="Smoke test only; default evaluates all val images")
    parser.add_argument("--scales", nargs="+", type=float, default=[2.0])
    parser.add_argument("--budgets", nargs="+", type=int, default=[4, 8])
    args = parser.parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA required; refusing CPU fallback")
    torch.set_num_threads(4); cv2.setNumThreads(1)
    free, _ = torch.cuda.mem_get_info()
    if free < 5*2**30:
        raise RuntimeError("Less than 5 GiB free GPU memory")

    parent_manifest = read(args.parent/"manifest.json")
    if read(args.parent/"progress.json").get("status") != "SUCCEEDED":
        raise ValueError("Full validation parent ablation must have succeeded")
    if read(args.zoom/"progress.json").get("status") != "SUCCEEDED":
        raise ValueError("Full validation fixed-128 zoom run must have succeeded")
    weight_hash = hashlib.sha256(args.weight.read_bytes()).hexdigest()
    if weight_hash != parent_manifest["weight_sha256"]:
        raise ValueError("Checkpoint differs from existing ablation")
    split_path = Path("data/split.json")
    split_hash = hashlib.sha256(split_path.read_bytes()).hexdigest()
    if split_hash != parent_manifest["split_sha256"]:
        raise ValueError("Validation split differs from existing ablation")

    split = read(split_path)
    source = Path("9_16_train_set/train/IR")
    val_ids = sorted(k for k, part in split["split"].items() if part == "val")
    if args.limit:
        val_ids = val_ids[:args.limit]
    keys = [f"train/IR/image/{fid}.jpg" for fid in val_ids]
    gt = {key: [{"label": "solar_panel", "points": sh["points"]}
                for sh in read(source/"label"/(Path(key).stem+".json"))["shapes"]] for key in keys}
    coarse = read(args.parent/"A_full640_quad.json")
    fixed128 = read(args.zoom/"B_tile128_quad.json")
    if any(k not in coarse or k not in fixed128 for k in keys):
        raise ValueError("Existing full-frame or fixed-128 predictions are incomplete")

    from ultralytics import YOLO, settings
    settings.update({k: False for k in ("sync", "wandb", "mlflow") if k in settings})
    model = YOLO(str(args.weight))
    model.predict(np.zeros((512, 640, 3), np.uint8), device=0, imgsz=640, verbose=False)
    args.out.mkdir(parents=True, exist_ok=True)
    manifest = {"date": "2026-10-13", "scope": "Frozen IR model proposal-crop refinement; fixed validation only",
                "weight_sha256": weight_hash, "split_sha256": split_hash,
                "n_val_images": len(keys), "scales": args.scales, "crop_budgets": args.budgets,
                "selection": "lowest confidence coarse-frame predictions first; crop from original image",
                "matched_baseline": "same number and dimensions of deterministic uniform crops per image",
                "arms": ["full640", "fixed_tile128", "full_plus_proposal_crops", "full_plus_uniform_crops",
                         "tile128_plus_proposal_crops"],
                "warning": "Previously inspected development validation; geometry proxy, not official competition score"}
    write(args.out/"manifest.json", manifest)
    report = {"manifest": manifest, "metric": "Local geometry-only TIoU F1; not official score",
              "gpu": {"name": torch.cuda.get_device_name(0), "torch": torch.__version__, "cuda": torch.version.cuda},
              "arms": {}}
    groups = {fid: split["groups"][fid] for fid in val_ids}
    started = time.perf_counter()
    base_full = {k: coarse[k] for k in keys}
    base_tile = {k: fixed128[k] for k in keys}
    for name, predictions in (("full640", base_full), ("fixed_tile128", base_tile)):
        metrics, diagnostics = score_arm(gt, predictions, groups)
        report["arms"][name] = dict(metrics, extra_inference_seconds=0.0, crops=0)
        write(args.out/f"{name}_diagnostics.json", diagnostics)

    for scale in args.scales:
        for budget in args.budgets:
            suffix = f"s{scale:g}_k{budget}"
            pred_refine, pred_uniform, pred_hybrid = {}, {}, {}
            crop_stats = {}
            for idx, key in enumerate(keys):
                image = cv2.imread(str(source/"image"/Path(key).name))
                if image is None:
                    raise FileNotFoundError(key)
                proposals = choose_proposals(coarse[key], budget)
                windows = [expanded_box_crop(image, obj, scale) for obj in proposals]
                windows = [w for w in windows if w is not None]
                uniform = uniform_windows(image.shape, windows)
                crop_outputs, refine_stats = evaluate_windows(model, image, windows)
                uniform_outputs, uniform_stats = evaluate_windows(model, image, uniform)
                pred_refine[key] = polygon_nms(list(coarse[key])+crop_outputs)
                pred_uniform[key] = polygon_nms(list(coarse[key])+uniform_outputs)
                pred_hybrid[key] = polygon_nms(list(fixed128[key])+crop_outputs)
                crop_stats[key] = {"proposal_crops": refine_stats["n_crops"],
                                   "uniform_crops": uniform_stats["n_crops"],
                                   "proposal_seconds": refine_stats["seconds"],
                                   "uniform_seconds": uniform_stats["seconds"],
                                   "raw_refine": refine_stats["raw_candidates"],
                                   "raw_uniform": uniform_stats["raw_candidates"],
                                   "selected_proposals": len(proposals)}
                if (idx+1) % 20 == 0 or idx+1 == len(keys):
                    write(args.out/"progress.json", {"status": "RUNNING", "arm": suffix,
                          "completed_images": idx+1, "total_images": len(keys),
                          "elapsed_seconds": time.perf_counter()-started})
                    print(f"{suffix}: {idx+1}/{len(keys)}", flush=True)
            torch.cuda.synchronize()
            for arm, predictions in ((f"proposal_{suffix}", pred_refine),
                                     (f"uniform_{suffix}", pred_uniform),
                                     (f"tile128_proposal_{suffix}", pred_hybrid)):
                metrics, diagnostics = score_arm(gt, predictions, groups)
                extra = sum(v["proposal_crops"] if arm.startswith(("proposal_", "tile128_proposal_"))
                            else v["uniform_crops"] for v in crop_stats.values())
                runtime = sum(v["proposal_seconds"] if arm.startswith(("proposal_", "tile128_proposal_"))
                              else v["uniform_seconds"] for v in crop_stats.values())
                report["arms"][arm] = dict(metrics, crops=extra, crop_inference_seconds=runtime, crop_stats={
                    "images_with_crops": sum(v["proposal_crops"] > 0 for v in crop_stats.values()),
                    "mean_crops_per_image": float(np.mean([v["proposal_crops"] for v in crop_stats.values()])),
                    "crop_forward_budget": "matched proposal vs uniform within each image"})
                write(args.out/f"{arm}_predictions.json", predictions)
                write(args.out/f"{arm}_diagnostics.json", diagnostics)
                write(args.out/f"{arm}_crop_counts.json", crop_stats)
            write(args.out/"report.json", report)
    report["elapsed_seconds"] = time.perf_counter()-started
    report["peak_allocated_MiB"] = torch.cuda.max_memory_allocated()/2**20
    write(args.out/"report.json", report)
    write(args.out/"progress.json", {"status": "SUCCEEDED", "n_val_images": len(keys),
                                       "elapsed_seconds": report["elapsed_seconds"]})
    print(json.dumps(report["arms"], ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
