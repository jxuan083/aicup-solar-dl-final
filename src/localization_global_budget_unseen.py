"""Confirm global crop-budget allocation on model-unseen scene groups."""
import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import random
import time

import cv2
import numpy as np
import torch

from localization_ablation import polygon_nms, predict, read, write
from localization_adaptive_crop import evaluate_windows, score_arm
from localization_coarse_roi import (allocate_global_budget, grid_windows,
                                     paired_scene_bootstrap, roi_scores,
                                     select_uniform)


def choose_unseen_scene_images(split, seen_train_ids, scene_count=12,
                               images_per_scene=4, seed=20261014):
    """Seed a scene holdout from training groups absent from checkpoint training."""
    seen_groups = {split["groups"][file_id] for file_id in seen_train_ids}
    groups = defaultdict(list)
    for file_id, partition in split["split"].items():
        group = split["groups"][file_id]
        if partition == "train" and group not in seen_groups:
            groups[group].append(file_id)
    candidates = [group for group, ids in groups.items() if len(ids) >= images_per_scene]
    if len(candidates) < scene_count:
        raise ValueError("Not enough model-unseen train scenes for requested holdout")
    rng = random.Random(seed)
    chosen_groups = sorted(rng.sample(candidates, scene_count), key=str)
    selected = []
    for group in chosen_groups:
        selected.extend(sorted(rng.sample(sorted(groups[group]), images_per_scene)))
    return selected, chosen_groups


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--weight", type=Path, default=Path("outputs/pilot-1012/runs/ir_30_5ep/weights/last.pt"))
    parser.add_argument("--train-manifest", type=Path, default=Path("outputs/pilot-fullval-1012/manifest.json"))
    parser.add_argument("--parent", type=Path, default=Path("outputs/localization-ablation-1012/manifest.json"))
    parser.add_argument("--out", type=Path, default=Path("outputs/localization-global-budget-unseen-1014"))
    parser.add_argument("--scene-count", type=int, default=12)
    parser.add_argument("--images-per-scene", type=int, default=4)
    parser.add_argument("--seed", type=int, default=20261014)
    parser.add_argument("--budgets", nargs="+", type=int, default=[8, 16])
    parser.add_argument("--minimum", type=int, default=4)
    parser.add_argument("--tile", type=int, default=128)
    parser.add_argument("--overlap", type=float, default=.25)
    parser.add_argument("--max-multiplier", type=float, default=2.0)
    parser.add_argument("--limit", type=int, default=0, help="Smoke test only")
    args = parser.parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA required; refusing CPU fallback")
    if any(k < args.minimum for k in args.budgets):
        raise ValueError("budgets must be >= minimum coverage")
    torch.set_num_threads(4); cv2.setNumThreads(1)
    free, _ = torch.cuda.mem_get_info()
    if free < 5*2**30:
        raise RuntimeError("Less than 5 GiB free GPU memory")

    split_path = Path("data/split.json")
    split = read(split_path)
    train_manifest = read(args.train_manifest)
    parent_manifest = read(args.parent)
    if hashlib.sha256(split_path.read_bytes()).hexdigest() != train_manifest["split_sha256"]:
        raise ValueError("Scene split differs from the model training manifest")
    weight_hash = hashlib.sha256(args.weight.read_bytes()).hexdigest()
    if weight_hash != parent_manifest["weight_sha256"]:
        raise ValueError("Checkpoint differs from the model training manifest")
    selected_ids, chosen_groups = choose_unseen_scene_images(
        split, train_manifest["train_ids"], args.scene_count,
        args.images_per_scene, args.seed)
    if args.limit:
        selected_ids = selected_ids[:args.limit]
    keys = [f"train/IR/image/{file_id}.jpg" for file_id in selected_ids]
    source = Path("9_16_train_set/train/IR")
    gt = {key: [{"label": "solar_panel", "points": shape["points"]}
                for shape in read(source/"label"/(Path(key).stem+".json"))["shapes"]]
          for key in keys}
    groups = {file_id: split["groups"][file_id] for file_id in selected_ids}

    from ultralytics import YOLO, settings
    settings.update({k: False for k in ("sync", "wandb", "mlflow") if k in settings})
    model = YOLO(str(args.weight))
    if model.task != "segment":
        raise ValueError("The frozen checkpoint must be an instance-segmentation model")
    model.predict(np.zeros((512, 640, 3), np.uint8), device=0, imgsz=640, verbose=False)
    args.out.mkdir(parents=True, exist_ok=True)
    report = {"manifest": {"date": "2026-10-14",
                  "scope": "Seeded scene-held-out confirmation from model-unseen training partition scenes",
                  "weight_sha256": weight_hash,
                  "split_sha256": hashlib.sha256(split_path.read_bytes()).hexdigest(),
                  "seed": args.seed, "selected_scenes": chosen_groups,
                  "selected_image_ids": selected_ids,
                  "n_images": len(keys), "n_scenes": len(set(groups.values())),
                  "mean_budgets": args.budgets, "tile": args.tile,
                  "overlap": args.overlap, "minimum_coverage_crops_per_image": args.minimum,
                  "max_crops_per_image": "2x mean budget",
                  "selector": "coarse proposal-center count + uncertainty, globally ranked after minimum spatial coverage",
                  "gt_policy": "Annotations used only for scoring; crop routing uses frozen-model proposals",
                  "warning": "Held-out from checkpoint training by scene group but sampled from the training partition; confirmation evidence, not official validation or competition score"},
              "metric": "Local geometry-only TIoU F1; not official score",
              "gpu": {"name": torch.cuda.get_device_name(0), "torch": torch.__version__, "cuda": torch.version.cuda},
              "arms": {}}
    write(args.out/"manifest.json", report["manifest"])
    started = time.perf_counter()
    images, coarse, windows_by_image, scores_by_image = [], {}, [], []
    for index, key in enumerate(keys):
        image = cv2.imread(str(source/"image"/Path(key).name))
        if image is None:
            raise FileNotFoundError(key)
        predictions, _ = predict(model, image)
        coarse[key] = polygon_nms(predictions)
        windows = grid_windows(image.shape, args.tile, args.overlap)
        images.append(image); windows_by_image.append(windows)
        scores_by_image.append(roi_scores(coarse[key], windows))
        if (index+1) % 10 == 0 or index+1 == len(keys):
            write(args.out/"progress.json", {"status": "RUNNING", "stage": "coarse",
                  "completed_images": index+1, "total_images": len(keys)})
            print(f"coarse: {index+1}/{len(keys)}", flush=True)

    _, detail = score_arm(gt, coarse, groups)
    report["arms"]["full640"] = dict(detail["count_metrics"],
        image_macro_tiou_f1=float(np.mean([row["tiou"] for row in detail["images"].values()])),
        scene_macro_tiou=detail["scene_macro_tiou"], crops=0, crop_inference_seconds=0.0)
    write(args.out/"full640_diagnostics.json", detail)
    for mean_budget in args.budgets:
        allocations = allocate_global_budget(scores_by_image, windows_by_image,
            mean_budget*len(keys), min_per_image=args.minimum,
            max_per_image=max(args.minimum, int(round(mean_budget*args.max_multiplier))),
            signal="hybrid")
        predictions_by_arm = {f"uniform_k{mean_budget}": {},
                              f"global_budget_k{mean_budget}": {}}
        crop_details = {}
        for index, key in enumerate(keys):
            uniform = select_uniform(windows_by_image[index], mean_budget)
            crop_details[key] = {}
            for arm, indices in ((f"uniform_k{mean_budget}", uniform),
                                 (f"global_budget_k{mean_budget}", allocations[index])):
                crops, stats = evaluate_windows(model, images[index],
                    [windows_by_image[index][i] for i in indices])
                predictions_by_arm[arm][key] = polygon_nms(list(coarse[key])+crops)
                crop_details[key][arm] = {"n_crops": stats["n_crops"],
                    "raw_candidates": stats["raw_candidates"], "crop_seconds": stats["seconds"],
                    "selected_grid_indices": indices,
                    "selected_scores": [scores_by_image[index][i] for i in indices]}
            if (index+1) % 10 == 0 or index+1 == len(keys):
                write(args.out/"progress.json", {"status": "RUNNING", "stage": f"K={mean_budget}",
                      "completed_images": index+1, "total_images": len(keys)})
                print(f"K={mean_budget}: {index+1}/{len(keys)}", flush=True)
        for arm, predictions in predictions_by_arm.items():
            metrics, detail = score_arm(gt, predictions, groups)
            counts = [crop_details[key][arm]["n_crops"] for key in keys]
            report["arms"][arm] = dict(metrics,
                crops=sum(counts),
                crop_inference_seconds=sum(crop_details[key][arm]["crop_seconds"] for key in keys),
                crop_stats={"mean_crops_per_image": float(np.mean(counts)),
                            "min_crops_per_image": min(counts), "max_crops_per_image": max(counts)})
            write(args.out/f"{arm}_diagnostics.json", detail)
            write(args.out/f"{arm}_predictions.json", predictions)
        write(args.out/f"crop_selection_k{mean_budget}.json", crop_details)
        # Score helpers retain per-image diagnostics; build the paired comparison
        # from both arms for scene-cluster resampling.
        diag_arms = {}
        for arm in predictions_by_arm:
            _, diag_arms[arm] = score_arm(gt, predictions_by_arm[arm], groups)
        paired = paired_scene_bootstrap(diag_arms, f"uniform_k{mean_budget}",
                                        [f"global_budget_k{mean_budget}"])
        write(args.out/f"paired_k{mean_budget}.json", paired)
        write(args.out/"report.json", report)
    report["elapsed_seconds"] = time.perf_counter()-started
    report["peak_allocated_MiB"] = torch.cuda.max_memory_allocated()/2**20
    write(args.out/"report.json", report)
    write(args.out/"progress.json", {"status": "SUCCEEDED", "n_images": len(keys),
                                       "n_scenes": len(set(groups.values())),
                                       "elapsed_seconds": report["elapsed_seconds"]})
    print(json.dumps(report["arms"], ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
