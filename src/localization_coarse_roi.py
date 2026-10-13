"""Coarse proposal heatmaps with budgeted, coverage-preserving ROI crops."""
import argparse
import heapq
from pathlib import Path
import hashlib
import json
import random
import time

import cv2
import numpy as np
import torch

from localization_ablation import matching_diagnostics, polygon_nms, predict, read, tile_starts, write
from localization_adaptive_crop import evaluate_windows, score_arm


SIGNALS = ("density", "uncertainty", "hybrid")


def grid_windows(shape, tile=128, overlap=.25):
    height, width = shape[:2]
    return [(x, y, min(x+tile, width), min(y+tile, height))
            for y in tile_starts(height, tile, overlap)
            for x in tile_starts(width, tile, overlap)]


def roi_scores(objects, windows):
    """Accumulate coarse proposal count and uncertainty at proposal centers."""
    scores = [{"density": 0.0, "uncertainty": 0.0} for _ in windows]
    for obj in objects:
        points = np.asarray(obj["points"], dtype=np.float32)
        if points.ndim != 2 or points.shape[1] != 2 or len(points) < 3:
            continue
        cx, cy = points.mean(axis=0)
        uncertainty = 1.0-float(obj.get("confidence", 1.0))
        for i, (left, top, right, bottom) in enumerate(windows):
            if left <= cx < right and top <= cy < bottom:
                scores[i]["density"] += 1.0
                scores[i]["uncertainty"] += max(0.0, uncertainty)
    for row in scores:
        row["hybrid"] = row["density"]+row["uncertainty"]
    return scores


def center(window):
    left, top, right, bottom = window
    return ((left+right)/2, (top+bottom)/2)


def farthest_point_select(windows, count, selected=(), tie_scores=None):
    """Select spatially spread windows; optional scores break distance ties."""
    chosen = list(selected)
    remaining = [i for i in range(len(windows)) if i not in set(chosen)]
    if not chosen and remaining and count:
        frame_cx = max(w[2] for w in windows)/2
        frame_cy = max(w[3] for w in windows)/2
        first = min(remaining, key=lambda i: (sum((a-b)**2 for a, b in zip(center(windows[i]), (frame_cx, frame_cy))), i))
        chosen.append(first); remaining.remove(first)
    while remaining and len(chosen) < count:
        def rank(i):
            cx, cy = center(windows[i])
            distance = min((cx-center(windows[j])[0])**2+(cy-center(windows[j])[1])**2 for j in chosen)
            score = tie_scores[i] if tie_scores is not None else 0.0
            return (distance, score, -i)
        best = max(remaining, key=rank)
        chosen.append(best); remaining.remove(best)
    return chosen


def select_guided(scores, windows, budget, signal):
    """Greedily rank by signal and spatially spread score ties."""
    ranked_scores = [float(row[signal]) for row in scores]
    selected = []
    while len(selected) < min(budget, len(windows)):
        remaining = [i for i in range(len(windows)) if i not in set(selected)]
        highest = max(ranked_scores[i] for i in remaining)
        tied = [i for i in remaining if ranked_scores[i] == highest]
        if selected:
            spread = farthest_point_select(windows, len(selected)+1, selected, ranked_scores)
            candidate = next(i for i in spread if i not in set(selected))
            if candidate not in tied:
                candidate = max(tied, key=lambda i: (min((center(windows[i])[0]-center(windows[j])[0])**2+
                                                         (center(windows[i])[1]-center(windows[j])[1])**2
                                                         for j in selected), -i))
        else:
            frame_cx = max(w[2] for w in windows)/2
            frame_cy = max(w[3] for w in windows)/2
            candidate = max(tied, key=lambda i: (-((center(windows[i])[0]-frame_cx)**2+
                                                   (center(windows[i])[1]-frame_cy)**2), -i))
        selected.append(candidate)
    return selected


def select_with_coverage(scores, windows, budget, signal, coverage_fraction=.25):
    if not 0 <= coverage_fraction <= 1:
        raise ValueError("coverage_fraction must be in [0, 1]")
    coverage_count = min(budget, int(round(budget*coverage_fraction)))
    guided_count = min(budget, max(0, budget-coverage_count))
    ranked_scores = [float(row[signal]) for row in scores]
    selected = select_guided(scores, windows, guided_count, signal)
    selected = farthest_point_select(windows, min(budget, len(windows)), selected, ranked_scores)
    return selected


def select_uniform(windows, budget):
    return farthest_point_select(windows, min(budget, len(windows)))


def allocate_global_budget(scores_by_image, windows_by_image, total_budget,
                           min_per_image=4, max_per_image=None, signal="hybrid"):
    """Allocate an exact crop budget across images using coarse ROI scores.

    Every image first receives spatially spread coverage crops. Remaining slots
    go to the globally strongest unselected windows, subject to a per-image cap.
    Score ties favor images with fewer crops, then windows farther from crops
    already selected in that image.
    """
    if len(scores_by_image) != len(windows_by_image):
        raise ValueError("scores and windows must have one entry per image")
    n_images = len(windows_by_image)
    if total_budget < 0 or min_per_image < 0:
        raise ValueError("budgets must be non-negative")
    if max_per_image is None:
        max_per_image = max((len(w) for w in windows_by_image), default=0)
    if max_per_image < min_per_image:
        raise ValueError("max_per_image must be >= min_per_image")
    if total_budget > sum(min(max_per_image, len(w)) for w in windows_by_image):
        raise ValueError("total budget exceeds available per-image capacity")
    selected = [select_uniform(windows, min(min_per_image, len(windows)))
                for windows in windows_by_image]
    if sum(map(len, selected)) > total_budget:
        raise ValueError("total budget is below the required coverage minimum")
    capacity = [min(max_per_image, len(windows)) for windows in windows_by_image]
    # Build each image's sequence of next-best crops once. Spatial distance only
    # breaks equal-score ties; heap-merge these sequences for global allocation.
    sequences = []
    for scores, windows, chosen in zip(scores_by_image, windows_by_image, selected):
        order = list(chosen)
        chosen_set = set(order)
        while len(order) < capacity[len(sequences)]:
            remaining = [i for i in range(len(windows)) if i not in chosen_set]
            if not remaining:
                break
            highest = max(float(scores[i][signal]) for i in remaining)
            tied = [i for i in remaining if float(scores[i][signal]) == highest]
            def tie_rank(i):
                cx, cy = center(windows[i])
                distance = min(((cx-center(windows[j])[0])**2+
                                (cy-center(windows[j])[1])**2 for j in order),
                               default=0.0)
                return distance, -i
            candidate = max(tied, key=tie_rank)
            order.append(candidate); chosen_set.add(candidate)
        sequences.append(order)
    heap = []
    for image_index, order in enumerate(sequences):
        next_position = len(selected[image_index])
        if next_position < len(order):
            tile_index = order[next_position]
            score = float(scores_by_image[image_index][tile_index][signal])
            distance = min(((center(windows_by_image[image_index][tile_index])[0]-
                             center(windows_by_image[image_index][j])[0])**2+
                            (center(windows_by_image[image_index][tile_index])[1]-
                             center(windows_by_image[image_index][j])[1])**2
                            for j in selected[image_index]), default=0.0)
            heapq.heappush(heap, (-score, len(selected[image_index]), -distance,
                                  image_index, tile_index))
    while sum(map(len, selected)) < total_budget:
        if not heap:
            raise ValueError("unable to allocate the requested crop budget")
        _, _, _, image_index, tile_index = heapq.heappop(heap)
        selected[image_index].append(tile_index)
        next_position = len(selected[image_index])
        order = sequences[image_index]
        if next_position < len(order):
            next_tile = order[next_position]
            score = float(scores_by_image[image_index][next_tile][signal])
            distance = min(((center(windows_by_image[image_index][next_tile])[0]-
                             center(windows_by_image[image_index][j])[0])**2+
                            (center(windows_by_image[image_index][next_tile])[1]-
                             center(windows_by_image[image_index][j])[1])**2
                            for j in selected[image_index]), default=0.0)
            heapq.heappush(heap, (-score, next_position, -distance,
                                  image_index, next_tile))
    return selected


def paired_scene_bootstrap(diagnostics, baseline, candidates, draws=10000, seed=1013):
    base = diagnostics[baseline]["images"]
    keys = sorted(base)
    scenes = {}
    for key in keys:
        scenes.setdefault(str(base[key]["scene"]), []).append(key)
    scene_ids = sorted(scenes)
    rng = random.Random(seed)
    result = {"method": f"Per-image paired TIoU F1 delta; {draws} scene-cluster bootstrap draws",
              "n_images": len(keys), "n_scenes": len(scene_ids), "comparisons": []}
    for candidate in candidates:
        images = diagnostics[candidate]["images"]
        diffs = {key: images[key]["tiou"]-base[key]["tiou"] for key in keys}
        cluster_rows = {scene: [diffs[key] for key in scenes[scene]] for scene in scene_ids}
        bootstrap = []
        for _ in range(draws):
            sample = [rng.choice(scene_ids) for _ in scene_ids]
            values = [value for scene in sample for value in cluster_rows[scene]]
            bootstrap.append(sum(values)/len(values))
        bootstrap.sort()
        result["comparisons"].append({
            "candidate": candidate, "baseline": baseline,
            "mean_delta": sum(diffs.values())/len(diffs),
            "ci95_scene_bootstrap": [bootstrap[int(draws*.025)], bootstrap[min(draws-1, int(draws*.975))]],
            "wins": sum(v > 1e-12 for v in diffs.values()),
            "ties": sum(abs(v) <= 1e-12 for v in diffs.values()),
            "losses": sum(v < -1e-12 for v in diffs.values()),
        })
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--parent", type=Path, default=Path("outputs/localization-ablation-1012"))
    parser.add_argument("--zoom", type=Path, default=Path("outputs/localization-zoom-sweep-1013"))
    parser.add_argument("--weight", type=Path, default=Path("outputs/pilot-1012/runs/ir_30_5ep/weights/last.pt"))
    parser.add_argument("--out", type=Path, default=Path("outputs/localization-coarse-roi-1013"))
    parser.add_argument("--limit", type=int, default=0, help="Smoke test only; default evaluates all 265 val images")
    parser.add_argument("--budgets", nargs="+", type=int, default=[8, 16])
    parser.add_argument("--tile", type=int, default=128)
    parser.add_argument("--overlap", type=float, default=.25)
    parser.add_argument("--coverage-fraction", type=float, default=.25)
    args = parser.parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA required; refusing CPU fallback")
    if any(k <= 0 for k in args.budgets) or args.tile <= 0:
        raise ValueError("budgets and tile size must be positive")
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
    base = {"full640": {k: coarse[k] for k in keys}, "fixed_tile128": {k: fixed128[k] for k in keys}}
    report = {"manifest": {"date": "2026-10-14", "scope": "Frozen model coarse proposal heatmap and coverage-preserving ROI crops",
                "weight_sha256": weight_hash, "split_sha256": split_hash, "n_val_images": len(keys),
                "tile": args.tile, "overlap": args.overlap, "budgets": args.budgets,
                "signals": list(SIGNALS), "coverage_fraction": args.coverage_fraction,
                "roi_score": "proposal-center count; uncertainty=sum(1-confidence); hybrid=count+uncertainty",
                "selection": "top score with spatially spread ties; hybrid_cov reserves configured crop share for farthest-point coverage",
                "control": "same 128px candidate grid and exact crop-forward budget; uniform uses farthest-point coverage only",
                "gt_policy": "GT used only for scoring, never to generate or route crops",
                "warning": "Previously inspected development validation; local geometry proxy, not official score"},
              "metric": "Local geometry-only TIoU F1; not official score",
              "gpu": {"name": torch.cuda.get_device_name(0), "torch": torch.__version__, "cuda": torch.version.cuda},
              "arms": {}}
    write(args.out/"manifest.json", report["manifest"])
    groups = {fid: split["groups"][fid] for fid in val_ids}
    diagnostics = {}
    for name, predictions in base.items():
        metrics, detail = score_arm(gt, predictions, groups)
        report["arms"][name] = dict(metrics, crops=0, crop_inference_seconds=0.0)
        diagnostics[name] = detail
        write(args.out/f"{name}_diagnostics.json", detail)

    started = time.perf_counter()
    for budget in args.budgets:
        arms = [f"uniform_k{budget}"]
        arms += [f"{signal}_k{budget}" for signal in SIGNALS]
        arms += [f"hybrid_cov{int(args.coverage_fraction*100)}_k{budget}"]
        predictions = {arm: {} for arm in arms}
        crop_counts = {}
        for index, key in enumerate(keys):
            image = cv2.imread(str(source/"image"/Path(key).name))
            if image is None:
                raise FileNotFoundError(key)
            windows = grid_windows(image.shape, args.tile, args.overlap)
            scores = roi_scores(coarse[key], windows)
            selected = {f"uniform_k{budget}": select_uniform(windows, budget)}
            selected.update({f"{signal}_k{budget}": select_guided(scores, windows, budget, signal)
                             for signal in SIGNALS})
            cov_name = f"hybrid_cov{int(args.coverage_fraction*100)}_k{budget}"
            selected[cov_name] = select_with_coverage(scores, windows, budget, "hybrid", args.coverage_fraction)
            per_image = {}
            for arm, indices in selected.items():
                chosen = [windows[i] for i in indices]
                crops, stats = evaluate_windows(model, image, chosen)
                predictions[arm][key] = polygon_nms(list(coarse[key])+crops)
                per_image[arm] = {"n_crops": stats["n_crops"], "raw_candidates": stats["raw_candidates"],
                                  "crop_seconds": stats["seconds"],
                                  "selected_grid_indices": indices,
                                  "selected_scores": [scores[i] for i in indices]}
            crop_counts[key] = per_image
            if (index+1) % 20 == 0 or index+1 == len(keys):
                write(args.out/"progress.json", {"status": "RUNNING", "budget": budget,
                      "completed_images": index+1, "total_images": len(keys),
                      "elapsed_seconds": time.perf_counter()-started})
                print(f"K={budget}: {index+1}/{len(keys)}", flush=True)
        torch.cuda.synchronize()
        for arm in arms:
            metrics, detail = score_arm(gt, predictions[arm], groups)
            seconds = sum(crop_counts[k][arm]["crop_seconds"] for k in keys)
            report["arms"][arm] = dict(metrics, crops=sum(crop_counts[k][arm]["n_crops"] for k in keys),
                                       crop_inference_seconds=seconds,
                                       crop_stats={"mean_crops_per_image": float(np.mean([crop_counts[k][arm]["n_crops"] for k in keys])),
                                                   "images_with_crops": sum(crop_counts[k][arm]["n_crops"] > 0 for k in keys)})
            diagnostics[arm] = detail
            write(args.out/f"{arm}_predictions.json", predictions[arm])
            write(args.out/f"{arm}_diagnostics.json", detail)
            write(args.out/"report.json", report)
        write(args.out/f"crop_selection_k{budget}.json", crop_counts)
        comparison_arms = [a for a in arms if a != f"uniform_k{budget}"]
        paired = paired_scene_bootstrap(diagnostics, f"uniform_k{budget}", comparison_arms)
        write(args.out/f"paired_k{budget}.json", paired)
    report["elapsed_seconds"] = time.perf_counter()-started
    report["peak_allocated_MiB"] = torch.cuda.max_memory_allocated()/2**20
    write(args.out/"report.json", report)
    write(args.out/"progress.json", {"status": "SUCCEEDED", "n_val_images": len(keys),
                                       "elapsed_seconds": report["elapsed_seconds"]})
    print(json.dumps(report["arms"], ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
