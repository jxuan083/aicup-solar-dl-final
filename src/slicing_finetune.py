"""Compare clean-label original-image and original-plus-tile YOLO-seg fine-tuning.

The same scene-grouped train IDs, source checkpoint, seed, image size, batch, and
epoch count are used for both arms. The mixed arm adds every overlapping tile;
therefore its optimizer-step count and wall time are intentionally larger.

    python src/slicing_finetune.py --out outputs/slicing-finetune-1015 --prepare-only
    python src/slicing_finetune.py --out outputs/slicing-finetune-1015
"""
import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
import random
import shutil
import time
from collections import defaultdict

import cv2
import numpy as np
from shapely.geometry import Polygon, box

from panel_labels import panel_shapes


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def tile_starts(length, size, overlap):
    if length <= size:
        return [0]
    step = max(1, round(size*(1-overlap)))
    return sorted(set(range(0, length-size+1, step)) | {length-size})


def clipped_tile_polygon(points, x, y, size, min_area=8.0, min_visible=.5):
    """Clip a panel polygon to a tile; ignore tiny slivers and mostly cut instances."""
    polygon = Polygon(points)
    if not polygon.is_valid:
        polygon = polygon.buffer(0)
    if polygon.is_empty or polygon.area <= 0:
        return None
    clipped = polygon.intersection(box(x, y, x+size, y+size))
    if clipped.is_empty:
        return None
    if clipped.geom_type == "MultiPolygon":
        clipped = max(clipped.geoms, key=lambda part: part.area)
    if clipped.geom_type != "Polygon" or clipped.area < min_area:
        return None
    if clipped.area/polygon.area < min_visible:
        return None
    coords = np.asarray(clipped.exterior.coords[:-1], dtype=float)
    if len(coords) < 3:
        return None
    coords[:, 0] = np.clip(coords[:, 0]-x, 0, size)/size
    coords[:, 1] = np.clip(coords[:, 1]-y, 0, size)/size
    if not np.isfinite(coords).all():
        return None
    return coords


def panel_intersects_tile(points, x, y, size):
    polygon = Polygon(points)
    if not polygon.is_valid:
        polygon = polygon.buffer(0)
    return not polygon.is_empty and polygon.intersection(box(x, y, x+size, y+size)).area > .5


def sample_positive_tiles(candidates_by_image, image_ids, cap, seed=20261014):
    rng = random.Random(seed)
    selected = []
    for image_id in image_ids:
        candidates = candidates_by_image[image_id]
        if cap > 0 and len(candidates) > cap:
            selected.extend(rng.sample(candidates, cap))
        else:
            selected.extend(candidates)
    return selected


def write_yolo_label(path, shapes, width, height, tile=None):
    lines = []
    for shape in panel_shapes(shapes):
        points = shape.get("points", [])
        if tile is None:
            p = np.asarray(points, dtype=float).copy()
            if len(p) < 3:
                continue
            p[:, 0] /= width
            p[:, 1] /= height
        else:
            x, y, size = tile
            p = clipped_tile_polygon(points, x, y, size)
            if p is None:
                continue
        if not np.isfinite(p).all() or (p < 0).any() or (p > 1).any():
            raise ValueError(f"Invalid normalized panel polygon: {path}")
        lines.append("0 " + " ".join(f"{v:.8f}" for v in p.ravel()))
    Path(path).write_text("\n".join(lines)+("\n" if lines else ""), encoding="utf-8")
    return len(lines)


def prepare_datasets(root, out, train_ids, tile_size=128, overlap=.25,
                     positive_tiles_per_image=0, repeat_originals_to_match=False):
    source = root/"9_16_train_set/train/IR"
    dataset_root = out/"datasets"
    for arm in ("original_only", "original_plus_tiles"):
        shutil.rmtree(dataset_root/arm, ignore_errors=True)
    counts = {"train_ids": len(train_ids), "originals": 0, "tiles": 0,
              "tile_grid_positions": 0, "positive_tile_candidates": 0,
              "positive_tiles": 0, "negative_tiles": 0,
              "negative_tile_candidates": 0, "ignored_partial_tiles": 0,
              "panel_labels": 0,
              "excluded_non_panel_labels": 0, "tile_panel_instances": 0,
              "negative_sampling_ratio": 1.0,
              "positive_tiles_per_image_cap": positive_tiles_per_image,
              "original_only_repeat_images": 0,
              "tile_size": tile_size, "overlap": overlap,
              "min_visible_fraction": .5, "min_tile_instance_area_px": 8}
    for arm in ("original_only", "original_plus_tiles"):
        (dataset_root/arm/"images/train").mkdir(parents=True, exist_ok=True)
        (dataset_root/arm/"labels/train").mkdir(parents=True, exist_ok=True)
    negative_candidates = []
    positive_candidates = defaultdict(list)
    for file_id in train_ids:
        image_path = source/"image"/f"{file_id}.jpg"
        label_path = source/"label"/f"{file_id}.json"
        annotation = read(label_path)
        image = cv2.imread(str(image_path))
        if image is None:
            raise FileNotFoundError(image_path)
        height, width = image.shape[:2]
        shapes = annotation["shapes"]
        panels = panel_shapes(shapes)
        counts["panel_labels"] += len(panels)
        counts["excluded_non_panel_labels"] += len(shapes)-len(panels)
        for arm in ("original_only", "original_plus_tiles"):
            images = dataset_root/arm/"images/train"
            labels = dataset_root/arm/"labels/train"
            shutil.copy2(image_path, images/image_path.name)
            write_yolo_label(labels/f"{file_id}.txt", shapes, width, height)
        counts["originals"] += 1
        tile_images = dataset_root/"original_plus_tiles/images/train"
        tile_labels = dataset_root/"original_plus_tiles/labels/train"
        for y in tile_starts(height, tile_size, overlap):
            for x in tile_starts(width, tile_size, overlap):
                crop = image[y:min(y+tile_size, height), x:min(x+tile_size, width)]
                name = f"{file_id}_y{y}_x{x}.jpg"
                count = write_yolo_label(tile_labels/f"{Path(name).stem}.txt", shapes,
                                         crop.shape[1], crop.shape[0], (x, y, tile_size))
                counts["tile_grid_positions"] += 1
                if count:
                    positive_candidates[file_id].append((image_path, x, y, name, count))
                else:
                    Path(tile_labels/f"{Path(name).stem}.txt").unlink(missing_ok=True)
                    intersects = any(panel_intersects_tile(shape["points"], x, y, tile_size)
                                     for shape in panels)
                    if intersects:
                        counts["ignored_partial_tiles"] += 1
                    else:
                        negative_candidates.append((image_path, x, y, name))
    counts["positive_tile_candidates"] = sum(map(len, positive_candidates.values()))
    counts["negative_tile_candidates"] = len(negative_candidates)
    selected_positives = sample_positive_tiles(
        positive_candidates, train_ids, positive_tiles_per_image)
    selected_positive_names = {item[3] for item in selected_positives}
    for file_id, candidates in positive_candidates.items():
        for _, _, _, name, _ in candidates:
            if name not in selected_positive_names:
                Path(tile_labels/f"{Path(name).stem}.txt").unlink(missing_ok=True)
    for image_path, x, y, name, count in selected_positives:
        image = cv2.imread(str(image_path))
        crop = image[y:min(y+tile_size, image.shape[0]), x:min(x+tile_size, image.shape[1])]
        if not cv2.imwrite(str(tile_images/name), crop, [cv2.IMWRITE_JPEG_QUALITY, 95]):
            raise OSError(f"Could not write positive tile {name}")
        counts["positive_tiles"] += 1
        counts["tile_panel_instances"] += count
    negative_limit = round(counts["positive_tiles"]*counts["negative_sampling_ratio"])
    selected_negatives = random.Random(20261015).sample(
        negative_candidates, min(negative_limit, len(negative_candidates))) if negative_candidates else []
    for image_path, x, y, name in selected_negatives:
        image = cv2.imread(str(image_path))
        crop = image[y:min(y+tile_size, image.shape[0]), x:min(x+tile_size, image.shape[1])]
        if not cv2.imwrite(str(tile_images/name), crop, [cv2.IMWRITE_JPEG_QUALITY, 95]):
            raise OSError(f"Could not write negative tile {name}")
        (tile_labels/f"{Path(name).stem}.txt").write_text("", encoding="utf-8")
    counts["negative_tiles"] = len(selected_negatives)
    counts["tiles"] = counts["positive_tiles"]+counts["negative_tiles"]
    if repeat_originals_to_match:
        original_images = dataset_root/"original_only/images/train"
        original_labels = dataset_root/"original_only/labels/train"
        mixed_images = dataset_root/"original_plus_tiles/images/train"
        mixed_labels = dataset_root/"original_plus_tiles/labels/train"
        sources = [original_images/f"{file_id}.jpg" for file_id in train_ids]
        target_count = len(list(mixed_images.glob("*.jpg")))
        for index in range(max(0, target_count-len(sources))):
            source_image = sources[index % len(sources)]
            source_label = original_labels/f"{source_image.stem}.txt"
            repeat_name = f"{source_image.stem}_repeat{index:04d}"
            shutil.copy2(source_image, original_images/f"{repeat_name}.jpg")
            shutil.copy2(source_label, original_labels/f"{repeat_name}.txt")
            counts["original_only_repeat_images"] += 1
    for arm in ("original_only", "original_plus_tiles"):
        (dataset_root/arm/"data.yaml").write_text(
            f"path: {(dataset_root/arm).as_posix()}\ntrain: images/train\n"
            "val: images/train\nnames:\n  0: panel\n", encoding="utf-8")
    return counts


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024*1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, default=Path("outputs/pilot-1012/manifest.json"))
    parser.add_argument("--source-checkpoint", type=Path,
                        default=Path("outputs/pilot-1012/models/YOLOv8n_pv_module_thermo.pt"))
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--original-epochs", type=int)
    parser.add_argument("--mixed-epochs", type=int)
    parser.add_argument("--batch", type=int, default=4)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--tile-size", type=int, default=128)
    parser.add_argument("--overlap", type=float, default=.25)
    parser.add_argument("--positive-tiles-per-image", type=int, default=0,
                        help="0 keeps all positive tiles; a positive value caps them per source image")
    parser.add_argument("--repeat-originals-to-match-tiles", action="store_true",
                        help="repeat original-only examples so both arms have the same number of training images")
    parser.add_argument("--prepare-only", action="store_true")
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    manifest_path = args.manifest if args.manifest.is_absolute() else root/args.manifest
    checkpoint = args.source_checkpoint if args.source_checkpoint.is_absolute() else root/args.source_checkpoint
    pilot_manifest = read(manifest_path)
    train_ids = pilot_manifest["train_ids"]
    counts = prepare_datasets(root, out, train_ids, args.tile_size, args.overlap,
                              args.positive_tiles_per_image,
                              args.repeat_originals_to_match_tiles)
    epochs_per_arm = {"original_only": args.original_epochs or args.epochs,
                      "original_plus_tiles": args.mixed_epochs or args.epochs}
    train_images_per_arm = {arm: len(list((out/"datasets"/arm/"images/train").glob("*.jpg")))
                            for arm in ("original_only", "original_plus_tiles")}
    planned_steps = {arm: epochs_per_arm[arm]*math.ceil(count/args.batch)
                     for arm, count in train_images_per_arm.items()}
    steps_approximately_equal = abs(planned_steps["original_only"]-planned_steps["original_plus_tiles"]) <= max(
        2, math.ceil(.05*max(planned_steps.values())))
    manifest = {"scope": "IR-only clean-label slicing fine-tuning comparison",
                "train_ids": train_ids, "source_checkpoint": str(checkpoint),
                "source_checkpoint_sha256": sha256(checkpoint), "epochs_per_arm": epochs_per_arm,
                "batch": args.batch, "imgsz": args.imgsz, "seed": 20261012,
                "optimizer_steps_equalized": steps_approximately_equal,
                "planned_optimizer_steps": planned_steps,
                "arms": ["original_only", "original_plus_tiles"], "dataset": counts,
                "label_policy": "solar_panel only; hotspot and crack labels excluded",
                "tile_policy": "overlapping chips clipped to image bounds; keep clipped panel when at least 50% visible and area >= 8px",
                "negative_tile_policy": "sample tiles with no panel intersection at 1:1 with positive tiles; ignore partially cut tiles without a valid target",
                "compute_control": "repeat full-image examples in original-only arm to match mixed-arm image count" if args.repeat_originals_to_match_tiles else "none",
                "warnings": (["optimizer-step counts are matched approximately by the explicit per-arm epoch settings"]
                             if steps_approximately_equal
                             else ["mixed arm has a different optimizer-step count; score differences include training-budget effects"])
                            + [
                             "historically inspected validation; diagnostic, not official score",
                             "external pretraining overlap with organizer data has not been verified"]}
    (out/"manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(json.dumps({"status": "PREPARED", "out": str(out), "dataset": counts}, ensure_ascii=False), flush=True)
    if args.prepare_only:
        return
    import torch
    from ultralytics import YOLO, settings
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA required; refusing to silently train on CPU")
    torch.set_num_threads(4)
    free, total = torch.cuda.mem_get_info()
    if free < 5*2**30:
        raise RuntimeError("Less than 5 GiB free GPU memory; defer training")
    settings.update({key: False for key in ("sync", "wandb", "mlflow") if key in settings})
    manifest["gpu"] = {"name": torch.cuda.get_device_name(0), "torch": torch.__version__,
                        "cuda": torch.version.cuda, "free_before_train_MiB": free/2**20,
                        "total_MiB": total/2**20}
    all_started = time.perf_counter()
    manifest["status"] = "RUNNING"
    (out/"manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    for arm in manifest["arms"]:
        run_dir = out/"runs"/arm
        last = run_dir/"weights/last.pt"
        best = run_dir/"weights/best.pt"
        results_csv = run_dir/"results.csv"
        if last.is_file() and best.is_file() and results_csv.is_file():
            with results_csv.open(newline="", encoding="utf-8-sig") as stream:
                completed_rows = list(csv.DictReader(stream))
            arm_epochs = epochs_per_arm[arm]
            if len(completed_rows) >= arm_epochs and int(float(completed_rows[-1]["epoch"])) >= arm_epochs-1:
                train_images = len(list((out/"datasets"/arm/"images/train").glob("*.jpg")))
                manifest.setdefault("results", {})[arm] = {
                    "last_checkpoint": str(last), "last_sha256": sha256(last),
                    "best_checkpoint": str(best), "best_sha256": sha256(best),
                    "elapsed_seconds": None, "reused_completed_run": True,
                    "epochs_completed": len(completed_rows), "train_images": train_images,
                    "optimizer_steps": len(completed_rows)*math.ceil(train_images/args.batch)}
                (out/"manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
                print(json.dumps({"arm": arm, "reused_completed_run": True,
                                  "last_sha256": manifest["results"][arm]["last_sha256"]}), flush=True)
                continue
        start = time.perf_counter()
        model = YOLO(str(checkpoint))
        arm_epochs = epochs_per_arm[arm]
        model.train(data=str(out/"datasets"/arm/"data.yaml"), epochs=arm_epochs,
                    imgsz=args.imgsz, batch=args.batch, device=0, workers=0, cache=False,
                    amp=False, val=False, plots=False, seed=20261012, deterministic=True,
                    mosaic=0, close_mosaic=0, patience=0, project=str(out/"runs"),
                    name=arm, exist_ok=False)
        last = Path(model.trainer.last)
        best = Path(model.trainer.best)
        train_images = len(list((out/"datasets"/arm/"images/train").glob("*.jpg")))
        epochs_completed = int(model.trainer.epoch+1)
        manifest.setdefault("results", {})[arm] = {
            "last_checkpoint": str(last), "last_sha256": sha256(last),
            "best_checkpoint": str(best), "best_sha256": sha256(best),
            "elapsed_seconds": time.perf_counter()-start,
            "epochs_completed": epochs_completed,
            "train_images": train_images,
            "optimizer_steps": epochs_completed*math.ceil(train_images/args.batch)}
        (out/"manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
        print(json.dumps({"arm": arm, **manifest["results"][arm]}, ensure_ascii=False), flush=True)
        del model
        torch.cuda.empty_cache()
    manifest["training_seconds_this_invocation"] = time.perf_counter()-all_started
    measured_arm_times = [value["elapsed_seconds"] for value in manifest.get("results", {}).values()]
    manifest["total_training_seconds"] = (sum(measured_arm_times)
                                          if measured_arm_times and all(value is not None for value in measured_arm_times)
                                          else None)
    if manifest["total_training_seconds"] is None:
        manifest["training_timing_note"] = (
            "At least one completed arm was reused after its original wrapper failed during metadata collection; "
            "that arm's training duration was not captured, so total time is unknown.")
    manifest["status"] = "SUCCEEDED"
    (out/"manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(json.dumps({"status": "SUCCEEDED", "total_training_seconds": manifest["total_training_seconds"]}), flush=True)


if __name__ == "__main__":
    main()
