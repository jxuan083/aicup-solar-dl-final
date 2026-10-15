"""Frozen-checkpoint IR localization ablations; no retraining or competition test.

Predeclared primary comparison: A full640, B tile320, C geometry+recovery,
D tile320+geometry+recovery. Other arms diagnose scale and confidence.
The validation set has been inspected historically; this is development evidence.
"""
import argparse
from collections import Counter, defaultdict
import hashlib
import importlib.metadata
import json
from pathlib import Path
import time

import cv2
import numpy as np
from shapely.strtree import STRtree

from evaluate import aggregate, evaluate, score_image, to_poly
from mask_baseline import FG_THR, fit_quad


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def write(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")


def tile_starts(length, tile, overlap=.25):
    """Cover the last pixel exactly, with no duplicate terminal tile."""
    if tile <= 0 or not 0 <= overlap < 1:
        raise ValueError("Invalid tile size or overlap")
    if length <= tile:
        return [0]
    step = max(1, int(round(tile * (1-overlap))))
    return sorted(set(range(0, length-tile+1, step)) | {length-tile})


def object_from_contour(contour, width, height, confidence=1., source="mask"):
    contour = np.asarray(contour, dtype=np.float32).reshape(-1, 2)
    if len(contour) < 4:
        return None
    points = fit_quad(contour)
    points[:, 0] = np.clip(points[:, 0], 0, width)
    points[:, 1] = np.clip(points[:, 1], 0, height)
    polygon = to_poly(points)
    if polygon.is_empty or polygon.area < 4:
        return None
    return {"label": "solar_panel", "points": points.tolist(),
            "confidence": float(confidence), "source": source}


def geometry(obj, width=640, height=512):
    points = np.asarray(obj["points"], dtype=np.float32)
    polygon = to_poly(points)
    (_, _), (side1, side2), _ = cv2.minAreaRect(points)
    short, long = sorted((float(side1), float(side2)))
    corners = cv2.boxPoints(cv2.minAreaRect(points))
    edges = np.roll(corners, -1, axis=0)-corners
    edge = edges[np.argmax(np.linalg.norm(edges, axis=1))]
    angle = float(np.degrees(np.arctan2(edge[1], edge[0])) % 180)
    valid = not polygon.is_empty and polygon.area > 0
    center = ([float(polygon.centroid.x), float(polygon.centroid.y)] if valid
              else np.mean(points, axis=0).astype(float).tolist())
    return {"valid": valid, "area": float(polygon.area), "norm_area": float(polygon.area/(width*height)),
            "short": short, "long": long, "aspect": long/max(short, 1e-6),
            "rectangularity": float(polygon.area/max(short*long, 1e-6)),
            "angle": angle, "center": center}


def angle_distance(a, b):
    distance = abs(a-b) % 180
    return min(distance, 180-distance)


def polygon_nms(objects, iou=.5, ios=.8):
    """Suppress duplicate masks using polygons, not overlapping tilted AABBs.

    For containment duplicates prefer the larger complete polygon. Adjacent
    solar-panel boxes often have overlapping AABBs but disjoint polygons.
    """
    if not objects:
        return []
    polygons = [to_poly(obj["points"]) for obj in objects]
    tree = STRtree(polygons)
    order = sorted(range(len(objects)), key=lambda i: (
        objects[i].get("confidence", 1), polygons[i].area), reverse=True)
    suppressed = set()
    kept = []
    for index in order:
        if index in suppressed or polygons[index].is_empty:
            continue
        chosen = index
        p = polygons[index]
        duplicates = []
        for other in tree.query(p):
            other = int(other)
            if other == index or other in suppressed:
                continue
            q = polygons[other]
            intersection = p.intersection(q).area
            if intersection <= 0 or min(p.area, q.area) <= 0:
                continue
            overlap_iou = intersection/(p.area+q.area-intersection)
            overlap_ios = intersection/min(p.area, q.area)
            comparable_size = (2/3) <= p.area/q.area <= 1.5
            if overlap_iou >= iou or (overlap_ios >= ios and comparable_size):
                duplicates.append(other)
                # Recover a complete mask over a tile-truncated near-copy.
                if overlap_ios >= ios and comparable_size and q.area > polygons[chosen].area:
                    chosen = other
        suppressed.update(duplicates)
        suppressed.add(index)
        kept.append(objects[chosen])
    return kept


def localization_source_arms(full_frame, tile_candidates):
    """Build comparable tile-only and full-frame-plus-tile candidate sets."""
    return {
        "tile_only": polygon_nms(list(tile_candidates)),
        "full_plus_tiles": polygon_nms(list(full_frame) + list(tile_candidates)),
    }


def touches_internal_edge(contour, x, y, tile_width, tile_height, width, height, margin=3):
    minimum = contour.min(axis=0)
    maximum = contour.max(axis=0)
    return bool((x > 0 and minimum[0] <= margin)
                or (y > 0 and minimum[1] <= margin)
                or (x+tile_width < width and maximum[0] >= tile_width-1-margin)
                or (y+tile_height < height and maximum[1] >= tile_height-1-margin))


def calibrated_geometry(split, labels):
    """Train-only broad plausibility bounds; no validation labels in fitting."""
    measurements = []
    for file_id, partition in sorted(split["split"].items()):
        if partition != "train":
            continue
        annotation = read(labels/f"{file_id}.json")
        width, height = annotation.get("imageWidth", 640), annotation.get("imageHeight", 512)
        for shape in annotation["shapes"]:
            measurements.append(geometry(shape, width, height))
    values = {key: np.array([m[key] for m in measurements])
              for key in ("norm_area", "aspect", "rectangularity", "short")}
    return {"n_train_panels": len(measurements),
            "calibration_partition": "train only",
            "norm_area_min": float(np.quantile(values["norm_area"], .005)*.5),
            "norm_area_max": float(np.quantile(values["norm_area"], .995)*2),
            "aspect_max": float(np.quantile(values["aspect"], .995)*1.25),
            "rectangularity_min": float(max(.35, np.quantile(values["rectangularity"], .005)-.10)),
            "area_quantiles": {str(q): float(np.quantile(values["norm_area"], q))
                               for q in (.005, .05, .5, .95, .995)},
            "short_side_quantiles": {str(q): float(np.quantile(values["short"], q))
                                     for q in (.005, .05, .5, .95, .995)},
            "local_rule": "5 nearest anchors; >=3 within 6 anchor long sides; area ratio [0.25,3], angle <=30 degrees",
            "filter_policy": "absolute implausibility removed; local disagreement removes only confidence <0.5",
            "recovery_policy": "foreground component quad with train plausibility, local consistency, and <0.25 candidate coverage/<0.5 anchor coverage"}


def flags(measurement, anchors, calibration):
    if not measurement["valid"]:
        return ["invalid_geometry"]
    result = []
    if not calibration["norm_area_min"] <= measurement["norm_area"] <= calibration["norm_area_max"]:
        result.append("size_outside_train_range")
    if measurement["aspect"] > calibration["aspect_max"]:
        result.append("aspect_outside_train_range")
    if measurement["rectangularity"] < calibration["rectangularity_min"]:
        result.append("nonrectangular")
    center = np.asarray(measurement["center"])
    neighbors = sorted(anchors, key=lambda m: np.linalg.norm(center-np.asarray(m["center"])))
    neighbors = [m for m in neighbors[:5]
                 if np.linalg.norm(center-np.asarray(m["center"])) < 6*m["long"]]
    if len(neighbors) >= 3:
        median_area = float(np.median([m["area"] for m in neighbors]))
        if not .25 <= measurement["area"]/max(median_area, 1e-6) <= 3:
            result.append("local_size_disagreement")
        if np.median([angle_distance(measurement["angle"], m["angle"]) for m in neighbors]) > 30:
            result.append("local_direction_disagreement")
    return result


def geometry_layer(objects, baseline, calibration, width, height):
    measurements = [geometry(obj, width, height) for obj in objects]
    anchors = [m for obj, m in zip(objects, measurements) if obj.get("confidence", 1) >= .5]
    if len(anchors) < 3:
        anchors = measurements
    accepted, flagged, removed = [], [], []
    for obj, measurement in zip(objects, measurements):
        neighbors = [m for m in anchors if m is not measurement]
        reasons = flags(measurement, neighbors, calibration)
        absolute = any(not r.startswith("local_") for r in reasons)
        if reasons:
            flagged.append({"object": obj, "flags": reasons})
        if absolute or (reasons and obj.get("confidence", 1) < .5):
            removed.append(obj)
        else:
            accepted.append(obj)
    polygons = [to_poly(obj["points"]) for obj in accepted]
    additions = []
    for obj in baseline:
        measurement = geometry(obj, width, height)
        if flags(measurement, anchors, calibration):
            continue
        polygon = to_poly(obj["points"])
        if polygon.area <= 0:
            continue
        if any(polygon.intersection(p).area/polygon.area >= .25
               or polygon.intersection(p).area/max(p.area, 1e-6) >= .5 for p in polygons):
            continue
        added = dict(obj, source="foreground_gap_recovery", confidence=.25)
        additions.append(added)
        polygons.append(polygon)
    recovered = polygon_nms(accepted+additions)
    return accepted, recovered, {"flagged": len(flagged), "removed": len(removed),
                                 "added": len(additions), "flagged_objects": flagged,
                                 "removed_objects": removed, "added_objects": additions}


def foreground_variant(objects, image):
    height, width = image.shape[:2]
    result = []
    for obj in objects:
        mask = np.zeros((height, width), np.uint8)
        cv2.fillPoly(mask, [np.rint(obj["points"]).astype(np.int32)], 1)
        mask &= (image.max(2) > FG_THR).astype(np.uint8)
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        for contour in contours:
            if cv2.contourArea(contour) < 30:
                continue
            candidate = object_from_contour(contour, width, height, obj["confidence"], "foreground_clipped_quad")
            if candidate is not None:
                result.append(candidate)
    return result


def predict(model, image, imgsz=640, conf=.25, offset=(0, 0), full_shape=None, reject_cut=False):
    height, width = image.shape[:2]
    full_height, full_width = full_shape if full_shape is not None else (height, width)
    result = model.predict(image, device=0, imgsz=imgsz, conf=conf, iou=.7,
                           max_det=500, retina_masks=True, verbose=False)[0]
    objects, raw, rejected = [], 0, 0
    if result.masks is None:
        return objects, {"raw": raw, "rejected_internal_edge": rejected}
    scores = result.boxes.conf.detach().cpu().numpy()
    for contour, confidence in zip(result.masks.xy, scores):
        contour = np.asarray(contour, dtype=np.float32)
        if len(contour) < 4:
            continue
        raw += 1
        if reject_cut and touches_internal_edge(contour, *offset, width, height, full_width, full_height):
            rejected += 1
            continue
        contour = contour + np.asarray(offset)
        obj = object_from_contour(contour, full_width, full_height, confidence,
                                  "full" if not reject_cut else f"tile{width}x{height}")
        if obj is not None:
            objects.append(obj)
    return objects, {"raw": raw, "rejected_internal_edge": rejected}


def matching_diagnostics(gt, predictions, groups):
    """Same greedy IoU>=0.5 matching as existing local evaluator; count metrics
    are separate from tightness-weighted TIoU. GT is used only for assessment.
    """
    totals = Counter()
    sizes = defaultdict(Counter)
    densities = defaultdict(Counter)
    scenes = defaultdict(Counter)
    scene_rec, scene_prec = defaultdict(lambda: defaultdict(list)), defaultdict(lambda: defaultdict(list))
    images = {}
    for key, ground_truth in gt.items():
        objects = predictions[key]
        G = [to_poly(obj["points"]) for obj in ground_truth]
        D = [to_poly(obj["points"]) for obj in objects]
        tree = STRtree(G)
        candidates, best, merged = [], [0.]*len(G), set()
        for di, polygon in enumerate(D):
            covered = []
            for gi in tree.query(polygon):
                gi = int(gi)
                intersection = polygon.intersection(G[gi]).area
                union = polygon.area+G[gi].area-intersection
                overlap = intersection/union if union > 0 else 0
                best[gi] = max(best[gi], overlap)
                if overlap >= .5:
                    candidates.append((overlap, gi, di))
                if G[gi].area > 0 and intersection/G[gi].area >= .5:
                    covered.append(gi)
            if len(covered) >= 2:
                merged.add(di)
        matched_g, matched_d = set(), set()
        for overlap, gi, di in sorted(candidates, reverse=True):
            if gi not in matched_g and di not in matched_d:
                matched_g.add(gi); matched_d.add(di)
        tp, fp, fn = len(matched_g), len(D)-len(matched_d), len(G)-len(matched_g)
        density = "dense_50plus" if len(G) >= 50 else "sparse_under20" if len(G) < 20 else "medium_20to49"
        group = str(groups[Path(key).stem])
        image_counts = Counter(tp=tp, fp=fp, fn=fn, n_gt=len(G), n_pred=len(D), merged_predictions=len(merged))
        for gi, obj in enumerate(ground_truth):
            short = geometry(obj)["short"]
            size = "small_under16px" if short < 16 else "medium_16to32px" if short < 32 else "large_32pluspx"
            sizes[size]["n_gt"] += 1
            sizes[size]["tp"] += int(gi in matched_g)
            if gi not in matched_g:
                issue = "uncovered_bestIoU_under01" if best[gi] < .1 else "poor_geometry_or_conflict"
                image_counts[issue] += 1
                sizes[size][issue] += 1
        totals.update(image_counts); densities[density].update(image_counts); scenes[group].update(image_counts)
        rec, prec = score_image(ground_truth, objects)
        for c, values in rec.items(): scene_rec[group][c].extend(values)
        for c, values in prec.items(): scene_prec[group][c].extend(values)
        image_metric = aggregate(rec, prec)["micro"]
        images[key] = dict(image_counts, tiou=image_metric["F1"], density=density, scene=group)
    def count_metric(counter):
        result = dict(counter)
        tp, fp, fn = (counter[k] for k in ("tp", "fp", "fn"))
        result["recall"] = tp/(tp+fn) if tp+fn else 0
        result["precision"] = tp/(tp+fp) if tp+fp else 0
        result["F1"] = 2*tp/(2*tp+fp+fn) if 2*tp+fp+fn else 0
        return result
    scene_scores = {g: aggregate(scene_rec[g], scene_prec[g])["micro"]["F1"] for g in scenes}
    return {"count_metrics": count_metric(totals),
            "recall_by_gt_short_side": {k: dict(v, recall=v["tp"]/v["n_gt"]) for k, v in sizes.items()},
            "by_image_density": {k: count_metric(v) for k, v in densities.items()},
            "by_scene": {k: dict(count_metric(v), tiou=scene_scores[k]) for k, v in scenes.items()},
            "scene_macro_tiou": float(np.mean(list(scene_scores.values()))), "images": images}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--weight", type=Path, required=True)
    parser.add_argument("--baseline", type=Path, default=Path("outputs/pilot-fullval-1012/mask_baseline.json"))
    parser.add_argument("--limit", type=int, default=0, help="Development smoke test only; 0 evaluates all 265 val images")
    args = parser.parse_args()
    import os
    import torch
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA required; do not silently fall back to CPU")
    torch.set_num_threads(4); cv2.setNumThreads(1)
    free, total = torch.cuda.mem_get_info()
    if free < 5*2**30:
        raise RuntimeError("Less than 5 GiB free GPU memory; defer evaluation")
    (Path(os.environ.get("YOLO_CONFIG_DIR", ".yolo-config"))/"Ultralytics").mkdir(parents=True, exist_ok=True)
    from ultralytics import YOLO, settings
    settings.update({k: False for k in ("sync", "wandb", "mlflow") if k in settings})
    args.out.mkdir(parents=True, exist_ok=True)
    split = read("data/split.json")
    val_ids = sorted(k for k, partition in split["split"].items() if partition == "val")
    if args.limit:
        val_ids = val_ids[:args.limit]
    source = Path("9_16_train_set/train/IR")
    gt = {f"train/IR/image/{f}.jpg": [{"label": "solar_panel", "points": s["points"]}
                                    for s in read(source/"label"/f"{f}.json")["shapes"]] for f in val_ids}
    baseline_all = read(args.baseline)
    if any(k not in baseline_all for k in gt):
        raise ValueError("Baseline missing validation images")
    calibration = calibrated_geometry(split, source/"label")
    write(args.out/"geometry_calibration.json", calibration)
    manifest = {"date": "2026-10-12", "scope": "Frozen-checkpoint IR geometry-only development validation",
                "val_ids": val_ids, "n_val_scenes": len({split["groups"][f] for f in val_ids}),
                "split_sha256": hashlib.sha256(Path("data/split.json").read_bytes()).hexdigest(),
                "weight_sha256": hashlib.sha256(args.weight.read_bytes()).hexdigest(),
                "primary_arms": ["A_full640_quad", "B_tile320_quad", "C_geometry_recovery", "D_tile320_geometry_recovery"],
                "predeclared_settings": {"confidence": .25, "nms_iou_within_crop": .7, "max_det": 500,
                    "imgsz": 640, "tiles": [320, 384, 256], "overlap": .25,
                    "cross_tile_polygon_iou": .5, "cross_tile_polygon_ios": .8,
                    "ios_duplicate_area_ratio": [2/3, 1.5],
                    "internal_edge_rejection_pixels": 3, "full_frame_retained": True,
                    "diagnostic_arms": "full image 1024 and full640 confidence0.10; filter-only and foreground clipping"},
                "sources": ["https://arxiv.org/abs/2202.06934", "https://github.com/obss/sahi/blob/main/docs/guides/sliced-inference.md",
                            "https://docs.ultralytics.com/modes/predict"],
                "implementation_note": "SAHI-style overlapping slicing with native Ultralytics masks and polygon duplicate suppression; not the SAHI package",
                "warnings": ["Validation has been inspected historically; exploratory choices cannot establish untouched final performance",
                             "All GT labels collapsed to panel; no crack/hotspot classification or official text scoring",
                             "Train-only geometry calibration, no competition test inference, no retraining",
                             "Density and GT-size strata are diagnostic only, not inference routing rules"]}
    write(args.out/"manifest.json", manifest)
    names = ["baseline_mask", "A_full640_quad", "A_full640_foreground_quad", "B_tile320_quad", "B_tile384_quad", "B_tile256_quad",
             "E_full1024_quad", "E_full640_conf010_quad", "C_geometry_filter", "C_geometry_recovery",
             "D_tile320_geometry_filter", "D_tile320_geometry_recovery"]
    predictions = {name: {} for name in names}
    predictions["baseline_mask"] = {k: baseline_all[k] for k in gt}
    times = Counter()
    layers, tile_stats = {}, {}
    model = YOLO(str(args.weight))
    if model.task != "segment":
        raise ValueError("Need instance segmentation model")
    # Warm-up is excluded from per-arm timing and included in wall time.
    started = time.perf_counter()
    model.predict(np.zeros((512, 640, 3), np.uint8), device=0, imgsz=640, verbose=False)
    for index, key in enumerate(gt):
        image = cv2.imread(str(source/"image"/Path(key).name))
        if image is None:
            raise FileNotFoundError(key)
        height, width = image.shape[:2]
        start = time.perf_counter(); objects, _ = predict(model, image)
        times["A_full640_quad"] += time.perf_counter()-start
        predictions["A_full640_quad"][key] = objects
        start = time.perf_counter()
        predictions["A_full640_foreground_quad"][key] = foreground_variant(objects, image)
        times["A_foreground_increment"] += time.perf_counter()-start
        for tile in (320, 384, 256):
            start = time.perf_counter(); candidates = list(objects); stats = Counter()
            for y in tile_starts(height, tile):
                for x in tile_starts(width, tile):
                    crop = image[y:y+tile, x:x+tile]
                    crop_objects, detail = predict(model, crop, offset=(x, y), full_shape=(height, width), reject_cut=True)
                    candidates.extend(crop_objects); stats.update(detail); stats["n_tiles"] += 1
            arm = f"B_tile{tile}_quad"
            predictions[arm][key] = polygon_nms(candidates)
            times[f"{arm}_increment"] += time.perf_counter()-start
            tile_stats.setdefault(arm, {})[key] = dict(stats, before_dedup=len(candidates), after_dedup=len(predictions[arm][key]))
        for arm, size, confidence in (("E_full1024_quad", 1024, .25), ("E_full640_conf010_quad", 640, .10)):
            start = time.perf_counter(); predictions[arm][key], _ = predict(model, image, imgsz=size, conf=confidence)
            times[arm] += time.perf_counter()-start
        layers[key] = {}
        for prefix, source_arm in (("C", "A_full640_quad"), ("D_tile320", "B_tile320_quad")):
            start = time.perf_counter()
            filtered, recovered, detail = geometry_layer(predictions[source_arm][key], baseline_all[key], calibration, width, height)
            predictions[f"{prefix}_geometry_filter"][key] = filtered
            predictions[f"{prefix}_geometry_recovery"][key] = recovered
            layers[key][prefix] = detail
            times[f"{prefix}_geometry_increment"] += time.perf_counter()-start
        if (index+1) % 10 == 0 or index == 0 or index+1 == len(gt):
            write(args.out/"progress.json", {"status": "RUNNING", "completed_images": index+1, "total_images": len(gt),
                                           "elapsed_seconds": time.perf_counter()-started, "last_key": key})
            print(f"images {index+1}/{len(gt)} elapsed {time.perf_counter()-started:.1f}s", flush=True)
    torch.cuda.synchronize()
    report = {"manifest": manifest, "metric": "Approximate geometry-only TIoU, not official score", "arms": {},
              "incremental_latency_seconds": dict(times), "inference_wall_seconds": time.perf_counter()-started,
              "gpu": {"name": torch.cuda.get_device_name(0), "torch": torch.__version__, "cuda": torch.version.cuda,
                      "peak_allocated_MiB": torch.cuda.max_memory_allocated()/2**20},
              "versions": {p: importlib.metadata.version(p) for p in ("ultralytics", "numpy", "opencv-python", "shapely")}}
    write(args.out/"geometry_actions.json", layers); write(args.out/"tile_actions.json", tile_stats)
    for name, objects in predictions.items():
        assert set(objects) == set(gt)
        write(args.out/f"{name}.json", objects)
        metric = evaluate(gt, objects, list(gt))
        diagnostics = matching_diagnostics(gt, objects, split["groups"])
        write(args.out/f"{name}_diagnostics.json", diagnostics)
        report["arms"][name] = {"tiou": metric["all"]["micro"],
                               "n_gt": metric["all"]["per_class"]["solar_panel"]["n_gt"],
                               "n_pred": metric["all"]["per_class"]["solar_panel"]["n_dt"],
                               "count_metrics": diagnostics["count_metrics"],
                               "scene_macro_tiou": diagnostics["scene_macro_tiou"],
                               "recall_by_gt_short_side": diagnostics["recall_by_gt_short_side"],
                               "by_image_density": diagnostics["by_image_density"]}
        write(args.out/"report.json", report)
        print(name, json.dumps(report["arms"][name]["tiou"]), flush=True)
    report["total_wall_seconds"] = time.perf_counter()-started
    write(args.out/"report.json", report)
    write(args.out/"progress.json", {"status": "SUCCEEDED", "completed_images": len(gt), "total_images": len(gt),
                                   "elapsed_seconds": report["total_wall_seconds"]})
    print("Complete; frozen checkpoint, no training or competition test", flush=True)


if __name__ == "__main__":
    main()
