"""Scene-held-out stress test for simulated pseudocolor IR preprocessing.

The original grayscale train images fit the reference CDF and M0 threshold.
Only held-out validation images are colorized, JPEG-compressed, and converted
back using the existing candidate methods. This tests pipeline robustness to
the project simulator, not generalization to unknown real palettes.
"""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np

from hotspot_baseline import extract
from hotspot_rules import calibrate, metrics

FG = 10


def inferno_lut():
    # OpenCV ships the same named 256-entry Inferno family without matplotlib.
    ramp = np.arange(256, dtype=np.uint8).reshape(256, 1)
    return cv2.applyColorMap(ramp, cv2.COLORMAP_INFERNO)[:, 0, ::-1].copy()


def simulate_pseudo(gray, fg, lut):
    values = gray[fg].astype(np.float32)
    lo, hi = np.quantile(values, [0.05, 0.90])
    indices = np.clip(100 + (gray.astype(np.float32) - lo) / max(hi - lo, 1) * 155, 0, 255).astype(np.uint8)
    rgb = lut[indices]
    rgb[~fg] = 0
    ok, encoded = cv2.imencode(".jpg", rgb[..., ::-1], [cv2.IMWRITE_JPEG_QUALITY, 90])
    if not ok:
        raise RuntimeError("JPEG simulation failed")
    return cv2.imdecode(encoded, cv2.IMREAD_COLOR)[..., ::-1]


def luminance(rgb):
    return cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)


def invert_palette(rgb, lut):
    flat = rgb.reshape(-1, 3).astype(np.float32)
    unique, inverse = np.unique(flat, axis=0, return_inverse=True)
    distances = ((unique[:, None, :] - lut[None, :, :]) ** 2).sum(axis=2)
    return distances.argmin(axis=1).astype(np.uint8)[inverse].reshape(rgb.shape[:2])


def match_fg(gray, ref_cdf, fg):
    values = gray[fg]
    hist = np.bincount(values, minlength=256).astype(np.float64)
    cdf = np.cumsum(hist) / hist.sum()
    mapping = np.searchsorted(ref_cdf, cdf).clip(0, 255).astype(np.uint8)
    out = np.zeros_like(gray)
    out[fg] = mapping[values]
    return out


def tie_aware_auc(labels, scores):
    labels = np.asarray(labels, dtype=np.int8)
    scores = np.asarray(scores, dtype=np.float64)
    pos, neg = int(labels.sum()), int((1 - labels).sum())
    if not pos or not neg:
        return None
    order = np.argsort(scores, kind="mergesort")
    ranks = np.empty(len(scores), dtype=np.float64)
    i = 0
    while i < len(order):
        j = i + 1
        while j < len(order) and scores[order[j]] == scores[order[i]]:
            j += 1
        ranks[order[i:j]] = (i + 1 + j) / 2
        i = j
    return float((ranks[labels == 1].sum() - pos * (pos + 1) / 2) / (pos * neg))


def train_reference_cdf(root, train_files):
    values = []
    for file_id in train_files:
        gray = cv2.imread(str(root / "IR/image" / f"{file_id}.jpg"), cv2.IMREAD_GRAYSCALE)
        if gray is None:
            raise FileNotFoundError(file_id)
        values.append(gray[gray > FG])
    hist = np.bincount(np.concatenate(values), minlength=256).astype(np.float64)
    return np.cumsum(hist) / hist.sum()


def read_shapes(root, file_id):
    return json.loads((root / "IR/label" / f"{file_id}.json").read_text(encoding="utf-8"))["shapes"]


def get_features(gray, shapes):
    # extract() expects BGR and independently checks palette ambiguity.
    bgr = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
    rows = extract(bgr, shapes, "white-hot")
    if rows is None:
        raise ValueError("Grayscale feature extraction unexpectedly rejected image")
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train-dir", type=Path, required=True)
    ap.add_argument("--split-file", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    cv2.setNumThreads(1)
    split = json.loads(args.split_file.read_text(encoding="utf-8"))
    train_ids = sorted(f for f, part in split["split"].items() if part == "train")
    val_ids = sorted(f for f, part in split["split"].items() if part == "val")
    assert train_ids and val_ids and not set(train_ids) & set(val_ids)
    assert not ({split["groups"][f] for f in train_ids} & {split["groups"][f] for f in val_ids})

    # Fit the reference distribution exclusively on training-scene grayscale pixels.
    ref_cdf = train_reference_cdf(args.train_dir, train_ids)
    train_labels, train_scores = [], []
    for file_id in train_ids:
        shapes = read_shapes(args.train_dir, file_id)
        gray = cv2.imread(str(args.train_dir / "IR/image" / f"{file_id}.jpg"), cv2.IMREAD_GRAYSCALE)
        rows = get_features(gray, shapes)
        for shape, row in zip(shapes, rows):
            if row is not None:
                train_labels.append(int(shape["label"] == "hotspot"))
                train_scores.append(row["scores"]["M0"])
    threshold = calibrate(train_labels, train_scores)

    methods = ("raw_grayscale", "pseudo_luminance", "pseudo_palette_inverse", "pseudo_inverse_train_cdf")
    labels_by_method = {m: [] for m in methods}
    scores_by_method = {m: [] for m in methods}
    scene_labels = {m: {} for m in methods}
    scene_scores = {m: {} for m in methods}
    val_image_count = val_normal_only_count = 0
    excluded_instances = 0
    palette = inferno_lut()
    for number, file_id in enumerate(val_ids, 1):
        shapes = read_shapes(args.train_dir, file_id)
        gray = cv2.imread(str(args.train_dir / "IR/image" / f"{file_id}.jpg"), cv2.IMREAD_GRAYSCALE)
        if gray is None:
            raise FileNotFoundError(file_id)
        if not any(s["label"] == "hotspot" for s in shapes):
            val_normal_only_count += 1

        fg = gray > FG
        pseudo_rgb = simulate_pseudo(gray, fg, palette)
        pseudo_fg = pseudo_rgb.max(axis=2) > FG
        lum = luminance(pseudo_rgb)
        lum[~pseudo_fg] = 0
        inv = invert_palette(pseudo_rgb, palette)
        inv[~pseudo_fg] = 0
        matched = match_fg(inv, ref_cdf, pseudo_fg)
        variants = {
            "raw_grayscale": gray,
            "pseudo_luminance": lum,
            "pseudo_palette_inverse": inv,
            "pseudo_inverse_train_cdf": matched,
        }
        feature_rows = {name: get_features(image, shapes) for name, image in variants.items()}
        for shape_i, shape in enumerate(shapes):
            aligned_rows = [feature_rows[method][shape_i] for method in methods]
            if any(row is None for row in aligned_rows):
                excluded_instances += 1
                continue
            label = int(shape["label"] == "hotspot")
            group = str(split["groups"][file_id])
            for method, row in zip(methods, aligned_rows):
                labels_by_method[method].append(label)
                scores_by_method[method].append(row["scores"]["M0"])
                scene_labels[method].setdefault(group, []).append(label)
                scene_scores[method].setdefault(group, []).append(row["scores"]["M0"])
        val_image_count += 1
        if number % 50 == 0:
            print(f"processed val images {number}/{len(val_ids)}", flush=True)

    results = {}
    for method in methods:
        labels = labels_by_method[method]
        scores = scores_by_method[method]
        results[method] = {
            "instances": len(labels), "hotspots": int(sum(labels)),
            "auc_tie_aware": tie_aware_auc(labels, scores),
            "threshold_metrics_train_threshold": metrics(labels, scores, threshold),
            "unique_score_fraction": len(set(scores)) / max(len(scores), 1),
            "held_out_scenes": {
                group: {
                    "instances": len(scene_labels[method][group]),
                    "hotspots": int(sum(scene_labels[method][group])),
                    "auc_tie_aware": tie_aware_auc(scene_labels[method][group], scene_scores[method][group]),
                    "threshold_metrics": metrics(scene_labels[method][group], scene_scores[method][group], threshold),
                }
                for group in sorted(scene_labels[method])
            },
        }
    report = {
        "status": "measured_local_run",
        "experiment": "fixed scene split; simulate inferno/JPEG on every held-out IR image; GT-panel M0 diagnostic",
        "split_file": str(args.split_file), "train_images": len(train_ids),
        "val_images": val_image_count, "val_normal_only_images": val_normal_only_count,
        "common_instances_excluded_for_any_method": excluded_instances,
        "calibration_instances": len(train_labels), "calibration_hotspots": int(sum(train_labels)),
        "train_only_m0_threshold": threshold,
        "cdf_fit": "all non-background grayscale pixels from train partition only",
        "pseudo_simulation": "per-image q05/q90 -> OpenCV Inferno LUT, JPEG quality 90; palette is a close implementation-level approximation of the earlier matplotlib LUT",
        "features": "existing hotspot_baseline.extract white-hot M0, eroded GT polygons and fg exclusion",
        "results": results,
        "limitations": [
            "Simulated held-out pseudocolor is derived from the same grayscale validation image; this is a stress test, not real-camera domain validation.",
            "GT polygons isolate classification/preprocessing and do not measure automatic localization or platform score.",
            "The per-image simulator uses image intensity quantiles and OpenCV's Inferno LUT; it approximates but is not byte-identical to the earlier matplotlib LUT, and is not fitted to real pseudocolor palette metadata.",
            "The single operating threshold is calibrated on raw grayscale train scenes; it is not retuned on validation.",
        ],
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"threshold": threshold, "val_images": val_image_count,
                      "normal_only_images": val_normal_only_count, "results": results}, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
