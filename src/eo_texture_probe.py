"""EO crack precision experiment: texture statistics / HOG / DINO fusion.

All model and threshold selection uses TRAIN scene OOF. The fixed full val
is scored after selection; no competition test data is opened.
"""
import argparse
from pathlib import Path
import time

import cv2
import numpy as np

from crack_texture_baseline import describe
from defect_linear_probe import (best_threshold, classification_metrics, read, sha,
                                validate_candidates, validate_split, write)
from evaluate import evaluate
from thermal_feature_probe import estimator

SEED = 20261019
TEXTURE_DIM = 359


def texture_matrix(objects, cache, image_dir, title):
    """Preserve the exact file/index ordering used by the frozen visual cache."""
    positions = {}
    for row, (file_id, index) in enumerate(zip(cache["file_ids"], cache["indices"])):
        positions.setdefault(str(file_id), []).append((row, int(index)))
    output = np.zeros((len(cache["indices"]), TEXTURE_DIM+1), dtype=np.float32)
    for number, file_id in enumerate(sorted(positions)):
        image = cv2.imread(str(image_dir/f"{file_id}.jpg"))
        if image is None:
            raise FileNotFoundError(image_dir/f"{file_id}.jpg")
        for row, index in positions[file_id]:
            feature = describe(image, objects[file_id][index]["points"])
            if feature is not None:
                if feature.shape != (TEXTURE_DIM,) or not np.isfinite(feature).all():
                    raise ValueError("Unexpected texture descriptor")
                output[row, :-1] = feature
                output[row, -1] = 1
        if (number+1) % 100 == 0 or number+1 == len(positions):
            print(f"{title}: {number+1}/{len(positions)} images", flush=True)
    return output


def main():
    import joblib
    from sklearn.model_selection import StratifiedGroupKFold
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--probe-dir", type=Path, required=True)
    parser.add_argument("--candidates", type=Path, required=True)
    parser.add_argument("--split", type=Path, default=Path("data/split.json"))
    parser.add_argument("--train-dir", type=Path, default=Path("9_16_train_set/train"))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--run-date", required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    cv2.setNumThreads(1)
    started = time.perf_counter()
    split = read(args.split)
    train_ids, val_ids = validate_split(split)
    candidates = read(args.candidates)
    validate_candidates(candidates, val_ids, "EO")
    meta = read(args.probe_dir/"EO_auto_features.json")
    if meta["candidates_sha256"] != sha(args.candidates) or meta["split_sha256"] != sha(args.split):
        raise ValueError("Visual cache does not match the fixed split / candidates")
    gt_cache = np.load(args.probe_dir/"EO_gt_features.npz", allow_pickle=False)
    auto_cache = np.load(args.probe_dir/"EO_auto_features.npz", allow_pickle=False)
    annotations = {k: read(args.train_dir/"EO/label"/f"{k}.json")["shapes"] for k in train_ids+val_ids}
    labels = np.asarray([int(annotations[f][i]["label"] == "crack")
                         for f, i in zip(gt_cache["file_ids"], gt_cache["indices"])])
    groups = np.asarray([str(split["groups"][f]) for f in gt_cache["file_ids"]])
    train = np.asarray([split["split"][f] == "train" for f in gt_cache["file_ids"]])
    identity = {"split_sha256": sha(args.split), "candidate_sha256": sha(args.candidates),
                "gt_cache_sha256": sha(args.probe_dir/"EO_gt_features.npz"),
                "auto_cache_sha256": sha(args.probe_dir/"EO_auto_features.npz"),
                "descriptor_source_sha256": sha(Path(__file__).with_name("crack_texture_baseline.py"))}
    cache_path, meta_path = args.out/"texture_features.npz", args.out/"texture_features.json"
    if cache_path.exists() and meta_path.exists() and read(meta_path) == identity:
        texture_cache = np.load(cache_path, allow_pickle=False)
        texture, automatic = texture_cache["gt"], texture_cache["auto"]
    else:
        texture = texture_matrix(annotations, gt_cache, args.train_dir/"EO/image", "GT texture")
        automatic = texture_matrix({Path(k).stem: v for k, v in candidates.items()}, auto_cache,
                                   args.train_dir/"EO/image", "Automatic texture")
        np.savez_compressed(cache_path, gt=texture, auto=automatic)
        write(meta_path, identity)
    # Last 35 original descriptor entries are histogram, gradient and intensity
    # statistics. The final additional entry indicates a valid feature vector.
    matrices = {"texture_linear": (texture, automatic),
                "texture_stats_boost": (texture[:, 324:], automatic[:, 324:]),
                "fusion_linear": (np.column_stack([gt_cache["features"], texture]),
                                  np.column_stack([auto_cache["features"], automatic]))}
    results, fitted = {}, {}
    for name, (x, _) in matrices.items():
        y, g = labels[train], groups[train]
        oof = np.full(len(y), np.nan)
        factory_name = "thermal_boost" if name.endswith("boost") else name
        folds = []
        for fit, hold in StratifiedGroupKFold(3, shuffle=True, random_state=SEED).split(x[train], y, g):
            if set(g[fit]) & set(g[hold]) or len(set(y[fit])) != 2:
                raise ValueError("Invalid train-scene fold")
            model = estimator(factory_name).fit(x[train][fit], y[fit])
            oof[hold] = model.predict_proba(x[train][hold])[:, 1]
            folds.append({"fit_scenes": sorted(set(g[fit])), "held_out_scenes": sorted(set(g[hold]))})
        threshold = best_threshold(y, oof)
        results[name] = {"threshold": threshold, "train_oof": classification_metrics(y, oof, threshold, g),
                         "folds": folds}
        fitted[name] = estimator(factory_name).fit(x[train], y)
        print(name, "train OOF F1", results[name]["train_oof"]["f1"], flush=True)
    selected = max(results, key=lambda name: results[name]["train_oof"]["f1"])
    write(args.out/"selection.json", {"selected": selected, "source": "train-scene OOF F1 only", "candidates": results})
    gt = {f"train/EO/image/{f}.jpg": annotations[f] for f in val_ids}
    reason = read(args.probe_dir/"EO_report.json")["reason"]
    for name, (x, auto_x) in matrices.items():
        model, threshold = fitted[name], results[name]["threshold"]
        scores = model.predict_proba(x[~train])[:, 1]
        results[name]["gt_crop_val"] = classification_metrics(labels[~train], scores, threshold, groups[~train])
        auto_scores = model.predict_proba(auto_x)[:, 1]
        predictions = {k: [] for k in gt}
        for file_id, index, score in zip(auto_cache["file_ids"], auto_cache["indices"], auto_scores):
            key = f"train/EO/image/{file_id}.jpg"
            obj = {"label": "crack" if score >= threshold else "solar_panel", "points": candidates[key][index]["points"]}
            if obj["label"] == "crack":
                obj["reason"] = reason
            predictions[key].append(obj)
        results[name]["automatic_geometry"] = evaluate(gt, predictions, list(gt))["all"]
        if name == selected:
            joblib.dump(model, args.out/"selected_model.joblib")
            write(args.out/"EO_val_predictions.json", predictions)
        print(name, "val F1", results[name]["gt_crop_val"]["f1"],
              "automatic", results[name]["automatic_geometry"]["per_class"].get("crack"), flush=True)
    write(args.out/"report.json", {"date": args.run_date, "selected": selected,
          "selection": "Train-scene OOF F1 only", "metric": "Local class-aware TIoU; not competition score",
          "n_val_images": len(val_ids), "n_val_cracks": int(labels[~train].sum()),
          "identity": identity, "candidates": results, "elapsed_seconds": time.perf_counter()-started,
          "missing_gt_features": int((texture[:, -1] == 0).sum()),
          "warnings": ["Historically inspected development validation; only 9 cracks in 2 held-out scenes.",
                       "GT-crop and automatic geometry scores are separate.",
                       "No competition test images; do not reselect by these val results."]})


if __name__ == "__main__":
    main()
