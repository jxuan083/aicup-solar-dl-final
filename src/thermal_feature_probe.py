"""Train-only scene-OOF selection of thermal statistics and visual fusion.

Reuses frozen DINO caches and the existing IR intensity feature extraction.
The historically inspected outer val is scored once per declared candidate;
model selection and thresholds use TRAIN scenes only. No competition test.
"""
import argparse
from pathlib import Path
import time

import cv2
import numpy as np

from defect_linear_probe import (best_threshold, classification_metrics, geometric_label_oracle,
                                read, sha, validate_candidates, validate_split, write)
from evaluate import evaluate
from hotspot_baseline import extract

SEED = 20261019
FEATURES = ("median", "q95_delta", "max_delta", "bright_fraction", "d2", "d6", "d12", "mad_z")


def thermal_vector(row):
    if row is None:
        return np.zeros(13, dtype=np.float32)
    values = [float(row["scores"][k]) for k in ("M0", "M1", "M2", "M3")]
    values += [float(row.get(k) or 0) for k in FEATURES]
    return np.asarray(values+[1.0], dtype=np.float32)


def estimator(name):
    if name == "thermal_boost":
        from sklearn.ensemble import HistGradientBoostingClassifier
        return HistGradientBoostingClassifier(max_iter=100, max_leaf_nodes=7,
            learning_rate=.05, l2_regularization=10, min_samples_leaf=20,
            class_weight="balanced", early_stopping=False, random_state=SEED)
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    return make_pipeline(StandardScaler(), LogisticRegression(C=.1, class_weight="balanced",
                         max_iter=2000, solver="lbfgs", random_state=SEED))


def main():
    from sklearn.model_selection import StratifiedGroupKFold
    import joblib
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--probe-dir", type=Path, required=True)
    parser.add_argument("--thermal-features", type=Path, required=True)
    parser.add_argument("--candidates", type=Path, required=True)
    parser.add_argument("--split", type=Path, default=Path("data/split.json"))
    parser.add_argument("--train-dir", type=Path, default=Path("9_16_train_set/train"))
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    cv2.setNumThreads(1)
    split = read(args.split)
    train_ids, val_ids = validate_split(split)
    candidates = read(args.candidates)
    validate_candidates(candidates, val_ids, "IR")
    metadata = read(args.probe_dir/"IR_auto_features.json")
    if metadata["candidates_sha256"] != sha(args.candidates) or metadata["split_sha256"] != sha(args.split):
        raise ValueError("DINO cache does not match candidates / split")
    gt_cache = np.load(args.probe_dir/"IR_gt_features.npz", allow_pickle=False)
    auto_cache = np.load(args.probe_dir/"IR_auto_features.npz", allow_pickle=False)
    records = read(args.thermal_features)
    lookup = {(r["file"], int(r["instance"])): r for r in records}
    if len(lookup) != len(records):
        raise ValueError("Duplicate thermal feature identities")
    annotations = {k: read(args.train_dir/"IR/label"/f"{k}.json")["shapes"] for k in train_ids+val_ids}
    files, indices = gt_cache["file_ids"], gt_cache["indices"]
    labels = np.asarray([int(annotations[f][i]["label"] == "hotspot") for f, i in zip(files, indices)])
    groups = np.asarray([str(split["groups"][f]) for f in files])
    train = np.asarray([split["split"][f] == "train" for f in files])
    for f, i, label in zip(files, indices, labels):
        row = lookup.get((f, int(i)))
        if row is not None and (row["hotspot"] != label or row["partition"] != split["split"][f]
                                or str(row["group"]) != str(split["groups"][f])):
            raise ValueError("Thermal / visual feature identities disagree")
    thermal = np.stack([thermal_vector(lookup.get((f, int(i)))) for f, i in zip(files, indices)])
    auto_lookup = {}
    for n, (key, objects) in enumerate(sorted(candidates.items())):
        image = cv2.imread(str(args.train_dir/"IR/image"/Path(key).name))
        if image is None:
            raise FileNotFoundError(key)
        features = extract(image, objects, "white-hot")
        for i, row in enumerate(features or [None]*len(objects)):
            auto_lookup[(Path(key).stem, i)] = thermal_vector(row)
        if (n+1) % 50 == 0:
            print(f"Thermal automatic features {n+1}/{len(candidates)}", flush=True)
    auto_thermal = np.stack([auto_lookup[(f, int(i))]
                             for f, i in zip(auto_cache["file_ids"], auto_cache["indices"])])
    matrices = {"thermal_linear": (thermal, auto_thermal), "thermal_boost": (thermal, auto_thermal),
                "fusion_linear": (np.column_stack([gt_cache["features"], thermal]),
                                  np.column_stack([auto_cache["features"], auto_thermal]))}
    fitted, results = {}, {}
    # No outer val labels are evaluated until all train-only selection is frozen.
    for name, (x, _) in matrices.items():
        y, g = labels[train], groups[train]
        oof = np.full(len(y), np.nan)
        folds = []
        for fit, hold in StratifiedGroupKFold(3, shuffle=True, random_state=SEED).split(x[train], y, g):
            if set(g[fit]) & set(g[hold]) or len(set(y[fit])) != 2:
                raise ValueError("Invalid train-scene fold")
            model = estimator(name).fit(x[train][fit], y[fit])
            oof[hold] = model.predict_proba(x[train][hold])[:, 1]
            folds.append({"fit_scenes": sorted(set(g[fit])), "held_out_scenes": sorted(set(g[hold]))})
        threshold = best_threshold(y, oof)
        results[name] = {"threshold": threshold, "train_oof": classification_metrics(y, oof, threshold, g),
                         "folds": folds}
        fitted[name] = estimator(name).fit(x[train], y)
        print(name, "train OOF F1", results[name]["train_oof"]["f1"], flush=True)
    selected = max(results, key=lambda n: results[n]["train_oof"]["f1"])
    write(args.out/"selection.json", {"selected": selected, "source": "train-scene OOF only",
                                      "candidates": results})
    gt = {f"train/IR/image/{f}.jpg": annotations[f] for f in val_ids}
    reason = read(args.probe_dir/"IR_report.json")["reason"]
    for name, (x, automatic) in matrices.items():
        model, threshold = fitted[name], results[name]["threshold"]
        scores = model.predict_proba(x[~train])[:, 1]
        results[name]["gt_crop_val"] = classification_metrics(labels[~train], scores, threshold, groups[~train])
        auto_scores = model.predict_proba(automatic)[:, 1]
        predictions = {k: [] for k in gt}
        for file_id, i, score in zip(auto_cache["file_ids"], auto_cache["indices"], auto_scores):
            key = f"train/IR/image/{file_id}.jpg"
            obj = {"label": "hotspot" if score >= threshold else "solar_panel", "points": candidates[key][i]["points"]}
            if obj["label"] == "hotspot":
                obj["reason"] = reason
            predictions[key].append(obj)
        results[name]["automatic_geometry"] = evaluate(gt, predictions, list(gt))["all"]
        if name == selected:
            joblib.dump(model, args.out/"selected_model.joblib")
            write(args.out/"IR_val_predictions.json", predictions)
        print(name, "val", results[name]["gt_crop_val"]["f1"], "auto", results[name]["automatic_geometry"], flush=True)
    write(args.out/"report.json", {"date": "2026-10-19", "selected": selected, "selection": "Train-scene OOF F1 only",
          "metric": "Local approximate TIoU; not competition score", "n_val_images": len(val_ids),
          "features": list(FEATURES)+["M0", "M1", "M2", "M3", "valid_feature_indicator"],
          "n_missing_gt_features": int((thermal[:, -1] == 0).sum()),
          "input_sha256": {str(p): sha(p) for p in (args.thermal_features, args.candidates, args.split)},
          "candidates": results, "elapsed_seconds": time.perf_counter()-started,
          "warnings": ["Development validation; feature design informed by earlier failures.",
                       "GT-crop classification and automatic localization are separate metrics.",
                       "No competition test images; do not reselect the model by these val results."]})


if __name__ == "__main__":
    main()
