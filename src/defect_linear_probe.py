"""Frozen DINOv2 panel classifier; train-scene OOF calibration, fixed val only.

No competition test inference. GT crops diagnose classification, while supplied
automatic validation polygons measure class-aware end-to-end TIoU separately.
"""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import time

import cv2
import numpy as np

SEED = 20261019
DEFECT = {"EO": "crack", "IR": "hotspot"}


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def write(path, data):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def validate_split(split):
    train = sorted(k for k, v in split["split"].items() if v == "train")
    val = sorted(k for k, v in split["split"].items() if v == "val")
    if not train or not val or len(train) + len(val) != len(split["split"]):
        raise ValueError("Expected nonempty fixed train and val partitions only")
    if {split["groups"][k] for k in train} & {split["groups"][k] for k in val}:
        raise ValueError("Train and val scenes overlap")
    return train, val


def validate_candidates(candidates, val_ids, modality):
    expected = {f"train/{modality}/image/{key}.jpg" for key in val_ids}
    if set(candidates) != expected:
        raise ValueError("Candidates must cover every fixed val image, with no extra images")


def geometric_label_oracle(gt, candidates):
    """GT-assisted diagnostic only: can the frozen polygons reach defects at all?

    One-to-one greedy IoU matching ignores labels; unmatched polygons remain
    normal. These labels must never enter model fitting or exported predictions.
    """
    from evaluate import to_poly
    from shapely.strtree import STRtree
    result = {}
    for key, objects in candidates.items():
        ground = gt[key]
        polygons = [to_poly(o["points"]) for o in ground]
        predictions = [{"label": "solar_panel", "points": o["points"]} for o in objects]
        pairs = []
        if polygons:
            tree = STRtree(polygons)
            for di, obj in enumerate(objects):
                detection = to_poly(obj["points"])
                for gi in tree.query(detection):
                    intersection = detection.intersection(polygons[gi]).area
                    union = detection.area + polygons[gi].area - intersection
                    iou = intersection/union if union else 0
                    if iou >= .5:
                        pairs.append((iou, int(gi), di))
        used_gt, used_dt = set(), set()
        for _, gi, di in sorted(pairs, reverse=True):
            if gi not in used_gt and di not in used_dt:
                used_gt.add(gi)
                used_dt.add(di)
                predictions[di]["label"] = ground[gi]["label"]
        result[key] = predictions
    return result


def rectify(image, points, size=(96, 160)):
    """Canonical long-axis-vertical crop; no labels or GT-dependent transforms."""
    points = np.asarray(points, dtype=np.float32)
    if points.ndim != 2 or points.shape[1] != 2 or len(points) < 3 or not np.isfinite(points).all():
        raise ValueError("Invalid panel polygon")
    rect = cv2.minAreaRect(points)
    if min(rect[1]) < 0.25:
        raise ValueError("Degenerate panel polygon")
    corners = cv2.boxPoints(rect)
    center = corners.mean(axis=0)
    corners = corners[np.argsort(np.arctan2(corners[:, 1]-center[1], corners[:, 0]-center[0]))]
    corners = np.roll(corners, -int(np.argmin(corners.sum(axis=1))), axis=0)
    w, h = np.linalg.norm(corners[1]-corners[0]), np.linalg.norm(corners[3]-corners[0])
    width, height = size if h >= w else size[::-1]
    target = np.float32([[0, 0], [width-1, 0], [width-1, height-1], [0, height-1]])
    patch = cv2.warpPerspective(image, cv2.getPerspectiveTransform(corners, target), (width, height),
                                flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
    return patch if h >= w else cv2.rotate(patch, cv2.ROTATE_90_CLOCKWISE)


def best_threshold(labels, scores):
    """Maximize pooled train-OOF F1 at complete tie groups; prefer fewer FP."""
    labels, scores = np.asarray(labels, dtype=int), np.asarray(scores, dtype=float)
    if len(labels) != len(scores) or not np.isfinite(scores).all() or set(labels) != {0, 1}:
        raise ValueError("Calibration needs finite scores and both classes")
    order = np.argsort(-scores, kind="stable")
    y, s = labels[order], scores[order]
    ends = np.flatnonzero(np.r_[s[:-1] != s[1:], True])
    tp = np.cumsum(y)[ends]
    fp = ends + 1 - tp
    fn = labels.sum() - tp
    f1 = 2 * tp / (2 * tp + fp + fn)
    index = int(np.argmax(f1))  # higher threshold wins ties in F1
    return float(s[ends[index]])


def classification_metrics(labels, scores, threshold, groups):
    from sklearn.metrics import average_precision_score, roc_auc_score
    labels, scores, groups = np.asarray(labels), np.asarray(scores), np.asarray(groups)

    def counts(mask):
        y, p = labels[mask].astype(bool), scores[mask] >= threshold
        tp, fp, fn, tn = (int(np.sum(a)) for a in (y & p, ~y & p, y & ~p, ~y & ~p))
        return {"tp": tp, "fp": fp, "fn": fn, "tn": tn,
                "precision": tp/(tp+fp) if tp+fp else 0,
                "recall": tp/(tp+fn) if tp+fn else 0,
                "f1": 2*tp/(2*tp+fp+fn) if 2*tp+fp+fn else 0,
                "fp_per_1000_normal": 1000*fp/(fp+tn) if fp+tn else 0}

    result = counts(np.ones(len(labels), dtype=bool))
    result.update(n_panels=len(labels), n_positive=int(labels.sum()),
                  ap=float(average_precision_score(labels, scores)) if labels.sum() else None,
                  auc=float(roc_auc_score(labels, scores)) if len(set(labels)) == 2 else None,
                  per_scene={str(g): counts(groups == g) for g in sorted(set(groups))})
    return result


def fit_probe(x, labels):
    from sklearn.linear_model import LogisticRegression
    model = LogisticRegression(C=1.0, class_weight="balanced", max_iter=2000,
                               solver="lbfgs", random_state=SEED)
    model.fit(x, labels)
    return model


def grouped_oof(x, labels, groups):
    from sklearn.model_selection import StratifiedGroupKFold
    labels, groups = np.asarray(labels), np.asarray(groups)
    if len(set(groups[labels == 1])) < 3:
        raise ValueError("Need at least three positive TRAIN scenes for three-fold OOF")
    result = np.full(len(labels), np.nan)
    folds = []
    for train, hold in StratifiedGroupKFold(3, shuffle=True, random_state=SEED).split(x, labels, groups):
        if set(groups[train]) & set(groups[hold]) or len(set(labels[train])) != 2:
            raise ValueError("Invalid group fold")
        model = fit_probe(x[train], labels[train])
        result[hold] = model.predict_proba(x[hold])[:, 1]
        folds.append({"fit_scenes": sorted(set(groups[train].tolist())),
                      "held_out_scenes": sorted(set(groups[hold].tolist())),
                      "held_out_panels": len(hold), "held_out_positive": int(labels[hold].sum())})
    if not np.isfinite(result).all():
        raise ValueError("Incomplete OOF predictions")
    return result, folds


class Encoder:
    def __init__(self, model_path, batch_size):
        import torch
        from transformers import AutoImageProcessor, AutoModel
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA required; refusing CPU fallback")
        self.torch = torch
        torch.set_num_threads(4)
        free, _ = torch.cuda.mem_get_info()
        if free < 4 * 2**30:
            raise RuntimeError("Need at least 4 GiB free VRAM")
        self.processor = AutoImageProcessor.from_pretrained(model_path, local_files_only=True, use_fast=False)
        self.model = AutoModel.from_pretrained(model_path, local_files_only=True).cuda().eval()
        for parameter in self.model.parameters():
            parameter.requires_grad_(False)
        self.batch_size = batch_size

    def encode(self, crops):
        from PIL import Image
        t = self.torch
        features = []
        for start in range(0, len(crops), self.batch_size):
            images = [Image.fromarray(c[:, :, ::-1]) for c in crops[start:start+self.batch_size]]
            inputs = self.processor(images=images, return_tensors="pt").to("cuda")
            with t.inference_mode(), t.autocast("cuda", dtype=t.float16):
                hidden = self.model(**inputs).last_hidden_state
                values = t.cat([hidden[:, 0], hidden[:, 1:].mean(1)], dim=1).float()
                features.append(t.nn.functional.normalize(values, dim=1).cpu().numpy())
        return np.concatenate(features) if features else np.empty((0, 768), np.float32)


def features_for_objects(encoder, objects_by_file, source, cache_path, identity):
    metadata_path = cache_path.with_suffix(".json")
    if cache_path.exists() and metadata_path.exists() and read(metadata_path) == identity:
        data = np.load(cache_path, allow_pickle=False)
        return data["features"], data["file_ids"], data["indices"]
    features, files, indices = [], [], []
    for number, file_id in enumerate(sorted(objects_by_file)):
        image = cv2.imread(str(source/"image"/f"{file_id}.jpg"))
        if image is None:
            raise FileNotFoundError(source/"image"/f"{file_id}.jpg")
        objects = objects_by_file[file_id]
        crops = [rectify(image, obj["points"]) for obj in objects]
        if crops:
            features.append(encoder.encode(crops))
            files.extend([file_id]*len(crops))
            indices.extend(range(len(crops)))
        if (number+1) % 50 == 0 or number+1 == len(objects_by_file):
            print(f"{source.name}: images {number+1}/{len(objects_by_file)}, panels={len(files)}", flush=True)
    x = np.concatenate(features) if features else np.empty((0, 768), np.float32)
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(cache_path, features=x, file_ids=np.asarray(files), indices=np.asarray(indices, dtype=int))
    write(metadata_path, identity)
    return x, np.asarray(files), np.asarray(indices, dtype=int)


def run_modality(args, modality, encoder, split, train_ids, val_ids):
    from evaluate import evaluate
    from hotspot_baseline import classify, extract
    source = args.train_dir/modality
    missing = [k for k in train_ids+val_ids if not (source/"image"/f"{k}.jpg").is_file()]
    if missing:
        raise ValueError(f"{modality}: {len(missing)} missing images; refusing partial-val results")
    annotations = {k: read(source/"label"/f"{k}.json")["shapes"] for k in train_ids+val_ids}
    allowed = {"solar_panel", DEFECT[modality]}
    if any(o["label"] not in allowed for rows in annotations.values() for o in rows):
        raise ValueError("Unexpected labels")
    annotation_hash = hashlib.sha256(json.dumps(annotations, sort_keys=True).encode()).hexdigest()
    identity = {"split_sha256": sha(args.split_file), "annotations_sha256": annotation_hash,
                "model_sha256": sha(args.encoder/"model.safetensors"),
                "crop": "minAreaRect 96x160 canonical vertical; DINO processor; CLS+mean L2; fp16"}
    x, file_ids, indices = features_for_objects(encoder, annotations, source,
        args.out/f"{modality}_gt_features.npz", identity)
    labels = np.asarray([int(annotations[k][i]["label"] == DEFECT[modality]) for k, i in zip(file_ids, indices)])
    groups = np.asarray([str(split["groups"][k]) for k in file_ids])
    train_mask = np.asarray([split["split"][k] == "train" for k in file_ids])
    val_mask = ~train_mask
    oof, folds = grouped_oof(x[train_mask], labels[train_mask], groups[train_mask])
    threshold = best_threshold(labels[train_mask], oof)
    probe = fit_probe(x[train_mask], labels[train_mask])
    val_scores = probe.predict_proba(x[val_mask])[:, 1]
    report = {"modality": modality, "defect": DEFECT[modality], "threshold": threshold,
              "threshold_source": "3-fold scene-group OOF on train partition only; pooled F1",
              "features": identity, "folds": folds,
              "train_oof": classification_metrics(labels[train_mask], oof, threshold, groups[train_mask]),
              "gt_crop_val": classification_metrics(labels[val_mask], val_scores, threshold, groups[val_mask]),
              "n_val_images": len(val_ids), "n_train_images": len(train_ids)}
    np.savez_compressed(args.out/f"{modality}_probe.npz", coef=probe.coef_, intercept=probe.intercept_,
                        threshold=threshold, classes=probe.classes_)
    reason_counts = Counter(o.get("reason", "").strip() for k in train_ids for o in annotations[k]
                            if o["label"] == DEFECT[modality] and o.get("reason", "").strip())
    reason = reason_counts.most_common(1)[0][0] if reason_counts else ""
    report["reason"] = reason
    gt = {f"train/{modality}/image/{k}.jpg": annotations[k] for k in val_ids}
    gt_predictions = {k: [] for k in gt}
    for file_id, index, score in zip(file_ids[val_mask], indices[val_mask], val_scores):
        obj = annotations[file_id][index]
        gt_predictions[f"train/{modality}/image/{file_id}.jpg"].append({
            "points": obj["points"], "label": DEFECT[modality] if score >= threshold else "solar_panel"})
    report["gt_geometry_class_aware_tiou"] = evaluate(gt, gt_predictions, list(gt))["all"]
    candidates_path = args.ir_candidates if modality == "IR" else args.eo_candidates
    if candidates_path:
        candidates = read(candidates_path)
        validate_candidates(candidates, val_ids, modality)
        objects = {Path(k).stem: v for k, v in candidates.items()}
        auto_identity = {**identity, "candidates_sha256": sha(candidates_path)}
        auto_x, auto_files, auto_indices = features_for_objects(encoder, objects, source,
            args.out/f"{modality}_auto_features.npz", auto_identity)
        auto_scores = probe.predict_proba(auto_x)[:, 1] if len(auto_x) else np.empty(0)
        baseline, predictions = {k: [] for k in gt}, {k: [] for k in gt}
        for file_id, index, score in zip(auto_files, auto_indices, auto_scores):
            key = f"train/{modality}/image/{file_id}.jpg"
            normal = {"label": "solar_panel", "points": objects[file_id][index]["points"]}
            baseline[key].append(normal)
            pred = dict(normal)
            if score >= threshold:
                pred.update(label=DEFECT[modality], reason=reason)
            predictions[key].append(pred)
        write(args.out/f"{modality}_val_predictions.json", predictions)
        write(args.out/f"{modality}_val_scores.json", [
            {"file": f, "index": int(i), "score": float(s)} for f, i, s in zip(auto_files, auto_indices, auto_scores)])
        report["automatic_geometry_all_normal"] = evaluate(gt, baseline, list(gt))["all"]
        report["automatic_geometry_probe"] = evaluate(gt, predictions, list(gt))["all"]
        report["gt_assisted_geometry_diagnostic"] = evaluate(
            gt, geometric_label_oracle(gt, baseline), list(gt))["all"]
        report["candidate_sha256"] = sha(candidates_path)
        # Paired old-rule arm on the exact same new polygons isolates the classifier.
        if modality == "IR" and args.ir_rule_model:
            rule_model = read(args.ir_rule_model)
            rules = {}
            for key in gt:
                image = cv2.imread(str(source/"image"/Path(key).name))
                normal = baseline[key]
                rules[key] = classify(normal, extract(image, normal, rule_model["direction"]),
                                      rule_model, rule_model.get("reason", ""))
            report["automatic_geometry_old_rule"] = evaluate(gt, rules, list(gt))["all"]
        report["automatic_per_scene"] = {
            g: evaluate(gt, predictions, [k for k in gt if str(split["groups"][Path(k).stem]) == g])["all"]
            for g in sorted({str(split["groups"][k]) for k in val_ids})}
    write(args.out/f"{modality}_report.json", report)
    print(json.dumps({k: v for k, v in report.items() if k in
          ("modality", "threshold", "gt_crop_val", "automatic_geometry_probe", "automatic_geometry_old_rule")},
          ensure_ascii=False), flush=True)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train-dir", type=Path, default=Path("9_16_train_set/train"))
    parser.add_argument("--split-file", type=Path, default=Path("data/split.json"))
    parser.add_argument("--encoder", type=Path, required=True)
    parser.add_argument("--modalities", nargs="+", choices=["EO", "IR"], default=["IR"])
    parser.add_argument("--ir-candidates", type=Path)
    parser.add_argument("--eo-candidates", type=Path)
    parser.add_argument("--ir-rule-model", type=Path)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    split = read(args.split_file)
    train_ids, val_ids = validate_split(split)
    cv2.setNumThreads(1)
    args.out.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    write(args.out/"progress.json", {"status": "RUNNING", "phase": "encoder"})
    try:
        encoder = Encoder(args.encoder, args.batch_size)
        import sklearn
        report = {"date": "2026-10-19", "method": "Frozen DINOv2-small CLS+mean, L2; balanced logistic C=1",
                  "metric": "Local approximate class-aware TIoU; no text metric or competition score",
                  "environment": {"torch": encoder.torch.__version__, "sklearn": sklearn.__version__,
                                  "gpu": encoder.torch.cuda.get_device_name(0)},
                  "warnings": ["Historically inspected development validation, not an independent test.",
                               "Train OOF F1 selects threshold; no val/test threshold tuning.",
                               "GT-crop results exclude localization errors; automatic arm is separate.",
                               "No competition test inference or submission is performed."], "modalities": {}}
        for modality in args.modalities:
            write(args.out/"progress.json", {"status": "RUNNING", "phase": modality})
            report["modalities"][modality] = run_modality(args, modality, encoder, split, train_ids, val_ids)
            write(args.out/"report.json", report)
        write(args.out/"progress.json", {"status": "SUCCEEDED", "elapsed_seconds": time.perf_counter()-started})
    except Exception as exc:
        write(args.out/"progress.json", {"status": "FAILED", "error": str(exc)})
        raise


if __name__ == "__main__":
    main()
