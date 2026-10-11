"""Remote IR intensity baseline with scene-held-out validation and an export gate.

Display intensity is not Celsius. Unknown pseudocolor is left unchanged.
GT polygons diagnose classification; predicted polygons measure end-to-end loss.
No test labels or public scores are used to choose rules or thresholds.
"""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np

from evaluate import evaluate
from hotspot_rules import choose_rule, metrics
from mask_baseline import FG_THR, predict_image


def extract(image, objects, direction):
    fg = image.max(2) > FG_THR
    pixels = image[fg].astype(float)
    if not len(pixels) or np.mean(np.ptp(pixels, axis=1)) > 30:
        return None  # No reliable heat ordering for an unknown color palette.
    intensity = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY).astype(float)
    if direction == "black-hot":
        intensity = 255 - intensity
    features = []
    for obj in objects:
        points = np.asarray(obj["points"], np.float32)
        mask = np.zeros(fg.shape, np.uint8)
        cv2.fillPoly(mask, [np.rint(points).astype(np.int32)], 1)
        area = float(cv2.contourArea(points))
        _, size, angle = cv2.minAreaRect(points)
        if size[0] < size[1]:
            angle += 90
        angle %= 180
        radius = max(1, int(round(0.03 * min(size))))
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * radius + 1,) * 2)
        valid = cv2.erode(mask, kernel) > 0
        valid &= fg
        usable = np.count_nonzero(valid)
        if usable < 8:
            features.append(None)
            continue
        values = intensity[valid]
        median = float(np.median(values))
        q95, q99 = np.quantile(values, [0.95, 0.99])
        features.append({"median": median, "contrast": float(q99 - median),
                         "q95_delta": float(q95 - median), "max_delta": float(values.max() - median),
                         "bright_fraction": float(np.mean(values > median + 10)),
                         "center": points.mean(0), "area": area, "angle": angle,
                         "usable_pixels": usable})
    result = []
    for i, item in enumerate(features):
        if item is None:
            result.append(None)
            continue
        peers = sorted((j for j, f in enumerate(features) if j != i and f is not None),
                       key=lambda j: np.linalg.norm(features[j]["center"] - item["center"]))
        comparable = [j for j in peers if 0.5 <= features[j]["area"] / max(item["area"], 1) <= 2
                      and min(abs(features[j]["angle"] - item["angle"]),
                              180 - abs(features[j]["angle"] - item["angle"])) <= 20]

        def delta(neighbors):
            return (item["median"] - float(np.median([features[j]["median"] for j in neighbors]))) if neighbors else 0.0

        d2, d6, d12, dc = [delta(p) for p in (peers[:2], peers[:6], peers[:12], comparable[:12])]
        medians = np.array([features[j]["median"] for j in peers[:12]])
        z = None
        if len(medians) >= 4:
            scale = max(1.0, 1.4826 * float(np.median(abs(medians - np.median(medians)))))
            z = d12 / scale
        # Keep raw differences on one display scale. Z is a diagnostic, not mixed into raw scores.
        contrast = item["contrast"]
        result.append({"scores": {"M0": contrast, "M1": max(contrast, d2),
                                  "M2": max(contrast, d6, d12), "M3": max(contrast, dc)},
                       "median": item["median"], "q95_delta": item["q95_delta"],
                       "max_delta": item["max_delta"], "bright_fraction": item["bright_fraction"],
                       "d2": d2, "d6": d6, "d12": d12, "mad_z": z,
                       "peers": len(peers), "comparable_peers": len(comparable),
                       "usable_pixels": item["usable_pixels"]})
    return result


def classify(objects, features, model, reason):
    predictions = []
    for obj, feature in zip(objects, features or [None] * len(objects)):
        pred = {"label": "solar_panel", "points": obj["points"]}
        if feature is not None and feature["scores"][model["rule"]] >= model["threshold"]:
            pred.update(label="hotspot", reason=reason)
        predictions.append(pred)
    return predictions


def proxy_macro_three(result):
    return sum(result["all"]["per_class"].get(c, {}).get("F1", 0)
               for c in ("solar_panel", "crack", "hotspot")) / 3


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train-dir", type=Path, required=True)
    ap.add_argument("--split-file", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--direction", choices=["white-hot", "black-hot"], required=True,
                    help="Explicit assumption for grayscale display ordering, not temperature calibration")
    ap.add_argument("--test-dir", type=Path)
    ap.add_argument("--test-pred", type=Path, help="Existing automatic EO+IR polygon predictions")
    args = ap.parse_args()
    if bool(args.test_dir) != bool(args.test_pred):
        ap.error("--test-dir and --test-pred must be supplied together")
    cv2.setNumThreads(1)
    args.out.mkdir(parents=True, exist_ok=True)
    split = json.loads(args.split_file.read_text(encoding="utf-8"))
    train_ids = {f for f, s in split["split"].items() if s == "train"}
    val_ids = {f for f, s in split["split"].items() if s == "val"}
    assert train_ids and val_ids and not train_ids & val_ids
    assert not ({split["groups"][f] for f in train_ids} & {split["groups"][f] for f in val_ids})
    rows, gt, annotations = [], {}, {}
    reasons = Counter()
    excluded = []
    for number, file_id in enumerate(sorted(train_ids | val_ids)):
        key = f"train/IR/image/{file_id}.jpg"
        shapes = json.loads((args.train_dir / "IR/label" / f"{file_id}.json").read_text(encoding="utf-8"))["shapes"]
        if any(s["label"] not in ("solar_panel", "hotspot") for s in shapes):
            raise ValueError(f"Unexpected IR class: {file_id}")
        annotations[key] = shapes
        gt[key] = [{"label": s["label"], "points": s["points"]} for s in shapes]
        image = cv2.imread(str(args.train_dir / "IR/image" / f"{file_id}.jpg"))
        if image is None:
            raise FileNotFoundError(key)
        features = extract(image, shapes, args.direction)
        if features is None:
            excluded.append({"key": key, "cause": "unknown_palette_or_no_foreground"})
            continue
        for i, (shape, feature) in enumerate(zip(shapes, features)):
            if feature is None:
                excluded.append({"key": key, "instance": i, "cause": "too_few_interior_pixels"})
                continue
            rows.append({"key": key, "instance": i, "file": file_id, "group": split["groups"][file_id],
                         "partition": split["split"][file_id], "hotspot": int(shape["label"] == "hotspot"),
                         **feature})
        if file_id in train_ids:
            for shape in shapes:
                if shape["label"] == "hotspot" and isinstance(shape.get("reason"), str) and shape["reason"].strip():
                    reasons[shape["reason"].strip()] += 1
        if number % 100 == 0:
            print(f"features {number + 1}/{len(train_ids | val_ids)}", flush=True)
    calibration = [r for r in rows if r["partition"] == "train"]
    held_out = [r for r in rows if r["partition"] == "val"]
    if not held_out or not any(r["hotspot"] for r in held_out):
        raise ValueError("Held-out scenes have no usable hotspot; no valid export gate")
    model, train_results = choose_rule(calibration)
    val_results = {rule: metrics([r["hotspot"] for r in held_out], [r["scores"][rule] for r in held_out],
                                train_results[rule]["threshold"]) for rule in train_results}
    # Reason is a train-only most frequent template, not a validated BERTScore optimum.
    reason = reasons.most_common(1)[0][0] if reasons else "面板內可見局部異常亮斑，疑似熱點。"
    model.update(direction=args.direction, reason=reason)
    val_keys = [f"train/IR/image/{f}.jpg" for f in sorted(val_ids)]
    base, improved, geometry = {}, {}, {}
    for key in val_keys:
        image = cv2.imread(str(args.train_dir / key.removeprefix("train/")))
        if image is None:
            raise FileNotFoundError(key)
        objects = predict_image(str(args.train_dir / key.removeprefix("train/")))
        base[key] = objects
        improved[key] = classify(objects, extract(image, objects, args.direction), model, reason)
        # Geometry ceiling over these same polygons, explicitly class-collapsed.
        geometry[key] = [{"label": "solar_panel", "points": s["points"]} for s in annotations[key]]
    baseline_score = evaluate(gt, base, val_keys)
    candidate_score = evaluate(gt, improved, val_keys)
    pass_gate = proxy_macro_three(candidate_score) > proxy_macro_three(baseline_score)
    scenes = {}
    for group in sorted({r["group"] for r in held_out}):
        subset = [r for r in held_out if r["group"] == group]
        scenes[str(group)] = metrics([r["hotspot"] for r in subset],
                                    [r["scores"][model["rule"]] for r in subset], model["threshold"])
    report = {"status": "measured_remote_run", "metric": "Approximate local TIoU; not official score",
              "split_sha256": hashlib.sha256(args.split_file.read_bytes()).hexdigest(),
              "display_assumption": args.direction, "model": model, "train_rules": train_results,
              "held_out_rules": val_results, "held_out_scenes": scenes, "excluded": excluded,
              "calibration_instances": len(calibration), "held_out_instances": len(held_out),
              "val_baseline": baseline_score, "val_candidate": candidate_score,
              "val_geometry_only": evaluate(geometry, base, val_keys), "export_gate_passed": pass_gate,
              "warnings": ["Rule selected on training scenes only; no neural-network training",
                           "GT-crop metrics exclude invalid crops; end-to-end metrics include every val image",
                           "Pseudocolor remains normal; EO crack classifier not implemented",
                           "Raw display brightness, not Celsius; most frequent reason is not BERTScore-validated"]}
    (args.out / "report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    (args.out / "model.json").write_text(json.dumps(model, ensure_ascii=False, indent=2), encoding="utf-8")
    (args.out / "val_candidate.json").write_text(json.dumps(improved, ensure_ascii=False), encoding="utf-8")
    (args.out / "features.json").write_text(json.dumps(rows, ensure_ascii=False), encoding="utf-8")
    if args.test_pred:
        if not pass_gate:
            print("Export refused: frozen rule did not improve scene-val class-aware proxy", flush=True)
            return
        test = json.loads(args.test_pred.read_text(encoding="utf-8"))
        skipped = []
        for key, objects in test.items():
            if "/IR/" not in key:
                continue
            image = cv2.imread(str(args.test_dir / key.removeprefix("test/")))
            if image is None:
                raise FileNotFoundError(key)
            features = extract(image, objects, args.direction)
            if features is None:
                skipped.append(key)
            test[key] = classify(objects, features, model, reason)
        (args.out / "candidate_submission.json").write_text(json.dumps(test, ensure_ascii=False), encoding="utf-8")
        (args.out / "test_skipped_unknown_palette.json").write_text(json.dumps(skipped, indent=2), encoding="utf-8")
    print(json.dumps({"export_gate_passed": pass_gate, "model": model,
                      "baseline_proxy_macro3": proxy_macro_three(baseline_score),
                      "candidate_proxy_macro3": proxy_macro_three(candidate_score)}, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
