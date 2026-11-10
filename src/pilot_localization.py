"""Scene-grouped EO/IR panel-localization transfer learning; no test data used.

Validation examples span held-out scene groups. Last epoch is predeclared;
results are diagnostic, not an unbiased final estimate or official score.
"""
import argparse
from collections import defaultdict
import hashlib
import importlib.metadata
import json
from pathlib import Path
import random
import shutil
import time

from panel_labels import panel_shapes


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def localization_shapes(shapes, include_defects=True):
    """Include whole-panel defect polygons for single-class localization.

    Keep the historical normal-only path explicit for paired ablations.
    """
    if not include_defects:
        return panel_shapes(shapes)
    allowed = {"solar_panel", "hotspot", "crack"}
    if any(shape.get("label") not in allowed for shape in shapes):
        raise ValueError("Unexpected non-panel annotation")
    return list(shapes)


def sample_scenes(split, partition, count, seed):
    groups = defaultdict(list)
    for file_id, side in sorted(split["split"].items()):
        if side == partition:
            groups[split["groups"][file_id]].append(file_id)
    rng = random.Random(seed)
    group_ids = sorted(groups)
    rng.shuffle(group_ids)
    for ids in groups.values():
        rng.shuffle(ids)
    result = []
    while len(result) < count:
        changed = False
        for group in group_ids:
            if groups[group] and len(result) < count:
                result.append(groups[group].pop())
                changed = True
        if not changed:
            raise ValueError("Insufficient images for pilot")
    return result


def normalize_polygon(points, width, height):
    """Tolerate floating-point boundary noise, while rejecting real overruns."""
    import numpy as np
    points = np.asarray(points, dtype=float)
    bounds = np.asarray([width, height], dtype=float)
    if (not np.isfinite(points).all() or (points < -1e-9).any()
            or (points > bounds + 1e-9).any()):
        raise ValueError("Invalid GT polygon bounds")
    return np.clip(points, 0, bounds) / bounds


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--split", type=Path, default=Path("data/split.json"))
    parser.add_argument("--modality", choices=("EO", "IR"), default="IR")
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--batch", type=int, default=4)
    parser.add_argument("--gpu-check", action="store_true")
    parser.add_argument("--train-count", type=int, default=30)
    parser.add_argument("--val-count", type=int, default=20)
    parser.add_argument("--epochs", type=int, default=5)
    label_options = parser.add_mutually_exclusive_group()
    label_options.add_argument("--include-defects", dest="include_defects", action="store_true", default=True,
                               help="Collapse all whole-panel classes (default)")
    label_options.add_argument("--normal-only", dest="include_defects", action="store_false",
                               help="Explicit ablation: exclude defective panels from training targets")
    parser.add_argument("--eval-only", action="store_true")
    parser.add_argument("--reuse-pretrained-eval", action="store_true",
                        help="Recover interrupted final evaluation using a matching saved baseline report")
    parser.add_argument("--eval-weight", type=Path)
    parser.add_argument("--source-checkpoint", type=Path)
    args = parser.parse_args()
    if args.eval_only and args.eval_weight is None:
        parser.error("--eval-only requires a frozen --eval-weight")
    if args.reuse_pretrained_eval and not args.eval_only:
        parser.error("--reuse-pretrained-eval requires --eval-only")
    args.out = args.out.resolve()
    args.out.mkdir(parents=True, exist_ok=True)
    import torch
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable; do not silently fall back to CPU")
    torch.set_num_threads(4)
    started = time.perf_counter()
    a = torch.ones((256, 256), device="cuda")
    assert float((a @ a)[0, 0]) == 256
    torch.cuda.synchronize()
    free, total = torch.cuda.mem_get_info()
    gpu = {"torch": torch.__version__, "cuda": torch.version.cuda,
           "gpu": torch.cuda.get_device_name(0), "capability": torch.cuda.get_device_capability(0),
           "free_MiB": free / 2**20, "total_MiB": total / 2**20,
           "smoke_seconds": time.perf_counter()-started}
    (args.out / "gpu-check.json").write_text(json.dumps(gpu, indent=2), encoding="utf-8")
    print(json.dumps(gpu), flush=True)
    if args.gpu_check:
        return
    if free < 5 * 2**30:
        raise RuntimeError("Less than 5 GiB free GPU memory; defer pilot")
    import cv2
    import numpy as np
    import os
    config = Path(os.environ.get("YOLO_CONFIG_DIR", ".yolo-config")) / "Ultralytics"
    config.mkdir(parents=True, exist_ok=True)
    from ultralytics import YOLO, settings
    from evaluate import evaluate
    from mask_baseline import FG_THR, fit_quad, predict_image
    cv2.setNumThreads(1)
    settings.update({k: False for k in ("sync", "wandb", "mlflow") if k in settings})
    source = Path("9_16_train_set/train") / args.modality
    split = read(args.split)
    train_ids = sample_scenes(split, "train", args.train_count, 20261012)
    val_ids = sample_scenes(split, "val", args.val_count, 20261013)
    assert not set(train_ids) & set(val_ids)
    assert not {split["groups"][i] for i in train_ids} & {split["groups"][i] for i in val_ids}
    checkpoint = (args.source_checkpoint.resolve() if args.source_checkpoint is not None
                  else args.out / "models/YOLOv8n_pv_module_thermo.pt")
    if not checkpoint.is_file():
        raise FileNotFoundError(checkpoint)
    manifest = {"scope": f"{args.modality} scene-grouped training; no test; all panel classes collapsed",
                "sampling": "seeded scene-round-robin, not IID random sample",
                "train_ids": train_ids, "val_ids": val_ids,
                "train_scenes": len({split["groups"][i] for i in train_ids}),
                "val_scenes": len({split["groups"][i] for i in val_ids}),
                "split_sha256": hashlib.sha256(args.split.read_bytes()).hexdigest(),
                "source_checkpoint_sha256": hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
                "source": "https://imr.ciirc.cvut.cz/uploads/Datasets/PV_YOLOv8_models.zip",
                "epochs": args.epochs, "imgsz": args.imgsz, "batch": args.batch,
                "label_policy": "all panel classes collapsed" if args.include_defects else "historical normal-only",
                "evaluation_only": args.eval_only,
                "inference_conf": .25, "nms_iou": .7, "epoch_selection": "last, predeclared",
                "warnings": [f"{len(val_ids)} validation images; this does not establish official score or untouched final test performance",
                             "Existing validation has been inspected historically",
                             "External source training-data overlap with organizer data not verified"]}
    dataset = args.out / "dataset"
    gt = {}
    for side, ids in (("train", train_ids), ("val", val_ids)):
        images, labels = dataset / "images" / side, dataset / "labels" / side
        images.mkdir(parents=True, exist_ok=True)
        labels.mkdir(parents=True, exist_ok=True)
        for file_id in ids:
            image_path = source / "image" / f"{file_id}.jpg"
            annotation = read(source / "label" / f"{file_id}.json")
            image = cv2.imread(str(image_path))
            if image is None:
                raise FileNotFoundError(image_path)
            height, width = image.shape[:2]
            shutil.copy2(image_path, images / image_path.name)
            lines = []
            for shape in localization_shapes(annotation["shapes"], args.include_defects):
                points = normalize_polygon(shape["points"], width, height)
                lines.append("0 " + " ".join(f"{v:.8f}" for v in points.ravel()))
            (labels / f"{file_id}.txt").write_text("\n".join(lines)+"\n", encoding="utf-8")
            if side == "val":
                gt[f"train/{args.modality}/image/{file_id}.jpg"] = [{"label": "solar_panel", "points": s["points"]}
                                                          for s in localization_shapes(annotation["shapes"], args.include_defects)]
    yaml = dataset / "data.yaml"
    yaml.write_text("path: " + json.dumps(dataset.as_posix()) + "\ntrain: images/train\nval: images/val\nnames:\n  0: panel\n", encoding="utf-8")
    if args.reuse_pretrained_eval:
        report = read(args.out / "report.json")
        for key in ("train_ids", "val_ids", "split_sha256", "source_checkpoint_sha256",
                    "imgsz", "label_policy", "inference_conf", "nms_iou"):
            if report["manifest"].get(key) != manifest[key]:
                raise ValueError(f"Saved baseline identity mismatch: {key}")
        if report.get("trained_checkpoint_sha256") != hashlib.sha256(args.eval_weight.read_bytes()).hexdigest():
            raise ValueError("Recovery requires the original trained checkpoint")
        if not {"mask_baseline", "pretrained_native", "pretrained_quad", "pretrained_foreground_quad"} <= set(report["arms"]):
            raise ValueError("Saved pretrained evaluation is incomplete")
        report["recovery"] = {"gpu": gpu, "scope": "Final frozen-model evaluation resumed; no retraining"}
    else:
        (args.out / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
        baseline = {k: predict_image(str(source / "image" / f"{Path(k).stem}.jpg")) for k in gt}
        report = {"metric": f"Approximate geometry-only TIoU; not official score; same {len(gt)} keys in every arm",
                  "manifest": manifest, "gpu": gpu, "versions": {**{p: importlib.metadata.version(p) for p in ("ultralytics", "numpy", "shapely")}, "opencv-python": cv2.__version__},
                  "arms": {"mask_baseline": evaluate(gt, baseline, list(gt))}, "latency_seconds": {}}
        (args.out / "mask_baseline.json").write_text(json.dumps(baseline), encoding="utf-8")

    def save_report():
        (args.out / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")

    def score_model(weight, name):
        start = time.perf_counter()
        model = YOLO(str(weight))
        if model.task != "segment":
            raise RuntimeError("Expected instance segmentation checkpoint")
        arms = {suffix: {} for suffix in ("native", "quad", "foreground_quad")}
        for key in gt:
            image_path = source / "image" / f"{Path(key).stem}.jpg"
            image = cv2.imread(str(image_path))
            result = model.predict(str(image_path), device=0, imgsz=args.imgsz, conf=.25, iou=.7,
                                   max_det=500, retina_masks=True, verbose=False)[0]
            contours = result.masks.xy if result.masks is not None else []
            height, width = image.shape[:2]
            for suffix in arms:
                arms[suffix][key] = []
            for contour in contours:
                contour = np.asarray(contour, dtype=np.float32)
                if len(contour) < 3:
                    continue
                arms["native"][key].append({"label": "solar_panel", "points": contour.tolist()})
                quad = fit_quad(contour) if len(contour) >= 4 else contour
                quad[:, 0] = np.clip(quad[:, 0], 0, width)
                quad[:, 1] = np.clip(quad[:, 1], 0, height)
                arms["quad"][key].append({"label": "solar_panel", "points": quad.tolist()})
                mask = np.zeros((height, width), np.uint8)
                cv2.fillPoly(mask, [np.rint(contour).astype(np.int32)], 1)
                mask &= (image.max(2) > FG_THR).astype(np.uint8)
                components, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
                for component in components:
                    if len(component) >= 4 and cv2.contourArea(component) >= 30:
                        points = fit_quad(component[:, 0, :])
                        points[:, 0] = np.clip(points[:, 0], 0, width)
                        points[:, 1] = np.clip(points[:, 1], 0, height)
                        arms["foreground_quad"][key].append({"label": "solar_panel", "points": points.tolist()})
        for suffix, predictions in arms.items():
            arm = f"{name}_{suffix}"
            report["arms"][arm] = evaluate(gt, predictions, list(gt))
            (args.out / f"{arm}.json").write_text(json.dumps(predictions), encoding="utf-8")
        report["latency_seconds"][name] = time.perf_counter() - start
        print(name, {k: round(v["all"]["micro"]["F1"], 5) for k, v in report["arms"].items()}, flush=True)
        del model
        torch.cuda.empty_cache()
        save_report()

    if not args.reuse_pretrained_eval:
        score_model(checkpoint, "pretrained")
    if args.eval_only:
        report["trained_checkpoint_sha256"] = hashlib.sha256(args.eval_weight.read_bytes()).hexdigest()
        score_model(args.eval_weight, "finetuned_last")
        report["peak_GPU_allocated_MiB"] = torch.cuda.max_memory_allocated()/2**20
        save_report()
        print("Frozen-model evaluation complete; no retraining, test inference or submission", flush=True)
        return
    model = YOLO(str(checkpoint))
    start = time.perf_counter()
    model.train(data=str(yaml), epochs=args.epochs, imgsz=args.imgsz, batch=args.batch, device=0,
                workers=0, cache=False, amp=False, val=False, plots=False, seed=20261012,
                deterministic=True, mosaic=0, close_mosaic=0, patience=0,
                project=str(args.out / "runs"), name=f"{args.modality.lower()}_{args.train_count}_{args.epochs}ep", exist_ok=False)
    report["latency_seconds"]["training"] = time.perf_counter()-start
    last = Path(model.trainer.last)
    report["trained_checkpoint_sha256"] = hashlib.sha256(last.read_bytes()).hexdigest()
    del model
    torch.cuda.empty_cache()
    save_report()
    score_model(last, "finetuned_last")
    report["peak_GPU_allocated_MiB"] = torch.cuda.max_memory_allocated()/2**20
    save_report()
    print("Pilot complete; no test inference or leaderboard submission", flush=True)


if __name__ == "__main__":
    main()
