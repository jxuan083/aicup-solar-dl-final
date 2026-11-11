"""Whole-image two-class panel segmentation and train-prevalence calibration.

No inner retraining: the legacy train_oof/oof_scores names contain IN-SAMPLE
train-image predictions. They are optimistic diagnostics, never genuine OOF.
"""
import argparse
from collections import Counter
import json
import math
from pathlib import Path
import time

import cv2
import numpy as np
from apply_panel_cnn import assign_labels
from defect_linear_probe import (classification_metrics, read, sha,
                                 validate_candidates, validate_split, write)
from pilot_localization import normalize_polygon

SEED = 20261012
SOURCE = ('In-sample train-image predictions; threshold matches train panel prevalence '
          'at the nearest attainable complete score tie group; NOT OOF; no val/test calibration')
PREDICT = {'conf': .01, 'iou': .7, 'max_det': 1000, 'retina_masks': True,
           'agnostic_nms': False, 'verbose': False}
API_ASSUMPTIONS = [
    'Ultralytics 8.3.230: train(data=..., **options), trainer.last and trainer.amp; not runtime-tested here.',
    'Results.boxes.conf/cls align one-to-one with masks.xy in original-image pixels; guarded at inference.',
    'Training reconstructs a 2-class segmentation head from 1-class PV or COCO weights; class map checked on reload.',
    'Linux target permits dataset image symlinks; filesystem errors propagate without fallback.',
]


def require_cuda():
    import torch
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA required; no CPU fallback')
    torch.set_num_threads(4)
    cv2.setNumThreads(1)


def polygon(points, context):
    from evaluate import to_poly
    points = np.asarray(points, dtype=float)
    if points.ndim != 2 or points.shape[1] != 2 or len(points) < 3 or not np.isfinite(points).all():
        raise ValueError(f'Invalid polygon: {context}')
    poly = to_poly(points)
    if poly.is_empty or not poly.is_valid or poly.area <= 0:
        raise ValueError(f'Empty/degenerate polygon after evaluator repair: {context}')
    return poly


def load_yolo(weights, trained=False):
    from ultralytics import YOLO
    if not Path(weights).is_file():
        raise FileNotFoundError(weights)
    model = YOLO(str(weights))
    if model.task != 'segment':
        raise RuntimeError('Expected an Ultralytics instance segmentation checkpoint')
    if trained and model.names != {0: 'normal_panel', 1: 'defect_panel'}:
        raise RuntimeError(f'Trained class mapping changed: {model.names}')
    return model


def score_objects(model, objects, image_dir, imgsz):
    """Primary=max class-1 confidence with polygon IoU>=.3, else zero.

    Secondary=confidence of the best-overlapping CLASS-1 detection, even below
    .3, else zero. This is post-NMS detection confidence, not an exposed raw
    two-class probability/logit vector. Zero-IoU ties prefer higher confidence.
    """
    rows, scores, secondary, best_ious = [], [], [], []
    for fid in sorted(objects):
        if Path(fid).name != fid or fid in ('.', '..'):
            raise ValueError(f'Unsafe image ID: {fid}')
        path = image_dir / f'{fid}.jpg'
        if not path.is_file():
            raise FileNotFoundError(path)
        polygons = []
        for i, o in enumerate(objects[fid]):
            try:
                polygons.append(polygon(o['points'], f'{fid}:{i}'))
            except ValueError:
                polygons.append(None)  # degenerate panel: score 0, row order kept
        if not polygons:
            continue
        results = model.predict(str(path), device=0, imgsz=imgsz, **PREDICT)
        if len(results) != 1:
            raise RuntimeError(f'Expected one Results object for {fid}')
        result = results[0]
        if result.boxes is None:
            raise RuntimeError('Segmentation Results.boxes is missing')
        boxes = result.boxes
        conf = boxes.conf.detach().cpu().numpy()
        classes = boxes.cls.detach().cpu().numpy()
        if (conf.shape != classes.shape or conf.ndim != 1 or not np.isfinite(conf).all()
                or np.any((conf < 0) | (conf > 1)) or not np.isin(classes, [0, 1]).all()):
            raise RuntimeError('Unexpected YOLO detection confidence/class tensors')
        if len(conf) >= PREDICT['max_det']:
            raise RuntimeError(f'{fid}: max_det=1000 saturated; scores may be truncated')
        contours = result.masks.xy if result.masks is not None else []
        if len(contours) != len(conf):
            raise RuntimeError('Segmentation mask/box alignment mismatch (missing masks)')
        detections = []
        for i in range(len(conf)):
            if classes[i] != 1:
                continue
            try:
                detections.append((polygon(contours[i], f'{fid}:mask:{i}'), float(conf[i])))
            except ValueError:
                continue  # degenerate predicted mask; GT/candidate polygons stay strict
        for i, candidate in enumerate(polygons):
            primary, best_iou, best_conf = 0., 0., 0.
            for detection, confidence in (detections if candidate is not None else []):
                intersection = candidate.intersection(detection).area if candidate.intersects(detection) else 0.
                union = candidate.area + detection.area - intersection
                iou = float(intersection / union) if union else 0.
                if iou >= .3:
                    primary = max(primary, confidence)
                if iou > best_iou or (iou == best_iou and confidence > best_conf):
                    best_iou, best_conf = iou, confidence
            rows.append((fid, i)); scores.append(primary)
            secondary.append(best_conf); best_ious.append(best_iou)
    return (np.asarray(scores, dtype=float), rows, np.asarray(secondary, dtype=float),
            np.asarray(best_ious, dtype=float))


def prevalence_threshold(labels, scores):
    if len(labels) != len(scores) or set(labels.tolist()) != {0, 1}:
        raise ValueError('Calibration requires aligned panels and both training classes')
    if not np.isfinite(scores).all() or np.any((scores < 0) | (scores > 1)):
        raise ValueError('Invalid calibration scores')
    # Zero means no qualifying detection: never label all unmatched panels as defects.
    unique, counts = np.unique(scores[scores > 0], return_counts=True)
    thresholds = np.r_[np.nextafter(1., 2.), unique[::-1]]
    positives = np.r_[0, np.cumsum(counts[::-1])]
    target = int(labels.sum())
    index = int(np.argmin(np.abs(positives - target)))  # ties prefer fewer positives
    threshold = float(thresholds[index])
    return threshold, {'target_positive': target, 'achieved_positive': int(positives[index]),
                       'target_rate': target / len(labels), 'achieved_rate': int(positives[index]) / len(labels),
                       'exact_match': bool(positives[index] == target),
                       'tie_policy': 'Complete ties; nearest count, prefer fewer positives; zero scores excluded'}


def build_dataset(objects, source, out, defect, positive_repeat):
    """Repeat entire positive images, preserving context and every normal panel.

    The auto factor is sqrt(normal_panels/defect_panels), capped at 10; this is
    image oversampling, not a claim of balanced per-instance loss weights.
    """
    counts = Counter(o['label'] for items in objects.values() for o in items)
    if set(counts) != {'solar_panel', defect}:
        raise ValueError(f'Training requires normal and {defect} panels only: {dict(counts)}')
    repeat = positive_repeat or min(10, max(1, math.ceil(math.sqrt(counts['solar_panel'] / counts[defect]))))
    dataset = out / 'dataset'
    if dataset.exists():
        raise FileExistsError(f'Refusing stale/partial YOLO dataset: {dataset}; use a fresh --out')
    images, labels = dataset / 'images/train', dataset / 'labels/train'
    images.mkdir(parents=True); labels.mkdir(parents=True)
    manifest = []
    for fid in sorted(objects):
        if Path(fid).name != fid or fid in ('.', '..'):
            raise ValueError(f'Unsafe image ID: {fid}')
        image_path = (source / 'image' / f'{fid}.jpg').resolve()
        image = cv2.imread(str(image_path))
        if image is None:
            raise FileNotFoundError(image_path)
        height, width = image.shape[:2]
        lines = []
        for i, obj in enumerate(objects[fid]):
            try:
                polygon(obj['points'], f'{fid}:{i}')
            except ValueError:
                continue  # degenerate GT panel cannot form a YOLO segment
            points = normalize_polygon(obj['points'], width, height)
            lines.append(str(int(obj['label'] == defect)) + ' ' + ' '.join(f'{v:.10f}' for v in points.ravel()))
        copies = repeat if any(o['label'] == defect for o in objects[fid]) else 1
        for n in range(copies):
            # Unique names make repeats explicit, independent of loader deduplication.
            name = f'{len(manifest):08d}'
            (images / f'{name}.jpg').symlink_to(image_path)
            (labels / f'{name}.txt').write_text('\n'.join(lines) + '\n', encoding='utf-8')
            manifest.append({'name': name, 'image_id': fid, 'repeat': n})
    yaml = dataset / 'data.yaml'
    # Ultralytics may run a final validator even with val=False. Both paths are
    # TRAIN only: no outer-val labels/images enter training or checkpoint choice.
    yaml.write_text('path: ' + json.dumps(dataset.as_posix()) +
                    '\ntrain: images/train\nval: images/train\nnames:\n  0: normal_panel\n  1: defect_panel\n', encoding='utf-8')
    write(dataset / 'manifest.json', {'images': manifest, 'positive_repeat': repeat,
                                    'original_panel_counts': dict(counts), 'val_is_train': True})
    return yaml, repeat


def save_scores(path, scores, rows, secondary, ious, **extra):
    np.savez_compressed(path, scores=scores, file_ids=np.asarray([f for f, _ in rows], dtype=str),
                        indices=np.asarray([i for _, i in rows], dtype=int),
                        best_overlap_scores=secondary, best_overlap_ious=ious, **extra)


def load_checkpoint(path, modality, smoke):
    import torch
    checkpoint = torch.load(path, map_location='cpu', weights_only=True)
    if checkpoint.get('kind') != 'yolo-defect-v1' or checkpoint.get('modality') != modality:
        raise ValueError('Expected yolo-defect-v1 checkpoint for requested modality')
    if checkpoint['recipe']['smoke_only'] != smoke:
        raise ValueError('Smoke flag must match classifier checkpoint')
    threshold = float(checkpoint['threshold'])
    # nextafter(1,+inf) is the deliberate no-positive threshold, shared with >= assign_labels.
    if not np.isfinite(threshold) or not 0 < threshold <= np.nextafter(1., 2.):
        raise ValueError('Invalid checkpoint threshold')
    weights = Path(checkpoint['weights_path'])
    if not weights.is_absolute():
        weights = path.resolve().parent / weights
    if sha(weights) != checkpoint['weights_sha256']:
        raise ValueError('YOLO weight SHA256 mismatch; missing/moved weights must be restored')
    return checkpoint, load_yolo(weights, trained=True)


def main():
    import torch
    from evaluate import evaluate
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--modality', choices=['EO', 'IR'], required=True)
    parser.add_argument('--weights', type=Path, required=True)
    parser.add_argument('--candidates', type=Path, required=True)
    parser.add_argument('--split', type=Path, default=Path('data/split.json'))
    parser.add_argument('--train-dir', type=Path, default=Path('9_16_train_set/train'))
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--imgsz', type=int, default=1280)
    parser.add_argument('--epochs', type=int, default=60)
    parser.add_argument('--batch', type=int, default=8)
    parser.add_argument('--amp', action='store_true')
    parser.add_argument('--mosaic', type=float, default=0.)
    parser.add_argument('--positive-repeat', type=int, default=0, help='0=auto sqrt imbalance (cap 10); 1=off')
    parser.add_argument('--smoke', action='store_true')
    args = parser.parse_args()
    if min(args.imgsz, args.epochs, args.batch) < 1 or not 0 <= args.mosaic <= 1 or args.positive_repeat < 0:
        parser.error('Positive sizes, 0<=mosaic<=1 and nonnegative positive-repeat required')
    if args.smoke:
        args.epochs = 1
    require_cuda()
    args.out = args.out.resolve()
    args.out.mkdir(parents=True, exist_ok=True)
    state = args.out / 'job-state.json'
    write(state, {'status': 'RUNNING'})
    started = time.perf_counter()
    try:
        split = read(args.split); train_ids, val_ids = validate_split(split)
        candidates = read(args.candidates); validate_candidates(candidates, val_ids, args.modality)
        source = args.train_dir / args.modality
        defect = {'EO': 'crack', 'IR': 'hotspot'}[args.modality]
        objects = {f: read(source / 'label' / f'{f}.json')['shapes'] for f in train_ids}
        model = load_yolo(args.weights)
        previous = sorted((args.out / 'runs').glob('defect*/weights/last.pt'))
        reuse = len(previous) == 1 and (args.out / 'dataset/manifest.json').is_file()
        if reuse:
            repeat = read(args.out / 'dataset/manifest.json')['positive_repeat']
        else:
            yaml, repeat = build_dataset(objects, source, args.out, defect, args.positive_repeat)
        train_options = dict(epochs=args.epochs, imgsz=args.imgsz, batch=args.batch, device=0,
                             workers=0, cache=False, amp=args.amp, val=False, plots=False,
                             seed=SEED, deterministic=True, mosaic=args.mosaic, close_mosaic=0,
                             patience=0, fliplr=.5, flipud=.5,
                             hsv_h=0. if args.modality == 'IR' else .015,
                             hsv_s=0. if args.modality == 'IR' else .7,
                             hsv_v=0. if args.modality == 'IR' else .4,
                             degrees=5., translate=.1, scale=.3, shear=0., perspective=0.,
                             mixup=0., copy_paste=0., single_cls=False, classes=None,
                             resume=False, save=True, fraction=1.)
        recipe = {**train_options, 'positive_repeat': repeat, 'smoke_only': args.smoke,
                  'view_mode': 'whole_image', 'pooling': 'max', 'epoch_selection': 'last, predeclared',
                  'predict': PREDICT, 'match_iou': .3, 'secondary': score_objects.__doc__,
                  'imbalance': 'Repeat positive images; all panel labels retained; no per-class loss reweighting'}
        identity = {'split_sha256': sha(args.split), 'candidates_sha256': sha(args.candidates),
                    'source_sha256': sha(__file__), 'start_weights_sha256': sha(args.weights)}
        recipe['reused_training'] = reuse
        if reuse:
            last = previous[0].resolve()
        else:
            model.train(data=str(yaml), project=str(args.out / 'runs'), name='defect', exist_ok=False, **train_options)
            recipe['effective_amp'] = bool(model.trainer.amp)
            last = Path(model.trainer.last).resolve()
        if not last.is_file():
            raise RuntimeError('Ultralytics trainer.last did not produce last.pt')
        weights_sha = sha(last)
        del model
        torch.cuda.empty_cache()
        model = load_yolo(last, trained=True)
        scores, rows, secondary, ious = score_objects(model, objects, source / 'image', args.imgsz)
        y = np.asarray([int(objects[f][i]['label'] == defect) for f, i in rows], dtype=int)
        groups = np.asarray([str(split['groups'][f]) for f, _ in rows])
        threshold, calibration = prevalence_threshold(y, scores)
        selection = {'threshold': threshold, 'source': SOURCE,
                     'train_oof': classification_metrics(y, scores, threshold, groups), 'folds': [],
                     'fixed_recipe': recipe, 'synthetic_palette_oof': {}, 'calibration': calibration,
                     'is_oof': False}
        write(args.out / 'selection.json', selection)
        save_scores(args.out / 'oof_scores.npz', scores, rows, secondary, ious, labels=y, groups=groups)
        checkpoint = {'kind': 'yolo-defect-v1', 'threshold': threshold, 'modality': args.modality,
                      'weights_path': last.relative_to(args.out).as_posix(), 'weights_sha256': weights_sha,
                      'recipe': recipe, 'identity': identity}
        torch.save(checkpoint, args.out / 'model.pt')
        reloaded, model = load_checkpoint(args.out / 'model.pt', args.modality, args.smoke)
        if reloaded != checkpoint:
            raise RuntimeError('Checkpoint round-trip mismatch')
        # Only after the final model and threshold are frozen: outer-val diagnostics.
        val_objects = {f: read(source / 'label' / f'{f}.json')['shapes'] for f in val_ids}
        if any(o['label'] not in ('solar_panel', defect) for items in val_objects.values() for o in items):
            raise ValueError('Unexpected validation panel labels')
        val_scores, val_rows, _, _ = score_objects(model, val_objects, source / 'image', args.imgsz)
        val_y = np.asarray([int(val_objects[f][i]['label'] == defect) for f, i in val_rows])
        val_groups = np.asarray([str(split['groups'][f]) for f, _ in val_rows])
        auto, auto_rows, auto_secondary, auto_ious = score_objects(
            model, {Path(k).stem: v for k, v in candidates.items()}, source / 'image', args.imgsz)
        reasons = Counter(o.get('reason', '').strip() for items in objects.values() for o in items
                          if o['label'] == defect and o.get('reason', '').strip())
        reason = reasons.most_common(1)[0][0] if reasons else (
            '太陽能板表面有裂痕。' if args.modality == 'EO' else '太陽能板出現局部熱點。')
        predictions = assign_labels(candidates, auto_rows, auto, args.modality, threshold, reason)
        write(args.out / f'{args.modality}_val_predictions.json', predictions)
        np.savez_compressed(args.out / 'val_scores.npz', gt_scores=val_scores, auto_scores=auto,
                            auto_file_ids=np.asarray([f for f, _ in auto_rows], dtype=str),
                            auto_indices=np.asarray([i for _, i in auto_rows], dtype=int),
                            auto_best_overlap_scores=auto_secondary, auto_best_overlap_ious=auto_ious)
        gt = {f'train/{args.modality}/image/{f}.jpg': val_objects[f] for f in val_ids}
        import ultralytics
        write(args.out / 'report.json', {'identity': identity, 'modality': args.modality, 'defect_label': defect,
              'selection': selection, 'gpu': torch.cuda.get_device_name(0), 'torch': str(torch.__version__),
              'ultralytics': ultralytics.__version__, 'trained_checkpoint_sha256': weights_sha,
              'gt_crop_val': classification_metrics(val_y, val_scores, threshold, val_groups),
              'synthetic_palette_gt_crop_val': {}, 'automatic_geometry': evaluate(gt, predictions, list(gt))['all'],
              'n_val_images': len(val_ids), 'n_val_defects': int(val_y.sum()), 'final_history': [],
              'elapsed_seconds': time.perf_counter() - started,
              'unverified_api_assumptions': API_ASSUMPTIONS,
              'warnings': ['train_oof and oof_scores are IN-SAMPLE, optimistic; no OOF retraining.',
                           'Train prevalence is approximated when ties/missing detections prevent exact matching.',
                           'No val-based model/epoch/threshold selection; final validator sees train only.',
                           'Secondary score is best-overlapping class-1 detection confidence, not raw class logits.',
                           'Positive-image oversampling does not balance panel-instance counts.',
                           'Local proxy only, not competition score.']})
        write(state, {'status': 'SUCCEEDED', 'elapsed_seconds': time.perf_counter() - started})
    except Exception as error:
        write(state, {'status': 'FAILED', 'error': str(error)})
        raise


if __name__ == '__main__':
    main()
