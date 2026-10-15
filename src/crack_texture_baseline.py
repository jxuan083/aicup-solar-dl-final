"""Exploratory EO crack classification on annotated panel crops.

The crop is supplied by the ground-truth panel polygon, so this measures a
classification ceiling only; it is not end-to-end defect localization.
"""
import argparse
from collections import Counter
import json
from pathlib import Path
import random

import cv2
import numpy as np


def rectified_patch(image, points, size=32):
    points = np.asarray(points, dtype=np.float32)
    rect = cv2.minAreaRect(points)
    corners = cv2.boxPoints(rect)
    center = corners.mean(axis=0)
    angles = np.arctan2(corners[:, 1]-center[1], corners[:, 0]-center[0])
    corners = corners[np.argsort(angles)]
    start = int(np.argmin(corners.sum(axis=1)))
    corners = np.roll(corners, -start, axis=0)
    target = np.array([[0, 0], [size-1, 0], [size-1, size-1], [0, size-1]], dtype=np.float32)
    transform = cv2.getPerspectiveTransform(corners, target)
    patch = cv2.warpPerspective(image, transform, (size, size), flags=cv2.INTER_LINEAR,
                                borderMode=cv2.BORDER_REFLECT_101)
    mask = np.zeros(image.shape[:2], np.uint8)
    cv2.fillPoly(mask, [np.rint(points).astype(np.int32)], 255)
    mask = cv2.warpPerspective(mask, transform, (size, size), flags=cv2.INTER_NEAREST)
    mask = cv2.erode(mask, np.ones((3, 3), np.uint8))
    return patch, mask > 0


def describe(image, points):
    patch, mask = rectified_patch(image, points)
    if np.count_nonzero(mask) < 80:
        return None
    gray = cv2.cvtColor(patch, cv2.COLOR_BGR2GRAY)
    hog = cv2.HOGDescriptor((32, 32), (16, 16), (8, 8), (8, 8), 9)
    descriptor = hog.compute(gray).reshape(-1)
    values = gray[mask].astype(np.float32)
    hist = cv2.calcHist([gray], [0], (mask.astype(np.uint8)*255), [16], [0, 256]).reshape(-1)
    hist /= max(hist.sum(), 1)
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    mag, angle = cv2.cartToPolar(gx, gy, angleInDegrees=True)
    angles = angle[mask] % 180
    magnitudes = mag[mask]
    orient = np.histogram(angles, bins=9, range=(0, 180), weights=magnitudes)[0].astype(np.float32)
    orient /= max(float(orient.sum()), 1e-6)
    stats = np.array([np.mean(values), np.std(values), *np.percentile(values, [10, 25, 50, 75, 90]),
                      np.mean(magnitudes), np.std(magnitudes),
                      float(np.mean(cv2.Laplacian(gray, cv2.CV_32F)[mask]**2))], dtype=np.float32)
    return np.concatenate([descriptor, hist.astype(np.float32), orient, stats])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--train-dir', type=Path, required=True)
    parser.add_argument('--split-file', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--negative-ratio', type=int, default=5)
    args = parser.parse_args()
    cv2.setNumThreads(1)
    split = json.loads(args.split_file.read_text(encoding='utf-8-sig'))
    rows, skipped = [], 0
    for file_id, partition in split['split'].items():
        annotation_path = args.train_dir/'EO/label'/f'{file_id}.json'
        image_path = args.train_dir/'EO/image'/f'{file_id}.jpg'
        # Supports a compact scene-only data bundle. Missing-image scenes are
        # skipped symmetrically, while every loaded label is still evaluated.
        if not image_path.is_file():
            continue
        annotation = json.loads(annotation_path.read_text(encoding='utf-8-sig'))
        image = cv2.imread(str(image_path))
        if image is None:
            raise FileNotFoundError(image_path)
        for index, shape in enumerate(annotation['shapes']):
            feature = describe(image, shape['points'])
            if feature is None:
                skipped += 1
                continue
            rows.append({'file': file_id, 'group': str(split['groups'][file_id]),
                         'partition': partition, 'label': int(shape['label'] == 'crack'),
                         'instance': index, 'feature': feature})
        if len(rows) and len(rows) % 5000 < len(annotation['shapes']):
            print(f"features={len(rows)}", flush=True)
    train = [r for r in rows if r['partition'] == 'train']
    val = [r for r in rows if r['partition'] == 'val']
    positives = [r for r in train if r['label']]
    negatives = [r for r in train if not r['label']]
    if not positives or not negatives:
        raise ValueError('Train split needs both crack and normal panels')
    rng = random.Random(20261015)
    negatives = rng.sample(negatives, min(len(negatives), args.negative_ratio*len(positives)))
    fitted = positives + negatives
    x_train = np.stack([r['feature'] for r in fitted]).astype(np.float32)
    y_train = np.asarray([r['label'] for r in fitted], dtype=np.int32)
    mean = x_train.mean(axis=0)
    scale = x_train.std(axis=0)
    scale[scale < 1e-5] = 1
    x_train = np.clip((x_train-mean)/scale, -8, 8)
    x_val = np.stack([r['feature'] for r in val]).astype(np.float32)
    x_val = np.clip((x_val-mean)/scale, -8, 8)
    model = cv2.ml.SVM_create()
    model.setType(cv2.ml.SVM_C_SVC)
    model.setKernel(cv2.ml.SVM_LINEAR)
    model.setC(0.1)
    model.setClassWeights(np.array([[1.0], [float(args.negative_ratio)]], dtype=np.float32))
    model.train(x_train, cv2.ml.ROW_SAMPLE, y_train)
    _, train_pred = model.predict(x_train)
    _, val_pred = model.predict(x_val)
    _, train_margin = model.predict(x_train, flags=cv2.ml.STAT_MODEL_RAW_OUTPUT)
    _, val_margin = model.predict(x_val, flags=cv2.ml.STAT_MODEL_RAW_OUTPUT)

    def score(records, predicted, margin):
        y = np.asarray([r['label'] for r in records], dtype=bool)
        p = predicted.reshape(-1).astype(bool)
        tp, fp = int(np.sum(y & p)), int(np.sum(~y & p))
        fn, tn = int(np.sum(y & ~p)), int(np.sum(~y & ~p))
        return {'tp': tp, 'fp': fp, 'fn': fn, 'tn': tn,
                'precision': tp/(tp+fp) if tp+fp else 0,
                'recall': tp/(tp+fn) if tp+fn else 0,
                'f1': 2*tp/(2*tp+fp+fn) if 2*tp+fp+fn else 0,
                'positive_panels': int(y.sum()), 'panels': len(y),
                'groups': len({r['group'] for r in records}),
                'per_scene': {g: {'panels': sum(r['group']==g for r in records),
                                  'cracks': sum(r['group']==g and r['label'] for r in records),
                                  'predicted_cracks': sum(r['group']==g and bool(predicted[i]) for i,r in enumerate(records))}
                              for g in sorted({r['group'] for r in records})}}
    report = {'scope': 'EO crack vs normal panel classification from GT panel polygons; not automatic localization or official TIoU',
              'features': 'rectified 32x32 HOG + grayscale histogram + gradient orientation + intensity/texture statistics',
              'classifier': {'opencv': cv2.__version__, 'type': 'linear SVM', 'C': .1,
                             'negative_ratio': args.negative_ratio, 'seed': 20261015,
                             'train_normals_sampled': len(negatives), 'train_cracks': len(positives),
                             'threshold': 'OpenCV signed decision margin at zero'},
              'train': score(fitted, train_pred, train_margin),
              'held_out_scene_val': score(val, val_pred, val_margin),
              'included_scene_groups': sorted({r['group'] for r in rows}),
              'included_images': len({r['file'] for r in rows}),
              'skipped_small_polygons': skipped,
              'warnings': ['GT panel polygons provide oracle crops; localization errors are excluded.',
                           'Validation has only a few crack instances/scenes; exploratory result, not a reliable generalization estimate.',
                           'Training scores are in-sample and are not model quality estimates.']}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding='utf-8')
    print(json.dumps(report['held_out_scene_val'], ensure_ascii=False), flush=True)


if __name__ == '__main__':
    main()
