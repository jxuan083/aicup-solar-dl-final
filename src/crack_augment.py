"""Crack classifier with defect-copy-paste / augmentation (H100 only).

The frozen-feature linear probe trains on the ~352 real crack GT modules with NO
augmentation. This script enriches the crack-positive set three ways, re-extracts
C-RADIO features for the new crops, and trains the head on the enriched positives:
  1. geometric+photometric augmentation of each real crack crop (per-crop copy of
     "paste the crack module in a varied view"),
  2. copy-paste: alpha-blend a real crack's dark-line residual onto normal panel
     crops, giving new positives with varied panel backgrounds + real crack texture.
Negatives (normal panels) are unchanged. Output is a runner-compatible applied/scores.npz
on the fold's validation candidates. No validation GT informs training.
"""
import argparse
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from vfm_panel_probe import Encoder, feature_config, fit, predict, features_for_objects
from defect_linear_probe import read, rectify, validate_split, validate_candidates


def crop_of(image, points, size):
    return rectify(image, points, size=size)[:, :, ::-1].transpose(2, 0, 1)  # CHW RGB


def geo_photo_aug(chw, rng):
    """One random geometric + photometric variant of a CHW uint8 crop (shape preserved)."""
    c, h0, w0 = chw.shape
    img = chw.transpose(1, 2, 0).astype(np.float32)  # HWC
    if rng.random() < .5: img = img[:, ::-1]
    if rng.random() < .5: img = img[::-1, :]
    k = int(rng.integers(0, 4))
    if k: img = np.rot90(img, k)  # 90/270 swaps H/W; resize back below
    if img.shape[:2] != (h0, w0):
        img = cv2.resize(img, (w0, h0), interpolation=cv2.INTER_LINEAR)
    # brightness / contrast / gamma
    img = img * rng.uniform(.8, 1.2) + rng.uniform(-18, 18)
    img = np.clip(img, 0, 255)
    g = rng.uniform(.8, 1.25)
    img = 255.0 * (img / 255.0) ** g
    return np.ascontiguousarray(np.clip(img, 0, 255).astype(np.uint8).transpose(2, 0, 1))


def defect_residual(defect_chw, modality):
    """Residual alpha mask [H,W] 0..1. crack=dark lines (black-hat); hotspot=bright blob (top-hat)."""
    gray = cv2.cvtColor(defect_chw.transpose(1, 2, 0), cv2.COLOR_RGB2GRAY)
    op = cv2.MORPH_TOPHAT if modality == 'IR' else cv2.MORPH_BLACKHAT
    ksize = (25, 25) if modality == 'IR' else (9, 9)  # hotspot blobs are larger than crack lines
    r = cv2.morphologyEx(gray, op, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, ksize))
    m = r.astype(np.float32)
    m = m / (m.max() + 1e-6)
    return np.clip((m - .25) / .5, 0, 1)  # keep only the strong response


def copy_paste(normal_chw, defect_chw, rng, modality):
    """Blend a defect's residual onto a normal panel crop. crack darkens; hotspot brightens."""
    a = defect_residual(defect_chw, modality)
    if rng.random() < .5: a = a[:, ::-1]
    if rng.random() < .5: a = a[::-1, :]
    out = normal_chw.astype(np.float32)
    strength = rng.uniform(.5, 1.0)
    for c in range(3):
        if modality == 'IR':
            out[c] = out[c] + a * strength * (255.0 - out[c])  # brighten toward white (hot)
        else:
            out[c] = out[c] * (1 - a * strength)  # darken along the crack line
    return np.clip(out, 0, 255).astype(np.uint8)


def real_paste(normal_chw, defect_chw, modality, rng):
    """Poisson-blend a real defect's region onto a normal panel crop (seamless, real texture).

    Unlike copy_paste (crude darkening), this transfers the actual defect pixels within its
    residual mask onto a different background panel via cv2.seamlessClone. Returns CHW uint8;
    falls back to the normal crop if the mask is empty or the blend fails.
    """
    normal = np.ascontiguousarray(normal_chw.transpose(1, 2, 0))  # HWC RGB uint8
    defect = np.ascontiguousarray(defect_chw.transpose(1, 2, 0))
    a = defect_residual(defect_chw, modality)                      # [H,W] 0..1
    if rng.random() < .5: a = a[:, ::-1]
    if rng.random() < .5: a = a[::-1, :]
    mask = (a > 0.10).astype(np.uint8) * 255
    ys, xs = np.where(mask > 0)
    if len(xs) < 8:
        return normal_chw
    # seamlessClone needs the mask bbox strictly inside the image; inset the center/mask.
    h, w = mask.shape
    m = np.zeros_like(mask); m[1:h-1, 1:w-1] = mask[1:h-1, 1:w-1]
    ys, xs = np.where(m > 0)
    if len(xs) < 8:
        return normal_chw
    center = (int(xs.mean()), int(ys.mean()))
    try:
        out = cv2.seamlessClone(defect, normal, m, center, cv2.NORMAL_CLONE)
    except cv2.error:
        return normal_chw
    return np.ascontiguousarray(out.transpose(2, 0, 1))


def collect_crops(objects_by_image, image_dir, size, want):
    crops, src = [], []
    for f in sorted(objects_by_image):
        img = cv2.imread(str(image_dir / f'{f}.jpg'))
        if img is None:
            raise FileNotFoundError(image_dir / f'{f}.jpg')
        for o in objects_by_image[f]:
            if o['label'] in want:
                crops.append(crop_of(img, np.asarray(o['points'], np.float32), size))
                src.append(f)
    return crops, src


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--modality', default='EO')
    ap.add_argument('--candidates', type=Path, required=True)
    ap.add_argument('--split', type=Path, required=True)
    ap.add_argument('--train-dir', type=Path, required=True)
    ap.add_argument('--out', type=Path, required=True)
    ap.add_argument('--input-size', default='224x384')
    ap.add_argument('--aug-per-crack', type=int, default=8, help='geometric/photometric variants per real crack')
    ap.add_argument('--paste-count', type=int, default=1500, help='copy-paste positives')
    ap.add_argument('--epochs', type=int, default=6)
    ap.add_argument('--steps-per-epoch', type=int, default=150)
    ap.add_argument('--batch-size', type=int, default=128)
    ap.add_argument('--positive-sampling', type=float, default=.5)
    ap.add_argument('--feature-batch-size', type=int, default=64)
    ap.add_argument('--feature-cache', type=Path)
    ap.add_argument('--seed', type=int, default=0)
    args = ap.parse_args()
    w, h = map(int, args.input_size.lower().split('x')); size = (w, h)
    defect = {'EO': 'crack', 'IR': 'hotspot'}[args.modality]
    rng = np.random.default_rng(args.seed)
    args.out.mkdir(parents=True, exist_ok=True)

    split = read(args.split); train_ids, val_ids = validate_split(split)
    source = args.train_dir / args.modality
    train_objects = {f: read(source / 'label' / f'{f}.json')['shapes'] for f in train_ids}
    enc = Encoder(feature_config('c-radio-v4-h', size), args.feature_batch_size)

    # Base features over all real train GT modules (positives = defect, negatives = solar_panel).
    base, rows = features_for_objects(enc, train_objects, source / 'image', args.out / 'train_features.npy',
                                      args.modality, args.feature_cache)
    base = np.asarray(base)
    y = np.asarray([int(train_objects[f][i]['label'] == defect) for f, i in rows])
    print(f'base modules {len(y)}  real {defect} positives {int(y.sum())}', flush=True)

    # Real defect crops and normal crops for augmentation.
    defect_crops, _ = collect_crops(train_objects, source / 'image', size, {defect})
    normal_crops, _ = collect_crops(train_objects, source / 'image', size, {'solar_panel'})
    print(f'collected {len(defect_crops)} {defect} crops, {len(normal_crops)} normal crops', flush=True)

    aug_crops = []
    for c in defect_crops:
        for _ in range(args.aug_per_crack):
            aug_crops.append(geo_photo_aug(c, rng))
    for _ in range(args.paste_count):
        n = normal_crops[rng.integers(len(normal_crops))]
        cr = defect_crops[rng.integers(len(defect_crops))]
        aug_crops.append(copy_paste(n, cr, rng, args.modality))
    print(f'augmented positives: {len(aug_crops)}  ({len(defect_crops)*args.aug_per_crack} aug + {args.paste_count} paste)', flush=True)

    if aug_crops:
        t0 = time.time()
        aug_feats = np.asarray(enc.encode(aug_crops))
        print(f'encoded augmented positives in {time.time()-t0:.0f}s', flush=True)
        train_x = np.concatenate([base, aug_feats])
        train_y = np.concatenate([y, np.ones(len(aug_feats), dtype=y.dtype)])
    else:
        train_x, train_y = base, y  # baseline: plain single head, no augmentation
        print('no augmentation: plain baseline head', flush=True)
    head, _ = fit(train_x, train_y, np.arange(len(train_y)), args, 'final')

    # Apply to validation candidates. Candidate keys are full paths; re-key to stem for image lookup.
    raw_candidates = read(args.candidates); validate_candidates(raw_candidates, val_ids, args.modality)
    candidates = {Path(k).stem: v for k, v in raw_candidates.items()}
    val_feats, val_rows = features_for_objects(enc, candidates, source / 'image', args.out / 'val_features.npy',
                                               args.modality, args.feature_cache)
    scores = predict(head, np.asarray(val_feats))
    file_ids = np.asarray([Path(f).stem for f, _ in val_rows])
    indices = np.asarray([i for _, i in val_rows], dtype=np.int64)
    (args.out / 'applied').mkdir(exist_ok=True)
    np.savez_compressed(args.out / 'applied/scores.npz', scores=scores, file_ids=file_ids, indices=indices)
    (args.out / 'candidates_valid.json').write_text(json.dumps(candidates))
    print('DONE', len(scores), flush=True)


if __name__ == '__main__':
    main()


def scale_polygon(points, factor, width, height):
    """The same polygon grown about its centroid by `factor`, clipped to the frame.

    Hotspot GT comes at two annotation scales -- 190 train images annotate a single module
    (median 1.6k px) and 222 annotate a whole region (median 24k px) -- and the validation
    split holds 137 of the former against 7 of the latter. A ranker trained only on the
    polygons as drawn therefore never learns that a multi-module region containing a
    hotspot is also a positive, which is what the test candidates offer it.

    Note that `rectify` warps any box to the model's fixed input size, so this is not a
    scale augmentation: it changes how much surrounding panel the crop contains.
    """
    pts = np.asarray(points, np.float32)
    centre = pts.mean(axis=0)
    out = (pts - centre) * float(factor) + centre
    out[:, 0] = np.clip(out[:, 0], 0, width - 1)
    out[:, 1] = np.clip(out[:, 1], 0, height - 1)
    return out
