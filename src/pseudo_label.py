"""Pick self-training positives from unlabelled images with a precision-calibrated threshold.

The threshold comes from the supplying model's own out-of-fold scores, so the
cut is set on real labels and never on the predictions it is about to make.
No ground truth for the unlabelled images is read or required.
"""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import torch
from defect_linear_probe import read, rectify, write
from eo_cnn_probe import crop_size_for, normalized, panel_logits


def threshold_for_precision(scores, labels, target):
    """Largest cut whose out-of-fold precision still reaches the target.

    Candidates are selected later with `score >= cut`, so the precision is only
    measured at tie-group boundaries: cutting inside a group of equal scores
    would admit more rows than the measurement covered.
    """
    s = np.asarray(scores, float)
    order = np.argsort(-s)
    s, y = s[order], np.asarray(labels, int)[order]
    precision = np.cumsum(y)/np.arange(1, len(y)+1)
    boundary = np.flatnonzero(np.r_[s[:-1] != s[1:], True])
    reached = boundary[precision[boundary] >= target]
    if not len(reached):
        raise ValueError(f'No cut reaches precision {target}')
    k = int(reached.max())+1
    return float(s[k-1]), k, float(precision[k-1]), int(y[:k].sum())


def load_model(path, weights_only=True):
    from torchvision.models import mobilenet_v3_small
    saved = torch.load(path, map_location='cpu', weights_only=weights_only)
    model = mobilenet_v3_small(weights=None)
    model.classifier[-1] = torch.nn.Linear(model.classifier[-1].in_features, 1)
    model.load_state_dict(saved['state_dict'])
    return model.cuda().eval(), saved


def score_candidates(model, candidates, image_dir, crop_size, batch_size, view_mode, pooling):
    keys, scores = [], []
    batch_crops, batch_keys = [], []

    def flush():
        if not batch_crops:
            return
        x = torch.from_numpy(np.stack(batch_crops))
        with torch.no_grad(), torch.autocast('cuda', dtype=torch.bfloat16):
            logits = panel_logits(model, normalized(x), view_mode, pooling)
        scores.extend(torch.sigmoid(logits.float()).cpu().numpy().ravel().tolist())
        keys.extend(batch_keys)
        batch_crops.clear(); batch_keys.clear()

    for n, key in enumerate(sorted(candidates)):
        objects = candidates[key]
        if not objects:
            continue
        image = cv2.imread(str(image_dir/f'{Path(key).stem}.jpg'))
        if image is None:
            raise FileNotFoundError(image_dir/f'{Path(key).stem}.jpg')
        for index, obj in enumerate(objects):
            batch_crops.append(rectify(image, obj['points'], size=crop_size)[:, :, ::-1].transpose(2, 0, 1))
            batch_keys.append((key, index))
            if len(batch_crops) == batch_size:
                flush()
        if (n+1) % 100 == 0 or n+1 == len(candidates):
            print('scored', n+1, '/', len(candidates), flush=True)
    flush()
    return keys, np.asarray(scores, float)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--model', type=Path, required=True, help='model.pt from eo_cnn_probe')
    parser.add_argument('--oof', type=Path, required=True, help='oof_scores.npz of the same model')
    parser.add_argument('--candidates', type=Path, required=True, help='unlabelled candidate quads')
    parser.add_argument('--image-dir', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--target-precision', type=float, default=.95)
    parser.add_argument('--batch-size', type=int, default=256)
    parser.add_argument('--view-mode', default='full')
    parser.add_argument('--pooling', default='max')
    parser.add_argument('--max-positives', type=int, default=0, help='0 = no cap')
    args = parser.parse_args()
    if not 0 < args.target_precision <= 1:
        parser.error('Target precision must be in (0, 1]')
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA required; no CPU fallback')
    args.out.mkdir(parents=True, exist_ok=True)
    cv2.setNumThreads(1)

    oof = np.load(args.oof, allow_pickle=True)
    cut, k, precision, true_positives = threshold_for_precision(oof['scores'], oof['labels'], args.target_precision)
    print(f'calibration: cut={cut:.6f} k={k} oof_precision={precision:.4f} real_positives_kept={true_positives}', flush=True)

    model, saved = load_model(args.model)
    candidates = read(args.candidates)
    keys, scores = score_candidates(model, candidates, args.image_dir, crop_size_for(args.view_mode),
                                    args.batch_size, args.view_mode, args.pooling)
    chosen = np.flatnonzero(scores >= cut)
    if args.max_positives and len(chosen) > args.max_positives:
        chosen = chosen[np.argsort(-scores[chosen])[:args.max_positives]]
    picked = {}
    for i in chosen:
        key, index = keys[i]
        picked.setdefault(key, []).append({'points': candidates[key][index]['points'],
                                           'score': float(scores[i])})
    write(args.out/'pseudo_positives.json', picked)
    report = {'model': str(args.model), 'oof': str(args.oof), 'candidates': str(args.candidates),
              'target_precision': args.target_precision, 'cut': cut,
              'calibration': {'k': k, 'oof_precision': precision, 'real_positives_kept': true_positives,
                              'oof_n': int(len(oof['scores'])), 'oof_positives': int(np.sum(oof['labels']))},
              'scored_candidates': int(len(scores)), 'selected': int(len(chosen)),
              'selected_images': len(picked),
              'selected_rate': float(len(chosen)/max(len(scores), 1)),
              'score_quantiles': {q: float(np.quantile(scores, q)) for q in (.5, .9, .99, .999)},
              'model_threshold': float(saved.get('threshold', float('nan')))}
    write(args.out/'pseudo_report.json', report)
    print(json.dumps(report, ensure_ascii=False, indent=2), flush=True)


if __name__ == '__main__':
    main()
