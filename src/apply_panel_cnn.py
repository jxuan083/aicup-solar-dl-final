"""Apply a frozen panel CNN to automatic polygons without reading GT labels.

The checkpoint's train-OOF threshold is immutable. Validation coverage is
checked against the fixed split; test coverage is checked against image files.
"""
import argparse
from collections import Counter
from pathlib import Path

import numpy as np
from defect_linear_probe import read, sha, validate_candidates, validate_split, write
from eo_cnn_probe import build_crops, predict, crop_size_for


def assign_labels(candidates, rows, scores, modality, threshold, reason):
    """Keep key coverage/order and geometry; discard any incoming class labels."""
    if len(rows) != len(scores):
        raise ValueError('Crop/score alignment mismatch')
    lookup = {Path(key).stem: key for key in candidates}
    if len(lookup) != len(candidates):
        raise ValueError('Ambiguous image IDs')
    expected = {(file_id, i) for file_id, key in lookup.items() for i in range(len(candidates[key]))}
    if len(rows) != len(expected) or set(rows) != expected:
        raise ValueError('Incomplete or duplicate crop rows')
    if not np.isfinite(scores).all():
        raise ValueError('Non-finite classification scores')
    defect = {'EO': 'crack', 'IR': 'hotspot'}[modality]
    by_row = dict(zip(rows, scores))
    output = {key: [] for key in candidates}
    for file_id, key in lookup.items():
        for i, obj in enumerate(candidates[key]):
            label = defect if by_row[file_id, i] >= threshold else 'solar_panel'
            item = {'label': label, 'points': obj['points']}
            if label == defect:
                item['reason'] = reason
            output[key].append(item)
    return output


def main():
    import cv2
    import torch
    from torchvision.models import mobilenet_v3_small
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--modality', choices=['EO', 'IR'], required=True)
    parser.add_argument('--partition', choices=['val', 'test'], default='val')
    parser.add_argument('--weights', type=Path, required=True)
    parser.add_argument('--candidates', type=Path, required=True)
    parser.add_argument('--image-dir', type=Path, required=True)
    parser.add_argument('--split', type=Path, default=Path('data/split.json'))
    parser.add_argument('--templates', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--batch-size', type=int, default=128)
    args = parser.parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA required; no silent CPU fallback')
    torch.set_num_threads(4); cv2.setNumThreads(1)
    candidates = read(args.candidates)
    if args.partition == 'val':
        _, ids = validate_split(read(args.split))
        validate_candidates(candidates, ids, args.modality)
    else:
        expected = {f'test/{args.modality}/image/{p.name}' for p in args.image_dir.glob('*.jpg')}
        if not expected or set(candidates) != expected:
            raise ValueError('Test candidates must cover every image exactly')
    checkpoint = torch.load(args.weights, map_location='cpu', weights_only=True)
    view_mode = checkpoint.get('recipe', {}).get('view_mode', 'full')
    crop_size = crop_size_for(view_mode)
    pooling = checkpoint.get('recipe', {}).get('pooling', 'max')
    if pooling.startswith('max of') or pooling == 'single view':
        pooling = 'max'  # Compatibility with the first global-local recipe.
    threshold = float(checkpoint['threshold'])
    if not np.isfinite(threshold) or not 0 <= threshold <= 1:
        raise ValueError('Invalid checkpoint threshold')
    model = mobilenet_v3_small(weights=None)
    model.classifier[-1] = torch.nn.Linear(model.classifier[-1].in_features, 1)
    model.load_state_dict(checkpoint['state_dict'], strict=True); model.cuda().eval()
    defect = {'EO': 'crack', 'IR': 'hotspot'}[args.modality]
    reason = read(args.templates)['templates'][defect]
    if not isinstance(reason, str) or not reason.strip():
        raise ValueError('Missing frozen train-only reason')
    args.out.mkdir(parents=True, exist_ok=True)
    objects = {Path(k).stem: v for k, v in candidates.items()}
    if any(objects.values()):
        crops, rows = build_crops(objects, args.image_dir, args.out/'crops.npy', size=crop_size)
        scores = predict(model, crops, np.arange(len(rows)), args.batch_size, view_mode, pooling)
    else:
        rows, scores = [], np.asarray([], dtype=float)
    output = assign_labels(candidates, rows, scores, args.modality, threshold, reason)
    write(args.out/f'{args.modality}_predictions.json', output)
    np.savez_compressed(args.out/'scores.npz', scores=scores,
                        file_ids=np.asarray([f for f, _ in rows]), indices=np.asarray([i for _, i in rows]))
    report = {'modality': args.modality, 'partition': args.partition, 'images': len(output),
              'counts': dict(Counter(o['label'] for objects in output.values() for o in objects)),
              'view_mode': view_mode, 'pooling': pooling, 'threshold': threshold, 'threshold_source': 'Frozen train-scene OOF checkpoint; no recalibration',
              'input_sha256': {str(p): sha(p) for p in (args.weights, args.candidates, args.templates)},
              'gpu': torch.cuda.get_device_name(0), 'warnings': ['No GT labels read; incoming candidate labels ignored.',
              'Automatic-crop distribution shift is not corrected by this script.',
              'Raw RGB is preserved; pseudocolor IR robustness is not established.']}
    write(args.out/'inference.json', report)
    print(report, flush=True)


if __name__ == '__main__':
    main()
