"""Apply a pinned C-RADIO LoRA checkpoint; never read ground-truth labels."""
import argparse
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from defect_linear_probe import read, sha, validate_candidates, validate_split, write
from apply_vfm_probe import assign_labels
from vfm_panel_probe import require_cuda
from vfm_lora_probe import crop_cache, load_checkpoint, predict


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--modality', choices=['EO', 'IR'], required=True)
    parser.add_argument('--partition', choices=['val', 'test'], default='val')
    parser.add_argument('--weights', type=Path, required=True)
    parser.add_argument('--candidates', type=Path, required=True)
    parser.add_argument('--image-dir', type=Path, required=True)
    parser.add_argument('--split', type=Path, default=Path('data/split.json'))
    parser.add_argument('--templates', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--batch-size', type=int, default=32)
    parser.add_argument('--feature-cache', type=Path, help='Compatibility only; crops cached in --out')
    parser.add_argument('--smoke', action='store_true')
    args = parser.parse_args()
    if args.batch_size < 1:
        parser.error('Batch size must be positive')
    require_cuda()
    candidates = read(args.candidates)
    if args.partition == 'val':
        _, ids = validate_split(read(args.split))
        validate_candidates(candidates, ids, args.modality)
    else:
        expected = {f'test/{args.modality}/image/{p.name}' for p in args.image_dir.glob('*.jpg')}
        if not expected or set(candidates) != expected:
            raise ValueError('Test candidates must cover every image exactly')
    checkpoint = torch.load(args.weights, map_location='cpu', weights_only=True)
    if checkpoint.get('kind') != 'vfm-lora-v1' or checkpoint.get('modality') != args.modality:
        raise ValueError('Expected a vfm-lora-v1 checkpoint for the requested modality')
    if checkpoint['recipe']['smoke_only'] != args.smoke:
        raise ValueError('Smoke flag must match the classifier checkpoint')
    threshold = float(checkpoint['threshold'])
    if not np.isfinite(threshold) or not 0 <= threshold <= 1:
        raise ValueError('Invalid checkpoint threshold')
    defect = {'EO': 'crack', 'IR': 'hotspot'}[args.modality]
    reason = read(args.templates)['templates'][defect]
    if not isinstance(reason, str) or not reason.strip():
        raise ValueError('Missing frozen train-only reason')
    model = load_checkpoint(checkpoint)
    args.out.mkdir(parents=True, exist_ok=True)
    crops, rows = crop_cache({Path(k).stem: v for k, v in candidates.items()}, args.image_dir,
                             args.out/'crops.npy', tuple(checkpoint['feature_config']['input_size']))
    scores = predict(model, crops, np.arange(len(rows)), args.batch_size)
    output = assign_labels(candidates, rows, scores, args.modality, threshold, reason)
    write(args.out/f'{args.modality}_predictions.json', output)
    np.savez_compressed(args.out/'scores.npz', scores=scores,
                        file_ids=np.asarray([f for f, _ in rows]), indices=np.asarray([i for _, i in rows]))
    report = {'modality': args.modality, 'partition': args.partition, 'images': len(output),
              'counts': dict(Counter(o['label'] for objects in output.values() for o in objects)),
              'view_mode': checkpoint['recipe']['view_mode'], 'pooling': checkpoint['recipe']['pooling'],
              'threshold': threshold,
              'threshold_source': ('Frozen train-scene OOF checkpoint; no recalibration' if checkpoint['recipe']['oof_folds']
                                   else 'Frozen TRAIN IN-SAMPLE prevalence-quantile checkpoint; no recalibration'),
              'input_sha256': {str(p): sha(p) for p in (args.weights, args.candidates, args.templates)},
              'gpu': torch.cuda.get_device_name(0), 'feature_config': checkpoint['feature_config'],
              'smoke_only': args.smoke, 'warnings': ['No GT labels read; incoming candidate labels ignored.',
              'Automatic-crop distribution shift is not corrected by this script.',
              'Raw RGB is preserved; pseudocolor IR robustness is not established.']}
    write(args.out/'inference.json', report)
    print(report, flush=True)


if __name__ == '__main__':
    main()
