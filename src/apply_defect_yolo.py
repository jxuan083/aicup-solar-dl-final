"""Apply a frozen whole-image YOLO defect scorer; never read GT labels."""
import argparse
from collections import Counter
from pathlib import Path

from apply_panel_cnn import assign_labels
from defect_linear_probe import read, sha, validate_candidates, validate_split, write
from defect_yolo import API_ASSUMPTIONS, SOURCE, load_checkpoint, require_cuda, save_scores, score_objects


def main():
    import torch
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--modality', choices=['EO', 'IR'], required=True)
    parser.add_argument('--partition', choices=['val', 'test'], default='val')
    parser.add_argument('--weights', type=Path, required=True)
    parser.add_argument('--candidates', type=Path, required=True)
    parser.add_argument('--image-dir', type=Path, required=True)
    parser.add_argument('--split', type=Path, default=Path('data/split.json'))
    parser.add_argument('--templates', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--smoke', action='store_true')
    args = parser.parse_args()
    require_cuda()
    candidates = read(args.candidates)
    if args.partition == 'val':
        _, ids = validate_split(read(args.split))
        validate_candidates(candidates, ids, args.modality)
    else:
        expected = {f'test/{args.modality}/image/{p.name}' for p in args.image_dir.glob('*.jpg')}
        if not expected or set(candidates) != expected:
            raise ValueError('Test candidates must cover every image exactly')
    objects = {Path(k).stem: v for k, v in candidates.items()}
    if len(objects) != len(candidates):
        raise ValueError('Ambiguous image IDs')
    checkpoint, model = load_checkpoint(args.weights, args.modality, args.smoke)
    threshold = float(checkpoint['threshold'])
    defect = {'EO': 'crack', 'IR': 'hotspot'}[args.modality]
    reason = read(args.templates)['templates'][defect]
    if not isinstance(reason, str) or not reason.strip():
        raise ValueError('Missing frozen train-only reason')
    scores, rows, secondary, ious = score_objects(model, objects, args.image_dir, checkpoint['recipe']['imgsz'])
    output = assign_labels(candidates, rows, scores, args.modality, threshold, reason)
    args.out.mkdir(parents=True, exist_ok=True)
    write(args.out / f'{args.modality}_predictions.json', output)
    save_scores(args.out / 'scores.npz', scores, rows, secondary, ious)
    report = {'modality': args.modality, 'partition': args.partition, 'images': len(output),
              'counts': dict(Counter(o['label'] for items in output.values() for o in items)),
              'view_mode': checkpoint['recipe']['view_mode'], 'pooling': checkpoint['recipe']['pooling'],
              'threshold': threshold, 'threshold_source': f'Frozen checkpoint; {SOURCE}; no recalibration',
              'input_sha256': {str(p): sha(p) for p in (args.weights, args.candidates, args.templates)},
              'weights_sha256': checkpoint['weights_sha256'], 'recipe': checkpoint['recipe'],
              'gpu': torch.cuda.get_device_name(0), 'smoke_only': args.smoke,
              'unverified_api_assumptions': API_ASSUMPTIONS,
              'warnings': ['No GT labels read; incoming candidate labels ignored.',
                           'Calibration uses in-sample train predictions; it is not OOF.',
                           'Secondary score is best-overlapping class-1 detection confidence, not raw class logits.',
                           'Pseudocolor IR robustness is not established.']}
    write(args.out / 'inference.json', report)
    print(report, flush=True)


if __name__ == '__main__':
    main()
