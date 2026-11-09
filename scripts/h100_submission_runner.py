"""Run frozen full50 CNNs with last-epoch localization; no model selection on val/test."""
import argparse
from collections import Counter
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
import time


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--models', type=Path, default=Path('/data/solar-results'))
    args = parser.parse_args()
    root = args.root.resolve()
    os.chdir(root)
    sys.path.insert(0, str(root/'src'))
    import cv2
    import numpy as np
    import torch
    from ultralytics import YOLO
    import ultralytics
    from mask_baseline import fit_quad
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA required')
    cv2.setNumThreads(1)
    torch.set_num_threads(4)
    out = root/'outputs/submission-1109'
    out.mkdir(parents=True, exist_ok=True)
    def write(path, data):
        path.write_text(json.dumps(data, ensure_ascii=False, indent=2))
    def state(status, **extra):
        write(out/'state.json', {'status': status, 'utc': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()), **extra})
    def sha(path):
        return hashlib.sha256(path.read_bytes()).hexdigest()
    def run(parts):
        subprocess.run([sys.executable, '-u', *map(str, parts)], check=True)
    try:
        input_hashes = json.loads((root.parent/'input-hashes.json').read_text())
        for name, expected in input_hashes.items():
            if sha(root/name) != expected:
                raise ValueError(f'Transfer checksum mismatch: {name}')
        manifest = {'classifier_selection': 'EO_full50 and IR_full50: provisional original-color train-scene OOF winners, selected before this run',
                    'geometry': 'last epoch 20, quad, imgsz960/conf0.25/iou0.7/max_det500; predeclared primary branch',
                    'pseudocolor': 'raw RGB, identical to validation; real palette robustness not established',
                    'gpu': torch.cuda.get_device_name(0),
                    'versions': {'torch': torch.__version__, 'ultralytics': ultralytics.__version__,
                                 'opencv': cv2.__version__, 'numpy': np.__version__},
                    'verified_transfer_files': len(input_hashes), 'sha256': {}}
        for modality in ('EO', 'IR'):
            arm = args.models/f'{modality}_full50'
            weight = arm/'model.pt'
            expected = (arm/'model.sha256').read_text().strip().split()[0]
            if sha(weight) != expected:
                raise ValueError(f'Corrupt classifier: {weight}')
            checkpoint = torch.load(weight, map_location='cpu', weights_only=True)
            selection = json.loads((arm/'selection.json').read_text())
            if float(checkpoint['threshold']) != float(selection['threshold']):
                raise ValueError('Frozen threshold mismatch')
            for path in (weight, root/f'outputs/full-loc-{modality.lower()}-1022/last.pt'):
                manifest['sha256'][str(path)] = sha(path)
        templates = root/'outputs/text-full-1022/deployment_templates.json'
        manifest['sha256'][str(templates)] = sha(templates)
        write(out/'manifest.json', manifest)
        split = json.loads((root/'data/split.json').read_text())['split']
        for partition in ('val', 'test'):
            for modality in ('EO', 'IR'):
                source = root/('9_16_train_set/train' if partition == 'val' else '9_30_test_set/test')/modality/'image'
                paths = sorted(p for p in source.glob('*.jpg') if partition == 'test' or split.get(p.stem) == 'val')
                expected_count = 265 if partition == 'val' else 696
                if len(paths) != expected_count:
                    raise ValueError(f'Wrong coverage {partition}/{modality}: {len(paths)}')
                model = YOLO(str(root/f'outputs/full-loc-{modality.lower()}-1022/last.pt'))
                predictions = {}
                for i, path in enumerate(paths):
                    image = cv2.imread(str(path))
                    if image is None:
                        raise ValueError(f'Unreadable image {path}')
                    h, w = image.shape[:2]
                    result = model.predict(str(path), device=0, imgsz=960, conf=.25, iou=.7,
                                           max_det=500, retina_masks=True, verbose=False)[0]
                    objects = []
                    for contour in (result.masks.xy if result.masks is not None else []):
                        contour = np.asarray(contour, dtype=np.float32)
                        if len(contour) < 3:
                            continue
                        quad = fit_quad(contour) if len(contour) >= 4 else contour
                        quad[:, 0] = np.clip(quad[:, 0], 0, w)
                        quad[:, 1] = np.clip(quad[:, 1], 0, h)
                        if not np.isfinite(quad).all():
                            raise ValueError('Nonfinite geometry')
                        objects.append({'label': 'solar_panel', 'points': quad.tolist()})
                    key = f'{"train" if partition == "val" else "test"}/{modality}/image/{path.name}'
                    predictions[key] = objects
                    if i % 50 == 0:
                        state('LOCALIZING', partition=partition, modality=modality, completed=i+1, total=len(paths))
                        print(partition, modality, i+1, len(paths), flush=True)
                del model
                torch.cuda.empty_cache()
                candidates = out/f'{modality}_{partition}_quad.json'
                write(candidates, predictions)
                state('CLASSIFYING', partition=partition, modality=modality)
                run(['src/apply_panel_cnn.py', '--modality', modality, '--partition', partition,
                     '--weights', args.models/f'{modality}_full50/model.pt', '--candidates', candidates,
                     '--image-dir', source, '--templates', templates, '--out', out/f'{modality}_{partition}'])
            if partition == 'val':
                state('EVALUATING')
                run(['src/compare_defect_push.py', '--eo', out/'EO_val/EO_predictions.json',
                     '--ir', out/'IR_val/IR_predictions.json', '--out', out/'validation.json'])
        merged = {}
        for modality in ('EO', 'IR'):
            merged.update(json.loads((out/f'{modality}_test/{modality}_predictions.json').read_text()))
        ids = {f'test/{m}/image/{p.name}' for m in ('EO', 'IR')
               for p in (root/f'9_30_test_set/test/{m}/image').glob('*.jpg')}
        if set(merged) != ids or len(ids) != 1392:
            raise ValueError('Incomplete test keys')
        submission = out/'submit.json'
        submission.write_text(json.dumps(merged, ensure_ascii=False, separators=(',', ':')))
        spec = importlib.util.spec_from_file_location('official', root/'9_16_train_set/make_submission.py')
        checker = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(checker)
        official_ids = checker.load_test_list(str(root/'9_30_test_set/test_images.csv'))
        if len(official_ids) != len(set(official_ids)) or set(official_ids) != ids:
            raise ValueError('Organizer test list differs from test image files')
        errors = checker.check(str(submission), official_ids)
        if errors:
            raise ValueError(errors)
        counts = Counter(o['label'] for objects in merged.values() for o in objects)
        if any(not o.get('reason', '').strip() for objects in merged.values() for o in objects if o['label'] != 'solar_panel'):
            raise ValueError('Missing anomaly reason')
        state('COMPLETED', images=len(merged), counts=dict(counts), sha256=sha(submission),
              official_format_check='passed', test_list_source='organizer test_images.csv, cross-checked against image files',
              official_submission='not uploaded', official_score=None)
    except Exception as error:
        state('FAILED', error_type=type(error).__name__, error=str(error))
        raise


if __name__ == '__main__':
    main()
