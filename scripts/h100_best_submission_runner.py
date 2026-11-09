"""Reproduce historical 0.7916 primary / 0.8113 foreground diagnostic pipelines."""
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
    args = parser.parse_args()
    root = args.root.resolve()
    os.chdir(root)
    sys.path.insert(0, str(root/'src'))
    import cv2
    import numpy as np
    import torch
    from ultralytics import YOLO
    from mask_baseline import FG_THR, fit_quad, predict_image
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA required')
    cv2.setNumThreads(1)
    torch.set_num_threads(4)
    out = Path('/tmp/solar-best-1109')
    out.mkdir(exist_ok=True)
    def write(path, data):
        path.write_text(json.dumps(data, ensure_ascii=False, indent=2))
    def state(status, **kwargs):
        write(out/'state.json', {'status': status, 'utc': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()), **kwargs})
    def run(parts):
        subprocess.run([sys.executable, '-u', *map(str, parts)], check=True)
    weights = {'EO': Path('/tmp/eo-original-1022.pt'), 'IR': Path('/tmp/ir-original-1022.pt')}
    expected = {'EO': 'a88173abc0bdbccab2c7119e0e836024ce65077c759de088cb5668e7f0512760',
                'IR': '1adab554b9854cfcd368665e7b750980b3d23c9a5afbc02f9d14299beb94a19b'}
    try:
        for m, p in weights.items():
            if hashlib.sha256(p.read_bytes()).hexdigest() != expected[m]:
                raise ValueError(f'Original model checksum mismatch: {m}')
        write(out/'manifest.json', {'model_sha256': expected,
              'EO_geometry': 'Original model-free foreground connected components, mask_baseline.predict_image',
              'IR_geometry': '20-epoch last checkpoint; quad primary and foreground_quad diagnostic',
              'selection': 'User requests highest historical development result; foreground branch was inspected on val, not independent generalization evidence',
              'thresholds': 'Original 2026-10-22 train-scene OOF checkpoints; unchanged',
              'text': 'Frozen train-only scene-medoid deployment templates; no official text score',
              'official_score': None})
        split = json.loads((root/'data/split.json').read_text())['split']
        templates = root/'outputs/text-full-1022/deployment_templates.json'
        for partition in ('val', 'test'):
            folder = root/('9_16_train_set/train' if partition == 'val' else '9_30_test_set/test')
            count = 265 if partition == 'val' else 696
            def paths(m):
                result = sorted(p for p in (folder/m/'image').glob('*.jpg')
                                if not p.name.startswith('.') and (partition == 'test' or split.get(p.stem) == 'val'))
                if len(result) != count:
                    raise ValueError('Incomplete image coverage')
                return result
            prefix = 'train' if partition == 'val' else 'test'
            eo = {}
            for i, p in enumerate(paths('EO')):
                eo[f'{prefix}/EO/image/{p.name}'] = predict_image(str(p))
                if i % 50 == 0:
                    state('EO_GEOMETRY', partition=partition, completed=i+1, total=count)
            eo_path = out/f'EO_{partition}_geometry.json'
            write(eo_path, eo)
            run(['src/apply_panel_cnn.py', '--modality', 'EO', '--partition', partition,
                 '--weights', weights['EO'], '--candidates', eo_path, '--image-dir', folder/'EO/image',
                 '--templates', templates, '--out', out/f'EO_{partition}'])
            model = YOLO(str(root/'outputs/full-loc-ir-1022/last.pt'))
            foreground = {}
            for i, p in enumerate(paths('IR')):
                image = cv2.imread(str(p))
                h, w = image.shape[:2]
                result = model.predict(str(p), device=0, imgsz=960, conf=.25, iou=.7,
                                       max_det=500, retina_masks=True, verbose=False)[0]
                objects = []
                for contour in (result.masks.xy if result.masks is not None else []):
                    contour = np.asarray(contour, dtype=np.float32)
                    if len(contour) < 3:
                        continue
                    mask = np.zeros((h, w), np.uint8)
                    cv2.fillPoly(mask, [np.rint(contour).astype(np.int32)], 1)
                    mask &= (image.max(2) > FG_THR).astype(np.uint8)
                    components, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
                    for component in components:
                        if len(component) >= 4 and cv2.contourArea(component) >= 30:
                            q = fit_quad(component[:, 0, :])
                            q[:, 0] = np.clip(q[:, 0], 0, w)
                            q[:, 1] = np.clip(q[:, 1], 0, h)
                            objects.append({'label': 'solar_panel', 'points': q.tolist()})
                foreground[f'{prefix}/IR/image/{p.name}'] = objects
                if i % 50 == 0:
                    state('IR_GEOMETRY', partition=partition, completed=i+1, total=count)
            del model
            torch.cuda.empty_cache()
            fg_path = out/f'IR_{partition}_foreground_quad.json'
            write(fg_path, foreground)
            for geometry in ('quad', 'foreground_quad'):
                candidates = root/f'outputs/submission-1109/IR_{partition}_quad.json' if geometry == 'quad' else fg_path
                run(['src/apply_panel_cnn.py', '--modality', 'IR', '--partition', partition,
                     '--weights', weights['IR'], '--candidates', candidates, '--image-dir', folder/'IR/image',
                     '--templates', templates, '--out', out/f'IR_{partition}_{geometry}'])
                if partition == 'val':
                    run(['src/compare_defect_push.py', '--eo', out/'EO_val/EO_predictions.json',
                         '--ir', out/f'IR_val_{geometry}/IR_predictions.json', '--out', out/f'validation_{geometry}.json'])
        spec = importlib.util.spec_from_file_location('official', root/'9_16_train_set/make_submission.py')
        checker = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(checker)
        ids = checker.load_test_list(str(root/'9_30_test_set/test_images.csv'))
        reports = {}
        for geometry in ('quad', 'foreground_quad'):
            eo = json.loads((out/'EO_test/EO_predictions.json').read_text())
            ir = json.loads((out/f'IR_test_{geometry}/IR_predictions.json').read_text())
            merged = {**eo, **ir}
            if set(merged) != set(ids) or len(merged) != 1392:
                raise ValueError('Incomplete official image coverage')
            path = out/f'submit_{geometry}.json'
            path.write_text(json.dumps(merged, ensure_ascii=False, separators=(',', ':')))
            if checker.check(str(path), ids):
                raise ValueError('Official format validation failed')
            if any(not obj.get('reason', '').strip() for rows in merged.values() for obj in rows if obj['label'] != 'solar_panel'):
                raise ValueError('Missing anomaly reason')
            validation = json.loads((out/f'validation_{geometry}.json').read_text())
            reports[geometry] = {'macro_tiou': validation['arms']['EO_and_IR_classifiers']['all']['macro_F1'],
                                 'sha256': hashlib.sha256(path.read_bytes()).hexdigest(),
                                 'counts': dict(Counter(obj['label'] for rows in merged.values() for obj in rows))}
        state('COMPLETED', files=reports, official_score=None, official_submission='not uploaded')
    except Exception as error:
        state('FAILED', error_type=type(error).__name__, error=str(error))
        raise


if __name__ == '__main__':
    main()
