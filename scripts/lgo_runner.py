"""Training-only official-group validation. Run smoke in a separate output directory.

Windows: invoke with the project's .vision-venv Python. No test paths are used.
Completed stages are reused only with the same input identity and recipe.
"""
import argparse
from datetime import datetime, timezone
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import traceback

ROOT = Path(__file__).resolve().parents[1]


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + '.tmp')
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    temp.replace(path)


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def utc():
    return datetime.now(timezone.utc).isoformat()


def score(gt, pred, keys, evaluator):
    macro, classes = evaluator.score_tiou(gt, pred, keys)
    return {'images': len(keys), 'macro': macro, 'classes': classes}


def smoke_split(split, root, modality):
    """Small train-only-selected smoke sample, keeping three-scene OOF intact."""
    from defect_linear_probe import validate_split
    defect = {'EO': 'crack', 'IR': 'hotspot'}[modality]
    train, val = validate_split(split)
    # Retain a positive image from every positive training scene before negatives.
    chosen = {}
    for fid in train:
        shapes = read(root / '9_16_train_set/train' / modality / 'label' / f'{fid}.json')['shapes']
        positive = any(s['label'] == defect for s in shapes)
        group = split['groups'][fid]
        if group not in chosen or positive > chosen[group][0]:
            chosen[group] = (positive, fid)
    selected = {fid for _, fid in chosen.values()} | set(val[:4])
    small = {**split, 'split': {k: v for k, v in split['split'].items() if k in selected},
             'smoke_only': True}
    validate_split(small)
    return small


def aligned_labels(gt, candidates, scores_path, destination):
    """Diagnostic labels only; never used by training, selection or inference.

    Greedy class-agnostic IoU >= .5 matching agrees with the existing oracle.
    Unmatched candidates have label solar_panel and matched=False explicitly.
    """
    import numpy as np
    from defect_linear_probe import geometric_label_oracle
    oracle = geometric_label_oracle(gt, candidates)
    # Record explicit matched GT index/IoU as well as legacy oracle labels.
    from evaluate import to_poly
    lookup = {}
    for key, objects in candidates.items():
        ground = gt[key]
        gp = [to_poly(o['points']) for o in ground]
        pairs = []
        for di, obj in enumerate(objects):
            p = to_poly(obj['points'])
            for gi, g in enumerate(gp):
                if p is None or g is None:
                    continue
                inter = p.intersection(g).area
                union = p.area + g.area - inter
                overlap = inter / union if union else 0
                if overlap >= .5:
                    pairs.append((overlap, gi, di))
        matched, used_gt = {}, set()
        for overlap, gi, di in sorted(pairs, reverse=True):
            if gi not in used_gt and di not in matched:
                used_gt.add(gi)
                matched[di] = (gi, overlap)
        for di in range(len(objects)):
            gi, overlap = matched.get(di, (-1, 0.0))
            lookup[Path(key).stem, di] = (oracle[key][di]['label'], gi, overlap)
    with np.load(scores_path, allow_pickle=False) as data:
        rows = list(zip(data['file_ids'].tolist(), data['indices'].tolist()))
        assert len(rows) == len(lookup) and set(rows) == set(lookup)
        labels, indices, overlaps = zip(*(lookup[row] for row in rows)) if rows else ([], [], [])
        np.savez_compressed(destination, scores=data['scores'], file_ids=data['file_ids'],
                            indices=data['indices'], gt_labels=np.asarray(labels, dtype='U16'),
                            matched_gt_indices=np.asarray(indices, dtype=int),
                            matched_iou=np.asarray(overlaps, dtype=float),
                            matched=np.asarray(indices, dtype=int) >= 0)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=ROOT)
    parser.add_argument('--folds', nargs='+', choices=['A', 'B', 'C'], default=['A', 'B', 'C'])
    parser.add_argument('--out', type=Path, default=Path('outputs/lgo-1110'))
    parser.add_argument('--modalities', nargs='+', choices=['EO', 'IR'], default=['EO', 'IR'])
    parser.add_argument('--classifier', choices=['mobilenet', 'vfm', 'yolo', 'lora'], default='mobilenet')
    parser.add_argument('--lora-rank', type=int, default=16)
    parser.add_argument('--lora-blocks', type=int, default=8)
    parser.add_argument('--lora-epochs', type=int, default=3)
    parser.add_argument('--lora-steps', type=int, default=60)
    parser.add_argument('--yolo-weights', nargs=2, metavar=('EO', 'IR'), help='YOLO defect start weights relative to root')
    parser.add_argument('--yolo-imgsz', type=int, default=1280)
    parser.add_argument('--yolo-epochs', type=int, default=60)
    parser.add_argument('--yolo-batch', type=int, default=8)
    parser.add_argument('--yolo-amp', action='store_true')
    parser.add_argument('--backbone', choices=['c-radio-v4-h', 'dinov3-l'], default='c-radio-v4-h')
    parser.add_argument('--input-size', default='224x384', help='VFM WIDTHxHEIGHT, multiples of patch16')
    parser.add_argument('--feature-batch-size', type=int, default=8)
    parser.add_argument('--feature-cache', type=Path, help='VFM shared cache; default: OUT/feature-cache')
    parser.add_argument('--palette-train', action='store_true', help='VFM IR head also fits synthetic palettes')
    parser.add_argument('--loc-imgsz', type=int, default=960)
    parser.add_argument('--loc-epochs', type=int, default=20)
    parser.add_argument('--loc-batch', type=int, default=8)
    parser.add_argument('--loc-checkpoint', nargs=2, metavar=('EO', 'IR'), help='Localizer start weights relative to root')
    parser.add_argument('--smoke', action='store_true', help='1 epoch, 1 CNN step, small scene sample; separate --out required')
    args = parser.parse_args()
    root = args.root.resolve()
    os.chdir(root)
    out = args.out.resolve()
    if args.classifier == 'lora':
        if min(args.lora_rank, args.lora_blocks, args.lora_epochs, args.lora_steps) < 1:
            parser.error('LoRA rank, blocks, epochs and steps must be positive')
        if args.backbone != 'c-radio-v4-h' or args.input_size != '224x384' or args.palette_train:
            parser.error('LoRA requires C-RADIOv4-H, 224x384 and actual RGB (no --palette-train)')
    if args.classifier == 'yolo' and min(args.yolo_imgsz, args.yolo_epochs, args.yolo_batch) < 1:
        parser.error('YOLO image size, epochs and batch must be positive')
    if args.classifier == 'vfm':
        sys.path.insert(0, str(root / 'src'))
        from vfm_panel_probe import input_size
        input_size(args.input_size)
        if args.feature_batch_size < 1:
            parser.error('Feature batch size must be positive')
    feature_cache = args.feature_cache.resolve() if args.feature_cache else out / 'feature-cache'
    if args.smoke and out == root / 'outputs/lgo-1110':
        parser.error('Smoke must use a separate output, e.g. outputs/lgo-1110/smoke')
    if len(set(args.folds)) != len(args.folds) or len(set(args.modalities)) != len(args.modalities):
        parser.error('Duplicate folds/modalities')
    out.mkdir(parents=True, exist_ok=True)
    sys.path.insert(0, str(root / 'src'))
    env = os.environ.copy()
    env.update(PYTHONUTF8='1', PYTHONIOENCODING='utf-8', CUDA_VISIBLE_DEVICES='0',
               OMP_NUM_THREADS='4', OPENBLAS_NUM_THREADS='1', MKL_NUM_THREADS='4',
               YOLO_CONFIG_DIR=str(root / '.yolo-config'))
    state_path = out / 'state.json'
    state = {'status': 'RUNNING', 'started_utc': utc(), 'pid': os.getpid(), 'errors': [], 'stages': {}}

    def record(**values):
        state.update(values)
        state['updated_utc'] = utc()
        write(state_path, state)

    def stage(name, directory, products, action):
        marker = directory / f'{name}.done.json'
        paths = [Path(p) for p in products]
        record(stage=name)
        if marker.exists() and all(p.is_file() for p in paths):
            saved = read(marker)
            if saved['products'] == {str(p.relative_to(out)): sha(p) for p in paths}:
                state['stages'][name] = {'status': 'REUSED', 'utc': utc()}
                record()
                return
        state['stages'][name] = {'status': 'RUNNING', 'utc': utc()}
        record()
        print(utc(), 'START', name, flush=True)
        try:
            action()
        except Exception as error:
            state['stages'][name] = {'status': 'FAILED', 'utc': utc(), 'error': str(error)}
            record()
            raise
        if not all(p.is_file() for p in paths):
            raise RuntimeError(f'Missing stage products: {paths}')
        write(marker, {'utc': utc(), 'products': {str(p.relative_to(out)): sha(p) for p in paths}})
        state['stages'][name] = {'status': 'SUCCEEDED', 'utc': utc()}
        record()
        print(utc(), 'DONE', name, flush=True)

    def run(command, log):
        command = list(map(str, command))
        write(log.with_suffix('.command.json'), command)
        with log.open('ab') as stream:
            subprocess.run([sys.executable, '-u', *command], cwd=root, env=env,
                           stdout=stream, stderr=subprocess.STDOUT, check=True)

    try:
        from defect_linear_probe import validate_split
        spec = importlib.util.spec_from_file_location('official_local_eval', root / 'outputs/github-research-1109/aicup_eval.py')
        evaluator = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(evaluator)
        sources = ['scripts/lgo_runner.py', 'src/pilot_localization.py', 'src/eo_cnn_probe.py',
                   'src/apply_panel_cnn.py', 'src/defect_linear_probe.py', 'src/evaluate.py',
                   'src/mask_baseline.py', 'src/panel_labels.py', 'outputs/github-research-1109/aicup_eval.py']
        if args.classifier == 'mobilenet':
            sources.append('outputs/panel-batch-1027-offline/mobilenet_v3_small-047dcff4.pth')
        elif args.classifier == 'yolo':
            sources += ['src/defect_yolo.py', 'src/apply_defect_yolo.py']
        else:
            sources += ['src/vfm_panel_probe.py', 'src/apply_vfm_probe.py',
                        'research_notes/太陽能板 視覺模型 微調 重構/backbones_checkpoint_metadata.json']
        loc_start = dict(zip(('EO', 'IR'), args.loc_checkpoint or
                             [f'outputs/pilot-1012/models/YOLOv8n_pv_module_{s}.pt' for s in ('rgb', 'thermo')]))
        sources += sorted(set(loc_start.values()))
        if args.classifier == 'lora':
            sources += ['src/vfm_lora_probe.py', 'src/apply_vfm_lora.py']
        if args.classifier == 'yolo':
            yolo_start = dict(zip(('EO', 'IR'), args.yolo_weights or
                                  [f'outputs/pilot-1012/models/YOLOv8n_pv_module_{s}.pt' for s in ('rgb', 'thermo')]))
            sources += sorted(set(yolo_start.values()))
        sources += [f'data/lgo/fold_{f}.json' for f in args.folds]
        identity = {'sha256': {p: sha(root / p) for p in sources}, 'smoke': args.smoke,
                    'folds': args.folds, 'modalities': args.modalities, 'classifier': args.classifier,
                    'localizer': {'imgsz': args.loc_imgsz, 'epochs': args.loc_epochs, 'batch': args.loc_batch,
                                  'start': loc_start},
                    'backbone': args.backbone if args.classifier == 'vfm' else None}
        if args.classifier == 'vfm':
            identity['vfm'] = {'input_size': args.input_size, 'feature_batch_size': args.feature_batch_size,
                               'palette_train': args.palette_train,
                               'feature_cache': str(feature_cache)}
        identity_path = out / 'identity.json'
        if args.classifier == 'lora':
            identity['lora'] = {'rank': args.lora_rank, 'blocks': args.lora_blocks,
                                'epochs': args.lora_epochs, 'steps': args.lora_steps,
                                'backbone': args.backbone, 'input_size': args.input_size,
                                'batch_size': 32, 'oof_folds': 0}
        if args.classifier == 'yolo':
            identity['yolo'] = {'start': yolo_start, 'imgsz': args.yolo_imgsz,
                                'epochs': args.yolo_epochs, 'batch': args.yolo_batch, 'amp': args.yolo_amp}
        if identity_path.exists() and read(identity_path) != identity:
            raise RuntimeError('Resume identity mismatch; use a new output directory')
        write(identity_path, identity)
        record()
        import torch
        if not torch.cuda.is_available():
            raise RuntimeError('CUDA required; no CPU fallback')
        all_gt, all_pred, results = {}, {}, {}
        for fold in args.folds:
            folder = out / f'fold_{fold}'
            folder.mkdir(parents=True, exist_ok=True)
            base_split = read(root / f'data/lgo/fold_{fold}.json')
            result = {'fold': fold, 'smoke_only': args.smoke, 'held_out_groups': base_split['held_out_groups'],
                      'modalities': {}, 'combined': None}
            fold_gt, fold_pred = {}, {}
            for modality in args.modalities:
                directory = folder / modality
                directory.mkdir(parents=True, exist_ok=True)
                record(fold=fold, modality=modality)
                try:
                    split_path = root / f'data/lgo/fold_{fold}.json'
                    split = base_split
                    if args.smoke:
                        split = smoke_split(base_split, root, modality)
                        split_path = directory / 'smoke_split.json'
                        write(split_path, split)
                    train, val = validate_split(split)
                    official = split['official_group']
                    assert not {official[k] for k in train} & {official[k] for k in val}
                    loc = directory / 'localization'
                    candidates = directory / 'candidates.json'
                    def localization():
                        run(['src/pilot_localization.py', '--split', split_path, '--modality', modality,
                             '--train-count', len(train), '--val-count', len(val), '--epochs', 1 if args.smoke else args.loc_epochs,
                             '--imgsz', args.loc_imgsz, '--batch', args.loc_batch, '--source-checkpoint',
                             root / loc_start[modality], '--out', loc],
                            directory / 'localization.log')
                        report = read(loc / 'report.json')
                        last = [p for p in (loc / 'runs').glob('*/weights/last.pt')
                                if sha(p) == report['trained_checkpoint_sha256']]
                        if not last:
                            raise RuntimeError('Ambiguous or mismatched last checkpoint')
                        # pilot uses conf=.25, iou=.7, max_det=500, retina_masks,
                        # mask_baseline.fit_quad and image-boundary clipping.
                        shutil.copyfile(loc / 'finetuned_last_quad.json', candidates)
                    stage(f'{fold}_{modality}_localization', directory, [candidates, loc / 'report.json'], localization)
                    # rectify() rejects sub-pixel quads; drop them so one bad detection cannot abort a fold.
                    import cv2
                    import numpy as np
                    raw = read(candidates)
                    kept = {key: [obj for obj in objects if len(obj['points']) >= 3 and min(
                        cv2.minAreaRect(np.asarray(obj['points'], dtype=np.float32))[1]) >= 0.25]
                        for key, objects in raw.items()}
                    dropped = sum(map(len, raw.values())) - sum(map(len, kept.values()))
                    print(utc(), 'DEGENERATE_DROPPED', fold, modality, dropped, flush=True)
                    candidates = directory / 'candidates_valid.json'
                    write(candidates, kept)
                    cnn = directory / 'classifier'
                    def classifier():
                        command = ['src/eo_cnn_probe.py', '--modality', modality, '--split', split_path,
                                   '--weights', root / 'outputs/panel-batch-1027-offline/mobilenet_v3_small-047dcff4.pth',
                                   '--candidates', candidates, '--out', cnn, '--epochs', 1 if args.smoke else 6,
                                   '--steps-per-epoch', 1 if args.smoke else 150, '--batch-size', 128,
                                   '--positive-sampling', .5, '--view-mode', 'full', '--pooling', 'max',
                                   '--loss', 'bce', '--augmentation', 'standard']
                        if modality == 'IR':
                            command.append('--palette-diagnostics')
                        if args.classifier == 'vfm':
                            command[0] = 'src/vfm_panel_probe.py'
                            index = command.index('--weights')
                            del command[index:index+2]
                            command += ['--backbone', args.backbone, '--input-size', args.input_size,
                                        '--feature-batch-size', args.feature_batch_size, '--feature-cache', feature_cache]
                            if args.smoke:
                                command.append('--smoke')
                            if args.palette_train and modality == 'IR':
                                command.append('--palette-train')
                        if args.classifier == 'yolo':
                            command = ['src/defect_yolo.py', '--modality', modality, '--split', split_path,
                                       '--weights', root / yolo_start[modality], '--candidates', candidates,
                                       '--out', cnn, '--imgsz', args.yolo_imgsz, '--epochs', args.yolo_epochs,
                                       '--batch', args.yolo_batch]
                            if args.yolo_amp:
                                command.append('--amp')
                            if args.smoke:
                                command.append('--smoke')
                        if args.classifier == 'lora':
                            command = ['src/vfm_lora_probe.py', '--modality', modality, '--split', split_path,
                                       '--candidates', candidates, '--out', cnn,
                                       '--lora-rank', args.lora_rank, '--lora-blocks', args.lora_blocks,
                                       '--epochs', args.lora_epochs, '--steps-per-epoch', args.lora_steps]
                            if args.smoke:
                                command.append('--smoke')
                        run(command, directory / 'classifier.log')
                    stage(f'{fold}_{modality}_classifier', directory,
                          [cnn / p for p in ('model.pt', 'report.json', 'selection.json', 'oof_scores.npz',
                                            f'{modality}_val_predictions.json')], classifier)
                    selection = read(cnn / 'selection.json')
                    templates = directory / 'templates.json'
                    # Frozen train-only reason emitted by classifier; no validation GT.
                    predicted = read(cnn / f'{modality}_val_predictions.json')
                    defect = {'EO': 'crack', 'IR': 'hotspot'}[modality]
                    reason = next((o['reason'] for objs in predicted.values() for o in objs if o.get('reason')),
                                  '太陽能板表面有裂痕。' if modality == 'EO' else '推測旁路二極體發生異常，導致該區電池串被迫旁通而發熱。')
                    write(templates, {'templates': {defect: reason}})
                    applied = directory / 'applied'
                    apply_script = 'src/apply_vfm_probe.py' if args.classifier == 'vfm' else 'src/apply_panel_cnn.py'
                    apply_options = (['--feature-cache', feature_cache, '--batch-size', args.feature_batch_size]
                                     + (['--smoke'] if args.smoke else [])) if args.classifier == 'vfm' else []
                    if args.classifier == 'lora':
                        apply_script = 'src/apply_vfm_lora.py'
                        apply_options = ['--batch-size', 32] + (['--smoke'] if args.smoke else [])
                    if args.classifier == 'yolo':
                        apply_script = 'src/apply_defect_yolo.py'
                        apply_options = ['--smoke'] if args.smoke else []
                    stage(f'{fold}_{modality}_apply', directory,
                          [applied / f'{modality}_predictions.json', applied / 'scores.npz', applied / 'inference.json'],
                          lambda: run([apply_script, '--modality', modality, '--partition', 'val',
                                       '--weights', cnn / 'model.pt', '--candidates', candidates, '--split', split_path,
                                       '--image-dir', root / '9_16_train_set/train' / modality / 'image',
                                       '--templates', templates, '--out', applied, *apply_options], directory / 'apply.log'))
                    gt = {f'train/{modality}/image/{fid}.jpg': read(root / '9_16_train_set/train' / modality / 'label' / f'{fid}.json')['shapes']
                          for fid in val}
                    pred = read(applied / f'{modality}_predictions.json')
                    assert set(pred) == set(gt)
                    stage(f'{fold}_{modality}_score_labels', directory, [applied / 'scores_with_gt.npz'],
                          lambda: aligned_labels(gt, read(candidates), applied / 'scores.npz', applied / 'scores_with_gt.npz'))
                    result['modalities'][modality] = {'status': 'SUCCEEDED', 'train_images': len(train),
                        'score': score(gt, pred, sorted(gt), evaluator), 'threshold': selection['threshold'],
                        'inner_oof': selection['train_oof'], 'scores': str((applied / 'scores.npz').relative_to(out)),
                        'scores_with_gt': str((applied / 'scores_with_gt.npz').relative_to(out)),
                        'gt_match_policy': 'class-agnostic greedy IoU>=0.5; unmatched solar_panel, matched=False'}
                    fold_gt.update(gt)
                    fold_pred.update(pred)
                except Exception as error:
                    message = str(error)
                    # Preserve original subprocess traceback rather than only an exit code.
                    logs = {}
                    for log in directory.glob('*.log'):
                        logs[log.name] = log.read_bytes()[-8000:].decode('utf-8', errors='replace')
                    result['modalities'][modality] = {'status': 'FAILED', 'error': message, 'log_tails': logs,
                                                     'threshold': None, 'inner_oof': None, 'score': None}
                    result['status'] = 'FAILED'
                    state['errors'].append({'fold': fold, 'modality': modality, 'stage': state.get('stage'),
                                            'error': message, 'utc': utc()})
                    record()
                    traceback.print_exc()
                    # Only the explicitly allowed OOF insufficiency is recoverable.
                    if 'Need three positive training scenes for OOF' not in ''.join(logs.values()):
                        write(folder / 'result.json', result)
                        raise
                write(folder / 'result.json', result)
            complete = all(v['status'] == 'SUCCEEDED' for v in result['modalities'].values())
            result['status'] = 'SUCCEEDED' if complete else 'PARTIAL_FAILED'
            if complete:
                result['combined'] = score(fold_gt, fold_pred, sorted(fold_gt), evaluator)
                all_gt.update(fold_gt)
                all_pred.update(fold_pred)
            write(folder / 'result.json', result)
            results[fold] = result
            good = [r for r in results.values() if r['combined'] is not None]
            total = sum(r['combined']['images'] for r in good)
            weighted = None if not total else {
                'macro': sum(r['combined']['macro'] * r['combined']['images'] for r in good) / total,
                'classes': {c: sum(r['combined']['classes'][c]['F1'] * r['combined']['images'] for r in good) / total
                            for c in evaluator.CLASSES}}
            write(out / 'summary.json', {'folds': results, 'completed_folds': [r['fold'] for r in good],
                'smoke_only': args.smoke, 'image_weighted': weighted,
                'pooled': score(all_gt, all_pred, sorted(all_gt), evaluator) if all_gt else None,
                'pooled_modalities': {m: score(all_gt, all_pred, sorted(k for k in all_gt if k.split('/')[1] == m), evaluator)
                                      for m in args.modalities} if all_gt else {},
                'aggregation_scope': 'Only complete folds; failed folds are excluded, never filled with empty predictions',
                'updated_utc': utc()})
        record(status='PARTIAL_FAILED' if state['errors'] else 'SUCCEEDED', stage='finished')
    except Exception as error:
        record(status='FAILED', error=str(error), traceback=traceback.format_exc())
        raise


if __name__ == '__main__':
    main()
