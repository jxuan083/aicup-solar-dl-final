"""Frozen foundation panel features and a train-scene OOF-calibrated linear head.

Runtime: CUDA bf16, transformers>=4.56, timm, einops, huggingface_hub,
safetensors, scikit-learn and the existing project dependencies.
"""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import time

import cv2
import numpy as np
from defect_linear_probe import (best_threshold, classification_metrics, read,
                                rectify, sha, validate_candidates, validate_split, write)
from eo_cnn_probe import SEED, palette_rgb, sampling_weights, scene_folds
from apply_panel_cnn import assign_labels

BACKBONES = {
    'c-radio-v4-h': {'id': 'nvidia/C-RADIOv4-H', 'revision': '0057b339059c0b9e1b4ba996f975410ebbfdfcc8'},
    'dinov3-l': {'id': 'facebook/dinov3-vitl16-pretrain-lvd1689m', 'revision': 'ea8dc2863c51be0a264bab82070e3e8836b02d51'},
    # Ungated stand-in for backbone comparisons: DINOv3 is a gated repo and the GPU box has no
    # Hugging Face credentials, so every DINOv3 fold failed with 401 before training started.
    'dinov2-l': {'id': 'facebook/dinov2-large', 'revision': 'main'},
}


def input_size(value):
    try:
        width, height = map(int, value.lower().split('x'))
    except (ValueError, AttributeError):
        raise argparse.ArgumentTypeError('Input size must be WIDTHxHEIGHT, e.g. 224x384')
    if not 0 < width <= height <= 2048 or width % 16 or height % 16:
        raise argparse.ArgumentTypeError('Need vertical WIDTHxHEIGHT, multiples of patch16, at most 2048')
    return width, height


def feature_config(backbone, size):
    return {'backbone': backbone, **BACKBONES[backbone], 'input_size': list(size), 'patch_size': 16,
            'pooling': 'summary+patch_mean+patch_max', 'dtype': 'bfloat16',
            'preprocessing': 'rgb_0_1_internal' if backbone == 'c-radio-v4-h' else 'rgb_0_1_imagenet',
            'version': 1}


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':')).encode()).hexdigest()


def require_cuda():
    import torch
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError('CUDA with bf16 support required; no CPU/fp16 fallback')
    torch.set_num_threads(4); cv2.setNumThreads(1)


class Encoder:
    def __init__(self, config, batch_size=8):
        if config != feature_config(config['backbone'], config['input_size']):
            raise ValueError('Unsupported checkpoint feature config or revision')
        self.config, self.batch_size, self.model = config, batch_size, None
        if batch_size < 1:
            raise ValueError('Feature batch size must be positive')

    def load(self):
        import torch
        if self.model is not None:
            return
        require_cuda()
        try:
            from transformers import AutoModel
            self.model = AutoModel.from_pretrained(
                self.config['id'], revision=self.config['revision'],
                trust_remote_code=self.config['backbone'] == 'c-radio-v4-h',
                torch_dtype=torch.bfloat16).cuda().eval()
            if self.config['backbone'] == 'dinov3-l':
                from transformers import AutoImageProcessor
                processor = AutoImageProcessor.from_pretrained(self.config['id'], revision=self.config['revision'])
                if (not getattr(processor, 'do_normalize', False)
                        or not np.allclose(processor.image_mean, [.485, .456, .406])
                        or not np.allclose(processor.image_std, [.229, .224, .225])
                        or not getattr(processor, 'do_rescale', False)
                        or not np.isclose(processor.rescale_factor, 1/255)):
                    raise ValueError('Pinned DINOv3 processor differs from the recorded RGB/ImageNet preprocessing')
        except Exception as error:
            hint = ('DINOv3 is gated: accept its HF license and supply HF_TOKEN or hf auth login. '
                    if self.config['backbone'] == 'dinov3-l' else '')
            raise RuntimeError(f"Cannot load pinned {self.config['id']}@{self.config['revision']}. "
                               f'{hint}Install transformers>=4.56, timm, einops and safetensors. {error}') from error
        for parameter in self.model.parameters():
            parameter.requires_grad_(False)

    def encode(self, crops, palette=None):
        import torch
        self.load()
        features = []
        width, height = self.config['input_size']
        count = (width//16)*(height//16)
        with torch.inference_mode(), torch.autocast('cuda', dtype=torch.bfloat16):
            for start in range(0, len(crops), self.batch_size):
                x = torch.from_numpy(np.stack(crops[start:start+self.batch_size])).cuda().float().div_(255)
                if palette is not None:
                    x = palette_rgb(x, palette)
                if self.config['backbone'] == 'c-radio-v4-h':
                    output = self.model(x.to(torch.bfloat16))
                    if not isinstance(output, (tuple, list)) or len(output) != 2:
                        raise RuntimeError('C-RADIO forward must return (summary, spatial_features); inspect pinned HF wrapper')
                    summary, patches = output
                else:
                    mean = x.new_tensor([.485, .456, .406])[None, :, None, None]
                    std = x.new_tensor([.229, .224, .225])[None, :, None, None]
                    output = self.model(pixel_values=((x-mean)/std).to(torch.bfloat16))
                    hidden = getattr(output, 'last_hidden_state', None)
                    registers = getattr(self.model.config, 'num_register_tokens', None)
                    if hidden is None or registers is None or hidden.ndim != 3 or hidden.shape[1] != 1+registers+count:
                        raise RuntimeError('DINOv3 needs CLS + num_register_tokens + patch grid in last_hidden_state')
                    summary, patches = hidden[:, 0], hidden[:, 1+registers:]
                if not isinstance(summary, torch.Tensor) or not isinstance(patches, torch.Tensor):
                    raise RuntimeError('Backbone summary/spatial output must be tensors')
                if summary.ndim != 2 or patches.ndim != 3 or patches.shape[:2] != (len(x), count) or summary.shape[0] != len(x):
                    raise RuntimeError(f'Unexpected summary/patch shapes: {tuple(summary.shape)}, {tuple(patches.shape)}; '
                                       f'expected [B,S] and [B,{count},D] (NLC, patch16)')
                values = torch.cat([summary.float(), patches.float().mean(1), patches.float().amax(1)], dim=1)
                if not torch.isfinite(values).all():
                    raise RuntimeError('Non-finite backbone features')
                features.append(values.cpu().numpy())
        return np.concatenate(features)


def features_for_objects(encoder, objects, image_dir, path, modality, shared=None, palette=None):
    """Per-image shared keys include image bytes and ordered polygons, never labels."""
    rows = [(f, i) for f in sorted(objects) for i in range(len(objects[f]))]
    config = {'features': encoder.config, 'palette': palette, 'modality': modality,
              'encoder_source': sha(__file__), 'rectify_source': sha(Path(__file__).with_name('defect_linear_probe.py'))}
    entries = []
    for f in sorted(objects):
        if objects[f]:
            entries.append((f, digest({**config, 'image_id': f, 'image_sha256': sha(image_dir/f'{f}.jpg'),
                                      'points': [obj['points'] for obj in objects[f]]})))
    identity = {'config': config, 'entries': entries, 'rows': rows}
    # JSON round-trip keeps tuple/list representation stable on resume.
    identity = json.loads(json.dumps(identity))
    metadata = path.with_suffix('.json')
    if path.exists() and metadata.exists() and read(metadata) == identity:
        values = np.load(path, mmap_mode='r', allow_pickle=False)
        if values.ndim != 2 or len(values) != len(rows) or not np.isfinite(values).all():
            raise ValueError(f'Invalid feature cache: {path}')
        return values, rows
    metadata.unlink(missing_ok=True)
    if not rows:
        values = np.empty((0, 0), dtype=np.float32)
        np.save(path, values); write(metadata, identity)
        return values, rows
    values, offset = None, 0
    for n, (f, key) in enumerate(entries):
        cached = shared/key[:2]/f'{key}.npy' if shared is not None else None
        if cached is not None and cached.exists():
            batch = np.load(cached, allow_pickle=False)
        else:
            image = cv2.imread(str(image_dir/f'{f}.jpg'))
            if image is None:
                raise FileNotFoundError(image_dir/f'{f}.jpg')
            crops = [rectify(image, obj['points'], size=tuple(encoder.config['input_size']))[:, :, ::-1].transpose(2, 0, 1)
                     for obj in objects[f]]
            batch = encoder.encode(crops, palette)
            if cached is not None:
                cached.parent.mkdir(parents=True, exist_ok=True)
                temp = cached.with_suffix('.tmp.npy')
                np.save(temp, batch); temp.replace(cached)
        if batch.ndim != 2 or len(batch) != len(objects[f]) or not batch.shape[1] or not np.isfinite(batch).all():
            raise ValueError(f'Invalid features for {f}')
        if values is None:
            values = np.lib.format.open_memmap(path, mode='w+', dtype=np.float32, shape=(len(rows), batch.shape[1]))
        if batch.shape[1] != values.shape[1]:
            raise ValueError('Backbone feature dimension changed')
        values[offset:offset+len(batch)] = batch
        offset += len(batch)
        if (n+1) % 100 == 0 or n+1 == len(entries):
            print('features', path.name, n+1, '/', len(entries), flush=True)
    values.flush(); write(metadata, identity)
    return values, rows


def fit(features, labels, indices, args, tag):
    import torch
    torch.manual_seed(SEED); torch.cuda.manual_seed_all(SEED)
    x = np.asarray(features[indices], dtype=np.float32)
    mean, scale = x.mean(0), np.maximum(x.std(0), 1e-6)
    x = torch.from_numpy((x-mean)/scale).cuda()
    y = torch.as_tensor(labels[indices], dtype=torch.float32, device='cuda')
    weights = torch.as_tensor(sampling_weights(labels[indices], args.positive_sampling), dtype=torch.double)
    generator = torch.Generator().manual_seed(SEED)
    model = torch.nn.Linear(x.shape[1], 1).cuda()
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, args.epochs)
    history = []
    for epoch in range(args.epochs):
        sampled = torch.multinomial(weights, args.steps_per_epoch*args.batch_size, replacement=True, generator=generator)
        total = 0.
        for batch in sampled.split(args.batch_size):
            batch = batch.cuda()
            optimizer.zero_grad(set_to_none=True)
            loss = torch.nn.functional.binary_cross_entropy_with_logits(model(x[batch]).flatten(), y[batch])
            if not torch.isfinite(loss):
                raise RuntimeError('Non-finite head loss')
            loss.backward(); optimizer.step()
            total += float(loss.detach())
        scheduler.step()
        history.append({'epoch': epoch+1, 'loss': total/args.steps_per_epoch})
        print(tag, history[-1], flush=True)
        write(args.out/f'{tag}_history.json', history)
    return {'state_dict': model.cpu().state_dict(), 'mean': torch.from_numpy(mean), 'scale': torch.from_numpy(scale)}, history


def predict(head, features, indices=None):
    if indices is None:
        indices = np.arange(len(features))
    scores = []
    mean, scale = head['mean'].numpy(), head['scale'].numpy()
    weight = head['state_dict']['weight'].numpy().reshape(-1)
    bias = float(head['state_dict']['bias'].item())
    if mean.shape != scale.shape or mean.shape != weight.shape or not np.isfinite(scale).all() or np.any(scale <= 0):
        raise ValueError('Invalid head feature scaler/dimension')
    for start in range(0, len(indices), 4096):
        x = np.asarray(features[indices[start:start+4096]], dtype=np.float32)
        logits = ((x-mean)/scale) @ weight + bias
        scores.append(1/(1+np.exp(-np.clip(logits, -80, 80))))
    result = np.concatenate(scores) if scores else np.empty(0, dtype=np.float32)
    if not np.isfinite(result).all():
        raise ValueError('Non-finite head predictions')
    return result


def main():
    import torch
    from evaluate import evaluate
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--modality', choices=['EO', 'IR'], default='EO')
    parser.add_argument('--weights', type=Path, help='Accepted for runner compatibility; HF pinned weights are used')
    parser.add_argument('--backbone', choices=BACKBONES, default='c-radio-v4-h')
    parser.add_argument('--input-size', type=input_size, default=input_size('224x384'))
    parser.add_argument('--feature-batch-size', type=int, default=8)
    parser.add_argument('--feature-cache', type=Path)
    parser.add_argument('--candidates', type=Path, required=True)
    parser.add_argument('--split', type=Path, default=Path('data/split.json'))
    parser.add_argument('--train-dir', type=Path, default=Path('9_16_train_set/train'))
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--epochs', type=int, default=6)
    parser.add_argument('--steps-per-epoch', type=int, default=150)
    parser.add_argument('--batch-size', type=int, default=128)
    parser.add_argument('--positive-sampling', type=float, default=.5)
    parser.add_argument('--view-mode', choices=['full'], default='full')
    parser.add_argument('--pooling', choices=['max'], default='max')
    parser.add_argument('--loss', choices=['bce'], default='bce')
    parser.add_argument('--augmentation', choices=['standard'], default='standard')
    parser.add_argument('--palette-diagnostics', action='store_true')
    parser.add_argument('--palette-train', action='store_true', help='Also fit the head on synthetic-palette features')
    parser.add_argument('--smoke', action='store_true', help='1 epoch, 1 head step; use runner for scene subsampling')
    args = parser.parse_args()
    if args.smoke:
        args.epochs, args.steps_per_epoch = 1, 1
    if min(args.epochs, args.steps_per_epoch, args.batch_size, args.feature_batch_size) < 1 or not 0 < args.positive_sampling < 1:
        parser.error('Positive training sizes and 0 < positive-sampling < 1 required')
    if args.palette_train and not args.palette_diagnostics:
        parser.error('Palette training needs --palette-diagnostics')
    if args.palette_diagnostics and args.modality != 'IR':
        parser.error('Palette diagnostics are IR-only')
    require_cuda()
    args.out.mkdir(parents=True, exist_ok=True)
    state_path = args.out/'job-state.json'
    write(state_path, {'status': 'RUNNING', 'started_utc': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())})
    started = time.perf_counter()
    try:
        split = read(args.split); train_ids, val_ids = validate_split(split)
        candidates = read(args.candidates); validate_candidates(candidates, val_ids, args.modality)
        source = args.train_dir/args.modality
        defect = {'EO': 'crack', 'IR': 'hotspot'}[args.modality]
        train_objects = {f: read(source/'label'/f'{f}.json')['shapes'] for f in train_ids}
        if any(o['label'] not in ('solar_panel', defect) for objects in train_objects.values() for o in objects):
            raise ValueError('Unexpected training labels')
        config = feature_config(args.backbone, args.input_size)
        encoder = Encoder(config, args.feature_batch_size)
        identity = {'split_sha256': sha(args.split), 'candidates_sha256': sha(args.candidates),
                    'source_sha256': sha(__file__), 'backbone': config}

        def extract(objects, tag, palette=None):
            return features_for_objects(encoder, objects, source/'image', args.out/f'{tag}_features.npy',
                                        args.modality, args.feature_cache, palette)

        features, rows = extract(train_objects, 'train')
        y = np.asarray([int(train_objects[f][i]['label'] == defect) for f, i in rows])
        groups = np.asarray([str(split['groups'][f]) for f, _ in rows])
        inner_folds = scene_folds(y, groups)
        palettes = {}
        if args.palette_diagnostics:
            palettes = {name: extract(train_objects, f'train_{name}', name)[0] for name in ('inferno', 'jet')}
        train_x, train_y = features, y
        expand = lambda ids: ids
        if args.palette_train:
            train_x = np.concatenate([np.asarray(features)] + [np.asarray(v) for v in palettes.values()])
            train_y = np.tile(y, 1+len(palettes))
            expand = lambda ids: np.concatenate([ids + k*len(y) for k in range(1+len(palettes))])
        oof = np.full(len(y), np.nan); folds = []
        oof_palettes = {name: np.full(len(y), np.nan) for name in palettes}
        for n, (fit_ids, hold_ids) in enumerate(inner_folds):
            head, history = fit(train_x, train_y, expand(fit_ids), args, f'fold{n+1}')
            oof[hold_ids] = predict(head, features, hold_ids)
            for name, values in palettes.items():
                oof_palettes[name][hold_ids] = predict(head, values, hold_ids)
            folds.append({'fit_scenes': sorted(set(groups[fit_ids])), 'held_out_scenes': sorted(set(groups[hold_ids])),
                          'held_out_positive': int(y[hold_ids].sum()), 'history': history})
        if not np.isfinite(oof).all():
            raise ValueError('Incomplete OOF predictions')
        threshold = best_threshold(y, oof)
        recipe = {'epochs': args.epochs, 'steps_per_epoch': args.steps_per_epoch, 'batch_size': args.batch_size,
                  'positive_sampling': args.positive_sampling, 'lr': .0003, 'seed': SEED, 'view_mode': args.view_mode,
                  'crop': f'{args.input_size[0]}x{args.input_size[1]} canonical',
                  'pooling': args.pooling, 'loss': args.loss, 'augmentation': 'none; frozen deterministic features',
                  'head': 'linear; fit-only feature standardization', 'features': config,
                  'palette_diagnostics': args.palette_diagnostics, 'palette_train': args.palette_train, 'smoke_only': args.smoke}
        selection = {'threshold': threshold, 'source': 'Train-scene 3-fold OOF F1 only',
                     'train_oof': classification_metrics(y, oof, threshold, groups), 'folds': folds, 'fixed_recipe': recipe,
                     'synthetic_palette_oof': {name: classification_metrics(y, scores, threshold, groups)
                                               for name, scores in oof_palettes.items()}}
        write(args.out/'selection.json', selection)
        np.savez_compressed(args.out/'oof_scores.npz', scores=oof, labels=y, groups=groups,
                            **{f'palette_{name}': scores for name, scores in oof_palettes.items()})
        head, history = fit(train_x, train_y, expand(np.arange(len(y))), args, 'final')
        checkpoint = {**head, 'kind': 'vfm-linear-v1', 'threshold': threshold, 'modality': args.modality,
                      'identity': identity, 'recipe': recipe, 'feature_config': config}
        torch.save(checkpoint, args.out/'model.pt')
        reloaded = torch.load(args.out/'model.pt', map_location='cpu', weights_only=True)
        check_ids = np.arange(min(16, len(y)))
        if not np.allclose(predict(head, features, check_ids), predict(reloaded, features, check_ids), rtol=0, atol=1e-7):
            raise RuntimeError('Checkpoint round-trip changed head scores')
        # Outer validation annotations are opened only after the head/threshold are frozen.
        val_objects = {f: read(source/'label'/f'{f}.json')['shapes'] for f in val_ids}
        val_features, val_rows = extract(val_objects, 'val')
        val_y = np.asarray([int(val_objects[f][i]['label'] == defect) for f, i in val_rows])
        val_groups = np.asarray([str(split['groups'][f]) for f, _ in val_rows])
        val_scores = predict(head, val_features)
        synthetic_val = {name: classification_metrics(val_y, predict(head, extract(val_objects, f'val_{name}', name)[0]),
                                                       threshold, val_groups) for name in palettes}
        auto_features, auto_rows = extract({Path(k).stem: v for k, v in candidates.items()}, 'auto')
        auto_scores = predict(head, auto_features)
        reasons = Counter(o.get('reason', '') for objects in train_objects.values() for o in objects
                          if o['label'] == defect and o.get('reason'))
        reason = reasons.most_common(1)[0][0] if reasons else ('太陽能板表面有裂痕。' if args.modality == 'EO' else '太陽能板出現局部熱點。')
        predictions = assign_labels(candidates, auto_rows, auto_scores, args.modality, threshold, reason)
        write(args.out/f'{args.modality}_val_predictions.json', predictions)
        np.savez_compressed(args.out/'val_scores.npz', gt_scores=val_scores, auto_scores=auto_scores,
                            auto_file_ids=np.asarray([f for f, _ in auto_rows]), auto_indices=np.asarray([i for _, i in auto_rows]))
        gt = {f'train/{args.modality}/image/{f}.jpg': val_objects[f] for f in val_ids}
        write(args.out/'report.json', {'date': time.strftime('%Y-%m-%d', time.gmtime()), 'identity': identity,
              'gpu': torch.cuda.get_device_name(0), 'torch': str(torch.__version__), 'selection': selection,
              'gt_crop_val': classification_metrics(val_y, val_scores, threshold, val_groups),
              'synthetic_palette_gt_crop_val': synthetic_val, 'automatic_geometry': evaluate(gt, predictions, list(gt))['all'],
              'n_val_images': len(val_ids), 'modality': args.modality, 'defect_label': defect,
              'n_val_defects': int(val_y.sum()), 'final_history': history, 'elapsed_seconds': time.perf_counter()-started,
              'warnings': ['Local proxy only, not competition score.', 'No val-based model/epoch/threshold selection.',
                           'GT-crop OOF calibration may shift on automatic crops.',
                           'Deterministic frozen features; standard augmentation is accepted but not applied.',
                           'Synthetic palettes are stress tests, not measured real pseudocolor robustness.']})
        write(state_path, {'status': 'SUCCEEDED', 'elapsed_seconds': time.perf_counter()-started})
    except Exception as error:
        write(state_path, {'status': 'FAILED', 'error': str(error)})
        raise


if __name__ == '__main__':
    main()
