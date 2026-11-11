"""Pinned C-RADIO panel LoRA; train-only calibration, fixed outer validation.

No PEFT dependency. Default budget: 3 x 60 balanced batches of 32; full train
scoring is still required for prevalence calibration. H100 timing is unverified.
"""
import argparse
from collections import Counter
import hashlib
import inspect
from pathlib import Path
import time
import types

import cv2
import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, WeightedRandomSampler

from defect_linear_probe import (best_threshold, classification_metrics, read, rectify,
                                 sha, validate_candidates, validate_split, write)
from eo_cnn_probe import SEED, CropDataset, sampling_weights, scene_folds
from vfm_panel_probe import feature_config, input_size, require_cuda
from apply_vfm_probe import assign_labels


class LoRALinear(nn.Module):
    def __init__(self, base, rank):
        super().__init__()
        self.base = base
        self.lora_a = nn.Parameter(torch.empty(rank, base.in_features, device=base.weight.device))
        self.lora_b = nn.Parameter(torch.zeros(base.out_features, rank, device=base.weight.device))
        nn.init.kaiming_uniform_(self.lora_a, a=5**.5)
        self.scale = 1.0  # alpha = rank

    def forward(self, x):
        return self.base(x) + nn.functional.linear(
            nn.functional.linear(x, self.lora_a), self.lora_b).to(x.dtype)*self.scale


def attention_targets(block):
    return {name: layer for name, layer in block.named_modules()
            if isinstance(layer, nn.Linear) and name.split('.')[-1] in ('qkv', 'proj')
            and any('attn' in part.lower() or 'attention' in part.lower() for part in name.split('.')[:-1])}


def crop_cache(objects, image_dir, path, size):
    """Per-run RGB uint8 NCHW memmap; metadata excludes labels."""
    rows = [(f, i) for f in sorted(objects) for i in range(len(objects[f]))]
    identity = {'size': list(size), 'rectify_source': sha(Path(__file__).with_name('defect_linear_probe.py')),
                'images': [[f, sha(image_dir/f'{f}.jpg'), [o['points'] for o in objects[f]]]
                           for f in sorted(objects) if objects[f]]}
    metadata = path.with_suffix('.json')
    shape = (len(rows), 3, size[1], size[0])
    if path.exists() and metadata.exists() and read(metadata) == identity:
        crops = np.load(path, mmap_mode='r', allow_pickle=False)
        if crops.shape != shape or crops.dtype != np.uint8:
            raise ValueError(f'Invalid crop cache: {path}')
        return crops, rows
    metadata.unlink(missing_ok=True)
    if not rows:
        np.save(path, np.empty(shape, dtype=np.uint8))
        write(metadata, identity)
        return np.load(path, mmap_mode='r', allow_pickle=False), rows
    crops = np.lib.format.open_memmap(path, mode='w+', dtype=np.uint8, shape=shape)
    offset = 0
    for n, f in enumerate(sorted(objects)):
        if not objects[f]:
            continue
        image = cv2.imread(str(image_dir/f'{f}.jpg'))
        if image is None:
            raise FileNotFoundError(image_dir/f'{f}.jpg')
        for obj in objects[f]:
            crops[offset] = rectify(image, obj['points'], size=size)[:, :, ::-1].transpose(2, 0, 1)
            offset += 1
        if (n+1) % 100 == 0:
            print('crops', path.name, n+1, '/', len(objects), flush=True)
    crops.flush()
    write(metadata, identity)
    return crops, rows


class PanelLoRA(nn.Module):
    def __init__(self, config, rank=16, blocks=8, expected_targets=None):
        super().__init__()
        if config != feature_config('c-radio-v4-h', (224, 384)):
            raise ValueError('LoRA requires pinned C-RADIOv4-H and 224x384 crops')
        if min(rank, blocks) < 1:
            raise ValueError('LoRA rank and block count must be positive')
        require_cuda()
        from transformers import AutoModel
        self.backbone = AutoModel.from_pretrained(config['id'], revision=config['revision'],
                                                  trust_remote_code=True, dtype=torch.bfloat16).cuda().eval()
        for p in self.backbone.parameters():
            p.requires_grad_(False)
        # HF/contextlib decorators preserve __wrapped__. Unwrap forward only,
        # keeping RADIO's own preprocessing and summary/patch pooling intact.
        for name, module in self.backbone.named_modules():
            forward = module.forward
            if hasattr(forward, '__wrapped__'):
                source = inspect.getsource(forward)
                if 'no_grad' in source or 'inference_mode' in source:
                    module.forward = types.MethodType(inspect.unwrap(forward), module)
                    print('bypass forward decorator:', name or '<HF root>', flush=True)
        # Prefer RADIO's complete inner module over a potentially detached HF
        # wrapper. Do not call the bare ViT, which omits RADIO preprocessing.
        inner = getattr(self.backbone, 'radio_model', None)
        self.forward_path = 'radio_model' if isinstance(inner, nn.Module) else '<HF root>'
        print('RADIO forward path:', self.forward_path, flush=True)
        stacks = [(name, layer) for name, layer in self.backbone.named_modules()
                  if isinstance(layer, (nn.ModuleList, nn.Sequential)) and len(layer)
                  and name.split('.')[-1] in ('blocks', 'layers')
                  and all({'qkv', 'proj'} <= {n.split('.')[-1] for n in attention_targets(b)} for b in layer)]
        print('RADIO block stacks:', [(name, len(stack)) for name, stack in stacks], flush=True)
        if len(stacks) != 1:
            raise RuntimeError(f'Need exactly one transformer block stack with attention qkv/proj; found {[n for n, _ in stacks]}')
        stack_name, stack = stacks[0]
        if blocks > len(stack):
            raise RuntimeError(f'Requested last {blocks} blocks, found only {len(stack)} in {stack_name}')
        self.targets = []
        for index in range(len(stack)-blocks, len(stack)):
            for name, layer in attention_targets(stack[index]).items():
                parent_name, _, leaf = name.rpartition('.')
                parent = stack[index].get_submodule(parent_name) if parent_name else stack[index]
                setattr(parent, leaf, LoRALinear(layer, rank))
                self.targets.append(f'{stack_name}.{index}.{name}')
        if not self.targets or (expected_targets is not None and self.targets != expected_targets):
            raise RuntimeError(f'LoRA target mismatch: discovered {self.targets}; expected {expected_targets}')
        print('LoRA targets:', self.targets, flush=True)
        self.head = nn.Linear(5120, 1).cuda()

    def features(self, x):
        module = self.backbone.radio_model if self.forward_path == 'radio_model' else self.backbone
        output = module(x)
        if not isinstance(output, (tuple, list)) or len(output) != 2:
            raise RuntimeError('RADIO must return (summary, patches); inspect internal forward/preprocessing')
        summary, patches = output
        if (not isinstance(summary, torch.Tensor) or not isinstance(patches, torch.Tensor)
                or summary.ndim != 2 or patches.ndim != 3
                or summary.shape[0] != len(x) or patches.shape[:2] != (len(x), 336)):
            raise RuntimeError('RADIO expected summary [B,S], patches [B,336,D] for 224x384')
        features = torch.cat([summary.float(), patches.float().mean(1), patches.float().amax(1)], 1)
        if features.shape[1] != 5120 or not torch.isfinite(features).all():
            raise RuntimeError(f'Invalid RADIO pooled features: {features.shape}; expected 5120 finite values')
        if torch.is_grad_enabled() and not features.requires_grad:
            raise RuntimeError('RADIO detached features: no_grad/inference wrapper still active; inspect internal module')
        return features

    def forward(self, x):
        return self.head(self.features(x)).flatten()

    def adapter_state(self):
        return {name: p.detach().cpu().clone() for name, p in self.named_parameters() if p.requires_grad}


def frozen_digest(model):
    """Exact full frozen-weight bytes, streamed one tensor at a time (no sample)."""
    h = hashlib.sha256()
    for name, p in model.named_parameters():
        if not p.requires_grad:
            h.update(name.encode())
            h.update(p.detach().contiguous().reshape(-1).view(torch.uint8).cpu().numpy().tobytes())
    return h.hexdigest()


def prepare(x, augment=False):
    x = x.cuda(non_blocking=True).float().div_(255)
    if augment:
        for axis in (-1, -2):
            mask = torch.rand((len(x), 1, 1, 1), device=x.device) < .5
            x = torch.where(mask, x.flip(axis), x)
        brightness = .95 + .1*torch.rand((len(x), 1, 1, 1), device=x.device)
        contrast = .95 + .1*torch.rand((len(x), 1, 1, 1), device=x.device)
        center = x.mean((2, 3), keepdim=True)
        x = ((x-center)*contrast+center)*brightness
        x = x.clamp(0, 1)
    return x  # RADIO owns normalization; preserve actual IR RGB palette.


def fit(crops, labels, indices, args, tag):
    torch.manual_seed(SEED); torch.cuda.manual_seed_all(SEED)
    model = PanelLoRA(feature_config(args.backbone, args.input_size), args.lora_rank, args.lora_blocks)
    adapters = [(n, p) for n, p in model.named_parameters() if '.lora_' in n]
    optimizer = torch.optim.AdamW([{'params': [p for _, p in adapters], 'lr': args.lr},
                                  {'params': model.head.parameters(), 'lr': args.head_lr}], weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, args.epochs)
    sampler = WeightedRandomSampler(sampling_weights(labels[indices], args.positive_sampling),
                                    args.steps_per_epoch*args.batch_size, replacement=True,
                                    generator=torch.Generator().manual_seed(SEED))
    loader = DataLoader(CropDataset(crops, indices, labels), batch_size=args.batch_size,
                        sampler=sampler, num_workers=2, pin_memory=True)
    before_base = frozen_digest(model)
    before_adapter = {n: p.detach().clone() for n, p in adapters}
    verified, history = False, []
    for epoch in range(args.epochs):
        # LoRA has no dropout; eval freezes all original stochastic/stateful layers
        # without disabling autograd, including the trainable linear head.
        model.eval()
        torch.cuda.synchronize(); started = time.perf_counter()
        total, seen = 0., 0
        for x, target in loader:
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast('cuda', dtype=torch.bfloat16):
                loss = nn.functional.binary_cross_entropy_with_logits(model(prepare(x, True)).float(), target.cuda().float())
            if not torch.isfinite(loss):
                raise RuntimeError('Non-finite LoRA training loss')
            loss.backward()
            for name, p in adapters:
                if p.grad is None or not torch.isfinite(p.grad).all():
                    raise RuntimeError(f'LoRA gradient missing/non-finite: {name}; inspect RADIO no_grad wrappers')
            optimizer.step()
            if any(not torch.isfinite(p).all() for _, p in adapters):
                raise RuntimeError('Non-finite LoRA parameters after optimizer step')
            if not verified:
                unchanged = [n for n, p in adapters if n.endswith('lora_b') and torch.equal(p, before_adapter[n])]
                base_changed = frozen_digest(model) != before_base
                if unchanged or base_changed:
                    raise RuntimeError(f'First-step integrity failure: unchanged LoRA B={unchanged}; frozen_base_changed={base_changed}')
                verified = True
                print('FIRST_STEP_VERIFIED: every LoRA B changed; all frozen base weights byte-identical', flush=True)
                del before_adapter
            total += float(loss.detach())*len(x); seen += len(x)
        scheduler.step()
        torch.cuda.synchronize(); elapsed = time.perf_counter()-started
        history.append({'epoch': epoch+1, 'loss': total/seen, 'seconds': elapsed,
                        'crops_per_second': seen/elapsed, 'first_step_verified': verified})
        print(tag, history[-1], flush=True)
        write(args.out/f'{tag}_history.json', history)
    return model, history


def predict(model, crops, indices, batch_size):
    loader = DataLoader(CropDataset(crops, indices), batch_size=batch_size, num_workers=2, pin_memory=True)
    scores = []
    model.eval()
    with torch.inference_mode(), torch.autocast('cuda', dtype=torch.bfloat16):
        for x, _ in loader:
            scores.append(model(prepare(x)).float().sigmoid().cpu().numpy())
    result = np.concatenate(scores) if scores else np.empty(0, dtype=np.float32)
    if not np.isfinite(result).all():
        raise RuntimeError('Non-finite LoRA predictions')
    return result


def load_checkpoint(checkpoint):
    if checkpoint.get('kind') != 'vfm-lora-v1':
        raise ValueError('Expected vfm-lora-v1 checkpoint')
    config = checkpoint['lora_config']
    features = checkpoint['feature_config']
    if (checkpoint['backbone_id'] != features['id'] or checkpoint['backbone_revision'] != features['revision']
            or config['alpha'] != config['rank']):
        raise ValueError('Inconsistent checkpoint backbone revision or LoRA scaling')
    model = PanelLoRA(checkpoint['feature_config'], config['rank'], config['blocks'], config['targets'])
    expected = model.adapter_state()
    state = checkpoint['state_dict']
    if set(state) != set(expected) or any(state[k].shape != expected[k].shape for k in expected):
        raise ValueError('Checkpoint must contain exactly LoRA and head tensors with matching shapes')
    if any(not torch.isfinite(value).all() for value in state.values()):
        raise ValueError('Non-finite checkpoint adapter/head')
    model.load_state_dict(state, strict=False)  # Exact trainable key set checked above; base intentionally omitted.
    return model


def main():
    from evaluate import evaluate
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--modality', choices=['EO', 'IR'], default='EO')
    parser.add_argument('--weights', type=Path, help='Compatibility only; pinned HF base is used')
    parser.add_argument('--backbone', choices=['c-radio-v4-h'], default='c-radio-v4-h')
    parser.add_argument('--input-size', type=input_size, default=(224, 384))
    parser.add_argument('--feature-batch-size', type=int, default=32, help='Compatibility only; use --batch-size')
    parser.add_argument('--feature-cache', type=Path, help='Compatibility only; uint8 crops are cached per output run')
    parser.add_argument('--candidates', type=Path, required=True)
    parser.add_argument('--split', type=Path, default=Path('data/split.json'))
    parser.add_argument('--train-dir', type=Path, default=Path('9_16_train_set/train'))
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--lora-rank', type=int, default=16)
    parser.add_argument('--lora-blocks', type=int, default=8)
    parser.add_argument('--lr', type=float, default=1e-4)
    parser.add_argument('--head-lr', type=float, default=1e-3)
    parser.add_argument('--epochs', type=int, default=3)
    parser.add_argument('--steps-per-epoch', type=int, default=60)
    parser.add_argument('--batch-size', type=int, default=32)
    parser.add_argument('--positive-sampling', type=float, default=.5)
    parser.add_argument('--oof-folds', type=int, choices=[0, 3], default=0)
    parser.add_argument('--view-mode', choices=['full'], default='full')
    parser.add_argument('--pooling', choices=['max'], default='max')
    parser.add_argument('--loss', choices=['bce'], default='bce')
    parser.add_argument('--augmentation', choices=['standard'], default='standard')
    parser.add_argument('--palette-diagnostics', action='store_true', help='Compatibility only; synthetic palettes are disabled')
    parser.add_argument('--palette-train', action='store_true')
    parser.add_argument('--smoke', action='store_true')
    args = parser.parse_args()
    if args.smoke:
        args.epochs, args.steps_per_epoch = 1, 1
    if (min(args.epochs, args.steps_per_epoch, args.batch_size, args.lora_rank, args.lora_blocks) < 1
            or not 0 < args.positive_sampling < 1 or not np.isfinite([args.lr, args.head_lr]).all()
            or min(args.lr, args.head_lr) <= 0 or tuple(args.input_size) != (224, 384)):
        parser.error('Need positive sizes/rates, 0 < positive-sampling < 1, and input size 224x384')
    if args.palette_train:
        parser.error('LoRA preserves actual IR RGB; synthetic palette training is unsupported')
    if args.palette_diagnostics:
        print('Palette diagnostics compatibility flag accepted; synthetic palettes disabled', flush=True)
    require_cuda()
    args.out.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    state_path = args.out/'job-state.json'
    write(state_path, {'status': 'RUNNING'})
    try:
        split = read(args.split); train_ids, val_ids = validate_split(split)
        candidates = read(args.candidates); validate_candidates(candidates, val_ids, args.modality)
        source = args.train_dir/args.modality
        defect = {'EO': 'crack', 'IR': 'hotspot'}[args.modality]
        objects = {f: read(source/'label'/f'{f}.json')['shapes'] for f in train_ids}
        if any(o['label'] not in ('solar_panel', defect) for obs in objects.values() for o in obs):
            raise ValueError('Unexpected training labels')
        crops, rows = crop_cache(objects, source/'image', args.out/'train_crops.npy', args.input_size)
        y = np.asarray([int(objects[f][i]['label'] == defect) for f, i in rows], dtype=int)
        sampling_weights(y, args.positive_sampling)  # Fail before loading base for empty/single-class train.
        groups = np.asarray([str(split['groups'][f]) for f, _ in rows])
        ids = np.arange(len(y)); folds = []
        scores = np.full(len(y), np.nan)
        if args.oof_folds:
            for n, (fit_ids, hold_ids) in enumerate(scene_folds(y, groups)):
                model, history = fit(crops, y, fit_ids, args, f'fold{n+1}')
                scores[hold_ids] = predict(model, crops, hold_ids, args.batch_size)
                folds.append({'fit_scenes': sorted(set(groups[fit_ids])), 'held_out_scenes': sorted(set(groups[hold_ids])),
                              'held_out_positive': int(y[hold_ids].sum()), 'history': history})
                del model; torch.cuda.empty_cache()
        model, history = fit(crops, y, ids, args, 'final')
        if not args.oof_folds:
            scores = predict(model, crops, ids, args.batch_size)
        if not np.isfinite(scores).all():
            raise RuntimeError('Incomplete calibration predictions')
        threshold = best_threshold(y, scores) if args.oof_folds else float(np.quantile(scores, 1-float(y.mean())))
        config = feature_config(args.backbone, args.input_size)
        recipe = {'epochs': args.epochs, 'steps_per_epoch': args.steps_per_epoch, 'batch_size': args.batch_size,
                  'positive_sampling': args.positive_sampling, 'lr': args.lr, 'head_lr': args.head_lr,
                  'seed': SEED, 'view_mode': args.view_mode, 'crop': '224x384 canonical', 'pooling': args.pooling,
                  'loss': args.loss, 'augmentation': 'flips + brightness/contrast +/-5%; actual RGB',
                  'head': 'linear on summary+patch_mean+patch_max', 'features': config,
                  'palette_diagnostics': False, 'palette_train': False, 'oof_folds': args.oof_folds,
                  'smoke_only': args.smoke}
        selection = {'threshold': threshold,
                     'source': ('Train-scene 3-fold OOF F1 only' if args.oof_folds else
                                'TRAIN IN-SAMPLE predictions, NOT OOF; score quantile matches train positive prevalence; ties may differ'),
                     'train_oof': classification_metrics(y, scores, threshold, groups), 'folds': folds,
                     'fixed_recipe': recipe, 'synthetic_palette_oof': {}}
        write(args.out/'selection.json', selection)
        np.savez_compressed(args.out/'oof_scores.npz', scores=scores, labels=y, groups=groups)
        identity = {'split_sha256': sha(args.split), 'candidates_sha256': sha(args.candidates),
                    'source_sha256': sha(__file__), 'backbone': config}
        checkpoint = {'kind': 'vfm-lora-v1', 'state_dict': model.adapter_state(), 'threshold': threshold,
                      'modality': args.modality, 'identity': identity, 'recipe': recipe, 'feature_config': config,
                      'backbone_id': config['id'], 'backbone_revision': config['revision'],
                      'lora_config': {'rank': args.lora_rank, 'alpha': args.lora_rank,
                                      'blocks': args.lora_blocks, 'targets': model.targets}}
        torch.save(checkpoint, args.out/'model.pt')
        # Verify serialized adapter/head exactly, without loading a second base.
        saved = torch.load(args.out/'model.pt', map_location='cpu', weights_only=True)
        if any(not torch.equal(v, saved['state_dict'][k]) for k, v in checkpoint['state_dict'].items()):
            raise RuntimeError('Checkpoint round-trip changed adapter/head tensors')
        val_objects = {f: read(source/'label'/f'{f}.json')['shapes'] for f in val_ids}
        val_crops, val_rows = crop_cache(val_objects, source/'image', args.out/'val_crops.npy', args.input_size)
        val_y = np.asarray([int(val_objects[f][i]['label'] == defect) for f, i in val_rows])
        val_groups = np.asarray([str(split['groups'][f]) for f, _ in val_rows])
        val_scores = predict(model, val_crops, np.arange(len(val_rows)), args.batch_size)
        auto_crops, auto_rows = crop_cache({Path(k).stem: v for k, v in candidates.items()}, source/'image',
                                          args.out/'auto_crops.npy', args.input_size)
        auto_scores = predict(model, auto_crops, np.arange(len(auto_rows)), args.batch_size)
        reasons = Counter(o['reason'] for obs in objects.values() for o in obs if o['label'] == defect and o.get('reason'))
        reason = reasons.most_common(1)[0][0] if reasons else ('太陽能板表面有裂痕。' if args.modality == 'EO' else '太陽能板出現局部熱點。')
        predictions = assign_labels(candidates, auto_rows, auto_scores, args.modality, threshold, reason)
        write(args.out/f'{args.modality}_val_predictions.json', predictions)
        np.savez_compressed(args.out/'val_scores.npz', gt_scores=val_scores, auto_scores=auto_scores,
                            auto_file_ids=np.asarray([f for f, _ in auto_rows]), auto_indices=np.asarray([i for _, i in auto_rows]))
        gt = {f'train/{args.modality}/image/{f}.jpg': val_objects[f] for f in val_ids}
        elapsed = time.perf_counter()-started
        write(args.out/'report.json', {'date': time.strftime('%Y-%m-%d', time.gmtime()), 'identity': identity,
              'gpu': torch.cuda.get_device_name(0), 'torch': str(torch.__version__), 'selection': selection,
              'gt_crop_val': classification_metrics(val_y, val_scores, threshold, val_groups),
              'synthetic_palette_gt_crop_val': {}, 'automatic_geometry': evaluate(gt, predictions, list(gt))['all'],
              'n_val_images': len(val_ids), 'modality': args.modality, 'defect_label': defect,
              'n_val_defects': int(val_y.sum()), 'final_history': history, 'elapsed_seconds': elapsed,
              'warnings': ['Local proxy only, not competition score.', 'No val-based model/epoch/threshold selection.',
                           'Default train_oof is IN-SAMPLE, not held-out; see selection.source.',
                           'GT-crop calibration may shift on automatic crops.', 'IR synthetic palettes disabled.',
                           '15-minute H100 runtime target is unverified; OOF trains four models.']})
        print('TOTAL_SECONDS', elapsed, 'TARGET_SECONDS', 900, flush=True)
        write(state_path, {'status': 'SUCCEEDED', 'elapsed_seconds': elapsed})
    except Exception as error:
        write(state_path, {'status': 'FAILED', 'error': str(error)})
        raise


if __name__ == '__main__':
    main()
