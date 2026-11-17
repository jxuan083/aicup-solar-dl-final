"""EO crack / IR hotspot MobileNetV3 with train-scene OOF calibration.

Fixed epochs and sampling are chosen before opening validation results. This
experiment changes classification only; supplied automatic polygons stay fixed.
"""
import argparse
from collections import Counter
import math
from pathlib import Path
import random
import time

import cv2
import numpy as np
from defect_linear_probe import (best_threshold, classification_metrics, read,
                                rectify, sha, validate_candidates, validate_split, write)

SEED = 20261022


def scene_folds(labels, groups):
    from sklearn.model_selection import StratifiedGroupKFold
    labels, groups = np.asarray(labels), np.asarray(groups)
    if len(set(groups[labels == 1])) < 3:
        raise ValueError('Need three positive training scenes for OOF')
    folds = list(StratifiedGroupKFold(3, shuffle=True, random_state=SEED).split(labels, labels, groups))
    for fit, hold in folds:
        if set(groups[fit]) & set(groups[hold]) or set(labels[fit]) != {0, 1}:
            raise ValueError('Invalid training scene fold')
    return folds


def build_crops(objects, image_dir, path, size=(128, 224)):
    rows = [(f, i) for f in sorted(objects) for i in range(len(objects[f]))]
    if not rows:
        raise ValueError('No panel crops')
    crops = np.lib.format.open_memmap(path, mode='w+', dtype=np.uint8, shape=(len(rows), 3, size[1], size[0]))
    row = 0
    for n, f in enumerate(sorted(objects)):
        image = cv2.imread(str(image_dir/f'{f}.jpg'))
        if image is None:
            raise FileNotFoundError(image_dir/f'{f}.jpg')
        for obj in objects[f]:
            crops[row] = rectify(image, obj['points'], size=size)[:, :, ::-1].transpose(2, 0, 1)
            row += 1
        if (n+1) % 100 == 0 or n+1 == len(objects):
            print('crops', path.name, n+1, '/', len(objects), flush=True)
    crops.flush()
    return crops, rows


class StackedCrops:
    """Index two crop arrays as one without copying either memmap."""

    def __init__(self, first, second):
        self.first, self.second, self.offset = first, second, len(first)

    def __len__(self):
        return self.offset + len(self.second)

    def __getitem__(self, index):
        return self.first[index] if index < self.offset else self.second[index-self.offset]


class CropDataset:
    def __init__(self, crops, indices, labels=None):
        self.crops, self.indices, self.labels = crops, np.asarray(indices), labels

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, index):
        import torch
        i = self.indices[index]
        return torch.from_numpy(np.array(self.crops[i], copy=True)), float(self.labels[i]) if self.labels is not None else 0.


def palette_rgb(x, palette):
    """Synthetic color-map stress test; RGB intensity is not calibrated temperature."""
    if palette not in ('inferno', 'jet'):
        raise ValueError('Unknown synthetic palette')
    lut = cv2.applyColorMap(np.arange(256, dtype=np.uint8)[:, None],
                           cv2.COLORMAP_INFERNO if palette == 'inferno' else cv2.COLORMAP_JET)
    lut = x.new_tensor(lut[:, 0, ::-1].copy()).div_(255)
    intensity = (x.mean(dim=1)*255).round().long().clamp_(0, 255)
    return lut[intensity].permute(0, 3, 1, 2)


def normalized(x, augment=False, augmentation='standard', palette=None):
    import torch
    x = x.cuda(non_blocking=True).float().div_(255)
    if augment:
        horizontal = torch.rand((len(x), 1, 1, 1), device='cuda') < .5
        vertical = torch.rand((len(x), 1, 1, 1), device='cuda') < .5
        x = torch.where(horizontal, x.flip(-1), x)
        x = torch.where(vertical, x.flip(-2), x)
        brightness = .85 + .3*torch.rand((len(x), 1, 1, 1), device='cuda')
        x = (x*brightness).clamp_(0, 1)
        if augmentation == 'thermal-palette':
            choice = torch.rand((len(x), 1, 1, 1), device='cuda')
            # Half raw RGB, a quarter inferno, a quarter jet. No test data used.
            raw = x
            x = torch.where(choice < .25, palette_rgb(raw, 'inferno'), x)
            x = torch.where((choice >= .25) & (choice < .5), palette_rgb(raw, 'jet'), x)
        elif augmentation != 'standard':
            raise ValueError('Unknown augmentation')
    if palette is not None:
        x = palette_rgb(x, palette)
    mean = x.new_tensor([.485, .456, .406])[None, :, None, None]
    std = x.new_tensor([.229, .224, .225])[None, :, None, None]
    return (x-mean)/std


def sampling_weights(labels, positive_sampling):
    if not 0 < positive_sampling < 1:
        raise ValueError('Positive sampling must be between zero and one')
    counts = np.bincount(labels, minlength=2)
    if min(counts) == 0:
        raise ValueError('Training needs both classes')
    return np.where(labels == 1, positive_sampling/counts[1],
                    (1-positive_sampling)/counts[0])


def crop_size_for(view_mode):
    if view_mode == 'full':
        return (128, 224)
    if view_mode in ('highres', 'global-local', 'global-local-overlap'):
        return (256, 448)
    raise ValueError('Unknown view mode')


def panel_logits(model, x, view_mode='full', pooling='max'):
    """Weakly supervised MIL: only the panel bag has a label, never each tile."""
    import torch
    if pooling not in ('max', 'logmeanexp'):
        raise ValueError('Unknown pooling')
    crop_size_for(view_mode)
    if view_mode in ('full', 'highres'):
        return model(x).flatten()
    if tuple(x.shape[-2:]) != (448, 256):
        raise ValueError('Global-local requires a 256x448 rectified panel')
    global_view = torch.nn.functional.interpolate(x, size=(224, 128), mode='bilinear', align_corners=False)
    views = [global_view] + [x[:, :, y:y+224, z:z+128] for y in (0, 224) for z in (0, 128)]
    if view_mode == 'global-local-overlap':
        views.append(x[:, :, 112:336, 64:192])
    logits = model(torch.cat(views)).reshape(len(views), len(x))
    # A panel-level loss is applied after pooling; no positive tile labels.
    if pooling == 'max':
        return logits.amax(dim=0)
    return torch.logsumexp(logits.float(), dim=0)-math.log(len(views))


def panel_loss(logits, targets, kind='bce'):
    import torch
    loss = torch.nn.functional.binary_cross_entropy_with_logits(logits.float(), targets.float(), reduction='none')
    if kind == 'bce':
        return loss.mean()
    if kind == 'focal':
        pt = torch.exp(-loss)
        return (loss*(1-pt).square()).mean()  # gamma=2, no extra class alpha
    if kind == 'hard-negative':
        positive, negative = loss[targets == 1], loss[targets == 0]
        if not len(negative):
            return loss.mean()
        hard = negative.topk(max(1, math.ceil(len(negative)*.5))).values
        # Retain original class mass; focus the normal loss on its hardest half.
        return (positive.sum()+hard.mean()*len(negative))/len(loss)
    raise ValueError('Unknown panel loss')


def fit(crops, labels, indices, args, tag):
    import torch
    from torch.utils.data import DataLoader, WeightedRandomSampler
    from torchvision.models import mobilenet_v3_small
    random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED); torch.cuda.manual_seed_all(SEED)
    model = mobilenet_v3_small(weights=None)
    model.load_state_dict(torch.load(args.weights, map_location='cpu', weights_only=True))
    model.classifier[-1] = torch.nn.Linear(model.classifier[-1].in_features, 1)
    model.cuda()
    y = labels[indices]
    weights = sampling_weights(y, args.positive_sampling)
    sampler = WeightedRandomSampler(weights, args.steps_per_epoch*args.batch_size, replacement=True,
                                    generator=torch.Generator().manual_seed(SEED))
    loader = DataLoader(CropDataset(crops, indices, labels), batch_size=args.batch_size, sampler=sampler,
                        num_workers=2, pin_memory=True)
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, args.epochs)
    history = []
    for epoch in range(args.epochs):
        model.train()
        # Preserve pretrained running statistics under class-oversampled batches.
        for layer in model.modules():
            if isinstance(layer, torch.nn.modules.batchnorm._BatchNorm):
                layer.eval()
        total, seen = 0., 0
        for x, target in loader:
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast('cuda', dtype=torch.bfloat16):
                output = panel_logits(model, normalized(x, augment=True, augmentation=args.augmentation), args.view_mode, args.pooling)
                loss = panel_loss(output, target.cuda().float(), args.loss)
            if not torch.isfinite(loss):
                raise RuntimeError('Non-finite training loss')
            loss.backward(); optimizer.step()
            total += float(loss.detach())*len(x); seen += len(x)
        scheduler.step()
        history.append({'epoch': epoch+1, 'loss': total/seen})
        print(tag, 'epoch', epoch+1, 'loss', total/seen, flush=True)
        write(args.out/f'{tag}_history.json', history)
    return model, history


def predict(model, crops, indices, batch_size, view_mode='full', pooling='max', palette=None):
    import torch
    from torch.utils.data import DataLoader
    loader = DataLoader(CropDataset(crops, indices), batch_size=batch_size, num_workers=2, pin_memory=True)
    result = []
    model.eval()
    with torch.inference_mode():
        for x, _ in loader:
            with torch.autocast('cuda', dtype=torch.bfloat16):
                score = panel_logits(model, normalized(x, palette=palette), view_mode, pooling).float().sigmoid()
            result.append(score.cpu().numpy())
    return np.concatenate(result)


def main():
    import torch
    from evaluate import evaluate
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--modality', choices=['EO', 'IR'], default='EO')
    parser.add_argument('--weights', type=Path, required=True)
    parser.add_argument('--candidates', type=Path, required=True)
    parser.add_argument('--split', type=Path, default=Path('data/split.json'))
    parser.add_argument('--train-dir', type=Path, default=Path('9_16_train_set/train'))
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--epochs', type=int, default=6)
    parser.add_argument('--steps-per-epoch', type=int, default=150)
    parser.add_argument('--batch-size', type=int, default=128)
    parser.add_argument('--positive-sampling', type=float, default=.25)
    parser.add_argument('--view-mode', choices=['full', 'highres', 'global-local', 'global-local-overlap'], default='full')
    parser.add_argument('--pooling', choices=['max', 'logmeanexp'], default='max')
    parser.add_argument('--loss', choices=['bce', 'focal', 'hard-negative'], default='bce')
    parser.add_argument('--augmentation', choices=['standard', 'thermal-palette'], default='standard')
    parser.add_argument('--palette-diagnostics', action='store_true')
    parser.add_argument('--pseudo-positives', type=Path,
                        help='Self-training positives: JSON {image key: [{points: quad}]} scored by an earlier model')
    parser.add_argument('--pseudo-image-dir', type=Path,
                        help='Image directory the pseudo-positive keys live in (e.g. 9_30_test_set/test/IR/image)')
    args = parser.parse_args()
    if args.modality != 'IR' and (args.augmentation == 'thermal-palette' or args.palette_diagnostics):
        parser.error('Thermal palette settings are IR-only')
    if args.view_mode in ('full', 'highres') and args.pooling != 'max':
        parser.error('Multiple-view pooling requires a global-local view mode')
    if not 0 < args.positive_sampling < 1:
        parser.error('Positive sampling must be between zero and one')
    crop_size = crop_size_for(args.view_mode)
    modality = args.modality
    defect = {'EO': 'crack', 'IR': 'hotspot'}[modality]
    if min(args.epochs, args.steps_per_epoch, args.batch_size) < 1:
        parser.error('Training settings must be positive')
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA required; no CPU fallback')
    args.out.mkdir(parents=True, exist_ok=True)
    state_path = args.out/'job-state.json'
    write(state_path, {'status': 'RUNNING', 'started_utc': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())})
    started = time.perf_counter()
    try:
        cv2.setNumThreads(1); torch.set_num_threads(4)
        split = read(args.split); train_ids, val_ids = validate_split(split)
        candidates = read(args.candidates); validate_candidates(candidates, val_ids, modality)
        source = args.train_dir/modality
        annotations = {f: read(source/'label'/f'{f}.json')['shapes'] for f in train_ids+val_ids}
        identity = {'split_sha256': sha(args.split), 'candidates_sha256': sha(args.candidates),
                    'weights_sha256': sha(args.weights), 'source_sha256': sha(__file__)}
        if identity['weights_sha256'] != '047dcff4addef86ea5bc2eff13c9614dc11f47ab1160d0a71a25e7db994f4e1f':
            raise ValueError('Unexpected pretrained weights')
        # Build the training cache without opening held-out annotations for selection.
        train_objects = {f: annotations[f] for f in train_ids}
        crops, rows = build_crops(train_objects, source/'image', args.out/'train_crops.npy', size=crop_size)
        y = np.asarray([int(train_objects[f][i]['label'] == defect) for f, i in rows])
        groups = np.asarray([str(split['groups'][f]) for f, _ in rows])
        # Self-training positives never enter a held-out fold, so the threshold stays calibrated on real labels only.
        train_crops, y_train, pseudo_indices = crops, y, np.empty(0, int)
        if bool(args.pseudo_positives) != bool(args.pseudo_image_dir):
            parser.error('Pseudo-labelling needs both --pseudo-positives and --pseudo-image-dir')
        if args.pseudo_positives:
            pseudo = {Path(k).stem: v for k, v in read(args.pseudo_positives).items() if v}
            pseudo_crops, pseudo_rows = build_crops(pseudo, args.pseudo_image_dir,
                                                    args.out/'pseudo_crops.npy', size=crop_size)
            train_crops = StackedCrops(crops, pseudo_crops)
            y_train = np.concatenate([y, np.ones(len(pseudo_rows), int)])
            pseudo_indices = np.arange(len(y), len(y_train))
            print('pseudo positives', len(pseudo_rows), 'from', len(pseudo), 'images', flush=True)
        oof = np.full(len(y), np.nan); folds = []
        oof_palettes = {name: np.full(len(y), np.nan) for name in ('inferno', 'jet')} if args.palette_diagnostics else {}
        for n, (fit_ids, hold_ids) in enumerate(scene_folds(y, groups)):
            model, history = fit(train_crops, y_train, np.concatenate([fit_ids, pseudo_indices]), args, f'fold{n+1}')
            oof[hold_ids] = predict(model, crops, hold_ids, args.batch_size, args.view_mode, args.pooling)
            for name, scores in oof_palettes.items():
                scores[hold_ids] = predict(model, crops, hold_ids, args.batch_size, args.view_mode, args.pooling, palette=name)
            folds.append({'fit_scenes': sorted(set(groups[fit_ids])), 'held_out_scenes': sorted(set(groups[hold_ids])),
                          'held_out_positive': int(y[hold_ids].sum()), 'history': history})
            del model; torch.cuda.empty_cache()
        if not np.isfinite(oof).all():
            raise ValueError('Incomplete OOF predictions')
        threshold = best_threshold(y, oof)
        selection = {'threshold': threshold, 'source': 'Train-scene 3-fold OOF F1 only',
                     'train_oof': classification_metrics(y, oof, threshold, groups), 'folds': folds,
                     'fixed_recipe': {'epochs': args.epochs, 'steps_per_epoch': args.steps_per_epoch,
                                      'batch_size': args.batch_size, 'lr': .0003, 'positive_sampling': args.positive_sampling,
                                      'seed': SEED, 'crop': f'{crop_size[0]}x{crop_size[1]} canonical', 'view_mode': args.view_mode,
                                      'pooling': args.pooling, 'loss': args.loss, 'augmentation': args.augmentation,
                                      'focal_gamma': 2 if args.loss == 'focal' else None,
                                      'hard_negative_fraction': .5 if args.loss == 'hard-negative' else None,
                                      'palette_diagnostics': args.palette_diagnostics, 'batchnorm': 'frozen running stats'}}
        selection['synthetic_palette_oof'] = {name: classification_metrics(y, scores, threshold, groups)
                                              for name, scores in oof_palettes.items()}
        write(args.out/'selection.json', selection)
        np.savez_compressed(args.out/'oof_scores.npz', scores=oof, labels=y, groups=groups,
                            **{f'palette_{name}': scores for name, scores in oof_palettes.items()})
        model, history = fit(train_crops, y_train, np.arange(len(y_train)), args, 'final')
        torch.save({'state_dict': model.cpu().state_dict(), 'threshold': threshold,
                    'identity': identity, 'recipe': selection['fixed_recipe']}, args.out/'model.pt')
        model.cuda()
        val_objects = {f: annotations[f] for f in val_ids}
        val_crops, val_rows = build_crops(val_objects, source/'image', args.out/'val_crops.npy', size=crop_size)
        val_y = np.asarray([int(val_objects[f][i]['label'] == defect) for f, i in val_rows])
        val_groups = np.asarray([str(split['groups'][f]) for f, _ in val_rows])
        val_scores = predict(model, val_crops, np.arange(len(val_rows)), args.batch_size, args.view_mode, args.pooling)
        synthetic_val = {}
        for name in oof_palettes:
            scores = predict(model, val_crops, np.arange(len(val_rows)), args.batch_size, args.view_mode, args.pooling, palette=name)
            synthetic_val[name] = classification_metrics(val_y, scores, threshold, val_groups)
        auto_objects = {Path(k).stem: v for k, v in candidates.items()}
        auto_crops, auto_rows = build_crops(auto_objects, source/'image', args.out/'auto_crops.npy', size=crop_size)
        auto_scores = predict(model, auto_crops, np.arange(len(auto_rows)), args.batch_size, args.view_mode, args.pooling)
        # Only training reasons are consulted. Geometry and candidate ordering remain fixed.
        reasons = Counter(obj.get('reason', '') for objects in train_objects.values() for obj in objects
                          if obj['label'] == defect and obj.get('reason'))
        reason = reasons.most_common(1)[0][0] if reasons else ('太陽能板表面有裂痕。' if modality == 'EO' else '太陽能板出現局部熱點。')
        predictions = {k: [] for k in candidates}
        for (f, i), score in zip(auto_rows, auto_scores):
            key = f'train/{modality}/image/{f}.jpg'
            obj = {'label': defect if score >= threshold else 'solar_panel', 'points': candidates[key][i]['points']}
            if obj['label'] == defect:
                obj['reason'] = reason
            predictions[key].append(obj)
        gt = {f'train/{modality}/image/{f}.jpg': val_objects[f] for f in val_ids}
        write(args.out/f'{modality}_val_predictions.json', predictions)
        np.savez_compressed(args.out/'val_scores.npz', gt_scores=val_scores, auto_scores=auto_scores,
                            auto_file_ids=np.asarray([f for f, _ in auto_rows]), auto_indices=np.asarray([i for _, i in auto_rows]))
        write(args.out/'report.json', {'date': time.strftime('%Y-%m-%d', time.gmtime()), 'identity': identity,
              'gpu': torch.cuda.get_device_name(0), 'torch': torch.__version__, 'selection': selection,
              'gt_crop_val': classification_metrics(val_y, val_scores, threshold, val_groups),
              'synthetic_palette_gt_crop_val': synthetic_val,
              'automatic_geometry': evaluate(gt, predictions, list(gt))['all'],
              'n_val_images': len(val_ids), 'modality': modality, 'defect_label': defect,
              'n_val_defects': int(val_y.sum()), 'final_history': history,
              'pseudo_positives': {'n': int(len(pseudo_indices)),
                                   'source': str(args.pseudo_positives) if args.pseudo_positives else None},
              'elapsed_seconds': time.perf_counter()-started,
              'warnings': ['Local proxy only, not competition score.', 'Development val has been inspected historically; report class and scene counts explicitly.',
                           'No val-based model/epoch/threshold selection; no competition test inference.',
                           'OOF calibration uses GT crops, so automatic-crop distribution shift remains possible.',
                           'Synthetic palettes are stress tests, not measured robustness on real pseudocolor test scenes.']})
        write(state_path, {'status': 'SUCCEEDED', 'elapsed_seconds': time.perf_counter()-started})
    except Exception as error:
        write(state_path, {'status': 'FAILED', 'error': str(error)})
        raise


if __name__ == '__main__':
    main()
