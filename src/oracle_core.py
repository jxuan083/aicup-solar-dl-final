"""Remote-only localization oracle: GT-shrunk cores, watershed, quad fitting.

GT is used only for seeds and evaluation. All GT/prediction labels are collapsed
to solar_panel, so this measures geometry, not defect classification or text.
The existing evaluator is approximate, not the competition evaluation kit.
"""
import argparse
import json
import multiprocessing as mp
from pathlib import Path

import cv2
import numpy as np
from scipy.ndimage import distance_transform_edt, find_objects
from skimage.segmentation import watershed

from evaluate import evaluate, to_poly
from mask_baseline import FG_THR, fit_quad, predict_image


def segment(image, shapes, shrink, elevation):
    fg = image.max(axis=2) > FG_THR
    markers = np.zeros(fg.shape, np.int32)
    missing = collisions = 0
    for idx, shape in enumerate(shapes, 1):
        poly = to_poly(shape['points'])
        distance = poly.area * (1 - shrink ** 2) / max(poly.length, 1e-9)
        core = poly.buffer(-distance, join_style=2)
        if core.is_empty:
            missing += 1
            continue
        if core.geom_type != 'Polygon':
            core = max((g for g in core.geoms if g.geom_type == 'Polygon'),
                       key=lambda g: g.area, default=None)
        if core is None:
            missing += 1
            continue
        mask = np.zeros(fg.shape, np.uint8)
        cv2.fillPoly(mask, [np.rint(core.exterior.coords).astype(np.int32)], 1)
        mask = (mask > 0) & fg
        collisions += int(np.count_nonzero(mask & (markers > 0)))
        mask &= markers == 0
        if not mask.any():
            missing += 1
            continue
        markers[mask] = idx
    core_union = (markers > 0).astype(np.uint8)
    component_count, markers = cv2.connectedComponents(core_union, connectivity=4)
    # Match the actual semantic model: binary cores -> connected components.
    # GT instance identities must not survive into watershed.
    if elevation == 'distance':
        energy = -distance_transform_edt(fg)
    else:
        energy = np.zeros(fg.shape, np.float32)
    regions = watershed(energy, markers, mask=fg, connectivity=1)
    predictions = []
    # Tight component ROIs avoid one full-frame scan per panel.
    for idx, slices in enumerate(find_objects(regions), 1):
        if slices is None:
            continue
        sy, sx = slices
        x0, y0 = sx.start, sy.start
        mask = (regions[slices] == idx).astype(np.uint8)
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        if not contours:
            continue
        contour = max(contours, key=cv2.contourArea)[:, 0, :]
        if len(contour) < 4:
            continue
        contour += np.array([x0, y0])
        quad = fit_quad(contour)
        center = quad.mean(0)
        delta = quad - center
        quad += 0.5 * delta / (np.linalg.norm(delta, axis=1, keepdims=True) + 1e-9)
        quad[:, 0] = quad[:, 0].clip(0, image.shape[1])
        quad[:, 1] = quad[:, 1].clip(0, image.shape[0])
        predictions.append({'label': 'solar_panel', 'points': quad.round(3).tolist()})
    return predictions, {'missing_cores': missing, 'core_collision_pixels': collisions,
                         'core_components': component_count - 1,
                         'gt_instances': len(shapes),
                         'unassigned_foreground_pixels': int(np.count_nonzero(fg & (regions == 0)))}


def process(task):
    key, train_dir, shrink, elevation = task
    cv2.setNumThreads(1)
    relative = key.removeprefix('train/')
    path = Path(train_dir) / relative
    image = cv2.imread(str(path))
    if image is None:
        raise ValueError(f'Cannot read {path}')
    annotation = path.parent.parent / 'label' / (path.stem + '.json')
    shapes = json.loads(annotation.read_text(encoding='utf-8'))['shapes']
    gt = [{'label': 'solar_panel', 'points': s['points']} for s in shapes]
    if elevation == 'baseline':
        pred, diagnostics = predict_image(str(path)), {}
    elif elevation == 'ceiling':
        pred, diagnostics = gt, {}
    else:
        pred, diagnostics = segment(image, shapes, shrink, elevation)
    score = evaluate({key: gt}, {key: pred}, keys=[key])['summary']['micro']
    return key, gt, pred, diagnostics, score


def self_test():
    image = np.zeros((64, 96, 3), np.uint8)
    image[10:50, 8:88] = 160
    shapes = [{'points': [[8, 10], [48, 10], [48, 50], [8, 50]]},
              {'points': [[48, 10], [88, 10], [88, 50], [48, 50]]}]
    for elevation in ('flat', 'distance'):
        pred, diag = segment(image, shapes, 0.4, elevation)
        assert len(pred) == 2 and diag['missing_cores'] == 0, (pred, diag)
        gt = [{'label': 'solar_panel', **s} for s in shapes]
        result = evaluate({'train/EO/image/synthetic.jpg': gt},
                          {'train/EO/image/synthetic.jpg': pred})
        assert result['summary']['micro'] > 0.9, result
    print('Synthetic touching-panel checks passed', flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--train-dir', required=True)
    parser.add_argument('--split-file', required=True)
    parser.add_argument('--out', required=True)
    parser.add_argument('--workers', type=int, default=6)
    parser.add_argument('--modalities', nargs='+', choices=('EO', 'IR'), default=['EO', 'IR'])
    args = parser.parse_args()
    self_test()
    split = json.loads(Path(args.split_file).read_text(encoding='utf-8'))['split']
    keys = [f'train/{mod}/image/{name}.jpg' for mod in dict.fromkeys(args.modalities)
            for name, subset in sorted(split.items()) if subset == 'val']
    assert keys, 'Empty validation split'
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    report = {'scope': 'scene-grouped validation, geometry only, oracle GT seeds',
              'evaluator': 'existing approximate evaluator; not official competition score',
              'images': len(keys), 'modalities': args.modalities, 'settings': {}}
    settings = [('ceiling', 0.4), ('baseline', 0.4), ('flat', 0.4),
                ('distance', 0.4), ('flat', 0.6), ('distance', 0.6),
                ('flat', 0.8), ('distance', 0.8)]
    for elevation, shrink in settings:
        name = f'{elevation}_r{shrink}'
        print(f'Start {name}: {len(keys)} images', flush=True)
        tasks = [(key, args.train_dir, shrink, elevation) for key in keys]
        with mp.Pool(args.workers) as pool:
            results = []
            for result in pool.imap(process, tasks, chunksize=1):
                results.append(result)
                if len(results) % 50 == 0:
                    print(f'{name}: {len(results)}/{len(keys)}', flush=True)
        gt = {r[0]: r[1] for r in results}
        pred = {r[0]: r[2] for r in results}
        scores = evaluate(gt, pred, keys=keys)  # Missing predictions never omit images.
        details = [{'key': r[0], 'micro': r[4], 'gt_count': len(r[1]),
                    'pred_count': len(r[2]), **r[3]} for r in results]
        report['settings'][name] = {'scores': scores,
                                   'worst_images': sorted(details, key=lambda r: r['micro'])[:20],
                                   'diagnostics': {k: sum(r[3].get(k, 0) for r in results)
                                                   for k in ('missing_cores', 'core_collision_pixels',
                                                             'unassigned_foreground_pixels', 'core_components', 'gt_instances')}}
        (out / f'{name}_predictions.json').write_text(json.dumps(pred))
        (out / f'{name}_per_image.json').write_text(json.dumps(details, indent=2))
        (out / 'report.json').write_text(json.dumps(report, indent=2))
        print(name, scores['summary'], flush=True)
    oracle = {k: v for k, v in report['settings'].items()
              if k.startswith(('flat', 'distance'))}
    best = max(oracle, key=lambda k: oracle[k]['scores']['summary']['micro'])
    report['best'] = best
    report['geometry_gate_0_97_passed'] = oracle[best]['scores']['summary']['micro'] >= 0.97
    (out / 'report.json').write_text(json.dumps(report, indent=2))
    print('Finished:', best, 'gate passed:', report['geometry_gate_0_97_passed'], flush=True)


if __name__ == '__main__':
    main()
