"""Short annotation-only test of copying IR hotspot locations to EO crack labels.

No training/inference. IR hotspot and EO panel polygons are ground truth, so this
is an optimistic diagnostic, not an end-to-end model score or true registration.
"""
import argparse
import json
from pathlib import Path


def area(poly):
    return abs(sum(a[0] * b[1] - b[0] * a[1]
                   for a, b in zip(poly, poly[1:] + poly[:1]))) / 2 if poly else 0.0


def intersection(subject, clip):
    orientation = sum(a[0] * b[1] - b[0] * a[1]
                      for a, b in zip(clip, clip[1:] + clip[:1]))
    sign = 1 if orientation >= 0 else -1
    output = subject
    for a, b in zip(clip, clip[1:] + clip[:1]):
        if not output:
            break
        def side(p):
            return sign * ((b[0] - a[0]) * (p[1] - a[1])
                           - (b[1] - a[1]) * (p[0] - a[0]))
        old, output = output, []
        previous = old[-1]
        for current in old:
            previous_side, current_side = side(previous), side(current)
            if (current_side >= 0) != (previous_side >= 0):
                t = previous_side / (previous_side - current_side)
                output.append([previous[0] + t * (current[0] - previous[0]),
                               previous[1] + t * (current[1] - previous[1])])
            if current_side >= 0:
                output.append(current)
            previous = current
    return output


def convex(poly):
    turns = []
    for a, b, c in zip(poly, poly[1:] + poly[:1], poly[2:] + poly[:2]):
        cross = (b[0] - a[0]) * (c[1] - b[1]) - (b[1] - a[1]) * (c[0] - b[0])
        if abs(cross) > 1e-8:
            turns.append(cross > 0)
    return not turns or all(v == turns[0] for v in turns)


def iou(a, b):
    inter = area(intersection(a, b))
    union = area(a) + area(b) - inter
    return inter / union if union > 0 else 0.0


def bounds(shapes):
    points = [p for s in shapes for p in s['points']]
    return [min(p[0] for p in points), min(p[1] for p in points),
            max(p[0] for p in points), max(p[1] for p in points)]


def transform(poly, eo, ir, mode):
    if mode == 'raw_coordinates':
        return poly
    if mode == 'image_size':
        return [[x * eo['imageWidth'] / ir['imageWidth'],
                 y * eo['imageHeight'] / ir['imageHeight']] for x, y in poly]
    source, target = bounds(ir['shapes']), bounds(eo['shapes'])
    return [[target[0] + (x - source[0]) * (target[2] - target[0]) / max(source[2] - source[0], 1e-9),
             target[1] + (y - source[1]) * (target[3] - target[1]) / max(source[3] - source[1], 1e-9)]
            for x, y in poly]


def metrics(counts):
    tp, fp, fn = counts['tp'], counts['fp'], counts['fn']
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    return {**counts, 'precision': precision, 'recall': recall,
            'f1': 2 * precision * recall / (precision + recall) if precision + recall else 0.0}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--train-dir', required=True)
    ap.add_argument('--split-file', required=True)
    ap.add_argument('--out', required=True)
    args = ap.parse_args()
    assert abs(iou([[0, 0], [2, 0], [2, 2], [0, 2]],
                   [[1, 0], [3, 0], [3, 2], [1, 2]]) - 1/3) < 1e-9
    split = json.loads(Path(args.split_file).read_text())['split']
    train = Path(args.train_dir)
    modes = ['raw_coordinates', 'image_size', 'panel_union_bbox']
    settings = [(m, t) for m in modes for t in (0.1, 0.25, 0.5)]
    counters = {f'{m}_iou{t}': {subset: dict(tp=0, fp=0, fn=0, unmatched_hotspots=0)
                               for subset in ('all', 'train', 'val')} for m, t in settings}
    examples = []
    population = dict(eo_panels=0, crack=0, ir_panels=0, hotspot=0,
                      pairs=0, excluded_pairs_nonconvex=0, same_panel_count_pairs=0)
    for path in sorted((train / 'EO/label').glob('*.json')):
        eo = json.loads(path.read_text())
        ir = json.loads((train / 'IR/label' / path.name).read_text())
        if any(not convex(s['points']) for d in (eo, ir) for s in d['shapes']):
            population['excluded_pairs_nonconvex'] += 1
            continue  # Do not silently use a convex clipper on nonconvex polygons.
        population['pairs'] += 1
        population['same_panel_count_pairs'] += len(eo['shapes']) == len(ir['shapes'])
        population['eo_panels'] += len(eo['shapes'])
        population['ir_panels'] += len(ir['shapes'])
        positives = {i for i, s in enumerate(eo['shapes']) if s['label'] == 'crack'}
        hotspots = [s for s in ir['shapes'] if s['label'] == 'hotspot']
        population['crack'] += len(positives)
        population['hotspot'] += len(hotspots)
        for mode in modes:
            scores = [[iou(transform(h['points'], eo, ir, mode), e['points'])
                       for e in eo['shapes']] for h in hotspots]
            for threshold in (0.1, 0.25, 0.5):
                # Label-blind, one-to-one greedy geometric correspondence.
                candidates = sorted([(s, h, e) for h, row in enumerate(scores)
                                     for e, s in enumerate(row) if s >= threshold], reverse=True)
                used_h, predicted = set(), set()
                for score, h, e in candidates:
                    if h not in used_h and e not in predicted:
                        used_h.add(h)
                        predicted.add(e)
                values = dict(tp=len(predicted & positives), fp=len(predicted - positives),
                              fn=len(positives - predicted), unmatched_hotspots=len(hotspots) - len(used_h))
                name = f'{mode}_iou{threshold}'
                for subset in ('all', split[path.stem]):
                    for key, value in values.items():
                        counters[name][subset][key] += value
                if mode == 'panel_union_bbox' and threshold == 0.25 and positives:
                    examples.append(dict(file=path.stem, eo_panels=len(eo['shapes']),
                                         ir_panels=len(ir['shapes']), **values))
    report = dict(scope='GT IR hotspots -> perfect GT EO panel candidates; label-blind simple transforms',
                  warning='No true cross-camera registration; not a learned-model or official TIoU score',
                  population=population,
                  settings={name: {subset: metrics(c) for subset, c in groups.items()}
                            for name, groups in counters.items()},
                  examples=examples[:30])
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2))
    print(json.dumps(population))
    for name, groups in report['settings'].items():
        print(name, 'all', groups['all'], 'val', groups['val'])


if __name__ == '__main__':
    main()
