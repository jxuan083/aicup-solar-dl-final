"""Geometry-only panel cleanup; Shapely >= 2. No dataset access on import/selftest.

H100 examples:
  python scripts/geom_postprocess.py --eval --root . --report geom_report.json
  python scripts/geom_postprocess.py --apply --in candidates.json --out cleaned.json
  python scripts/geom_postprocess.py --apply --submission-in sub.json --submission-out sub2.json
  python scripts/geom_postprocess.py --selftest

Eval searches the Cartesian product of --grid-* values (0 disables an op).
Select parameters on validation; use the matching explicit flags for apply.
Invalid/zero-area inputs pass through, still counting in the scorer denominator.
Splits use the parent's rotated rectangle, with no inferred inter-panel gaps.
"""
import argparse
import importlib.util
import itertools
import json
import math
import multiprocessing as mp
import os
import sys
import time
from collections import Counter
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from statistics import median

from shapely.geometry import Polygon, box
from shapely.strtree import STRtree

EPS = 1e-9
DEFECT = {'hotspot', 'crack'}


@dataclass(frozen=True)
class Config:
    rectify: bool = True
    split: bool = True
    dedupe: bool = True
    t_rect: float = .9
    rect_mode: str = 'minrect'
    split_tol: float = .2
    split_angle: float = 20.0
    min_samples: int = 3
    t_iou: float = .8
    t_contain: float = .95
    snap: float = 0.0
    snap_tol: float = .25

    def __post_init__(self):
        for name in ('t_rect', 'split_tol', 't_iou', 't_contain', 'snap', 'snap_tol'):
            if not 0 <= getattr(self, name) <= 1:
                raise ValueError(name + ' must be in [0, 1]')
        if self.rect_mode not in ('minrect', 'typical'):
            raise ValueError('rect_mode must be minrect or typical')
        if self.min_samples < 1 or not 0 <= self.split_angle <= 90:
            raise ValueError('min_samples >= 1 and split_angle in [0, 90] required')


def to_poly(points):
    """Same conversion/repair as aicup_eval.to_poly, including two-point boxes."""
    try:
        if len(points) == 2:
            (x1, y1), (x2, y2) = points
            p = box(min(x1, x2), min(y1, y2), max(x1, x2), max(y1, y2))
        else:
            p = Polygon([(float(x), float(y)) for x, y in points])
            if not p.is_valid:
                p = p.buffer(0)
        return None if p.is_empty or p.area <= 0 else p
    except Exception:
        return None


def frame(p):
    q = list(p.minimum_rotated_rectangle.exterior.coords)[:4]
    edges = [(q[(i + 1) % 4][0] - q[i][0],
              q[(i + 1) % 4][1] - q[i][1]) for i in (0, 1)]
    lengths = [math.hypot(*e) for e in edges]
    j = int(lengths[1] > lengths[0])
    return min(lengths), max(lengths), math.atan2(edges[j][1], edges[j][0]) % math.pi


def angle_delta(a, b):
    return (a - b + math.pi / 2) % math.pi - math.pi / 2


def estimate_typical(objects, min_samples=3):
    """Unweighted image medians; dominant axial orientation, in radians.

    Filter area outliers for size/orientation estimates. With too few valid
    samples, disable size-dependent operations instead of inventing a prior.
    """
    rows = []
    for obj in objects:
        p = to_poly(obj['points'])
        if p is not None:
            rows.append((p.area, *frame(p)))
    if len(rows) < min_samples:
        return None
    area = median(r[0] for r in rows)
    core = [r for r in rows if .5 * area <= r[0] <= 1.5 * area]
    if len(core) < min_samples:
        return None
    bins = Counter(int(r[3] / math.pi * 36) % 36 for r in core)
    b = max(range(36), key=lambda i: sum(bins[(i + j) % 36] for j in (-1, 0, 1)))
    center = (b + .5) * math.pi / 36
    angles = [r[3] for r in core if abs(angle_delta(r[3], center)) <= math.pi / 12]
    theta = (center + median(angle_delta(a, center) for a in angles)) % math.pi
    return dict(area=area, short=median(r[1] for r in core),
                long=median(r[2] for r in core), theta=theta)


def rectangle(cx, cy, short, long, theta):
    u, v = (math.cos(theta), math.sin(theta)), (-math.sin(theta), math.cos(theta))
    return [[cx + a * long * u[0] / 2 + b * short * v[0] / 2,
             cy + a * long * u[1] / 2 + b * short * v[1] / 2]
            for a, b in ((-1, -1), (1, -1), (1, 1), (-1, 1))]


def rectify(objects, t_rect=.9, mode='minrect', typical=None):
    out, changed = [], 0
    for obj in objects:
        p = to_poly(obj['points'])
        if p is not None and p.area / p.minimum_rotated_rectangle.area < t_rect:
            if mode == 'typical' and typical is None:
                out.append(dict(obj))
                continue
            points = (rectangle(p.centroid.x, p.centroid.y, typical['short'],
                                typical['long'], typical['theta']) if mode == 'typical'
                      else [list(q) for q in list(p.minimum_rotated_rectangle.exterior.coords)[:4]])
            obj = dict(obj, points=points)
            changed += 1
        out.append(dict(obj))
    return out, changed


def split_merged(objects, typical=None, tolerance=.2, angle_limit=20.0):
    out, parents, added = [], 0, 0
    for obj in objects:
        p = to_poly(obj['points'])
        choice = None
        if p is not None and typical:
            q = list(p.minimum_rotated_rectangle.exterior.coords)[:4]
            lengths = [math.dist(q[0], q[j]) for j in (1, 3)]
            theta = math.atan2(q[1][1] - q[0][1], q[1][0] - q[0][0])
            d = abs(angle_delta(theta, typical['theta']))
            aligned = min(d, abs(math.pi / 2 - d)) <= math.radians(angle_limit)
            expected = ([typical['long'], typical['short']] if d <= math.pi / 4
                        else [typical['short'], typical['long']])
            matches = []
            if aligned:
                for axis, k in itertools.product((0, 1), range(2, 5)):
                    errors = [abs(p.area / (k * typical['area']) - 1),
                              abs(lengths[axis] / (k * expected[axis]) - 1),
                              abs(lengths[1 - axis] / expected[1 - axis] - 1)]
                    if max(errors) <= tolerance:
                        matches.append((sum(errors), axis, k))
            if matches:
                _, axis, k = min(matches)
                # Reorder the rectangle so q0 -> q1 is the expansion axis.
                if axis:
                    q = [q[0], q[3], q[2], q[1]]
                choice = q, k
        if choice is None:
            out.append(dict(obj))
            continue
        q, k = choice
        def lerp(a, b, t):
            return [a[j] + (b[j] - a[j]) * t for j in (0, 1)]
        for i in range(k):
            points = [lerp(q[0], q[1], i / k), lerp(q[0], q[1], (i + 1) / k),
                      lerp(q[3], q[2], (i + 1) / k), lerp(q[3], q[2], i / k)]
            out.append(dict(obj, points=points))
        parents += 1
        added += k - 1
    return out, dict(split_parents=parents, split_added=added)


def snap_panels(objects, typical=None, strength=0.0, tolerance=.25):
    out, changed = [], 0
    for obj in objects:
        p = to_poly(obj['points'])
        if p is not None and typical and strength:
            short, long, theta = frame(p)
            if max(abs(p.area / typical['area'] - 1),
                   abs(short / typical['short'] - 1),
                   abs(long / typical['long'] - 1)) <= tolerance:
                target = rectangle(p.centroid.x, p.centroid.y,
                                   short + strength * (typical['short'] - short),
                                   long + strength * (typical['long'] - long),
                                   theta + strength * angle_delta(typical['theta'], theta))
                # A rectangle is the geometric interpretation of snapping.
                if not p.equals(Polygon(target)):
                    obj = dict(obj, points=target)
                    changed += 1
        out.append(dict(obj))
    return out, changed


def dedupe(objects, t_iou=.8, t_contain=.95, prefer_defect=False):
    """Greedy NMS by log-distance to image median area, stable on ties.

    Containment is symmetric: after ranking, either containment direction
    suppresses the lower-priority polygon. Return survivors in source order.
    """
    polys = [to_poly(o['points']) for o in objects]
    valid = [i for i, p in enumerate(polys) if p is not None]
    if not valid:
        return [dict(o) for o in objects], 0
    area = median(polys[i].area for i in valid)
    order = sorted(valid, key=lambda i: (
        -int(prefer_defect and objects[i].get('label') in DEFECT),
        abs(math.log(polys[i].area / area)), i))
    tree = STRtree([polys[i] for i in valid])
    kept, dropped = set(), set()
    for i in order:
        p = polys[i]
        for j0 in tree.query(p):
            j = valid[int(j0)]
            if j not in kept:
                continue
            q = polys[j]
            inter = p.intersection(q).area
            if (inter / (p.area + q.area - inter) > t_iou or
                    inter / min(p.area, q.area) > t_contain):
                dropped.add(i)
                break
        else:
            kept.add(i)
    return [dict(o) for i, o in enumerate(objects) if i not in dropped], len(dropped)


def process_image(objects, config=Config(), prefer_defect=False):
    """rectify -> split -> optional snap -> dedupe; never mutates input."""
    typical = estimate_typical(objects, config.min_samples)
    out = [dict(o) for o in objects]
    counts = Counter(n_in=len(out), rectified=0, split_parents=0,
                     split_added=0, snapped=0, dropped=0)
    if config.rectify:
        out, counts['rectified'] = rectify(out, config.t_rect, config.rect_mode, typical)
    if config.split:
        out, changes = split_merged(out, typical, config.split_tol, config.split_angle)
        counts.update(changes)
    if config.snap:
        out, counts['snapped'] = snap_panels(out, typical, config.snap, config.snap_tol)
    if config.dedupe:
        out, counts['dropped'] = dedupe(out, config.t_iou, config.t_contain, prefer_defect)
    counts['n_out'] = len(out)
    return out, dict(counts)


def _apply_image(task):
    key, objects, config, prefer_defect = task
    out, counts = process_image(objects, config, prefer_defect)
    return key, out, counts


def postprocess(data, config=Config(), prefer_defect=False, workers=1):
    """Return (same-schema dict, aggregate change counts); preserve key order."""
    tasks = ((k, v, config, prefer_defect) for k, v in data.items())
    counts, out = Counter(), {}
    if workers == 1:
        results = map(_apply_image, tasks)
        for key, objects, changes in results:
            out[key] = objects
            counts.update(changes)
    else:
        with mp.Pool(workers) as pool:
            for key, objects, changes in pool.imap(_apply_image, tasks, chunksize=8):
                out[key] = objects
                counts.update(changes)
    return out, dict(counts)


def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def write_json(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False, allow_nan=False, indent=1) + '\n',
                    encoding='utf-8')


def load_scorer(root):
    path = Path(root) / 'outputs/github-research-1109/aicup_eval.py'
    spec = importlib.util.spec_from_file_location('_geom_aicup_eval', path)
    ev = importlib.util.module_from_spec(spec)
    # Import the provided scorer without creating another file in the repo.
    old = sys.dont_write_bytecode
    sys.dont_write_bytecode = True
    try:
        spec.loader.exec_module(ev)
    finally:
        sys.dont_write_bytecode = old
    return ev


def make_grid(base, rects, splits, nms, snaps):
    configs = []
    for r, s, pair, strength in itertools.product(rects, splits, nms, snaps):
        iou, contain = pair
        configs.append(replace(base, rectify=bool(r), t_rect=r or base.t_rect,
                               split=bool(s), split_tol=s or base.split_tol,
                               dedupe=bool(iou or contain), t_iou=iou, t_contain=contain,
                               snap=strength))
    return list(dict.fromkeys(configs))


_EVAL = None
_CONFIGS = None


def _eval_init(root, configs):
    global _EVAL, _CONFIGS
    _EVAL, _CONFIGS = load_scorer(root), configs


def _eval_image(task):
    mod, key, gt, candidates = task
    gt = [dict(o, label='solar_panel') for o in gt]
    candidates = [dict(o, label='solar_panel') for o in candidates]
    cache, rows = {}, []
    for config in _CONFIGS:
        pred, changes = process_image(candidates, config)
        signature = json.dumps([o['points'] for o in pred], separators=(',', ':'))
        if signature not in cache:
            _, per = _EVAL.score_tiou({key: gt}, {key: pred}, [key])
            r = per['solar_panel']
            cache[signature] = (r['R'] * r['n_gt'], r['P'] * r['n_pred'],
                                r['n_gt'], r['n_pred'])
        rows.append((cache[signature], changes))
    return mod, rows


def pooled(total):
    r_sum, p_sum, n_gt, n_pred = total
    r, p = r_sum / n_gt if n_gt else 0.0, p_sum / n_pred if n_pred else 0.0
    return dict(F1=2 * r * p / (r + p) if r + p else 0.0,
                R=r, P=p, n_gt=n_gt, n_pred=n_pred)


def evaluate(args, configs):
    root = Path(args.root).resolve()
    lgo = root / args.lgo_out
    tasks, seen, sources = [], set(), []
    for fold, mod in itertools.product(args.folds, args.modalities):
        path = lgo / f'fold_{fold}' / mod / 'candidates_valid.json'
        data = read_json(path)
        sources.append(str(path))
        for key, objects in data.items():
            parts = Path(key).parts
            if len(parts) != 4 or parts[:3] != ('train', mod, 'image'):
                raise ValueError('unexpected validation key: ' + key)
            if (mod, key) in seen:
                raise ValueError('validation image repeated across folds: ' + key)
            seen.add((mod, key))
            gt = read_json(root / '9_16_train_set/train' / mod / 'label' /
                           (Path(key).stem + '.json'))['shapes']
            tasks.append((mod, key, gt, objects))
    if not tasks:
        raise ValueError('no validation images')
    totals = {m: [[0.0, 0.0, 0, 0] for _ in configs] for m in args.modalities}
    changes = {m: [Counter() for _ in configs] for m in args.modalities}
    start = time.monotonic()
    with mp.Pool(args.workers, initializer=_eval_init, initargs=(root, configs)) as pool:
        for done, (mod, rows) in enumerate(pool.imap_unordered(_eval_image, tasks, chunksize=1), 1):
            for i, (values, counts) in enumerate(rows):
                for j, value in enumerate(values):
                    totals[mod][i][j] += value
                changes[mod][i].update(counts)
            if done % 100 == 0 or done == len(tasks):
                print(f'{done}/{len(tasks)} images, {time.monotonic() - start:.1f}s', flush=True)
    rows = []
    for mod in args.modalities:
        ranked = sorted(range(len(configs)), key=lambda i: -pooled(totals[mod][i])['F1'])
        print(f'\n{mod}: pooled folds {",".join(args.folds)}')
        print('config    F1        R         P         n_pred  parameters')
        for i in ranked:
            scores = pooled(totals[mod][i])
            params = asdict(configs[i])
            print(f'c{i:03d}  {scores["F1"]:.6f}  {scores["R"]:.6f}  '
                  f'{scores["P"]:.6f}  {scores["n_pred"]:7d}  '
                  f'r={params["t_rect"] if params["rectify"] else 0} '
                  f's={params["split_tol"] if params["split"] else 0} '
                  f'd={str((params["t_iou"], params["t_contain"])) if params["dedupe"] else "off"} '
                  f'snap={params["snap"]}')
            rows.append(dict(modality=mod, config=f'c{i:03d}', params=params,
                             **scores, changes=dict(changes[mod][i])))
    write_json(args.report, dict(folds=args.folds, modalities=args.modalities,
                                sources=sources, n_images=len(tasks),
                                seconds=time.monotonic() - start, results=rows,
                                note='Validation parameter search, not an unbiased test estimate.'))


def selftest():
    def obj(x, y, w=10, h=20, **fields):
        return dict(label='solar_panel', points=[[x, y], [x + w, y],
                    [x + w, y + h], [x, y + h]], **fields)
    base = [obj(i * 30, 0) for i in range(5)]
    typ = estimate_typical(base)
    assert typ['area'] == 200 and typ['short'] == 10 and typ['long'] == 20
    assert estimate_typical(base[:2]) is None
    for w, h, k in ((20, 20, 2), (30, 20, 3), (40, 20, 4), (10, 40, 2), (10, 60, 3)):
        merged = obj(200, 0, w, h, reason='fake', extra=7)
        merged['label'] = 'crack'
        out, counts = split_merged([merged], typ)
        assert len(out) == k and counts['split_added'] == k - 1
        assert all(o['label'] == 'crack' and o['reason'] == 'fake' and o['extra'] == 7 for o in out)
        assert all(abs(to_poly(o['points']).area - 200) < EPS for o in out)
        assert abs(sum(to_poly(o['points']).area for o in out) - w * h) < EPS
    from shapely.affinity import rotate
    rotated = []
    for o in base + [obj(200, 0, 30, 20)]:
        p = rotate(to_poly(o['points']), 37, origin=(0, 0))
        rotated.append(dict(o, points=[list(p) for p in list(p.exterior.coords)[:4]]))
    out, _ = split_merged(rotated[-1:], estimate_typical(rotated))
    assert len(out) == 3
    duplicate = dict(base[0], label='hotspot', reason='keep me')
    out, n = dedupe(base + [duplicate], prefer_defect=True)
    assert n == 1 and out[-1]['reason'] == 'keep me' and len(out) == 5
    small = obj(1, 1, 8, 18)
    out, n = dedupe(base + [small], t_iou=1, t_contain=.99)
    assert n == 1 and small not in out
    out, n = dedupe([base[0], dict(base[0])], t_iou=1, t_contain=1)
    assert n == 0  # Strict > thresholds.
    crooked = dict(base[0], points=[[0, 0], [10, 0], [6, 20], [4, 20]])
    out, n = rectify([crooked])
    assert n == 1 and abs(to_poly(out[0]['points']).area - 200) < EPS
    out, n = rectify([crooked], mode='typical', typical=typ)
    assert n == 1 and abs(to_poly(out[0]['points']).area - 200) < EPS
    snapped, n = snap_panels([obj(0, 0, 11, 20)], typ, strength=1)
    assert n == 1 and abs(to_poly(snapped[0]['points']).area - 200) < EPS
    off = Config(rectify=False, split=False, dedupe=False)
    invalid = dict(label='solar_panel', points=[[0, 0], [1, 1], [2, 2]])
    data = {'fake/second': base + [invalid], 'fake/first': []}
    before = json.dumps(data)
    out, _ = postprocess(data, off)
    assert out == data and list(out) == list(data) and json.dumps(data) == before
    parallel, _ = postprocess(data, off, workers=2)
    assert parallel == out
    out, _ = process_image(base + [invalid], Config())
    assert invalid in out
    # Only fake polygons go through the official scorer, never its selftest.
    root = Path(__file__).resolve().parents[1]
    _eval_init(root, [off, Config()])
    gt = base + [obj(200, 0), obj(210, 0)]
    pred = base + [obj(200, 0, 20, 20), dict(base[0])]
    _, rows = _eval_image(('EO', 'fake', gt, pred))
    assert pooled(rows[1][0])['F1'] > pooled(rows[0][0])['F1']
    assert abs(pooled(rows[1][0])['F1'] - 1) < EPS
    # Unequal image populations: sum numerators, do not average image F1.
    _, more = _eval_image(('EO', 'other', base[:1], []))
    summed = [a + b for a, b in zip(rows[0][0], more[0][0])]
    _, per = _EVAL.score_tiou({'fake': gt, 'other': base[:1]},
                             {'fake': pred, 'other': []}, ['fake', 'other'])
    assert abs(pooled(summed)['F1'] - per['solar_panel']['F1']) < EPS
    assert len(make_grid(Config(), [0, .85, .9], [0, .15, .25],
                         [(0, 0), (.75, .9), (.85, .95)], [0])) == 27
    print('selftest OK (synthetic polygons only)')


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    mode = ap.add_mutually_exclusive_group(required=True)
    for name in ('eval', 'apply', 'selftest'):
        mode.add_argument('--' + name, action='store_true')
    ap.add_argument('--root', default=str(Path(__file__).resolve().parents[1]))
    ap.add_argument('--lgo-out', default='outputs/lgo-vfm-c4h')
    ap.add_argument('--folds', nargs='+', default=['A', 'B', 'C'])
    ap.add_argument('--modalities', nargs='+', choices=['EO', 'IR'], default=['EO', 'IR'])
    ap.add_argument('--report')
    ap.add_argument('--in', dest='input')
    ap.add_argument('--out', dest='output')
    ap.add_argument('--submission-in')
    ap.add_argument('--submission-out')
    ap.add_argument('--workers', type=int, default=max(1, os.cpu_count() or 1))
    for name in ('rectify', 'split', 'dedupe'):
        ap.add_argument('--' + name, action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument('--t-rect', type=float, default=.9)
    ap.add_argument('--rect-mode', choices=['minrect', 'typical'], default='minrect')
    ap.add_argument('--split-tol', type=float, default=.2)
    ap.add_argument('--split-angle', type=float, default=20)
    ap.add_argument('--min-samples', type=int, default=3)
    ap.add_argument('--t-iou', type=float, default=.8)
    ap.add_argument('--t-contain', type=float, default=.95)
    ap.add_argument('--snap', type=float, default=0)
    ap.add_argument('--snap-tol', type=float, default=.25)
    ap.add_argument('--grid-rect', nargs='+', type=float, default=[0, .85, .9])
    ap.add_argument('--grid-split', nargs='+', type=float, default=[0, .15, .25])
    ap.add_argument('--grid-dedupe', nargs='+', default=['off', '.75:.9', '.85:.95'],
                    help='off or iou:contain pairs')
    ap.add_argument('--grid-snap', nargs='+', type=float, default=[0])
    args = ap.parse_args()
    if args.workers < 1:
        ap.error('--workers must be >= 1')
    if args.selftest:
        return selftest()
    try:
        config = Config(**{k: getattr(args, k) for k in Config.__dataclass_fields__})
        if args.eval:
            if not args.report:
                ap.error('--eval requires --report')
            pairs = [(0., 0.) if s == 'off' else tuple(map(float, s.split(':')))
                     for s in args.grid_dedupe]
            if any(len(pair) != 2 for pair in pairs):
                raise ValueError('--grid-dedupe expects off or iou:contain')
            configs = make_grid(config, args.grid_rect, args.grid_split, pairs, args.grid_snap)
    except ValueError as e:
        ap.error(str(e))
    if args.eval:
        return evaluate(args, configs)
    if args.submission_in or args.submission_out:
        if not args.submission_in or not args.submission_out or args.input or args.output:
            ap.error('provide only the pair --submission-in / --submission-out')
        src, dst, prefer_defect = args.submission_in, args.submission_out, True
    else:
        if not args.input or not args.output:
            ap.error('--apply requires --in / --out or --submission-in / --submission-out')
        src, dst, prefer_defect = args.input, args.output, False
    if Path(src).resolve() == Path(dst).resolve():
        ap.error('input and output must be different files')
    out, counts = postprocess(read_json(src), config, prefer_defect, args.workers)
    write_json(dst, out)
    print(json.dumps(dict(images=len(out), **counts), sort_keys=True))


if __name__ == '__main__':
    main()
