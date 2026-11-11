"""Image-based quad refinement (NumPy, OpenCV, Shapely >= 2).

H100/Linux examples (no dataset is read by import or --selftest):
  python scripts/edge_refine.py --selftest
  python scripts/edge_refine.py --eval --root . --report edge_report.json
  python scripts/edge_refine.py --apply --submission-in in.json \
    --submission-out out.json --image-dir-eo EO/image --image-dir-ir IR/image

Search uses normalized Sobel magnitude minus quadratic displacement/rotation
cost and the fraction of black samples just INSIDE each edge. Rotation is about
the edge midpoint; offsets are in pixels, relative width uses the shorter
minimum-rectangle side. Endpoints are trimmed to avoid crossing-edge responses.
Subpixel offsets fit a parabola, then are accepted only if the actual score
does not decrease. All proposed quads pass convexity, area and original-IoU
guards, including after neighbor adjustment and optional mask clipping.

Assumptions: cyclic convex four-point inputs; other inputs pass through. Black
means max(B,G,R) <= threshold on the decoded image (JPEG ringing can violate
the ideal zero-mask assumption). Raster pixels occupy unit squares centered at
integer coordinates. Exact clipping may produce >4 vertices, holes or multiple
parts; these cannot be represented by a quad, so the ORIGINAL quad is retained.
Neighbor coupling is conservative mutual-best matching of facing overlapping
edges and refuses a detectable black gap. It cannot infer a hidden boundary.
Small/large means GT area below/at-or-above --small-area (default 1024 px^2,
independent of modality); unmatched panels do not enter matched-IoU means.
Evaluation always dedupes with .75/.9, no rectify/split. Apply never dedupes.
Grid selection on LGO validation is tuning, not an unbiased performance claim.
"""

import argparse
import itertools
import math
import multiprocessing as mp
import os
import sys
import time
from collections import Counter
from dataclasses import asdict, dataclass, replace
from pathlib import Path

# Avoid import bytecode side effects, including in multiprocessing children.
sys.dont_write_bytecode = True
import cv2
import numpy as np
from shapely.geometry import LineString, Polygon, box
from shapely.ops import unary_union
from shapely.strtree import STRtree

try:
    from . import geom_postprocess as geom
except ImportError:
    import geom_postprocess as geom


@dataclass(frozen=True)
class Config:
    edge: bool = True
    black: bool = True
    neighbor: bool = False
    clip_mask: bool = False
    w: float = .06
    min_w: float = 1.
    offset_step: float = .5
    rotation: bool = True
    rotation_deg: float = 2.
    rotation_step: float = 1.
    penalty: float = .03
    black_penalty: float = .3
    black_thr: float = 0.
    inside_px: float = .75
    blur_sigma: float = .6
    sample_step: float = 1.
    max_samples: int = 256
    trim: float = .08
    max_area_change: float = .25
    min_iou_keep: float = .65
    neighbor_gap: float = 1.
    neighbor_angle: float = 3.
    neighbor_overlap: float = .7

    def __post_init__(self):
        for k, v in asdict(self).items():
            if isinstance(v, (int, float)) and not math.isfinite(v):
                raise ValueError(k + ' must be finite')
        for k in ('w', 'penalty', 'black_penalty', 'blur_sigma',
                  'max_area_change', 'neighbor_gap'):
            if getattr(self, k) < 0:
                raise ValueError(k + ' must be nonnegative')
        for k in ('min_w', 'offset_step', 'rotation_step', 'sample_step', 'inside_px'):
            if getattr(self, k) <= 0:
                raise ValueError(k + ' must be positive')
        if not 0 <= self.trim < .5 or self.max_samples < 3:
            raise ValueError('trim must be in [0,.5); max_samples >= 3')
        if not 0 <= self.min_iou_keep <= 1 or not 0 < self.neighbor_overlap <= 1:
            raise ValueError('invalid IoU/neighbor overlap threshold')
        if not 0 <= self.black_thr <= 255:
            raise ValueError('black_thr must be in [0,255]')
        if not 0 <= self.rotation_deg <= 10 or not 0 <= self.neighbor_angle < 45:
            raise ValueError('rotation_deg in [0,10], neighbor_angle in [0,45)')


def quad(points):
    """Do not repair/reorder non-quads: their submission representation survives."""
    try:
        q = np.asarray(points, dtype=np.float64)
        if q.shape != (4, 2) or not np.isfinite(q).all():
            return None
        d = np.roll(q, -1, axis=0) - q
        cross = d[:, 0] * np.roll(d[:, 1], -1) - d[:, 1] * np.roll(d[:, 0], -1)
        if not (np.all(cross > 1e-8) or np.all(cross < -1e-8)):
            return None
        p = Polygon(q)
        return q if p.is_valid and p.area > 1e-8 else None
    except (ValueError, TypeError):
        return None


def iou(a, b):
    inter = a.intersection(b).area
    union = a.area + b.area - inter
    return inter / union if union > 0 else 0.


def guarded(original, proposal, cfg):
    q = quad(proposal)
    if q is None:
        return False
    a, b = Polygon(original), Polygon(q)
    return (abs(b.area / a.area - 1) <= cfg.max_area_change + 1e-10
            and iou(a, b) >= cfg.min_iou_keep - 1e-10)


def prepare(image, cfg):
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY).astype(np.float32)
    if cfg.blur_sigma:
        gray = cv2.GaussianBlur(gray, (0, 0), cfg.blur_sigma)
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    # 1020 is the maximum axis response for an 8-bit step with 3x3 Sobel.
    grad = cv2.magnitude(gx, gy) / 1020.
    mask = (image.max(axis=2) > cfg.black_thr).astype(np.uint8)
    return grad, mask


def sample(field, xy, nearest=False):
    """Out-of-image coordinates are black, not replicated border pixels."""
    shape = xy.shape[:-1]
    flat = np.asarray(xy).reshape(-1, 2)
    values = []
    # remap dimensions must be < SHRT_MAX even for a flattened sample map.
    for start in range(0, len(flat), 30000):
        part = flat[start:start + 30000]
        x = np.ascontiguousarray(part[:, 0].reshape(1, -1), dtype=np.float32)
        y = np.ascontiguousarray(part[:, 1].reshape(1, -1), dtype=np.float32)
        values.append(cv2.remap(field, x, y,
                      cv2.INTER_NEAREST if nearest else cv2.INTER_LINEAR,
                      borderMode=cv2.BORDER_CONSTANT, borderValue=0).ravel())
    if not values:
        return np.empty(shape, dtype=field.dtype)
    return np.concatenate(values).reshape(shape)


def lines_of(q):
    lines = []
    center = q.mean(axis=0)
    for a, b in zip(q, np.roll(q, -1, axis=0)):
        u = b - a
        u /= np.linalg.norm(u)
        n = np.array([-u[1], u[0]])
        m = (a + b) / 2
        if np.dot(n, center - m) < 0:
            n = -n
        lines.append((n, float(np.dot(n, m))))
    return lines


def corners(lines):
    result = []
    for j in range(4):
        n0, c0 = lines[j - 1]
        n1, c1 = lines[j]
        mat = np.array([n0, n1])
        if abs(np.linalg.det(mat)) < 1e-5:
            return None
        result.append(np.linalg.solve(mat, [c0, c1]))
    return np.asarray(result)


def refine_line(a, b, line, width, grad, mask, cfg):
    n, _ = line
    mid = (a + b) / 2
    length = np.linalg.norm(b - a)
    u = (b - a) / length
    count = min(cfg.max_samples, max(3, int(math.ceil(length / cfg.sample_step)) + 1))
    along = np.linspace(-.5 + cfg.trim, .5 - cfg.trim, count) * length
    steps = max(1, int(math.ceil(width / cfg.offset_step)))
    offsets = np.linspace(-width, width, 2 * steps + 1)
    angles = np.array([0.])
    if cfg.rotation and cfg.rotation_deg:
        k = max(1, int(math.ceil(cfg.rotation_deg / cfg.rotation_step)))
        angles = np.linspace(-cfg.rotation_deg, cfg.rotation_deg, 2 * k + 1)

    def scores(theta, off):
        rad = math.radians(theta)
        rot = np.array([[math.cos(rad), -math.sin(rad)],
                        [math.sin(rad), math.cos(rad)]])
        nn, uu = rot @ n, rot @ u
        xy = mid + np.asarray(off)[:, None, None] * nn + along[None, :, None] * uu
        value = np.zeros(len(off), dtype=np.float64)
        if cfg.edge:
            value += sample(grad, xy).mean(axis=1)
        if cfg.black:
            value -= cfg.black_penalty * (1 - sample(
                mask, xy + cfg.inside_px * nn, nearest=True)).mean(axis=1)
        value -= cfg.penalty * ((np.asarray(off) / width) ** 2 +
                                (theta / max(cfg.rotation_deg, 1e-9)) ** 2)
        return value, nn

    baseline = scores(0., [0.])[0][0]
    best_score, best_offset, best_n = baseline, 0., n
    # Start from the unchanged line. Flat images and ties stay unchanged.
    for angle in sorted(angles, key=abs):
        values, nn = scores(float(angle), offsets)
        j = int(np.argmax(values))
        off, score = float(offsets[j]), float(values[j])
        if 0 < j < len(offsets) - 1:
            v0, v1, v2 = values[j - 1:j + 2]
            curvature = v0 - 2 * v1 + v2
            if curvature < -1e-10:
                delta = np.clip(.5 * (v0 - v2) / curvature, -.5, .5)
                sub = off + float(delta) * (offsets[1] - offsets[0])
                subscore = float(scores(float(angle), [sub])[0][0])
                if subscore >= score:
                    off, score = sub, subscore
        if score > best_score + 1e-9:
            best_score, best_offset, best_n = score, off, nn
    return best_n, float(np.dot(best_n, mid) + best_offset)


def clip_quad(q, mask):
    """Exact local raster union; accept only a convex 4-corner intersection."""
    h, w = mask.shape
    lo = np.maximum(np.floor(q.min(axis=0) - 1).astype(int), [0, 0])
    hi = np.minimum(np.ceil(q.max(axis=0) + 1).astype(int), [w - 1, h - 1])
    runs = []
    for y in range(lo[1], hi[1] + 1):
        row = mask[y, lo[0]:hi[0] + 1]
        transitions = np.diff(np.r_[0, row, 0].astype(np.int16))
        for start, end in zip(np.flatnonzero(transitions == 1),
                              np.flatnonzero(transitions == -1)):
            runs.append(box(lo[0] + start - .5, y - .5,
                            lo[0] + end - .5, y + .5))
    if not runs:
        return None
    p = Polygon(q).intersection(unary_union(runs))
    if p.geom_type != 'Polygon' or p.interiors or p.is_empty:
        return None
    p = p.simplify(1e-8, preserve_topology=True)
    out = quad(list(p.exterior.coords)[:-1])
    if out is None:
        return None
    # Restore original corner correspondence and winding.
    choices = [np.roll(arr, k, axis=0) for arr in (out, out[::-1]) for k in range(4)]
    return min(choices, key=lambda arr: float(np.sum((arr - q) ** 2)))


def couple_neighbors(quads, originals, mask, cfg):
    """Mutual-best pairs, atomic two-panel updates; spatial index avoids O(N^2)."""
    records, segments = [], []
    for i, q in enumerate(quads):
        if q is None:
            continue
        for e, (n, c) in enumerate(lines_of(q)):
            a, b = q[e], q[(e + 1) % 4]
            u = (b - a) / np.linalg.norm(b - a)
            records.append((i, e, n, c, a, b, u))
            segments.append(LineString([a, b]))
    if not segments:
        return 0
    tree, best = STRtree(segments), {}
    for k, (i, e, n, c, a, b, u) in enumerate(records):
        for jj in tree.query(segments[k].buffer(max(cfg.neighbor_gap, 1e-6))):
            j = int(jj)
            if j <= k:
                continue
            ii, _, nn, cc, aa, bb, _ = records[j]
            if i == ii or np.dot(n, nn) > -math.cos(math.radians(cfg.neighbor_angle)):
                continue
            distance = max(abs(np.dot(n, x) - c) for x in (aa, bb))
            distance = max(distance, *(abs(np.dot(nn, x) - cc) for x in (a, b)))
            if distance > cfg.neighbor_gap:
                continue
            lo = max(min(a @ u, b @ u), min(aa @ u, bb @ u))
            hi = min(max(a @ u, b @ u), max(aa @ u, bb @ u))
            if hi - lo < cfg.neighbor_overlap * min(np.linalg.norm(b-a), np.linalg.norm(bb-aa)):
                continue
            # Check the strip between the two lines, not only the endpoints.
            t = np.linspace(lo, hi, 17)
            start = t[:, None] * u + c * n
            travel = (cc - start @ nn) / np.dot(n, nn)
            strip = start[:, None, :] + travel[:, None, None] * np.linspace(0, 1, 5)[None, :, None] * n
            if np.mean(sample(mask, strip, nearest=True) == 0) > .05:
                continue
            for x, y in ((k, j), (j, k)):
                if x not in best or (distance, y) < best[x]:
                    best[x] = (distance, y)
    changed = 0
    for k in sorted(best):
        j = best[k][1]
        if j <= k or best.get(j, (None, None))[1] != k:
            continue
        i, e = records[k][:2]
        ii, ee = records[j][:2]
        # Recompute from current quads: earlier pairs may have moved a corner.
        l0, l1 = lines_of(quads[i]), lines_of(quads[ii])
        n0, _ = l0[e]
        n1, _ = l1[ee]
        normal = n0 - n1
        normal /= np.linalg.norm(normal)
        mid = (quads[i][e] + quads[i][(e+1) % 4] +
               quads[ii][ee] + quads[ii][(ee+1) % 4]) / 4
        c = float(normal @ mid)
        l0[e], l1[ee] = (normal, c), (-normal, -c)
        p0, p1 = corners(l0), corners(l1)
        if guarded(originals[i], p0, cfg) and guarded(originals[ii], p1, cfg):
            quads[i], quads[ii] = p0, p1
            changed += 1
    return changed


def refine_objects(objects, image, cfg=Config(), prepared=None):
    """Preserve object order and every field except points; never mutate input."""
    originals = [quad(o.get('points')) for o in objects]
    proposals = [None if q is None else q.copy() for q in originals]
    counts = Counter(n_in=len(objects), changed=0, invalid=0, rejected=0,
                     neighbor_pairs=0, clip_rejected=0)
    if not any((cfg.edge, cfg.black, cfg.neighbor, cfg.clip_mask)):
        return [dict(o) for o in objects], dict(counts)
    grad, mask = prepared if prepared is not None else prepare(image, cfg)
    for i, q in enumerate(originals):
        if q is None:
            counts['invalid'] += 1
            continue
        if cfg.edge or cfg.black:
            width = max(cfg.min_w, cfg.w * geom.frame(Polygon(q))[0])
            lines = [refine_line(q[j], q[(j + 1) % 4], line, width, grad, mask, cfg)
                     for j, line in enumerate(lines_of(q))]
            candidate = corners(lines)
            if guarded(q, candidate, cfg):
                proposals[i] = candidate
            else:
                counts['rejected'] += 1
    if cfg.neighbor:
        counts['neighbor_pairs'] = couple_neighbors(proposals, originals, mask, cfg)
    if cfg.clip_mask:
        for i, q in enumerate(proposals):
            if q is None:
                continue
            clipped = clip_quad(q, mask)
            if guarded(originals[i], clipped, cfg):
                proposals[i] = clipped
            else:
                proposals[i] = originals[i].copy()
                counts['clip_rejected'] += 1
    out = []
    for obj, original, proposal in zip(objects, originals, proposals):
        if original is not None and not np.allclose(original, proposal, atol=1e-7, rtol=0):
            out.append(dict(obj, points=proposal.tolist()))
            counts['changed'] += 1
        else:
            out.append(dict(obj))
    return out, dict(counts)


def read_image(path):
    image = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if image is None:
        raise FileNotFoundError('cannot decode image: ' + str(path))
    return image


def matched_stats(gt, pred, small_area):
    """Global descending-IoU greedy one-to-one matching, inclusive IoU >= .3."""
    gs, ps = [geom.to_poly(o['points']) for o in gt], [geom.to_poly(o['points']) for o in pred]
    valid = [i for i, g in enumerate(gs) if g is not None]
    candidates = []
    if valid:
        tree = STRtree([gs[i] for i in valid])
        for j, p in enumerate(ps):
            if p is None:
                continue
            for index in tree.query(p):
                i = valid[int(index)]
                v = iou(gs[i], p)
                if v >= .3:
                    candidates.append((-v, i, j))
    sums, ng, npred = [0., 0, 0., 0, 0., 0], set(), set()
    for neg, i, j in sorted(candidates):
        if i in ng or j in npred:
            continue
        ng.add(i)
        npred.add(j)
        bucket = 2 if gs[i].area < small_area else 4
        sums[0] -= neg
        sums[1] += 1
        sums[bucket] -= neg
        sums[bucket + 1] += 1
    return sums


def matched_report(values):
    return {name: dict(mean_iou=values[k] / values[k+1] if values[k+1] else None,
                       n_matched=int(values[k+1]))
            for name, k in (('overall', 0), ('small', 2), ('large', 4))}


def make_grid(base, args):
    baseline = replace(base, edge=False, black=False, neighbor=False, clip_mask=False)
    configs = [baseline]
    for edge, black, neighbor, clip, w, penalty, rotation in itertools.product(
            args.grid_edge, args.grid_black, args.grid_neighbor, args.grid_clip_mask,
            args.grid_w, args.grid_penalty, args.grid_rotation):
        cfg = replace(base, edge=bool(edge), black=bool(black), neighbor=bool(neighbor),
                      clip_mask=bool(clip), w=w, penalty=penalty, rotation=bool(rotation))
        if not (cfg.edge or cfg.black):
            cfg = replace(cfg, w=base.w, penalty=base.penalty, rotation=base.rotation)
        if not any((cfg.edge, cfg.black, cfg.neighbor, cfg.clip_mask)):
            cfg = baseline
        if cfg not in configs:
            configs.append(cfg)
    return configs


_SCORER = _CONFIGS = _SMALL_AREA = None


def worker_init(root=None, configs=None, small_area=1024.):
    global _SCORER, _CONFIGS, _SMALL_AREA
    cv2.setNumThreads(1)  # One OpenCV thread per image process; avoid oversubscription.
    _CONFIGS, _SMALL_AREA = configs, small_area
    if root is not None:
        _SCORER = geom.load_scorer(root)


def eval_image(task):
    mod, key, image_path, gt_path, objects = task
    image = read_image(image_path)
    gt = [dict(o, label='solar_panel') for o in geom.read_json(gt_path)['shapes']]
    objects = [dict(o, label='solar_panel') for o in objects]
    objects, dropped = geom.dedupe(objects, t_iou=.75, t_contain=.9)
    rows, prepared_cache, score_cache = [], {}, {}
    for cfg in _CONFIGS:
        cache_key = (cfg.blur_sigma, cfg.black_thr)
        if cache_key not in prepared_cache:
            prepared_cache[cache_key] = prepare(image, cfg)
        out, counts = refine_objects(objects, image, cfg, prepared_cache[cache_key])
        counts['dropped'] = dropped
        signature = tuple(tuple(np.asarray(o['points']).reshape(-1)) for o in out)
        if signature not in score_cache:
            _, per = _SCORER.score_tiou({key: gt}, {key: out}, [key])
            r = per['solar_panel']
            score_cache[signature] = ([r['R'] * r['n_gt'], r['P'] * r['n_pred'],
                                      r['n_gt'], r['n_pred']],
                                     matched_stats(gt, out, _SMALL_AREA))
        values, matches = score_cache[signature]
        rows.append((values, matches, counts))
    return mod, rows


def evaluate(args, configs):
    root = Path(args.root).resolve()
    tasks, seen, sources = [], set(), []
    for fold, mod in itertools.product(args.folds, args.modalities):
        path = root / args.lgo_out / f'fold_{fold}' / mod / 'candidates_valid.json'
        sources.append(str(path))
        for key, objects in geom.read_json(path).items():
            parts = key.split('/')
            if len(parts) != 4 or parts[:3] != ['train', mod, 'image'] or Path(parts[-1]).suffix != '.jpg':
                raise ValueError('unexpected validation key: ' + key)
            if (mod, key) in seen:
                raise ValueError('repeated image across folds: ' + key)
            seen.add((mod, key))
            stem = Path(key).stem
            folder = root / '9_16_train_set/train' / mod
            tasks.append((mod, key, folder / 'image' / (stem + '.jpg'),
                          folder / 'label' / (stem + '.json'), objects))
    if not tasks:
        raise ValueError('no validation images')
    totals = {m: [[0., 0., 0, 0] for _ in configs] for m in args.modalities}
    matches = {m: [[0., 0, 0., 0, 0., 0] for _ in configs] for m in args.modalities}
    changes = {m: [Counter() for _ in configs] for m in args.modalities}
    start = time.monotonic()
    print(f'{len(tasks)} images; {len(configs)} configs; {args.workers} workers', flush=True)
    with mp.get_context('spawn').Pool(args.workers, initializer=worker_init,
                                    initargs=(root, configs, args.small_area)) as pool:
        for done, (mod, rows) in enumerate(pool.imap_unordered(eval_image, tasks, chunksize=1), 1):
            for i, (values, stats, counts) in enumerate(rows):
                totals[mod][i] = [a + b for a, b in zip(totals[mod][i], values)]
                matches[mod][i] = [a + b for a, b in zip(matches[mod][i], stats)]
                changes[mod][i].update(counts)
            if done % 50 == 0 or done == len(tasks):
                print(f'{done}/{len(tasks)} images, {time.monotonic()-start:.1f}s', flush=True)
    results = []
    for mod in args.modalities:
        baseline = geom.pooled(totals[mod][0])['F1']
        print(f'\n{mod}: pooled folds {",".join(args.folds)}; small GT area < {args.small_area:g}')
        print('config F1_TIoU  delta     R        P        mIoU     small    large    params')
        for i in sorted(range(len(configs)), key=lambda k: -geom.pooled(totals[mod][k])['F1']):
            scores = geom.pooled(totals[mod][i])
            stats, params = matched_report(matches[mod][i]), asdict(configs[i])
            means = ['   n/a ' if stats[s]['mean_iou'] is None else f'{stats[s]["mean_iou"]:.6f}'
                     for s in ('overall', 'small', 'large')]
            cfg = configs[i]
            print(f'c{i:03d} {scores["F1"]:.6f} {scores["F1"]-baseline:+.6f} '
                  f'{scores["R"]:.6f} {scores["P"]:.6f} ' + ' '.join(means) +
                  f' e={int(cfg.edge)} b={int(cfg.black)} n={int(cfg.neighbor)} '
                  f'clip={int(cfg.clip_mask)} w={cfg.w:g} p={cfg.penalty:g} rot={int(cfg.rotation)}')
            results.append(dict(modality=mod, config=f'c{i:03d}', params=params, **scores,
                                delta_F1=scores['F1']-baseline, matched_iou=stats,
                                changes=dict(changes[mod][i])))
    geom.write_json(args.report, dict(results=results, sources=sources, folds=args.folds,
                    modalities=args.modalities, n_images=len(tasks), small_area=args.small_area,
                    seconds=time.monotonic()-start,
                    dedupe=dict(t_iou=.75, t_contain=.9, rectify=False, split=False),
                    note='c000 = dedupe-only. Validation tuning; matched IoU uses greedy >=0.3; '
                         'size buckets use GT area, unmatched objects excluded.'))


def apply_image(task):
    key, objects, path, cfg = task
    out, counts = refine_objects(objects, read_image(path), cfg)
    return key, out, counts


def apply_submission(args, cfg):
    data, tasks = geom.read_json(args.submission_in), []
    for key, objects in data.items():
        parts = key.split('/')
        if len(parts) != 4 or parts[:1] != ['test'] or parts[1] not in ('EO', 'IR') or parts[2] != 'image':
            raise ValueError('unexpected submission key: ' + key)
        folder = args.image_dir_eo if parts[1] == 'EO' else args.image_dir_ir
        if not folder:
            raise ValueError('--image-dir-' + parts[1].lower() + ' is required')
        tasks.append((key, objects, Path(folder) / (Path(key).stem + '.jpg'), cfg))
    counts, out = Counter(), {}
    with mp.get_context('spawn').Pool(args.workers, initializer=worker_init) as pool:
        # imap preserves key order as well as per-image object order.
        for key, objects, changes in pool.imap(apply_image, tasks, chunksize=1):
            out[key] = objects
            counts.update(changes)
    geom.write_json(args.submission_out, out)
    print(dict(images=len(out), **counts))


def selftest():
    """Entirely generated in memory; no competition images/annotations accessed."""
    cv2.setNumThreads(1)
    rng = np.random.default_rng(7)
    image = np.zeros((260, 420, 3), dtype=np.uint8)
    gt, objects = [], []
    for row, col in itertools.product(range(3), range(4)):
        x, y, w, h = 20 + col * 95, 18 + row * 78, 80, 62
        cv2.rectangle(image, (x, y), (x+w, y+h), (145, 155, 170), -1)
        # Cell seams weaker than panel boundaries, but visible in gradients.
        for xx in range(x+16, x+w, 16):
            cv2.line(image, (xx, y+3), (xx, y+h-3), (100, 110, 120), 1)
        q = np.array([[x-.5, y-.5], [x+w+.5, y-.5],
                      [x+w+.5, y+h+.5], [x-.5, y+h+.5]])
        gt.append(dict(label='solar_panel', points=q.tolist()))
        center = q.mean(axis=0)
        theta = math.radians(float(rng.uniform(-1.4, 1.4)))
        rot = np.array([[math.cos(theta), -math.sin(theta)],
                        [math.sin(theta), math.cos(theta)]])
        noisy = (q-center) @ rot.T + center + rng.uniform(-2.4, 2.4, (4, 2))
        objects.append(dict(label='crack' if col % 2 else 'solar_panel',
                            reason=f'synthetic-{row}-{col}', points=noisy.tolist(), extra=col))
    import json
    before = json.dumps(objects)
    cfg = Config(w=.09, penalty=.015, rotation_step=.5)
    out, counts = refine_objects(objects, image, cfg)
    initial = np.mean([iou(Polygon(g['points']), Polygon(p['points'])) for g, p in zip(gt, objects)])
    final = np.mean([iou(Polygon(g['points']), Polygon(p['points'])) for g, p in zip(gt, out)])
    assert final > initial + .015, (initial, final)
    assert final > .97, final
    assert json.dumps(objects) == before
    for original, obj, q in zip(objects, out, (quad(o['points']) for o in out)):
        assert q is not None and guarded(original['points'], q, cfg)
        assert {k: v for k, v in obj.items() if k != 'points'} == {
            k: v for k, v in original.items() if k != 'points'}
    off = replace(cfg, edge=False, black=False, neighbor=False)
    assert refine_objects(objects, image, off)[0] == objects
    malformed = [dict(points=[[0, 0], [1, 1]]), dict(points=[[0, 0], [2, 2], [0, 2], [2, 0]])]
    assert refine_objects(malformed, image, cfg)[0] == malformed
    strict = replace(cfg, min_iou_keep=1., max_area_change=0.)
    assert refine_objects(objects, image, strict)[0] == objects
    flat = np.full_like(image, 130)
    assert refine_objects(objects, flat, cfg)[0] == objects
    many_samples = np.tile([[[15., 15.], [-2., -2.]]], (20000, 1, 1))
    sampled = sample(np.ones((30, 30), np.uint8), many_samples, nearest=True)
    assert sampled.shape == (20000, 2) and np.all(sampled[:, 0] == 1) and np.all(sampled[:, 1] == 0)
    for variant in (replace(cfg, black=False), replace(cfg, edge=False),
                    replace(cfg, rotation=False), replace(cfg, neighbor=True),
                    replace(cfg, clip_mask=True)):
        oo, _ = refine_objects(objects, image, variant)
        assert len(oo) == len(objects)
        assert all(guarded(a['points'], b['points'], variant) for a, b in zip(objects, oo))
    # Exact clipping of an expanded rectangle to a simple raster rectangle.
    mask = np.zeros((40, 60), np.uint8)
    mask[10:30, 10:50] = 1
    expanded = np.array([[8., 8.], [51., 8.], [51., 31.], [8., 31.]])
    clipped = clip_quad(expanded, mask)
    assert clipped is not None and abs(Polygon(clipped).area - 800) < 1e-7
    mask[15:20, 20:25] = 0  # A hole cannot be encoded as a convex quad.
    assert clip_quad(expanded, mask) is None
    # Couple touching panels with an inconsistent predicted common boundary.
    left = np.array([[10., 10.], [40., 10.], [40., 40.], [10., 40.]])
    right = left + [30., 0.]
    displaced = right.copy()
    displaced[[0, 3], 0] += .6
    pair = [left.copy(), displaced.copy()]
    solid = np.ones((60, 90), np.uint8)
    nc = replace(cfg, neighbor_gap=1.)
    assert couple_neighbors(pair, [left, displaced], solid, nc) == 1
    assert np.allclose(pair[0][[1, 2]], pair[1][[0, 3]])
    solid[:, 40:42] = 0
    pair = [left.copy(), displaced.copy()]
    assert couple_neighbors(pair, [left, displaced], solid, nc) == 0
    # Exercise the actual eval worker + official scorer using fake JSON/JPEG only.
    import tempfile
    with tempfile.TemporaryDirectory(prefix='edge-refine-selftest-') as tmp:
        folder = Path(tmp)
        cv2.imwrite(str(folder / 'fake.png'), image)  # Lossless synthetic raster.
        geom.write_json(folder / 'fake.json', dict(shapes=gt))
        worker_init(Path(__file__).resolve().parents[1], [off, cfg], 5500.)
        task = ('EO', 'synthetic', folder / 'fake.png', folder / 'fake.json', objects + objects[:1])
        _, rows = eval_image(task)
        assert rows[0][2]['dropped'] == 1
        assert geom.pooled(rows[1][0])['F1'] > geom.pooled(rows[0][0])['F1']
        assert matched_report(rows[1][1])['overall']['n_matched'] == len(gt)
        # Pooling check with an additional empty-prediction synthetic image.
        worker_init(Path(__file__).resolve().parents[1], [off], 5500.)
        _, empty = eval_image((*task[:4], []))
        total = [a+b for a, b in zip(rows[0][0], empty[0][0])]
        pure = [dict(o, label='solar_panel') for o in objects]
        _, per = _SCORER.score_tiou({'one': gt, 'two': gt}, {'one': pure, 'two': []}, ['one', 'two'])
        assert abs(geom.pooled(total)['F1'] - per['solar_panel']['F1']) < 1e-10
        # Linux evaluation/apply use spawned processes; test pickling and ordering.
        with mp.get_context('spawn').Pool(2, initializer=worker_init) as pool:
            result = list(pool.imap(apply_image, [('fake', objects, folder/'fake.png', cfg)]))
        assert result[0][0] == 'fake' and result[0][1] == out
        with mp.get_context('spawn').Pool(2, initializer=worker_init,
                initargs=(Path(__file__).resolve().parents[1], [off, cfg], 5500.)) as pool:
            parallel = list(pool.imap(eval_image, [task]))
        assert parallel[0][1] == rows
    print(f'selftest OK: synthetic mean IoU {initial:.6f} -> {final:.6f}; '
          f'{counts["changed"]}/{len(objects)} quads changed; guards, mask, neighbors, '
          'dedupe, scorer pooling and multiprocessing passed')


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    modes = ap.add_mutually_exclusive_group(required=True)
    for mode in ('eval', 'apply', 'selftest'):
        modes.add_argument('--' + mode, action='store_true')
    ap.add_argument('--root', default=str(Path(__file__).resolve().parents[1]))
    ap.add_argument('--lgo-out', default='outputs/lgo-vfm-c4h')
    ap.add_argument('--folds', nargs='+', default=['A', 'B', 'C'])
    ap.add_argument('--modalities', nargs='+', choices=['EO', 'IR'], default=['EO', 'IR'])
    ap.add_argument('--report')
    ap.add_argument('--submission-in')
    ap.add_argument('--submission-out')
    ap.add_argument('--image-dir-eo')
    ap.add_argument('--image-dir-ir')
    ap.add_argument('--workers', type=int, default=max(1, os.cpu_count() or 1))
    ap.add_argument('--small-area', type=float, default=1024.)
    for name, field in Config.__dataclass_fields__.items():
        default = field.default
        kwargs = dict(default=default)
        if isinstance(default, bool):
            kwargs['action'] = argparse.BooleanOptionalAction
        else:
            kwargs['type'] = type(default)
        ap.add_argument('--' + name.replace('_', '-'), **kwargs)
    for name, default in (('edge', [0, 1]), ('black', [0, 1]), ('neighbor', [0]),
                          ('clip-mask', [0]), ('rotation', [0, 1])):
        ap.add_argument('--grid-' + name, type=int, choices=[0, 1], nargs='+', default=default)
    ap.add_argument('--grid-w', type=float, nargs='+', default=[.04, .08])
    ap.add_argument('--grid-penalty', type=float, nargs='+', default=[.01, .05])
    args = ap.parse_args()
    if args.workers < 1 or not math.isfinite(args.small_area) or args.small_area <= 0:
        ap.error('workers >= 1 and finite small-area > 0 required')
    try:
        cfg = Config(**{k: getattr(args, k) for k in Config.__dataclass_fields__})
        configs = make_grid(cfg, args) if args.eval else None
    except ValueError as exc:
        ap.error(str(exc))
    if args.selftest:
        return selftest()
    if args.eval:
        if not args.report:
            ap.error('--eval requires --report')
        if Path(args.report).resolve() == Path(__file__).resolve():
            ap.error('report must not overwrite this script')
        return evaluate(args, configs)
    if not args.submission_in or not args.submission_out:
        ap.error('--apply requires --submission-in and --submission-out')
    if Path(args.submission_out).resolve() in (Path(args.submission_in).resolve(), Path(__file__).resolve()):
        ap.error('submission output must not overwrite input or script')
    return apply_submission(args, cfg)


if __name__ == '__main__':
    main()
