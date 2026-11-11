# Offline threshold diagnostics on LGO folds; validation GT only, no test data.
import json, sys, importlib.util
from pathlib import Path
import numpy as np
P = Path(sys.argv[1] if len(sys.argv) > 1 else '.').resolve(); O = P / (sys.argv[2] if len(sys.argv) > 2 else 'outputs/lgo-1110')
spec = importlib.util.spec_from_file_location('ev', P / 'outputs/github-research-1109/aicup_eval.py')
ev = importlib.util.module_from_spec(spec); spec.loader.exec_module(ev)
read = lambda p: json.loads(Path(p).read_text(encoding='utf-8-sig'))
DEF = {'EO': 'crack', 'IR': 'hotspot'}
MODS = sys.argv[3].split(',') if len(sys.argv) > 3 else ['EO', 'IR']
units = {}
for f in 'ABC':
    split = read(P / f'data/lgo/fold_{f}.json')
    for m in MODS:
        d = O / f'fold_{f}' / m; c = DEF[m]
        cand = read(d / 'candidates_valid.json')
        z = np.load(d / 'applied/scores.npz')
        by = {(str(a), int(b)): float(s) for a, b, s in zip(z['file_ids'], z['indices'], z['scores'])}
        keys = sorted(cand)
        rows = [(k, i, by[Path(k).stem, i]) for k in keys for i in range(len(cand[k]))]
        gt = {k: [o for o in read(P / '9_16_train_set/train' / m / 'label' / f'{Path(k).stem}.json')['shapes'] if o['label'] == c] for k in keys}
        tr = [k for k, v in split['split'].items() if v == 'train']
        lab = [o['label'] for k in tr for o in read(P / '9_16_train_set/train' / m / 'label' / f'{k}.json')['shapes']]
        q = sum(l == c for l in lab) / len(lab)
        thr = read(d / 'classifier/selection.json')['threshold'] if (d / 'classifier/selection.json').exists() else None
        units[f + m] = dict(c=c, cand=cand, rows=rows, gt=gt, keys=keys, q=q, s=np.array([r[2] for r in rows]), thr=thr)
def pred(u, t):
    out = {k: [] for k in u['keys']}
    for k, i, s in u['rows']:
        if s >= t: out[k].append({'label': u['c'], 'points': u['cand'][k][i]['points']})
    return out
def f1(u, t):
    _, per = ev.score_tiou(u['gt'], pred(u, t), u['keys']); r = per[u['c']]
    return r['F1'], r['n_pred']
def at_frac(u, fr):
    return np.inf if fr <= 0 else float(np.quantile(u['s'], 1 - fr))
res = {}
for name, u in units.items():
    n_gt = sum(map(len, u['gt'].values()))
    grid = [0.0005, 0.001, 0.002, 0.004, 0.007, 0.01, 0.015, 0.02, 0.03, 0.05, 0.08]
    curve = {fr: f1(u, at_frac(u, fr)) for fr in grid}
    best = max(curve.items(), key=lambda kv: kv[1][0])
    prev = f1(u, at_frac(u, u['q']))
    res[name] = dict(n_gt=n_gt, n_panels=len(u['rows']), gt_frac=n_gt / len(u['rows']), train_prev=u['q'],
                     oracle_frac=best[0], oracle=best[1], train_prev_rule=prev,
                     curve={str(k): v for k, v in curve.items()})
    print(name, json.dumps({k: v for k, v in res[name].items() if k != 'curve'}), flush=True)
    print('   curve', {k: (round(v[0], 3), v[1]) for k, v in curve.items()}, flush=True)
# pooled F1 per modality for a single shared fraction (selectable on validation) and train-prevalence rule
for m in MODS:
    us = [units[f + m] for f in 'ABC']; c = DEF[m]
    gt = {k: v for u in us for k, v in u['gt'].items()}; keys = sorted(gt)
    def pooled(ts):
        p = {}
        for u, t in zip(us, ts): p.update(pred(u, t))
        _, per = ev.score_tiou(gt, p, keys); return round(per[c]['F1'], 4), per[c]['n_pred']
    print(m, 'pooled train_prev_rule', pooled([at_frac(u, u['q']) for u in us]))
    for fr in [0.001, 0.002, 0.004, 0.007, 0.01, 0.015, 0.02, 0.03, 0.04, 0.05, 0.07]:
        print(m, 'pooled shared_frac', fr, pooled([at_frac(u, fr) for u in us]), flush=True)
json.dump(res, open(O / 'threshold_diag.json', 'w'), indent=1)
