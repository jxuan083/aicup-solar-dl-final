# Pooled 3-fold LGO F1 for score sources and their rank-average; validation GT only.
# Usage: python scripts/score_combo.py ROOT MOD NAME=DIR [NAME=DIR ...]
#   DIR/fold_{A,B,C}/MOD/{candidates_valid.json,applied/scores.npz}; ROOT has 9_16_train_set + evaluator.
import importlib.util, itertools, json, sys
from pathlib import Path
import numpy as np

root, mod = Path(sys.argv[1]), sys.argv[2]
srcs = dict(a.split('=', 1) for a in sys.argv[3:])
spec = importlib.util.spec_from_file_location('ev', root / 'outputs/github-research-1109/aicup_eval.py')
ev = importlib.util.module_from_spec(spec); spec.loader.exec_module(ev)
read = lambda p: json.loads(Path(p).read_text(encoding='utf-8-sig'))
cls = {'EO': 'crack', 'IR': 'hotspot'}[mod]
GRID = [0.002, 0.004, 0.007, 0.01, 0.015, 0.02, 0.03, 0.04, 0.05, 0.07]

def ranks(path):
    z = np.load(path); s = z['scores']
    r = s.argsort().argsort() / max(len(s) - 1, 1)
    return {(str(a), int(b)): float(x) for a, b, x in zip(z['file_ids'], z['indices'], r)}

base = Path(next(iter(srcs.values())))
folds = {}
for f in 'ABC':
    cand = read(base / f'fold_{f}' / mod / 'candidates_valid.json')
    gt = {k: [o for o in read(root / '9_16_train_set/train' / mod / 'label' / f'{Path(k).stem}.json')['shapes']
              if o['label'] == cls] for k in cand}
    folds[f] = cand, gt, {n: ranks(Path(d) / f'fold_{f}' / mod / 'applied/scores.npz') for n, d in srcs.items()}

def pooled(names, frac):
    gt, pred = {}, {}
    for cand, g, rk in folds.values():
        score = {k: [np.mean([rk[n].get((Path(k).stem, i), 0.0) for n in names]) for i in range(len(cand[k]))]
                 for k in cand}
        t = np.quantile([s for v in score.values() for s in v], 1 - frac)
        for k in cand:
            pred[k] = [{'label': cls, 'points': cand[k][i]['points']} for i, s in enumerate(score[k]) if s >= t]
        gt.update(g)
    _, per = ev.score_tiou(gt, pred, sorted(gt))
    return per[cls]['F1'], per[cls]['n_pred']

for r in range(1, len(srcs) + 1):
    for names in itertools.combinations(srcs, r):
        best = max(((fr, *pooled(names, fr)) for fr in GRID), key=lambda x: x[1])
        print(f'{mod} {cls} {"+".join(names):30s} best_frac={best[0]:<6} F1={best[1]:.4f} n_pred={best[2]}', flush=True)
