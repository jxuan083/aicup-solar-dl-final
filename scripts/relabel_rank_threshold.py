"""Relabel one modality of a submission by score rank; geometry and other modality unchanged.

Uses saved test scores only (no inference, no labels). The fraction is chosen on LGO folds.
"""
import argparse
import json
from pathlib import Path

import numpy as np

DEFECT = {'EO': 'crack', 'IR': 'hotspot'}
REASON = {'EO': '表層結構出現破裂，模組完整性受損。',
          'IR': '推測旁路二極體發生異常，導致該區電池串被迫旁通而發熱。'}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--submission', type=Path, required=True)
    parser.add_argument('--scores', type=Path, required=True)
    parser.add_argument('--modality', choices=DEFECT, required=True)
    parser.add_argument('--fraction', type=float, required=True)
    parser.add_argument('--strata', type=Path, help='JSON {image stem: group}; rank within each group')
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    sub = json.loads(args.submission.read_text(encoding='utf-8'))
    z = np.load(args.scores, allow_pickle=False)
    by_row = {(str(f), int(i)): float(s) for f, i, s in zip(z['file_ids'], z['indices'], z['scores'])}
    keys = [k for k in sub if f'/{args.modality}/' in k]
    if len(by_row) != sum(len(sub[k]) for k in keys):
        raise ValueError('Score/object count mismatch')
    strata = json.loads(args.strata.read_text(encoding='utf-8')) if args.strata else {}
    group = {(str(f), int(i)): str(strata.get(str(f), 'all')) for f, i in zip(z['file_ids'], z['indices'])}
    thresholds = {}
    for g in sorted(set(group.values())):
        values = np.asarray([s for row, s in by_row.items() if group[row] == g])
        thresholds[g] = float(np.quantile(values, 1 - args.fraction))
    defect = DEFECT[args.modality]
    for key in keys:
        stem = Path(key).stem
        for i, obj in enumerate(sub[key]):
            if obj['label'] not in ('solar_panel', defect):
                raise ValueError(f'Unexpected label {obj["label"]}')
            sub[key][i] = {'label': defect, 'points': obj['points'], 'reason': REASON[args.modality]} \
                if by_row[stem, i] >= thresholds[group[stem, i]] else {'label': 'solar_panel', 'points': obj['points']}
    args.out.write_text(json.dumps(sub, ensure_ascii=False), encoding='utf-8')
    n = sum(o['label'] == defect for k in keys for o in sub[k])
    print(json.dumps({'thresholds': thresholds, 'fraction': args.fraction, defect: n, 'out': str(args.out)}, ensure_ascii=False))


if __name__ == '__main__':
    main()
