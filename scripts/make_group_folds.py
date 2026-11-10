"""Generate fixed leave-official-group-out splits using training metadata only."""
import argparse
from collections import Counter
import csv
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from defect_linear_probe import validate_split

HELD_OUT = {'A': ['G04', 'G05', 'G09'],
            'B': ['G02', 'G07', 'G10', 'G12'],
            'C': ['G01', 'G03', 'G06', 'G08', 'G11']}


def make_folds(root):
    base = json.loads((root / 'data/split.json').read_text(encoding='utf-8'))
    with (root / 'official_kit_1012/SolarDefectDataset_supplement/train_groups.csv').open(
            encoding='utf-8-sig', newline='') as stream:
        rows = list(csv.DictReader(stream))
    official = {row['frame_id']: row['group'] for row in rows}
    assert len(official) == len(rows), 'Duplicate official frame IDs'
    assert set(official) == set(base['split']), 'Official/base coverage mismatch'
    folds, coverage = {}, Counter()
    for name, held in HELD_OUT.items():
        fold = {**base, 'official_group': official, 'held_out_groups': held,
                'split': {key: 'val' if group in held else 'train'
                          for key, group in official.items()}}
        train, val = validate_split(fold)
        assert not {official[k] for k in train} & {official[k] for k in val}
        coverage.update(val)
        folds[name] = fold
    assert set(coverage) == set(official) and set(coverage.values()) == {1}
    return folds


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=ROOT)
    args = parser.parse_args()
    folds = make_folds(args.root)
    out = args.root / 'data/lgo'
    out.mkdir(parents=True, exist_ok=True)
    for name, fold in folds.items():
        (out / f'fold_{name}.json').write_text(json.dumps(fold, indent=2) + '\n', encoding='utf-8')
        print(name, dict(Counter(fold['split'].values())))


if __name__ == '__main__':
    main()
