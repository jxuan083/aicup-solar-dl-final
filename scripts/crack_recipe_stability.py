"""Rank a crack recipe by how much two of its seeds agree with each other.

The crack ranker is unstable: five seeds of the deployed recipe agree with the
deployed top-125 anywhere between 25.6% and 55.2%, with pairwise Spearman from
+0.308 to +0.765. Rank-averaging saturates at three members and gets worse at
five, because averaging regresses an unstable recipe toward its mean instead of
making it stable. Loss reaches 0.0059 by epoch 9 over only 352 crack positives,
so each seed memorises a different subset.

Seed-to-seed agreement is the right objective here because it needs no labels at
all, so unlike LGO -- which on EO is provably uninformative (two seeds differing
by 0.0001, pooled 0.06 against an official 0.588) -- it cannot be fooled by a
validation split that does not represent the test set.

Agreement with the deployed top-125 is reported alongside as a sanity anchor,
not as the objective: the official inversion puts that set's precision at
0.85-1.0, so a recipe that loses it is worse, but a recipe that merely
reproduces it gains nothing.
"""
import argparse
import itertools
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from align_submission_rows import build_map, load_scores


def ranks(path):
    s = load_scores(path)
    return np.argsort(np.argsort(s)) / (len(s) - 1)


def deployed_rows(submission, candidates, modality, label):
    mapping, _ = build_map(submission, candidates, modality)
    deployed = {(Path(k).stem, i) for k, objects in submission.items()
                if f"/{modality}/" in k
                for i, o in enumerate(objects) if o.get("label") == label}
    return {mapping[k] for k in deployed if k in mapping}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--submission", type=Path, required=True)
    ap.add_argument("--candidates", type=Path, required=True)
    ap.add_argument("--modality", default="EO")
    ap.add_argument("--label", default="crack")
    ap.add_argument("--arm", action="append", nargs="+", metavar="NAME SCORES...",
                    required=True, help="arm name followed by its seeds' score files")
    args = ap.parse_args()

    submission = json.loads(args.submission.read_text())
    candidates = json.loads(args.candidates.read_text())
    rows = deployed_rows(submission, candidates, args.modality, args.label)
    print(f"deployed {args.label} rows: {len(rows)}\n")
    print(f"{'arm':12s} {'seeds':5s} {'seed 間 Spearman':>18s} {'top-125 互相重疊':>18s} "
          f"{'與現役一致性':>14s}")
    for entry in args.arm:
        name, paths = entry[0], [Path(p) for p in entry[1:]]
        R = [ranks(p) for p in paths]
        rho = [np.corrcoef(a, b)[0, 1] for a, b in itertools.combinations(R, 2)]
        tops = [set(np.argsort(-r)[:len(rows)].tolist()) for r in R]
        overlap = [len(a & b) / len(rows) for a, b in itertools.combinations(tops, 2)]
        ens = np.mean(R, axis=0)
        anchor = len(set(np.argsort(-ens)[:len(rows)].tolist()) & rows) / len(rows)
        print(f"{name:12s} {len(R):5d} {np.mean(rho) if rho else float('nan'):18.3f} "
              f"{np.mean(overlap) if overlap else float('nan'):17.1%} {anchor:13.1%}")


if __name__ == "__main__":
    main()
