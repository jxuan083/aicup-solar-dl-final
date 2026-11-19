"""Map a submitted box back to the candidate row whose score was computed for it.

Every score-based intervention so far assumed `(stem, index)` in a submission is
the same `(stem, index)` the score file was written against. It is not. The
submitted files passed through geom dedupe (IR 33377 -> 27785 objects) and then
edge_refine, so indices shift after the first removal in an image and the
coordinates no longer match exactly either. Only 410 of 696 IR images still have
the original object count; at the same index the p90 centroid distance is 326 px.

That broken map is why `submit_ck222_cap2` collapsed to 0.6648 and why local
score files looked like they agreed with the deployed ranking only ~30% of the
time: for 286 of 696 images the "proxy disagreement" was really this tool
reading the wrong row.

Matching greedily by centroid inside each image restores it exactly -- the worst
residual across all 27785 IR boxes is 5.4 px, far below the gap between distinct
panels -- and agreement with the deployed ranking rises from 32% to 60.5%.
"""
import argparse
import json
from pathlib import Path

import numpy as np


def centroids(objects):
    return np.stack([np.asarray(o["points"], float).mean(axis=0) for o in objects])


def candidate_rows(candidates):
    """Row index per (stem, candidate index), matching how score files were written."""
    rows, r = {}, 0
    for key in sorted(candidates):
        for i in range(len(candidates[key])):
            rows[(Path(key).stem, i)] = r
            r += 1
    return rows


def build_map(submission, candidates, modality):
    """{(stem, submission index): score row}, matched by centroid within each image."""
    by_stem = {Path(k).stem: v for k, v in candidates.items()}
    rows = candidate_rows(candidates)
    mapping, residual = {}, []
    for key, objects in submission.items():
        if f"/{modality}/" not in key or not objects:
            continue
        stem = Path(key).stem
        cand = by_stem.get(stem)
        if not cand:
            continue
        d = np.linalg.norm(centroids(objects)[:, None, :] - centroids(cand)[None, :, :], axis=2)
        # Nearest pair first, so a refined box never claims a row that fits another better.
        taken_s, taken_c = set(), set()
        for si, ci in np.dstack(np.unravel_index(np.argsort(d, axis=None), d.shape))[0]:
            if si in taken_s or ci in taken_c:
                continue
            taken_s.add(si)
            taken_c.add(ci)
            mapping[(stem, int(si))] = rows[(stem, int(ci))]
            residual.append(d[si, ci])
            if len(taken_s) == len(objects):
                break
    return mapping, np.asarray(residual)


def load_scores(path):
    """Scores as a flat per-row array, collapsing any per-view axis the way inference did."""
    data = np.load(path, allow_pickle=True)
    s = np.asarray(data["scores"], float)
    return s.max(axis=1) if s.ndim > 1 else s


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--submission", type=Path, required=True)
    ap.add_argument("--candidates", type=Path, required=True)
    ap.add_argument("--modality", default="IR")
    ap.add_argument("--out", type=Path, help="write the map as npz")
    args = ap.parse_args()

    submission = json.loads(args.submission.read_text())
    candidates = json.loads(args.candidates.read_text())
    mapping, residual = build_map(submission, candidates, args.modality)
    print(f"mapped {len(mapping)} {args.modality} boxes; centroid residual "
          f"median {np.median(residual):.2f} p99 {np.percentile(residual, 99):.2f} "
          f"max {residual.max():.2f} px")
    if args.out:
        np.savez(args.out,
                 stems=np.array([k[0] for k in mapping]),
                 indices=np.array([k[1] for k in mapping]),
                 rows=np.array([mapping[k] for k in mapping]))
        print("wrote", args.out)


if __name__ == "__main__":
    main()
