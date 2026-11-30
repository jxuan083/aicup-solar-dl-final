"""Generate four complete organizer-group-disjoint folds using metadata only."""
import argparse
from collections import Counter
import csv
from pathlib import Path

from protocol import digest, write_json


def generate(csv_path, output):
    with Path(csv_path).open(encoding="utf-8-sig", newline="") as stream:
        groups = {row["frame_id"]: row["group"] for row in csv.DictReader(stream)}
    counts = Counter(groups.values())
    bins, sizes = [set() for _ in range(4)], [0]*4
    # Balance image counts, never split a group; no labels enter fold assignment.
    for group, count in sorted(counts.items(), key=lambda x:(-x[1], x[0])):
        fold = min(range(4), key=lambda k:(sizes[k], k))
        bins[fold].add(group)
        sizes[fold] += count
    for k in range(4):
        write_json(Path(output)/f"ck_fold{k}.json", {
            "split":{fid:"val" if group in bins[k] else "train" for fid,group in sorted(groups.items())},
            "groups":dict(sorted(groups.items())), "group_source":"organizer train_groups.csv",
            "group_source_sha256":digest(csv_path), "heldout_official_groups":sorted(bins[k])})
    return sizes


if __name__ == "__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("csv", type=Path);p.add_argument("output", type=Path)
    a=p.parse_args();print(generate(a.csv,a.output))
