"""Rank-average several score files that score the same candidates (aligned by file_id, index)."""
import sys
import numpy as np
out, srcs = sys.argv[1], sys.argv[2:]
base = None; acc = None
for p in srcs:
    d = np.load(p, allow_pickle=True)
    s = np.asarray(d["scores"], float); s = s.max(axis=1) if s.ndim > 1 else s
    keys = list(zip(map(str, d["file_ids"]), map(int, d["indices"])))
    if base is None:
        base = keys; fid, idx = d["file_ids"], d["indices"]; acc = np.zeros(len(keys))
    pos = {k: j for j, k in enumerate(keys)}
    order = np.array([pos[k] for k in base])
    r = np.argsort(np.argsort(s[order])) / (len(s) - 1)
    acc += r
np.savez(out, scores=acc / len(srcs), file_ids=fid, indices=idx)
print("wrote", out, len(base))
