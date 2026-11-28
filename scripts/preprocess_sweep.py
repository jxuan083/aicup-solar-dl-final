"""Screen hundreds of preprocessing settings by how much they make the defect stand out.

A full 4-fold fine-tune costs ~30 GPU-minutes per setting, so a wide search has to be
screened first. The screen measures the intuition that made per-frame contrast work for
hotspots: after the transform, how far does the defect panel sit from the other panels of
its own frame? It is a z-score of one statistic per panel, averaged over every train frame
that holds a defect -- no model, seconds per setting, all settings in parallel.

The statistic follows what the defect looks like:
  hotspot, close/mid   brighter than its neighbours   (in-panel p95 intensity)
  hotspot, wide        darker than its neighbours     (negative mean intensity; 99% of
                                                        wide train hotspots are darker)
  crack                broken texture / white marks   (in-panel high-pass energy)

Only the top settings go on to the real test, a 4-fold fine-tune; the screen is a filter,
not a verdict.
"""
import argparse
import itertools
import json
import sys
from multiprocessing import Pool
from pathlib import Path

import cv2
import numpy as np

P = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(P / "src"))
from ir_contrast import invert_inferno, is_pseudocolor


def ir_transform(image, cfg):
    gray = invert_inferno(image) if is_pseudocolor(image) else image.max(axis=2)
    lo_p, hi_p, gamma, clahe = cfg
    fg = gray[gray > 8]
    out = gray.astype(np.float32)
    if lo_p is not None and fg.size > 100:
        lo, hi = np.percentile(fg, [lo_p, hi_p])
        out = np.clip((out - lo) / max(hi - lo, 1.0), 0, 1)
    else:
        out = out / 255.0
    out = np.power(out, gamma)
    out = (out * 255).astype(np.uint8)
    if clahe:
        out = cv2.createCLAHE(clipLimit=clahe, tileGridSize=(8, 8)).apply(out)
    out[gray <= 8] = 0
    return out


def eo_transform(image, cfg):
    clip, tiles, sigma, amount = cfg
    light = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)[:, :, 0]
    if clip:
        light = cv2.createCLAHE(clipLimit=clip, tileGridSize=(tiles, tiles)).apply(light)
    if amount:
        blur = cv2.GaussianBlur(light, (0, 0), sigma)
        light = cv2.addWeighted(light, 1.0 + amount, blur, -amount, 0)
    return light


def panel_stats(gray, shapes, stat):
    vals, is_defect = [], []
    for s in shapes:
        if s.get("label") not in ("solar_panel", "hotspot", "crack"):
            continue
        mask = np.zeros(gray.shape, np.uint8)
        cv2.fillPoly(mask, [np.rint(np.asarray(s["points"])).astype(np.int32)], 1)
        m = mask.astype(bool)
        if m.sum() < 30:
            continue
        v = gray[m].astype(np.float32)
        if stat == "bright":
            vals.append(np.percentile(v, 95))
        elif stat == "dark":
            vals.append(-v.mean())
        else:  # texture
            vals.append(float(np.abs(v - cv2.GaussianBlur(v.reshape(-1, 1), (1, 5), 0).ravel()).mean())
                        if v.size > 5 else 0.0)
        is_defect.append(s.get("label") != "solar_panel")
    return np.asarray(vals), np.asarray(is_defect)


def frame_z(gray, shapes, stat):
    vals, d = panel_stats(gray, shapes, stat)
    if len(vals) < 3 or not d.any() or d.all():
        return None
    sd = vals[~d].std() + 1e-6
    return float(((vals[d] - vals[~d].mean()) / sd).mean())


def distance(n):
    return "near" if n <= 10 else ("mid" if n <= 30 else "wide")


def load_frames(modality, defect, limit):
    out = []
    for path in sorted((P / f"9_16_train_set/train/{modality}/label").glob("*.json")):
        shapes = json.loads(path.read_text())["shapes"]
        if not any(s.get("label") == defect for s in shapes):
            continue
        n_panels = sum(1 for s in shapes if s.get("label") in ("solar_panel", defect))
        out.append((path.stem, shapes, distance(n_panels)))
    rng = np.random.default_rng(0)
    if limit and len(out) > limit:
        out = [out[i] for i in sorted(rng.choice(len(out), limit, replace=False))]
    return out


_FRAMES = None


def _init(frames):
    global _FRAMES
    _FRAMES = frames


def evaluate(job):
    modality, cfg = job
    per = {}
    for stem, shapes, dist in _FRAMES:
        image = cv2.imread(str(P / f"9_16_train_set/train/{modality}/image/{stem}.jpg"))
        if modality == "IR":
            gray = ir_transform(image, cfg)
            stat = "dark" if dist == "wide" else "bright"
        else:
            gray = eo_transform(image, cfg)
            stat = "texture"
        z = frame_z(gray, shapes, stat)
        if z is not None:
            per.setdefault(dist, []).append(z)
    return cfg, {k: (float(np.mean(v)), len(v)) for k, v in per.items()}


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--modality", required=True, choices=("IR", "EO"))
    ap.add_argument("--frames", type=int, default=160, help="defect frames sampled for the screen")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--top", type=int, default=8)
    args = ap.parse_args()

    defect = "hotspot" if args.modality == "IR" else "crack"
    frames = load_frames(args.modality, defect, args.frames)
    if args.modality == "IR":
        grid = [(None, None, g, c) for g in (0.5, 0.75, 1.0, 1.5, 2.0) for c in (0, 2.0, 4.0)]
        grid += [(lo, hi, g, c) for lo, hi in itertools.product((0.0, 1.0, 5.0, 10.0), (95.0, 99.0, 99.5, 99.9))
                 for g in (0.5, 0.75, 1.0, 1.5, 2.0) for c in (0, 2.0, 4.0)]
    else:
        grid = [(c, t, s, a) for c in (0, 1.5, 3.0, 6.0) for t in (4, 8, 16)
                for s in (1.0, 3.0, 6.0) for a in (0, 0.8, 1.5, 3.0)]
    print(f"{args.modality}/{defect}: {len(grid)} 種設定 × {len(frames)} 張有瑕疵的影像，{args.workers} 核並行")
    with Pool(args.workers, initializer=_init, initargs=(frames,)) as pool:
        results = pool.map(evaluate, [(args.modality, cfg) for cfg in grid], chunksize=2)

    dists = ("near", "mid", "wide")
    def overall(r):
        return np.mean([r[d][0] for d in dists if d in r])
    results.sort(key=lambda x: -overall(x[1]))
    base = next(r for c, r in results if (args.modality == "IR" and c == (None, None, 1.0, 0))
                or (args.modality == "EO" and c[0] == 0 and c[3] == 0 and c[1] == 4 and c[2] == 1.0))
    head = "  ".join(f"{d:>10}" for d in dists)
    print(f"\n{'設定':38s} {head}  {'平均':>8}")
    print(f"{'原圖（不處理）':36s} " + "  ".join(f"{base.get(d, (np.nan, 0))[0]:>10.3f}" for d in dists)
          + f"  {overall(base):>8.3f}")
    for cfg, r in results[:args.top]:
        print(f"{str(cfg):38s} " + "  ".join(f"{r.get(d, (np.nan, 0))[0]:>10.3f}" for d in dists)
              + f"  {overall(r):>8.3f}")
    print("\n（數字 = 瑕疵面板相對同圖其他面板的 z 分數，越大越『跳出來』）")


if __name__ == "__main__":
    main()
