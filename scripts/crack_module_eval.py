"""Validate the crack pipeline one module at a time, with errors split by image type.

The previous attempt validated the crack judge (module 2) on boxes from a different box
generator than the test set used (module 1): 7.6 boxes per crack frame on train, ~21 on
test. It scored 82.6% within-frame on train and 3.8% on test -- it had learned the box
format, not the crack. Each module is now checked on inputs of the same kind the test set
gets, and every number is broken down by image type so a failure shows where it lives.

  module 1  boxes  : does some candidate cover each crack GT (IoU >= 0.5)?
  module 2  judge  : inside a crack frame, does the ranker put the cracked panel first?
                     out-of-fold over scene groups
  transfer         : on test, does its first pick coincide with a deployed crack box?
                     those boxes are ~0.85-1.0 precise, so they stand in for labels

Image type is the number of candidate boxes in the frame -- close-up frames hold ~7 large
panels, wide ones dozens of small panels -- which is also what differed between the train
and test candidates last time.
"""
import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from crack_within_frame import CUES, box_cues, cue_maps, poly

P = Path(__file__).resolve().parent.parent
BINS = ((0, 10, "≤10 框"), (11, 30, "11–30 框"), (31, 10**6, ">30 框"))


def bin_of(n):
    for lo, hi, name in BINS:
        if lo <= n <= hi:
            return name
    return "?"


def iou(a, b):
    inter = a.intersection(b).area
    return inter / (a.area + b.area - inter) if inter > 0 else 0.0


def frame_features(image, objects):
    maps = cue_maps(image)
    rows, keep = [], []
    for i, o in enumerate(objects):
        if poly(o["points"]).area <= 0:
            continue
        c = box_cues(maps, o["points"])
        if c is None:
            continue
        rows.append([c[k] for k in CUES])
        keep.append(i)
    if len(rows) < 2:
        return None, None
    R = np.asarray(rows, float)
    return (R - R.mean(axis=0)) / (R.std(axis=0) + 1e-6), keep


def table(title, counts):
    print(f"\n{title}")
    print(f"  {'圖片類型':10s} {'張數':>6s} {'命中':>6s} {'命中率':>8s}")
    tot_n = tot_h = 0
    for _, _, name in BINS:
        n, h = counts[name]
        tot_n += n
        tot_h += h
        if n:
            print(f"  {name:10s} {n:>6d} {h:>6d} {h/n*100:>7.1f}%")
    if tot_n:
        print(f"  {'合計':10s} {tot_n:>6d} {tot_h:>6d} {tot_h/tot_n*100:>7.1f}%")


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--train-candidates", type=Path, required=True)
    ap.add_argument("--test-candidates", type=Path,
                    default=P / "outputs/submission-1109/EO_test_quad.json")
    ap.add_argument("--submission", type=Path,
                    default=P / "submissions/submit_frac_hs025_2026-11-16.json")
    ap.add_argument("--groups", type=Path, default=P / "data/lgo/fold_B.json")
    args = ap.parse_args()

    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import GroupKFold

    groups_map = json.loads(args.groups.read_text())["groups"]
    cand = {k: v for k, v in json.loads(args.train_candidates.read_text()).items() if v}

    # ---- module 1 and the data for module 2 ----------------------------------------
    m1 = defaultdict(lambda: [0, 0])
    X, y, frame_of, grp, frame_bin, frame_ids = [], [], [], [], [], []
    for key, objects in cand.items():
        stem = Path(key).stem
        shapes = json.loads((P / f"9_16_train_set/train/EO/label/{stem}.json").read_text())["shapes"]
        cracks = [poly(s["points"]) for s in shapes if s.get("label") == "crack"]
        if not cracks:
            continue
        b = bin_of(len(objects))
        polys = [poly(o["points"]) for o in objects]
        for g in cracks:
            m1[b][0] += 1
            m1[b][1] += int(any(iou(g, q) >= 0.5 for q in polys if q.area > 0))

        if stem not in groups_map:
            continue
        panels = [poly(s["points"]) for s in shapes if s.get("label") == "solar_panel"]
        image = cv2.imread(str(P / f"9_16_train_set/train/EO/image/{stem}.jpg"))
        if image is None:
            continue
        Z, keep = frame_features(image, objects)
        if Z is None:
            continue
        labels = []
        for i in keep:
            q = poly(objects[i]["points"])
            d = max((q.intersection(g).area for g in cracks), default=0.0)
            n = max((q.intersection(g).area for g in panels), default=0.0)
            labels.append(1 if d > n else 0)
        if not any(labels):
            continue
        fid = len(frame_ids)
        frame_ids.append(stem)
        frame_bin.append(b)
        X.extend(Z.tolist())
        y.extend(labels)
        frame_of.extend([fid] * len(labels))
        grp.extend([groups_map[stem]] * len(labels))

    table("【模組 1：框】每個裂痕標準答案，是否有候選框蓋得到它（IoU ≥ 0.5）",
          {k: tuple(v) for k, v in m1.items()} | {n: tuple(m1[n]) for _, _, n in BINS})

    # ---- module 2: within-frame judge, out-of-fold by scene group --------------------
    X, y = np.asarray(X), np.asarray(y)
    frame_of, grp = np.asarray(frame_of), np.asarray(grp)
    n_groups = len(set(grp))
    print(f"\n模組 2 資料：裂痕影像 {len(frame_ids)} 張  候選框 {len(y)}  場景群組 {n_groups}")
    oof = np.zeros(len(y))
    for tr, te in GroupKFold(n_splits=min(5, n_groups)).split(X, y, grp):
        model = LogisticRegression(max_iter=2000, class_weight="balanced").fit(X[tr], y[tr])
        oof[te] = model.decision_function(X[te])

    m2 = defaultdict(lambda: [0, 0])
    rnd = defaultdict(list)
    for f in range(len(frame_ids)):
        idx = np.where(frame_of == f)[0]
        best = idx[np.argmax(oof[idx])]
        m2[frame_bin[f]][0] += 1
        m2[frame_bin[f]][1] += int(y[best])
        rnd[frame_bin[f]].append(y[idx].mean())
    table("【模組 2：判斷】影像內第一名是裂痕面板（場景群組交叉驗證）",
          {n: tuple(m2[n]) for _, _, n in BINS})
    print("  隨機基準: " + "  ".join(f"{n} {np.mean(rnd[n])*100:.1f}%" for _, _, n in BINS if rnd[n]))

    # ---- transfer: agreement with deployed crack boxes on test -----------------------
    model = LogisticRegression(max_iter=2000, class_weight="balanced").fit(X, y)
    sub = json.loads(args.submission.read_text())
    test = {k: v for k, v in json.loads(args.test_candidates.read_text()).items() if v}
    tr_ = defaultdict(lambda: [0, 0])
    trnd = defaultdict(list)
    for key, objects in sub.items():
        if "/EO/" not in key:
            continue
        deployed = [poly(o["points"]) for o in objects if o.get("label") == "crack"]
        c = test.get(key)
        if not deployed or not c:
            continue
        image = cv2.imread(str(P / f"9_30_test_set/test/EO/image/{Path(key).stem}.jpg"))
        if image is None:
            continue
        Z, keep = frame_features(image, c)
        if Z is None:
            continue
        pick = poly(c[keep[int(np.argmax(model.decision_function(Z)))]]["points"])
        b = bin_of(len(c))
        tr_[b][0] += 1
        tr_[b][1] += int(any(iou(pick, g) > 0.5 for g in deployed))
        trnd[b].append(len(deployed) / len(keep))
    table("【遷移檢查】測試集上第一名 = 現役裂痕框",
          {n: tuple(tr_[n]) for _, _, n in BINS})
    print("  隨機基準: " + "  ".join(f"{n} {np.mean(trnd[n])*100:.1f}%" for _, _, n in BINS if trnd[n]))


if __name__ == "__main__":
    main()
