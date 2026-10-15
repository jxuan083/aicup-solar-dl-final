"""Build a scene-grouped train/val split and a YOLO-seg dataset with a single class "panel".

Grouping: average-linkage clustering of EO+IR DINOv2 embeddings (EO and IR of a file id share a group);
StratifiedGroupKFold balances far/near shots and defects across folds. Whole groups go to val
so that val -> train similarity looks like test -> train (~0.90) instead of ~0.99.

    python src/prepare_yolo.py            # writes $AICUP_WORK/yolo_panel/{images,labels}/{train,val} + data/split.json
"""
import json
import os
import shutil

import numpy as np
import pandas as pd

from panel_labels import panel_shapes

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TRAIN = os.path.join(ROOT, "9_16_train_set/train")
WORK = os.environ.get("AICUP_WORK", os.path.expanduser("~/work/aicup2026_solar"))  # 訓練資料與輸出放本機，不放 iCloud
OUT = os.path.join(WORK, "yolo_panel")
CUT = 0.12      # average-linkage cosine distance cut -> scenes; fold 0 gives val->train sim EO 0.93 / IR 0.89 (test 0.90 / 0.86)
N_FOLDS = 5
VAL_FOLD = 0
SEED = 0


def scene_groups():
    """Average-linkage clustering on concatenated EO+IR DINOv2 embeddings (no chaining, unlike connected
    components at a similarity threshold, which merged 35% of the data into one group)."""
    from scipy.cluster.hierarchy import fcluster, linkage
    from scipy.spatial.distance import pdist
    meta = pd.read_csv(os.path.join(ROOT, "eda/embeddings/meta.csv"))
    X = np.load(os.path.join(ROOT, "eda/embeddings/dinov2_small.npy"))
    tr = meta[meta.split == "train"]
    eo = tr[tr.modality == "EO"].sort_values("file"); ir = tr[tr.modality == "IR"].sort_values("file")
    assert (eo.file.values == ir.file.values).all()
    F = np.hstack([X[eo.index], X[ir.index]]) / np.sqrt(2)
    lab = fcluster(linkage(pdist(F, "cosine"), "average"), CUT, "distance")
    return dict(zip(eo.file.values, lab.tolist()))


def strat_label(f):
    """far/near shot x has crack x has hotspot, for StratifiedGroupKFold."""
    eo = json.load(open(f"{TRAIN}/EO/label/{f}.json"))["shapes"]; ir = json.load(open(f"{TRAIN}/IR/label/{f}.json"))["shapes"]
    return f"{int(len(eo) > 40)}{int(any(s['label'] == 'crack' for s in eo))}{int(any(s['label'] == 'hotspot' for s in ir))}"


def main():
    from sklearn.model_selection import StratifiedGroupKFold
    g = scene_groups()
    files = sorted(g); y = [strat_label(f) for f in files]; groups = [g[f] for f in files]
    fold = {}
    for k, (_, vi) in enumerate(StratifiedGroupKFold(N_FOLDS, shuffle=True, random_state=SEED).split(files, y, groups)):
        for i in vi: fold[files[i]] = k
    split = {f: ("val" if fold[f] == VAL_FOLD else "train") for f in files}
    os.makedirs(os.path.join(ROOT, "data"), exist_ok=True)
    json.dump({"cut": CUT, "groups": g, "fold": fold, "val_fold": VAL_FOLD, "split": split},
              open(os.path.join(ROOT, "data/split.json"), "w"), indent=0)
    print(f"scenes {len(set(groups))}, val images {sum(v == 'val' for v in split.values())}/{len(split)}")

    for sub in ("images", "labels"):  # 只清掉自己產生的子目錄
        shutil.rmtree(os.path.join(OUT, sub), ignore_errors=True)
    for mod in ("EO", "IR"):
        for f, s in split.items():
            d = json.load(open(f"{TRAIN}/{mod}/label/{f}.json")); W, H = d["imageWidth"], d["imageHeight"]
            os.makedirs(f"{OUT}/images/{s}", exist_ok=True); os.makedirs(f"{OUT}/labels/{s}", exist_ok=True)
            name = f"{mod}_{f}"
            os.symlink(f"{TRAIN}/{mod}/image/{f}.jpg", f"{OUT}/images/{s}/{name}.jpg")
            with open(f"{OUT}/labels/{s}/{name}.txt", "w") as fh:
                for sh in panel_shapes(d["shapes"]):
                    p = np.array(sh["points"], float); p[:, 0] = (p[:, 0] / W).clip(0, 1); p[:, 1] = (p[:, 1] / H).clip(0, 1)
                    fh.write("0 " + " ".join(f"{v:.6f}" for v in p.ravel()) + "\n")
    with open(f"{OUT}/data.yaml", "w") as fh:
        fh.write(f"path: {OUT}\ntrain: images/train\nval: images/val\nnames:\n  0: panel\n")
    print("yolo dataset at", OUT)


if __name__ == "__main__":
    main()
