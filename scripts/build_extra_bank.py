"""Pack an outside panel-crop dataset into the npz that lora_finetune.py --extra-bank reads.

Two sources, both single-panel IR crops:

InfraredSolarModules (Raptor Maps, MIT licence, ICLR 2020 AI4Earth workshop):
https://github.com/RaptorMaps/InfraredSolarModules -- 20,000 crops of 24x40 px, 12 classes,
each stretched over its own range. Train hotspots hold two looks, a hot single cell and a
hot third of the module (bypass diode), so the candidate positive sets are
  cell:  Cell, Cell-Multi
  diode: Cell, Cell-Multi, Diode, Diode-Multi
with No-Anomaly as negatives.

PVF-10 (Wang et al., Applied Energy 2024; free for non-commercial research):
https://github.com/wangbobby1026/PVF-Dataset -- 5,579 crops from DJI drone flights over 8
plants, rendered through a palette like the test set's 200 pseudo-colour frames. The palette
is undone with the same invert_inferno the test frames go through, and each crop, cut on its
axis-aligned box, is rectified on the panel's own rotated rectangle as train crops are.
  pvf_core: hot cell, substring open circuit (the two train hotspot looks)
  pvf_all:  pvf_core + junction box heat, string short circuit, short circuit panel
with healthy panel, bottom dirt, debris cover and shadow as negatives (non-hotspot panels).

Thin-film Hot-Spot, breaks and the other anomalies are left out as neither class. Which set
to use is decided by the 4-fold run, not here.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

SETS = {"cell": ["Cell", "Cell-Multi"], "diode": ["Cell", "Cell-Multi", "Diode", "Diode-Multi"],
        "pvf_core": ["hot cell", "substring open circuit"],
        "pvf_all": ["hot cell", "substring open circuit", "junction box heat", "string short circuit",
                    "short circuit panel"]}
PVF_NEG = ["healthy panel", "bottom dirt", "Debris cover", "shadow"]
PVF_SIZE = (96, 160)  # stored (w, h); lora_finetune resizes to its input size


def ism(root, pos_classes):
    from PIL import Image
    meta = json.loads((root / "module_metadata.json").read_text())
    pos, neg = [], []
    for _, v in sorted(meta.items(), key=lambda kv: int(kv[0])):
        cls = v["anomaly_class"]
        if cls in pos_classes or cls == "No-Anomaly":
            a = np.asarray(Image.open(root / v["image_filepath"]).convert("L"), np.uint8)
            (pos if cls in pos_classes else neg).append(a)
    return pos, neg


def pvf_crop(path):
    import cv2
    from defect_linear_probe import rectify
    from ir_contrast import invert_inferno
    gray = invert_inferno(cv2.imread(str(path)))
    pts, _ = cv2.findContours((gray > 8).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    box = cv2.boxPoints(cv2.minAreaRect(max(pts, key=cv2.contourArea)))
    return rectify(np.repeat(gray[:, :, None], 3, axis=2), box, size=PVF_SIZE)[:, :, 0]


def pvf(root, pos_classes):
    root = Path(root)
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
    pos, neg = [], []
    for d in sorted(p for p in root.glob("PVF_10_Ori/*/*") if p.is_dir()):
        cls = d.name[2:]  # folders are "<two-digit index><class>", index differs between splits
        if cls in pos_classes or cls in PVF_NEG:
            crops = [pvf_crop(f) for f in sorted(d.iterdir())]
            (pos if cls in pos_classes else neg).extend(crops)
    return pos, neg


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", type=Path, required=True, help="unzipped InfraredSolarModules or PVF-10 folder")
    ap.add_argument("--positives", required=True, choices=list(SETS))
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    pos_classes = set(SETS[args.positives])
    pos, neg = (pvf if args.positives.startswith("pvf") else ism)(args.root, pos_classes)
    np.savez_compressed(args.out, pos=np.stack(pos), neg=np.stack(neg))
    print(f"{args.positives}: {len(pos)} positives, {len(neg)} negatives, crop {pos[0].shape} -> {args.out}")


if __name__ == "__main__":
    main()
