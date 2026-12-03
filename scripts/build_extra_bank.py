"""Pack an outside panel-crop dataset into the npz that lora_finetune.py --extra-bank reads.

InfraredSolarModules (Raptor Maps, MIT licence, ICLR 2020 AI4Earth workshop):
https://github.com/RaptorMaps/InfraredSolarModules -- 20,000 IR crops of single modules,
24x40 px, 12 classes. Train hotspots hold two looks, a hot single cell and a hot third of
the module (bypass diode), so the candidate positive sets are
  cell:  Cell, Cell-Multi
  diode: Cell, Cell-Multi, Diode, Diode-Multi
and the negatives are No-Anomaly. Thin-film Hot-Spot and the other anomalies are left out
as neither class. Which set to use is decided by the 4-fold run, not here.
"""
import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image

SETS = {"cell": ["Cell", "Cell-Multi"], "diode": ["Cell", "Cell-Multi", "Diode", "Diode-Multi"]}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", type=Path, required=True, help="unzipped InfraredSolarModules folder")
    ap.add_argument("--positives", required=True, choices=list(SETS))
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    meta = json.loads((args.root / "module_metadata.json").read_text())
    pos_classes = set(SETS[args.positives])
    pos, neg = [], []
    for _, v in sorted(meta.items(), key=lambda kv: int(kv[0])):
        cls = v["anomaly_class"]
        if cls in pos_classes or cls == "No-Anomaly":
            a = np.asarray(Image.open(args.root / v["image_filepath"]).convert("L"), np.uint8)
            (pos if cls in pos_classes else neg).append(a)
    np.savez_compressed(args.out, pos=np.stack(pos), neg=np.stack(neg))
    print(f"{args.positives}: {len(pos)} positives, {len(neg)} negatives, crop {pos[0].shape} -> {args.out}")


if __name__ == "__main__":
    main()
