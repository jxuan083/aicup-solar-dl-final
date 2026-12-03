"""Weakly labelled hotspot panels from outside frames that only say "this frame has one hotspot".

Source: Hugging Face seyeddd/Solar-PV-Clean-Hotspot-Images, folder single_hotspot (2,549 DJI
drone IR frames, 640x640, image-level label only; its "clean" half is stock RGB and unused).

No model trained on our labels picks the panel, so 4-fold scores stay clean:
  1. box every panel with the module-1 detector (960, dedupe + edge refine, as deployed);
  2. per panel, brightness spread = p99 - mean of the raw gray crop;
  3. robust z within the frame: (spread - median) / (1.4826 * MAD);
  4. the frame's top panel is a positive when z >= 10 (on train wide frames this rule picks a
     true hotspot 93% of the time); panels with z < 3 are negatives, at most 4 per frame.
Frames that look like any competition test frame (difference hash of the 640x640 gray image,
Hamming distance <= 6) are dropped, so no test image enters training.
Crops are cut from the frame after the same per-frame stretch the classifier trains on
(ir_contrast.normalise), then stored gray at 128x224.
"""
import argparse
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts"), str(ROOT / "pipeline")]
SIZE = (128, 224)


def dhash(image):
    g = cv2.resize(cv2.cvtColor(cv2.resize(image, (640, 640)), cv2.COLOR_BGR2GRAY), (9, 8), interpolation=cv2.INTER_AREA)
    return np.packbits((g[:, 1:] > g[:, :-1]).ravel())


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--frames", type=Path, nargs="+", required=True, help="folders of single-hotspot frames, searched recursively")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--z-pos", type=float, default=10.0)
    ap.add_argument("--z-neg", type=float, default=3.0)
    ap.add_argument("--neg-per-frame", type=int, default=4)
    ap.add_argument("--exclude", type=Path, nargs="*", default=[], help="test image folders to dedupe against")
    ap.add_argument("--device", default="0")
    args = ap.parse_args()

    import config as C
    from defect_linear_probe import rectify
    from ir_contrast import invert_inferno, is_pseudocolor, normalise
    from rebox_pseudo import boxes_at, load
    from ultralytics import YOLO

    gp = load("geom_postprocess", ROOT / "scripts/geom_postprocess.py")
    er = load("edge_refine", ROOT / "scripts/edge_refine.py")
    dedupe_cfg = gp.Config(rectify=False, split=False, dedupe=True, **C.DEDUPE)
    edge_cfg = er.Config(**C.EDGE)
    model = YOLO(str(C.DETECTOR["IR"]))
    rng = np.random.default_rng(0)

    test_hashes = np.stack([dhash(cv2.imread(str(p))) for d in args.exclude for p in sorted(d.glob("*.jpg"))]) \
        if args.exclude else np.zeros((0, 8), np.uint8)
    frames = sorted(p for d in args.frames for p in d.rglob("*.jpg"))
    pos, neg, kept, skipped, dup = [], [], 0, 0, 0
    for n, path in enumerate(frames, 1):
        image = cv2.imread(str(path))
        if image is None:
            continue
        if len(test_hashes) and np.unpackbits(test_hashes ^ dhash(image), axis=1).sum(1).min() <= 6:
            dup += 1
            continue
        if is_pseudocolor(image):
            image = np.repeat(invert_inferno(image)[:, :, None], 3, axis=2)
        boxes = boxes_at(model, image, path.name, C.NEAR_IMGSZ, args.device, gp, er, dedupe_cfg, edge_cfg)
        if len(boxes) < 3:
            skipped += 1
            continue
        gray = image.max(axis=2)
        spread, crops = [], []
        stretched = normalise(image)
        for b in boxes:
            pts = np.asarray(b["points"], np.float32)
            try:
                raw = rectify(np.repeat(gray[:, :, None], 3, axis=2), pts, size=SIZE)[:, :, 0].astype(np.float32)
                crops.append(rectify(stretched, pts, size=SIZE)[:, :, 0])
            except ValueError:
                raw = None
                crops.append(None)
            spread.append(np.percentile(raw, 99) - raw.mean() if raw is not None else np.nan)
        s = np.asarray(spread)
        ok = ~np.isnan(s)
        med = np.median(s[ok]); mad = 1.4826 * np.median(np.abs(s[ok] - med)) + 1e-6
        z = (s - med) / mad
        top = int(np.nanargmax(z))
        if z[top] < args.z_pos:
            skipped += 1
            continue
        pos.append(crops[top]); kept += 1
        cand = [i for i in range(len(boxes)) if ok[i] and z[i] < args.z_neg and crops[i] is not None]
        for i in rng.permutation(cand)[:args.neg_per_frame]:
            neg.append(crops[i])
        if n % 200 == 0:
            print(f"  {n}/{len(frames)} kept {kept}", flush=True)
    np.savez_compressed(args.out, pos=np.stack(pos), neg=np.stack(neg))
    print(f"{len(frames)} frames: {kept} positives, {len(neg)} negatives, {skipped} frames skipped, {dup} dropped as test look-alikes -> {args.out}")


if __name__ == "__main__":
    main()
