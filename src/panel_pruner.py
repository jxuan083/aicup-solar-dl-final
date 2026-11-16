"""VFM panel pruner: classify candidate boxes as real panel vs false box (H100 only).

Panel is a precision problem — the localizer emits extra false candidate boxes
(recall ~98%, many false positives). This fine-tunes a VFM classifier on candidate
boxes labelled real (IoU>=0.5 with a GT solar_panel) vs false, so low-scoring boxes
can be pruned to raise panel precision. First validation is held-out real-vs-false
AUC per LGO fold (prior geometric prune only reached AUC ~0.694); if AUC is clearly
higher, it is worth deploying a prune on the submission.

LGO mode: for each val fold, train on the OTHER folds' candidates, score val fold.
Candidates come from candidates_valid.json (per fold = that fold's val images).
"""
import argparse
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from vfm_panel_probe import BACKBONES, require_cuda
from defect_linear_probe import read, rectify
from crack_augment import geo_photo_aug
from lora_finetune import LoraClassifier


def iou(a, b):
    from shapely.geometry import Polygon
    pa, pb = Polygon(a), Polygon(b)
    if not pa.is_valid: pa = pa.buffer(0)
    if not pb.is_valid: pb = pb.buffer(0)
    u = pa.union(pb).area
    return pa.intersection(pb).area / u if u > 0 else 0.0


def crop(image, points, size):
    return rectify(image, np.asarray(points, np.float32), size=size)[:, :, ::-1].transpose(2, 0, 1)


def labelled_candidates(folds, lgo, gt_dir, modality, image_dir, size):
    """Return (crops, labels, keys). label 1=real panel (IoU>=0.5 w/ GT panel), 0=false."""
    crops, labels, keys = [], [], []
    for F in folds:
        cand = read(f'{lgo}/fold_{F}/{modality}/candidates_valid.json')
        for k, boxes in cand.items():
            stem = Path(k).stem
            lp = gt_dir / modality / 'label' / f'{stem}.json'
            if not lp.exists():
                continue
            gts = [s['points'] for s in read(lp)['shapes'] if s['label'] == 'solar_panel']
            img = cv2.imread(str(image_dir / f'{stem}.jpg'))
            if img is None:
                continue
            for i, o in enumerate(boxes):
                real = max((iou(o['points'], g) for g in gts), default=0.0) >= 0.5
                crops.append(crop(img, o['points'], size)); labels.append(int(real)); keys.append((stem, i))
    return crops, np.asarray(labels), keys


def auc(y, s):
    order = np.argsort(s); y = y[order]
    pos = y.sum(); neg = len(y) - pos
    if pos == 0 or neg == 0: return float('nan')
    rank = np.arange(1, len(y) + 1)
    return (rank[y == 1].sum() - pos * (pos + 1) / 2) / (pos * neg)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--modality', default='EO')
    ap.add_argument('--backbone', default='c-radio-v4-h', choices=list(BACKBONES))
    ap.add_argument('--lgo', default='/data/solar-lgo-1110')
    ap.add_argument('--gt-dir', type=Path, required=True)
    ap.add_argument('--image-dir', type=Path, required=True)
    ap.add_argument('--out', type=Path, required=True)
    ap.add_argument('--deploy', type=int, default=0, help='1=train on all folds, apply to --quad')
    ap.add_argument('--quad', type=Path, help='deploy: test quad candidates')
    ap.add_argument('--test-image-dir', type=Path, help='deploy: test image dir')
    ap.add_argument('--input-size', default='224x384')
    ap.add_argument('--full', type=int, default=1)
    ap.add_argument('--lr', type=float, default=1e-5)
    ap.add_argument('--epochs', type=int, default=6)
    ap.add_argument('--steps-per-epoch', type=int, default=150)
    ap.add_argument('--batch-size', type=int, default=64)
    ap.add_argument('--false-sampling', type=float, default=0.5, help='fraction of batch that is false boxes')
    ap.add_argument('--augment', type=int, default=1)
    ap.add_argument('--seed', type=int, default=0)
    args = ap.parse_args()
    import torch
    w, h = map(int, args.input_size.lower().split('x')); size = (w, h)
    rng = np.random.default_rng(args.seed); torch.manual_seed(args.seed)
    require_cuda(); args.out.mkdir(parents=True, exist_ok=True)

    def train_clf(tx, ty):
        clf = LoraClassifier(args.backbone, size, 16, 32, 0.05, full=bool(args.full))
        with torch.autocast('cuda', dtype=torch.bfloat16):
            clf.forward_logits(tx[:1])
        opt = torch.optim.AdamW(clf.trainable_parameters(), lr=args.lr, weight_decay=1e-4)
        bce = torch.nn.BCEWithLogitsLoss()
        nfalse = max(1, int(round(args.batch_size * args.false_sampling))); nreal = args.batch_size - nfalse
        pos_idx = np.where(ty == 1)[0]; neg_idx = np.where(ty == 0)[0]
        clf.model.train(); clf.head.train(); t0 = time.time()
        for epoch in range(args.epochs):
            run = 0.0
            for _ in range(args.steps_per_epoch):
                fi = neg_idx[rng.integers(len(neg_idx), size=nfalse)]; ri = pos_idx[rng.integers(len(pos_idx), size=nreal)]
                batch = [tx[i] for i in np.concatenate([fi, ri])]
                if args.augment: batch = [geo_photo_aug(c, rng) for c in batch]
                y = torch.tensor([0.0] * nfalse + [1.0] * nreal, device='cuda')
                with torch.autocast('cuda', dtype=torch.bfloat16):
                    loss = bce(clf.forward_logits(batch).float(), y)
                opt.zero_grad(set_to_none=True); loss.backward(); opt.step(); run += float(loss)
            print(f'  epoch {epoch} loss {run/args.steps_per_epoch:.4f} ({time.time()-t0:.0f}s)', flush=True)
        clf.model.eval(); clf.head.eval()
        return clf

    def score_crops(clf, crops):
        out = np.empty(len(crops), dtype=np.float32)
        with torch.inference_mode(), torch.autocast('cuda', dtype=torch.bfloat16):
            for s in range(0, len(crops), args.batch_size):
                out[s:s+args.batch_size] = torch.sigmoid(clf.forward_logits(crops[s:s+args.batch_size]).float()).cpu().numpy()
        return out

    if args.deploy:
        tx, ty, _ = labelled_candidates(list('ABC'), args.lgo, args.gt_dir, args.modality, args.image_dir, size)
        print(f'DEPLOY train {len(ty)} (real {int(ty.sum())}, false {len(ty)-int(ty.sum())})', flush=True)
        clf = train_clf(tx, ty)
        import gc; del tx, ty; gc.collect()
        raw = read(args.quad); cand = {Path(k).stem: v for k, v in raw.items()}
        import cv2 as _cv2
        crops, keys = [], []
        for f in sorted(cand):
            img = _cv2.imread(str(args.test_image_dir / f'{f}.jpg'))
            for i, o in enumerate(cand[f]):
                crops.append(crop(img, o['points'], size)); keys.append((f, i))
        scores = score_crops(clf, crops)
        file_ids = np.asarray([f for f, _ in keys]); indices = np.asarray([i for _, i in keys], dtype=np.int64)
        (args.out / 'applied').mkdir(exist_ok=True)
        np.savez_compressed(args.out / 'applied/scores.npz', scores=scores, file_ids=file_ids, indices=indices)
        (args.out / 'candidates_valid.json').write_text(json.dumps(cand))
        print('DONE', len(scores), flush=True); return

    aucs = []
    for VAL in 'ABC':
        train_folds = [f for f in 'ABC' if f != VAL]
        tx, ty, _ = labelled_candidates(train_folds, args.lgo, args.gt_dir, args.modality, args.image_dir, size)
        vx, vy, _ = labelled_candidates([VAL], args.lgo, args.gt_dir, args.modality, args.image_dir, size)
        pos_idx = np.where(ty == 1)[0]; neg_idx = np.where(ty == 0)[0]  # neg = false boxes (minority)
        print(f'VAL {VAL}: train {len(ty)} (real {int(ty.sum())}, false {len(ty)-int(ty.sum())})  val {len(vy)} (false {len(vy)-int(vy.sum())})', flush=True)
        clf = LoraClassifier(args.backbone, size, 16, 32, 0.05, full=bool(args.full))
        with torch.autocast('cuda', dtype=torch.bfloat16):
            clf.forward_logits(tx[:1])
        opt = torch.optim.AdamW(clf.trainable_parameters(), lr=args.lr, weight_decay=1e-4)
        bce = torch.nn.BCEWithLogitsLoss()
        nfalse = max(1, int(round(args.batch_size * args.false_sampling))); nreal = args.batch_size - nfalse
        clf.model.train(); clf.head.train(); t0 = time.time()
        for epoch in range(args.epochs):
            run = 0.0
            for _ in range(args.steps_per_epoch):
                fi = neg_idx[rng.integers(len(neg_idx), size=nfalse)]
                ri = pos_idx[rng.integers(len(pos_idx), size=nreal)]
                idx = np.concatenate([fi, ri]); batch = [tx[i] for i in idx]
                if args.augment: batch = [geo_photo_aug(c, rng) for c in batch]
                y = torch.tensor([0.0] * nfalse + [1.0] * nreal, device='cuda')  # 1=real
                with torch.autocast('cuda', dtype=torch.bfloat16):
                    loss = bce(clf.forward_logits(batch).float(), y)
                opt.zero_grad(set_to_none=True); loss.backward(); opt.step(); run += float(loss)
            print(f'  VAL {VAL} epoch {epoch} loss {run/args.steps_per_epoch:.4f} ({time.time()-t0:.0f}s)', flush=True)
        clf.model.eval(); clf.head.eval()
        scores = np.empty(len(vx), dtype=np.float32)
        with torch.inference_mode(), torch.autocast('cuda', dtype=torch.bfloat16):
            for s in range(0, len(vx), args.batch_size):
                scores[s:s+args.batch_size] = torch.sigmoid(clf.forward_logits(vx[s:s+args.batch_size]).float()).cpu().numpy()
        a = auc(vy, scores)  # AUC of real detection; false-detection AUC = 1-a is symmetric
        aucs.append(a)
        print(f'VAL {VAL}: real-vs-false AUC {a:.4f}', flush=True)
        np.savez_compressed(args.out / f'fold_{VAL}.npz', scores=scores, labels=vy)
    print(f'MEAN AUC {np.nanmean(aucs):.4f}  (prior geometric ~0.694)', flush=True)
    print('DONE', flush=True)


if __name__ == '__main__':
    main()
