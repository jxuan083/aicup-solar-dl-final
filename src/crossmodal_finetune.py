"""Cross-modal defect classifier: primary modality + paired modality crop (H100 only).

EO and IR share filenames (same module, same shot). This crops each module from both
the primary modality (the defect's own modality) and the paired modality at the same
box points, encodes both with a shared fine-tuned backbone, concatenates the pooled
features, and trains a head on the pair. Bet: a hotspot (IR) often leaves a visible EO
trace and vice-versa, so the paired view sharpens the ranking. Boxes are not pixel-
aligned across modalities (different viewpoint), so the paired crop is approximate.

LGO/deploy modes mirror lora_finetune. Output: runner-compatible applied/scores.npz.
"""
import argparse
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from vfm_panel_probe import BACKBONES
from defect_linear_probe import read, rectify, validate_split, validate_candidates
from crack_augment import geo_photo_aug
from lora_finetune import LoraClassifier


def crop(image, points, size):
    return rectify(image, np.asarray(points, np.float32), size=size)[:, :, ::-1].transpose(2, 0, 1)


def collect_pairs(objects_by_image, pri_dir, pair_dir, size, want):
    """Per selected module: (primary_crop, pair_crop) from same box points. key=(stem,idx)."""
    pris, pairs, keys = [], [], []
    for f in sorted(objects_by_image):
        ip = cv2.imread(str(pri_dir / f'{f}.jpg')); iq = cv2.imread(str(pair_dir / f'{f}.jpg'))
        if ip is None or iq is None:
            raise FileNotFoundError(f'{f}.jpg in {pri_dir} or {pair_dir}')
        for i, o in enumerate(objects_by_image[f]):
            if want is None or o['label'] in want:
                pris.append(crop(ip, o['points'], size)); pairs.append(crop(iq, o['points'], size)); keys.append((f, i))
    return pris, pairs, keys


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--modality', default='IR')  # primary (defect) modality
    ap.add_argument('--backbone', default='c-radio-v4-h', choices=list(BACKBONES))
    ap.add_argument('--train-dir', type=Path, required=True)
    ap.add_argument('--pair-train-dir', type=Path, help='paired modality train images root (defaults to train-dir)')
    ap.add_argument('--out', type=Path, required=True)
    ap.add_argument('--candidates', type=Path)
    ap.add_argument('--split', type=Path)
    ap.add_argument('--deploy', type=int, default=0)
    ap.add_argument('--quad', type=Path)
    ap.add_argument('--image-dir', type=Path, help='deploy: primary test image dir')
    ap.add_argument('--pair-image-dir', type=Path, help='deploy: paired test image dir')
    ap.add_argument('--input-size', default='224x384')
    ap.add_argument('--full', type=int, default=1)
    ap.add_argument('--lr', type=float, default=1e-5)
    ap.add_argument('--epochs', type=int, default=8)
    ap.add_argument('--steps-per-epoch', type=int, default=120)
    ap.add_argument('--batch-size', type=int, default=16)
    ap.add_argument('--positive-sampling', type=float, default=0.5)
    ap.add_argument('--augment', type=int, default=1)
    ap.add_argument('--seed', type=int, default=0)
    args = ap.parse_args()
    import torch
    w, h = map(int, args.input_size.lower().split('x')); size = (w, h)
    pair_mod = {'IR': 'EO', 'EO': 'IR'}[args.modality]
    defect = {'EO': 'crack', 'IR': 'hotspot'}[args.modality]
    rng = np.random.default_rng(args.seed); torch.manual_seed(args.seed)
    args.out.mkdir(parents=True, exist_ok=True)
    pair_train = args.pair_train_dir or args.train_dir
    pri_src = args.train_dir / args.modality / 'image'
    pair_src = pair_train / pair_mod / 'image'

    source = args.train_dir / args.modality
    if args.deploy:
        train_ids = sorted(p.stem for p in (source / 'label').glob('*.json')); val_ids = None
    else:
        split = read(args.split); train_ids, val_ids = validate_split(split)
    train_objects = {f: read(source / 'label' / f'{f}.json')['shapes'] for f in train_ids}

    pp, qq, _ = collect_pairs(train_objects, pri_src, pair_src, size, {defect})
    npp, nqq, _ = collect_pairs(train_objects, pri_src, pair_src, size, {'solar_panel'})
    print(f'{defect} pos {len(pp)}  panel neg {len(npp)}  (primary {args.modality} + pair {pair_mod})', flush=True)
    if not pp:
        raise RuntimeError(f'no {defect} positives')

    clf = LoraClassifier(args.backbone, size, 16, 32, 0.05, full=bool(args.full))
    with torch.autocast('cuda', dtype=torch.bfloat16):
        dim = clf._pool(torch.from_numpy(np.stack(pp[:1])).cuda().float().div_(255)).shape[1]
    head = torch.nn.Linear(2 * dim, 1).cuda()
    params = [p for p in clf.model.parameters() if p.requires_grad] + list(head.parameters())
    opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=1e-4)
    bce = torch.nn.BCEWithLogitsLoss()
    npos = max(1, int(round(args.batch_size * args.positive_sampling))); nneg = args.batch_size - npos

    def logits(pri_crops, pair_crops):
        x = torch.from_numpy(np.stack(pri_crops)).cuda().float().div_(255)
        z = torch.from_numpy(np.stack(pair_crops)).cuda().float().div_(255)
        feat = torch.cat([clf._pool(x), clf._pool(z)], dim=1)
        return head(feat).squeeze(1)

    clf.model.train(); head.train(); t0 = time.time()
    for epoch in range(args.epochs):
        run = 0.0
        for _ in range(args.steps_per_epoch):
            pi = rng.integers(len(pp), size=npos); ni = rng.integers(len(npp), size=nneg)
            a = [pp[i] for i in pi] + [npp[i] for i in ni]
            b = [qq[i] for i in pi] + [nqq[i] for i in ni]
            if args.augment:
                seeds = rng.integers(1 << 30, size=len(a))
                a = [geo_photo_aug(c, np.random.default_rng(s)) for c, s in zip(a, seeds)]
                b = [geo_photo_aug(c, np.random.default_rng(s)) for c, s in zip(b, seeds)]  # same aug on the pair
            y = torch.tensor([1.0] * npos + [0.0] * nneg, device='cuda')
            with torch.autocast('cuda', dtype=torch.bfloat16):
                loss = bce(logits(a, b).float(), y)
            opt.zero_grad(set_to_none=True); loss.backward(); opt.step(); run += float(loss)
        print(f'epoch {epoch} loss {run/args.steps_per_epoch:.4f} ({time.time()-t0:.0f}s)', flush=True)

    import gc; del pp, qq, npp, nqq; gc.collect()
    if args.deploy:
        raw = read(args.quad); candidates = {Path(k).stem: v for k, v in raw.items()}
        pri_img, pair_img = args.image_dir, args.pair_image_dir
    else:
        raw = read(args.candidates); validate_candidates(raw, val_ids, args.modality)
        candidates = {Path(k).stem: v for k, v in raw.items()}
        pri_img, pair_img = pri_src, pair_src
    va, vb, vkeys = collect_pairs(candidates, pri_img, pair_img, size, None)
    clf.model.eval(); head.eval()
    scores = np.empty(len(va), dtype=np.float32); bs = args.batch_size
    with torch.inference_mode(), torch.autocast('cuda', dtype=torch.bfloat16):
        for s in range(0, len(va), bs):
            scores[s:s+bs] = torch.sigmoid(logits(va[s:s+bs], vb[s:s+bs]).float()).cpu().numpy()
    file_ids = np.asarray([f for f, _ in vkeys]); indices = np.asarray([i for _, i in vkeys], dtype=np.int64)
    (args.out / 'applied').mkdir(exist_ok=True)
    np.savez_compressed(args.out / 'applied/scores.npz', scores=scores, file_ids=file_ids, indices=indices)
    (args.out / 'candidates_valid.json').write_text(json.dumps(candidates))
    print('DONE', len(scores), flush=True)


if __name__ == '__main__':
    main()
