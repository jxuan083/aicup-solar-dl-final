"""PatchCore-style crack anomaly detection on EO panel crops (H100 only).

Rationale: crack is a rare, thin, local anomaly on abundant normal panels. Instead of
training a classifier on 352 positives, model the NORMAL patch-feature distribution from
crack-free panels (C-RADIO patch grid), then score each candidate by how far its most
anomalous patch lies from that distribution. Localisation is unchanged; we only re-rank.

Per fold: build a coreset memory bank from training crack-free panels, score validation
candidates, write runner-compatible applied/scores.npz. No validation GT informs the bank.
"""
import argparse
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from vfm_panel_probe import Encoder, input_size  # reuse pinned C-RADIO loader
from defect_linear_probe import read


def rectify_crop(image, points, size):
    from defect_linear_probe import rectify
    return rectify(image, points, size=size)[:, :, ::-1].transpose(2, 0, 1)


def patch_features(encoder, crops):
    """Return [N, P, D] per-patch features (no pooling) for a list of CHW uint8 crops."""
    import torch
    encoder.load()
    w, h = encoder.config['input_size']
    count = (w // 16) * (h // 16)
    out = []
    with torch.inference_mode(), torch.autocast('cuda', dtype=torch.bfloat16):
        for s in range(0, len(crops), encoder.batch_size):
            x = torch.from_numpy(np.stack(crops[s:s + encoder.batch_size])).cuda().float().div_(255)
            summary, patches = encoder.model(x.to(torch.bfloat16))
            if patches.ndim != 3 or patches.shape[1] != count:
                raise RuntimeError(f'Unexpected patch shape {tuple(patches.shape)}; expected [B,{count},D]')
            out.append(torch.nn.functional.normalize(patches.float(), dim=-1).cpu())
    return torch.cat(out)


def collect(objects_by_image, image_dir, size, want):
    """Yield (file_id, index, crop) for objects whose label is in `want` (or all if None)."""
    for f in sorted(objects_by_image):
        objs = objects_by_image[f]
        stem = Path(f).stem  # candidate keys are full paths; bank keys are already stems
        img = cv2.imread(str(image_dir / f'{stem}.jpg'))
        if img is None:
            raise FileNotFoundError(image_dir / f'{stem}.jpg')
        for i, o in enumerate(objs):
            if want is None or o.get('label') in want:
                yield stem, i, rectify_crop(img, np.asarray(o['points'], np.float32), size)


def coreset(bank, k, seed=0):
    """Greedy k-center coreset subsample (PatchCore), on GPU."""
    import torch
    g = torch.Generator().manual_seed(seed)
    n = len(bank)
    if n <= k:
        return bank
    bank = bank.cuda()
    start = int(torch.randint(n, (1,), generator=g).item())
    picked = [start]
    d = torch.cdist(bank[start:start + 1], bank).squeeze(0)
    for _ in range(k - 1):
        nxt = int(torch.argmax(d).item())
        picked.append(nxt)
        d = torch.minimum(d, torch.cdist(bank[nxt:nxt + 1], bank).squeeze(0))
    return bank[torch.tensor(picked, device=bank.device)].cpu()


def box_scores(encoder, bank, objects_by_image, image_dir, size, agg_q):
    import torch
    bank = bank.cuda()
    fids, idxs, scores = [], [], []
    crops, meta = [], []

    def flush():
        if not crops:
            return
        feats = patch_features(encoder, crops).cuda()  # [N,P,D]
        for j, (f, i) in enumerate(meta):
            d = torch.cdist(feats[j], bank).min(dim=1).values  # per-patch nearest distance
            s = torch.quantile(d, agg_q).item()
            fids.append(f); idxs.append(i); scores.append(s)
        crops.clear(); meta.clear()

    for f, i, c in collect(objects_by_image, image_dir, size, None):
        crops.append(c); meta.append((f, i))
        if len(crops) >= 256:
            flush()
    flush()
    return np.asarray(fids), np.asarray(idxs, np.int64), np.asarray(scores, np.float32)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--candidates', type=Path, required=True)
    ap.add_argument('--split', type=Path, required=True)
    ap.add_argument('--train-dir', type=Path, required=True)   # 9_16_train_set/train
    ap.add_argument('--image-dir', type=Path, required=True)   # .../EO/image
    ap.add_argument('--label-dir', type=Path, required=True)   # .../EO/label
    ap.add_argument('--out', type=Path, required=True)
    ap.add_argument('--input-size', type=input_size, default=input_size('224x384'))
    ap.add_argument('--bank-size', type=int, default=40000)
    ap.add_argument('--agg-q', type=float, default=0.999, help='Per-box patch-distance quantile')
    ap.add_argument('--max-normal-images', type=int, default=400)
    args = ap.parse_args()

    from vfm_panel_probe import feature_config
    enc = Encoder(feature_config('c-radio-v4-h', tuple(args.input_size)), batch_size=64)

    split = read(args.split)
    train_ids = [k for k, v in split['split'].items() if v == 'train']
    # Build normal-panel memory bank from crack-free panels in TRAIN images only.
    normal = {}
    for fid in train_ids[:args.max_normal_images]:
        shapes = read(args.label_dir / f'{fid}.json')['shapes']
        has_crack = any(s['label'] == 'crack' for s in shapes)
        panels = [s for s in shapes if s['label'] == 'solar_panel']
        if not has_crack and panels:
            normal[fid] = panels
    print(f'normal images for bank: {len(normal)}', flush=True)

    t0 = time.time()
    bank_crops = [c for _, _, c in collect(normal, args.image_dir, tuple(args.input_size), {'solar_panel'})]
    feats = patch_features(enc, bank_crops)
    feats = feats.reshape(-1, feats.shape[-1])
    print(f'bank patches before coreset: {len(feats)} ({time.time()-t0:.0f}s)', flush=True)
    bank = coreset(feats, args.bank_size)
    print(f'bank after coreset: {len(bank)}', flush=True)

    cand = read(args.candidates)
    fids, idxs, scores = box_scores(enc, bank, cand, args.image_dir, tuple(args.input_size), args.agg_q)
    (args.out / 'applied').mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.out / 'applied/scores.npz', scores=scores, file_ids=fids, indices=idxs)
    (args.out / 'candidates_valid.json').write_text(json.dumps(cand))
    print('DONE', len(scores), flush=True)


if __name__ == '__main__':
    main()
