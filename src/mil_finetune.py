"""Attention-MIL defect classifier: whole-module + high-res tiles (H100 only).

Each module (candidate box) is rectified at high resolution, then split into a
global view + a grid of tiles. The backbone (LoRA or full fine-tune) encodes every
view; an attention-MIL head (Ilse et al. 2018) pools the views into one module
score — so a positive module need not have every tile be positive (thin cracks /
small hotspots live in one tile). Trains on module-level labels only.

LGO mode: train on fold train ids, apply to fold val candidates (validatable).
Deploy mode: train on ALL train ids, apply to the test quad candidates.
Output: runner-compatible applied/scores.npz, scored off-box by score_combo.py.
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
from defect_linear_probe import read, rectify, validate_split, validate_candidates
from crack_augment import geo_photo_aug
from lora_finetune import LoraClassifier  # reuse backbone + LoRA/full loading + _pool


def module_views(image, points, tile_grid, input_size, hires):
    """Return (1 + gh*gw) CHW RGB uint8 views of one module: global + high-res tiles."""
    hi = rectify(image, np.asarray(points, np.float32), size=hires)  # HWC BGR at hires
    w, h = input_size
    views = [cv2.resize(hi, (w, h))[:, :, ::-1].transpose(2, 0, 1)]  # global
    gh, gw = tile_grid
    H, W = hi.shape[:2]
    for i in range(gh):
        for j in range(gw):
            tile = hi[i * H // gh:(i + 1) * H // gh, j * W // gw:(j + 1) * W // gw]
            views.append(cv2.resize(tile, (w, h))[:, :, ::-1].transpose(2, 0, 1))
    return views  # list of CHW uint8, length K=1+gh*gw


def collect_modules(objects_by_image, image_dir, tile_grid, input_size, hires, want):
    """Return list of (K-views, key) per selected module. key=(stem,obj_index)."""
    mods, keys = [], []
    for f in sorted(objects_by_image):
        img = cv2.imread(str(image_dir / f'{f}.jpg'))
        if img is None:
            raise FileNotFoundError(image_dir / f'{f}.jpg')
        for i, o in enumerate(objects_by_image[f]):
            if want is None or o['label'] in want:
                mods.append(module_views(img, o['points'], tile_grid, input_size, hires))
                keys.append((f, i))
    return mods, keys


class AttnMIL:
    """Attention pooling over a module's views -> one logit. Gated attention (Ilse 2018)."""

    def __init__(self, dim, hidden, torch):
        self.U = torch.nn.Linear(dim, hidden).cuda()
        self.V = torch.nn.Linear(dim, hidden).cuda()
        self.w = torch.nn.Linear(hidden, 1).cuda()
        self.cls = torch.nn.Linear(dim, 1).cuda()
        self.torch = torch

    def params(self):
        return list(self.U.parameters()) + list(self.V.parameters()) + list(self.w.parameters()) + list(self.cls.parameters())

    def forward(self, feats, k):
        """feats: [B*K, dim] pooled view features; k=K. Returns [B] logits."""
        torch = self.torch
        H = feats.view(-1, k, feats.shape[1])  # [B,K,dim]
        gate = torch.tanh(self.V(H)) * torch.sigmoid(self.U(H))  # gated
        a = torch.softmax(self.w(gate).squeeze(-1), dim=1)  # [B,K]
        z = (a.unsqueeze(-1) * H).sum(1)  # [B,dim]
        return self.cls(z).squeeze(1)  # [B]

    def train(self):
        for m in (self.U, self.V, self.w, self.cls): m.train()

    def eval(self):
        for m in (self.U, self.V, self.w, self.cls): m.eval()


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--modality', default='IR')
    ap.add_argument('--backbone', default='c-radio-v4-h', choices=list(BACKBONES))
    ap.add_argument('--train-dir', type=Path, required=True)
    ap.add_argument('--out', type=Path, required=True)
    ap.add_argument('--candidates', type=Path, help='LGO fold val candidates')
    ap.add_argument('--split', type=Path, help='LGO fold split')
    ap.add_argument('--deploy', type=int, default=0)
    ap.add_argument('--quad', type=Path, help='deploy: test quad candidates')
    ap.add_argument('--image-dir', type=Path, help='deploy: test image dir')
    ap.add_argument('--input-size', default='224x384')
    ap.add_argument('--hires', default='448x768', help='module rectify resolution before tiling')
    ap.add_argument('--tile-grid', default='2x2', help='GHxGW high-res tiles per module')
    ap.add_argument('--attn-hidden', type=int, default=256)
    ap.add_argument('--full', type=int, default=1)
    ap.add_argument('--lora-r', type=int, default=16)
    ap.add_argument('--lora-alpha', type=int, default=32)
    ap.add_argument('--lr', type=float, default=1e-5)
    ap.add_argument('--epochs', type=int, default=8)
    ap.add_argument('--steps-per-epoch', type=int, default=120)
    ap.add_argument('--modules-per-batch', type=int, default=8)
    ap.add_argument('--positive-sampling', type=float, default=0.5)
    ap.add_argument('--augment', type=int, default=1)
    ap.add_argument('--seed', type=int, default=0)
    args = ap.parse_args()
    import torch
    w, h = map(int, args.input_size.lower().split('x')); input_size = (w, h)
    hw, hh = map(int, args.hires.lower().split('x')); hires = (hw, hh)
    gh, gw = map(int, args.tile_grid.lower().split('x')); grid = (gh, gw)
    K = 1 + gh * gw
    defect = {'EO': 'crack', 'IR': 'hotspot'}[args.modality]
    rng = np.random.default_rng(args.seed); torch.manual_seed(args.seed)
    args.out.mkdir(parents=True, exist_ok=True)

    source = args.train_dir / args.modality
    if args.deploy:
        train_ids = sorted(p.stem for p in (source / 'label').glob('*.json')); val_ids = None
    else:
        split = read(args.split); train_ids, val_ids = validate_split(split)
    train_objects = {f: read(source / 'label' / f'{f}.json')['shapes'] for f in train_ids}

    pos, _ = collect_modules(train_objects, source / 'image', grid, input_size, hires, {defect})
    neg, _ = collect_modules(train_objects, source / 'image', grid, input_size, hires, {'solar_panel'})
    print(f'{defect} pos modules {len(pos)}  panel neg {len(neg)}  K={K}', flush=True)
    if not pos:
        raise RuntimeError(f'no {defect} positives')

    clf = LoraClassifier(args.backbone, input_size, args.lora_r, args.lora_alpha, 0.05, full=bool(args.full))
    with torch.autocast('cuda', dtype=torch.bfloat16):
        dim = clf._pool(torch.from_numpy(np.stack(pos[0][:1])).cuda().float().div_(255)).shape[1]
    mil = AttnMIL(dim, args.attn_hidden, torch)
    params = [p for p in clf.model.parameters() if p.requires_grad] + mil.params()
    opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=1e-4)
    bce = torch.nn.BCEWithLogitsLoss()
    npos = max(1, int(round(args.modules_per_batch * args.positive_sampling)))
    nneg = args.modules_per_batch - npos

    clf.model.train(); mil.train()
    t0 = time.time()
    for epoch in range(args.epochs):
        run = 0.0
        for _ in range(args.steps_per_epoch):
            pi = rng.integers(len(pos), size=npos); ni = rng.integers(len(neg), size=nneg)
            mods = [pos[i] for i in pi] + [neg[i] for i in ni]
            flat = [v for m in mods for v in m]  # B*K crops
            if args.augment:
                flat = [geo_photo_aug(c, rng) for c in flat]
            x = torch.from_numpy(np.stack(flat)).cuda().float().div_(255)
            y = torch.tensor([1.0] * npos + [0.0] * nneg, device='cuda')
            with torch.autocast('cuda', dtype=torch.bfloat16):
                feats = clf._pool(x)
                logits = mil.forward(feats, K)
                loss = bce(logits.float(), y)
            opt.zero_grad(set_to_none=True); loss.backward(); opt.step()
            run += float(loss)
        print(f'epoch {epoch} loss {run/args.steps_per_epoch:.4f} ({time.time()-t0:.0f}s)', flush=True)

    # Free training crops before building the (large) candidate view set to cap peak RAM.
    import gc
    del pos, neg; gc.collect()

    # Apply.
    if args.deploy:
        raw = read(args.quad); candidates = {Path(k).stem: v for k, v in raw.items()}; image_dir = args.image_dir
    else:
        raw = read(args.candidates); validate_candidates(raw, val_ids, args.modality)
        candidates = {Path(k).stem: v for k, v in raw.items()}; image_dir = source / 'image'
    vmods, vkeys = collect_modules(candidates, image_dir, grid, input_size, hires, None)
    clf.model.eval(); mil.eval()
    scores = np.empty(len(vmods), dtype=np.float32)
    bs = args.modules_per_batch
    with torch.inference_mode(), torch.autocast('cuda', dtype=torch.bfloat16):
        for s in range(0, len(vmods), bs):
            batch = vmods[s:s + bs]
            flat = [v for m in batch for v in m]
            x = torch.from_numpy(np.stack(flat)).cuda().float().div_(255)
            logits = mil.forward(clf._pool(x), K)
            scores[s:s + len(batch)] = torch.sigmoid(logits.float()).cpu().numpy()
    file_ids = np.asarray([f for f, _ in vkeys]); indices = np.asarray([i for _, i in vkeys], dtype=np.int64)
    (args.out / 'applied').mkdir(exist_ok=True)
    np.savez_compressed(args.out / 'applied/scores.npz', scores=scores, file_ids=file_ids, indices=indices)
    (args.out / 'candidates_valid.json').write_text(json.dumps(candidates))
    print('DONE', len(scores), flush=True)


if __name__ == '__main__':
    main()
