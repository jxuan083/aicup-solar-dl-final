"""Inpainting DDPM for synthetic defect generation (H100 only), rules-safe.

Trains a pixel-space conditional DDPM FROM SCRATCH (no external weights) on the
competition's own module crops: given a module with its defect region masked out,
the model learns to generate the defect inside the mask while keeping the real panel
background. At generation it fills a sampled defect mask on a normal panel, producing
a novel coherent defect (not a paste seam — the failure mode of copy_paste). Output
is a bank of synthetic defect crops (.npy) consumed by lora_finetune --synth-bank.

Uses diffusers UNet2DModel + DDPMScheduler, random init. Input channels:
[noisy_image(3), mask(1), masked_context(3)] -> predicts the image noise(3).
"""
import argparse
import sys
import time
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from defect_linear_probe import read, rectify, validate_split
from crack_augment import defect_residual


def crop_of(image, points, size):
    return rectify(image, np.asarray(points, np.float32), size=size)[:, :, ::-1].transpose(2, 0, 1)  # CHW RGB


def collect(objects_by_image, image_dir, size, want):
    crops = []
    for f in sorted(objects_by_image):
        img = cv2.imread(str(image_dir / f'{f}.jpg'))
        if img is None:
            continue
        for o in objects_by_image[f]:
            if o['label'] in want:
                crops.append(crop_of(img, np.asarray(o['points'], np.float32), size))
    return crops


def binmask(defect_chw, modality):
    a = defect_residual(defect_chw, modality)            # [H,W] 0..1
    return (a > 0.10).astype(np.float32)[None]           # [1,H,W]


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--modality', default='IR')
    ap.add_argument('--train-dir', type=Path, required=True)
    ap.add_argument('--split', type=Path, help='LGO split: train DDPM on this fold train ids only (so synth stays in-fold)')
    ap.add_argument('--out', type=Path, required=True)
    ap.add_argument('--size', type=int, default=128)
    ap.add_argument('--steps', type=int, default=4000)
    ap.add_argument('--batch-size', type=int, default=32)
    ap.add_argument('--lr', type=float, default=2e-4)
    ap.add_argument('--timesteps', type=int, default=1000)
    ap.add_argument('--n-generate', type=int, default=2000)
    ap.add_argument('--seed', type=int, default=0)
    args = ap.parse_args()
    import torch
    from diffusers import UNet2DModel, DDPMScheduler
    torch.manual_seed(args.seed); rng = np.random.default_rng(args.seed)
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA required')
    args.out.mkdir(parents=True, exist_ok=True)
    S = args.size; defect = {'EO': 'crack', 'IR': 'hotspot'}[args.modality]
    source = args.train_dir / args.modality

    ids = sorted(p.stem for p in (source / 'label').glob('*.json'))
    if args.split:
        tr, _ = validate_split(read(args.split)); ids = [i for i in ids if i in set(tr)]
    objs = {f: read(source / 'label' / f'{f}.json')['shapes'] for f in ids}
    defect_crops = collect(objs, source / 'image', (S, S), {defect})
    normal_crops = collect(objs, source / 'image', (S, S), {'solar_panel'})
    print(f'{defect} crops {len(defect_crops)}  normal {len(normal_crops)}', flush=True)
    masks = [binmask(c, args.modality) for c in defect_crops]

    def to_t(chw_list):  # uint8 CHW -> [-1,1] float
        return torch.from_numpy(np.stack(chw_list)).float().div_(127.5).sub_(1.0)

    model = UNet2DModel(
        sample_size=S, in_channels=7, out_channels=3, layers_per_block=2,
        block_out_channels=(64, 128, 256, 256),
        down_block_types=('DownBlock2D', 'DownBlock2D', 'AttnDownBlock2D', 'DownBlock2D'),
        up_block_types=('UpBlock2D', 'AttnUpBlock2D', 'UpBlock2D', 'UpBlock2D')).cuda()
    sched = DDPMScheduler(num_train_timesteps=args.timesteps)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr)
    nd = len(defect_crops); t0 = time.time()
    model.train()
    for step in range(args.steps):
        bi = rng.integers(nd, size=args.batch_size)
        x0 = to_t([defect_crops[i] for i in bi]).cuda()              # [-1,1]
        m = torch.from_numpy(np.stack([masks[i] for i in bi])).float().cuda()  # [B,1,H,W] 0/1
        ctx = x0 * (1 - m)                                            # masked context (defect removed)
        noise = torch.randn_like(x0)
        t = torch.randint(0, args.timesteps, (len(x0),), device='cuda').long()
        xt = sched.add_noise(x0, noise, t)
        inp = torch.cat([xt, m, ctx], dim=1)                          # 7ch
        pred = model(inp, t).sample
        loss = torch.nn.functional.mse_loss(pred, noise)
        opt.zero_grad(set_to_none=True); loss.backward(); opt.step()
        if step % 500 == 0 or step == args.steps - 1:
            print(f'step {step} loss {float(loss):.4f} ({time.time()-t0:.0f}s)', flush=True)

    # Generate: normal panel + a sampled real defect mask -> fill defect in mask.
    model.eval(); sched.set_timesteps(args.timesteps)
    bank = []
    bs = args.batch_size
    with torch.inference_mode():
        for start in range(0, args.n_generate, bs):
            n = min(bs, args.n_generate - start)
            ni = rng.integers(len(normal_crops), size=n); mi = rng.integers(nd, size=n)
            base = to_t([normal_crops[i] for i in ni]).cuda()
            m = torch.from_numpy(np.stack([masks[i] for i in mi])).float().cuda()
            ctx = base * (1 - m)
            x = torch.randn_like(base)
            for t in sched.timesteps:
                inp = torch.cat([x, m, ctx], dim=1)
                pred = model(inp, t).sample
                x = sched.step(pred, t, x).prev_sample
            out = ctx + x * m                                        # keep real bg, generated defect in mask
            out = ((out.clamp(-1, 1) + 1) * 127.5).round().byte().cpu().numpy()
            bank.append(out)
            print(f'generated {start+n}/{args.n_generate} ({time.time()-t0:.0f}s)', flush=True)
    bank = np.concatenate(bank)  # [N,3,S,S] uint8
    np.save(args.out / 'synth_bank.npy', bank)
    print('DONE', len(bank), flush=True)


if __name__ == '__main__':
    main()
