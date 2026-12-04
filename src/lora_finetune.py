"""LoRA fine-tune a VFM backbone end-to-end for defect ranking (H100 only).

The frozen linear-probe plateaus because the backbone never adapts to the defect
task. This trains LoRA adapters on the backbone + a linear head on the pooled
(summary + patch-mean + patch-max) features, over the real train GT modules
(positives = defect, negatives = solar_panel), then applies the trained model to
the fold's validation candidates. Output is a runner-compatible applied/scores.npz
scored off-box by scripts/score_combo.py. No validation GT informs training.

Default backbone is DINOv3-L (a standard transformers ViT, so peft target_modules
"all-linear" attaches cleanly); C-RADIO uses trust_remote_code and is not peft-safe.
"""
import argparse
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from vfm_panel_probe import BACKBONES, feature_config, require_cuda
from defect_linear_probe import read, rectify, validate_split, validate_candidates
from crack_augment import geo_photo_aug, real_paste, scale_polygon
from ir_contrast import normalise, normalise_by_distance
from eo_texture import enhance
from shapely.geometry import Polygon


def poly_of(points):
    p = Polygon([tuple(x) for x in points])
    return p if p.is_valid else p.buffer(0)


def crop_of(image, points, size, gray=False):
    out = rectify(image, points, size=size)[:, :, ::-1].transpose(2, 0, 1)  # CHW RGB uint8
    if gray:
        # Collapse to luminance, replicated to 3 channels. The test set renders 200 of its
        # 696 IR frames through an INFERNO colormap while train has none, so colour carries
        # no defect signal across the gap -- only a shortcut the backbone can latch onto.
        lum = (0.299 * out[0] + 0.587 * out[1] + 0.114 * out[2]).astype(out.dtype)
        out = np.repeat(lum[None], 3, axis=0)
    return out


PANEL_INPUT = None  # "channel:lo:hi:gamma" from --panel-input, overrides the numbered modes


def panel_custom(crop, spec):
    """--panel-input sweep: channel L (lightness), min (white channel), R, G, B or wsat
    (min - (max - min): bright AND unsaturated, i.e. white), stretched lo-hi percentile within
    the panel, then gamma."""
    ch, lo_p, hi_p, gamma = spec.split(":"); lo_p, hi_p, gamma = float(lo_p), float(hi_p), float(gamma)
    c = crop.astype(np.float32)
    v = {"L": 0.299 * c[0] + 0.587 * c[1] + 0.114 * c[2], "min": c.min(0), "R": c[0], "G": c[1], "B": c[2],
         "wsat": c.min(0) - (c.max(0) - c.min(0))}[ch]
    lo, hi = np.percentile(v, [lo_p, hi_p])
    u = np.clip((v - lo) / max(hi - lo, 1.0), 0, 1) ** gamma
    return np.repeat((u * 255).astype(np.uint8)[None], 3, axis=0)


def panel_stretch(crop, mode=2):
    """Per-panel crack inputs (CHW uint8 RGB -> 3-channel gray).
    2: lightness stretched over 0-255 within this panel (1st-99.9th percentile);
    3: 'white channel' min(R,G,B) -- blue cells go dark, only white specks (and the white grid)
       stay bright -- then the same per-panel stretch;
    4: white channel without any stretch;
    5: lightness stretch with a softer 99.5th-percentile top, so the grid is amplified less."""
    if PANEL_INPUT:
        return panel_custom(crop, PANEL_INPUT)
    if mode in (3, 4):
        v = crop.min(axis=0).astype(np.float32)
    else:
        v = (0.299 * crop[0] + 0.587 * crop[1] + 0.114 * crop[2]).astype(np.float32)
    if mode != 4:
        lo, hi = np.percentile(v, [1.0, 99.5 if mode == 5 else 99.9])
        v = (v - lo) / max(hi - lo, 1.0) * 255.0
    out = np.clip(v, 0, 255).astype(np.uint8)
    return np.repeat(out[None], 3, axis=0)


WIDE_PANEL_PX = 85  # median short side of a test EO panel in wide frames (>30 panels)


def far_factor(objects):
    """How much smaller this frame would have to be for its panels to look wide-range."""
    sides = [min(cv2.minAreaRect(np.asarray(o['points'], np.float32))[1]) for o in objects]
    return float(np.median(sides)) / WIDE_PANEL_PX if sides else 1.0


def degrade_to_far(img, objects, target=WIDE_PANEL_PX):
    """Shrink the frame until its panels are wide-range sized, then scale back up: the
    coordinates are unchanged, the detail is what a wide-range camera would have recorded.
    Train has 264 wide EO frames and no wide crack, so this is the only way to show the
    model a crack at wide-range resolution."""
    f = far_factor(objects) * WIDE_PANEL_PX / target
    if f < 1.3:
        return img, False
    h, w = img.shape[:2]
    small = cv2.resize(img, (max(1, round(w / f)), max(1, round(h / f))), interpolation=cv2.INTER_AREA)
    return cv2.resize(small, (w, h), interpolation=cv2.INTER_LINEAR), True


def collect(objects_by_image, image_dir, size, want, gray=False, contrast=False, texture=False, far=False):
    crops, keys = [], []
    for f in sorted(objects_by_image):
        img = cv2.imread(str(image_dir / f'{f}.jpg'))
        if img is None:
            raise FileNotFoundError(image_dir / f'{f}.jpg')
        if far:
            target = far[1] if isinstance(far, tuple) else WIDE_PANEL_PX
            img, changed = degrade_to_far(img, objects_by_image[f], target)
            if not changed and (far == 'only' or isinstance(far, tuple)):
                continue
        if contrast == 2:
            img = normalise_by_distance(img, len(objects_by_image[f]))
        elif contrast:
            # Per-frame stretch (INFERNO undone first): makes a mid-range stripe as visible
            # as a close-up hot block and puts every camera distance on one scale.
            img = normalise(img)
        if texture == 1:
            # EO counterpart: CLAHE + high-pass so small white crack marks survive the crop.
            img = enhance(img)
        for i, o in enumerate(objects_by_image[f]):
            if want is None or o['label'] in want:
                c = crop_of(img, np.asarray(o['points'], np.float32), size, gray)
                crops.append(panel_stretch(c, texture) if texture and texture >= 2 else c)
                keys.append((f, i, o))
    return crops, keys


def collect_expanded(objects_by_image, source, size, defect, args, rng):
    """Positives and negatives reframed on a larger box around the same spot.

    Both classes have to grow together. Expanded defect polygons alone would teach the
    ranker that a wide box is a defect, and on test 6.9% of candidates are wide -- that
    would flood the submission. The negatives are wide boxes drawn around panels that hold
    no defect, so the only thing separating the two classes is still the defect itself.
    """
    pos, neg = [], []
    for f in sorted(objects_by_image):
        img = cv2.imread(str(source / 'image' / f'{f}.jpg'))
        if img is None:
            raise FileNotFoundError(source / 'image' / f'{f}.jpg')
        h, w = img.shape[:2]
        shapes = objects_by_image[f]
        defects = [o for o in shapes if o['label'] == defect]
        panels = [o for o in shapes if o['label'] == 'solar_panel']
        defect_polys = [poly_of(o['points']) for o in defects]
        for o in defects:
            for _ in range(args.expand):
                k = rng.uniform(args.expand_min, args.expand_max)
                pts = scale_polygon(o['points'], k, w, h)
                pos.append(crop_of(img, pts, size, args.gray))
        # One wide negative per wide positive keeps the batch sampler's ratio meaningful.
        # Counted per image: comparing the running total against a per-image target starves
        # every image after the first.
        wanted = len(defects) * args.expand
        made, tries = 0, 0
        while made < wanted and tries < wanted * 30 and panels:
            tries += 1
            o = panels[rng.integers(len(panels))]
            k = rng.uniform(args.expand_min, args.expand_max)
            pts = scale_polygon(o['points'], k, w, h)
            q = poly_of(pts)
            if q.area <= 0 or any(q.intersects(d) for d in defect_polys):
                continue  # a wide box containing a defect is not a negative
            neg.append(crop_of(img, pts, size, args.gray))
            made += 1
    return pos, neg


class LoraClassifier:
    """DINOv3/C-RADIO backbone with LoRA adapters + a linear defect head on pooled features."""

    def __init__(self, backbone, size, lora_r, lora_alpha, lora_dropout, full=False):
        import torch
        from transformers import AutoModel
        require_cuda()
        cfg = BACKBONES[backbone]
        self.backbone, self.size, self.full = backbone, size, full
        self.is_cradio = backbone == 'c-radio-v4-h'
        self.count = (size[0] // 16) * (size[1] // 16)
        base = AutoModel.from_pretrained(cfg['id'], revision=cfg['revision'],
                                         trust_remote_code=self.is_cradio, torch_dtype=torch.bfloat16)
        if full:
            for p in base.parameters():
                p.requires_grad_(True)
            self.model = base.cuda()  # full-parameter fine-tune (no adapters)
        else:
            from peft import LoraConfig, get_peft_model
            lc = LoraConfig(r=lora_r, lora_alpha=lora_alpha, lora_dropout=lora_dropout,
                            target_modules='all-linear', bias='none')
            self.model = get_peft_model(base, lc).cuda()
        if not self.is_cradio:
            self.registers = int(getattr(base.config, 'num_register_tokens', 0))
            hidden = int(base.config.hidden_size)
        else:
            hidden = None  # inferred on first forward
        self.hidden = hidden
        self.head = None  # built lazily once pooled dim is known
        self._torch = torch

    def _pool(self, x01):
        """x01: [B,3,H,W] float in 0..1 on cuda. Returns pooled [B, 3*hidden]."""
        torch = self._torch
        if self.is_cradio:
            summary, patches = self.model(x01.to(torch.bfloat16))
        else:
            mean = x01.new_tensor([.485, .456, .406])[None, :, None, None]
            std = x01.new_tensor([.229, .224, .225])[None, :, None, None]
            out = self.model(pixel_values=((x01 - mean) / std).to(torch.bfloat16))
            hidden = out.last_hidden_state
            summary, patches = hidden[:, 0], hidden[:, 1 + self.registers:]
        summary, patches = summary.float(), patches.float()
        return torch.cat([summary, patches.mean(1), patches.amax(1)], dim=1)

    def build_head(self, pooled_dim):
        torch = self._torch
        self.head = torch.nn.Linear(pooled_dim, 1).cuda()

    def forward_logits(self, crops_uint8):
        torch = self._torch
        x = torch.from_numpy(np.stack(crops_uint8)).cuda().float().div_(255)
        pooled = self._pool(x)
        if self.head is None:
            self.build_head(pooled.shape[1])
        return self.head(pooled).squeeze(1)

    def trainable_parameters(self):
        return [p for p in self.model.parameters() if p.requires_grad] + list(self.head.parameters())

    def save(self, directory, recipe):
        """Persist enough to rebuild this exact scorer: backbone identity, weights, head.

        LoRA keeps only the adapters (a few MB); a full fine-tune has to keep the
        whole backbone. Either way the head is saved separately, because it is
        built lazily and lives outside `self.model`.
        """
        torch = self._torch
        directory.mkdir(parents=True, exist_ok=True)
        identity = {'backbone': self.backbone, 'size': list(self.size),
                    'is_cradio': self.is_cradio, 'pooled_dim': int(self.head.in_features)}
        # Branch on how the model was built, not on save_pretrained: a trust_remote_code
        # backbone (C-RADIO) carries that method even when it was fine-tuned whole.
        identity['kind'] = 'full' if self.full else 'lora'
        if self.full:
            torch.save(self.model.state_dict(), directory/'backbone.pt')
        else:
            self.model.save_pretrained(directory/'adapter')
        torch.save({'state_dict': self.head.state_dict(), 'identity': identity, 'recipe': recipe},
                   directory/'head.pt')
        (directory/'identity.json').write_text(json.dumps(identity, indent=2))
        print('saved weights ->', directory, identity['kind'], flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--modality', default='IR')
    ap.add_argument('--backbone', default='dinov3-l', choices=list(BACKBONES))
    ap.add_argument('--candidates', type=Path, help='fold val candidates (LGO mode)')
    ap.add_argument('--split', type=Path, help='fold split (LGO mode)')
    ap.add_argument('--train-dir', type=Path, required=True)
    ap.add_argument('--apply-image-dir', type=Path,
                    help='LGO: score the candidates against these images instead of the train images, '
                         'which is how a domain shift (e.g. colormapped frames) gets measured with labels')
    ap.add_argument('--expand', type=int, default=0,
                    help='extra reframed crops per defect GT (and as many wide negatives); '
                         '0 = off. Targets the large-annotation regime the val split lacks')
    ap.add_argument('--expand-min', type=float, default=1.5)
    ap.add_argument('--expand-max', type=float, default=6.0)
    ap.add_argument('--far-sim', type=int, default=0,
                    help='1 = also train on close/mid frames shrunk to wide-range resolution')
    ap.add_argument('--far-copies', type=int, default=1)
    ap.add_argument('--also-far-val', type=int, default=0,
                    help='1 = additionally score the val candidates on far-degraded frames (applied/scores_far.npz)')
    ap.add_argument('--eo-texture', type=int, default=0,
                    help='1 = CLAHE + unsharp texture enhancement of EO frames (src/eo_texture.py); 2-5 = per-panel inputs, see panel_stretch')
    ap.add_argument('--panel-input', default=None,
                    help='with --eo-texture 2: "channel:lo:hi:gamma" per-panel input, see panel_custom')
    ap.add_argument('--ir-contrast', type=int, default=0,
                    help='1 = per-frame contrast stretch (INFERNO inverted first); 2 = distance-aware: gamma-2 stretch on close/mid frames, wide frames raw')
    ap.add_argument('--gray', type=int, default=0,
                    help='1 = collapse every crop to luminance, train and apply alike')
    ap.add_argument('--out', type=Path, required=True)
    ap.add_argument('--deploy', type=int, default=0, help='1=train on ALL train ids, apply to --quad test candidates')
    ap.add_argument('--quad', type=Path, help='deploy: test quad candidates json (stem->[{points}])')
    ap.add_argument('--image-dir', type=Path, help='deploy: test image dir for --quad crops')
    ap.add_argument('--input-size', default='224x384')
    ap.add_argument('--lora-r', type=int, default=16)
    ap.add_argument('--lora-alpha', type=int, default=32)
    ap.add_argument('--lora-dropout', type=float, default=0.05)
    ap.add_argument('--full', type=int, default=0, help='1=full-parameter fine-tune (no LoRA); use a small --lr')
    ap.add_argument('--lr', type=float, default=2e-4)
    ap.add_argument('--epochs', type=int, default=10)
    ap.add_argument('--steps-per-epoch', type=int, default=120)
    ap.add_argument('--batch-size', type=int, default=32)
    ap.add_argument('--positive-sampling', type=float, default=0.5)
    ap.add_argument('--augment', type=int, default=1, help='1=random geo/photometric aug on train crops')
    ap.add_argument('--synth-paste', type=int, default=0, help='N real-module Poisson-blend synthetic positives to add')
    ap.add_argument('--synth-bank', type=Path, help='synth_bank.npy of diffusion-generated defect crops to add as positives')
    ap.add_argument('--extra-bank', type=Path, nargs='+',
                    help='npz of outside panel crops: pos/neg arrays [N,H,W] uint8 (e.g. InfraredSolarModules)')
    ap.add_argument('--extra-share', type=float, default=0.5,
                    help='share of positive slots per batch drawn from --extra-bank; as many negative slots '
                         'come from its negatives, so the outside source itself carries no label signal')
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--pseudo-positives', type=Path,
                    help='Self-training positives: JSON {image key: [{points: quad}]} from pseudo_label.py')
    ap.add_argument('--pseudo-image-dir', type=Path, help='Image directory the pseudo-positive keys live in')
    ap.add_argument('--save-weights', type=int, default=1,
                    help='1=persist the trained adapters/weights + head so the model can be reused')
    args = ap.parse_args()
    global PANEL_INPUT
    PANEL_INPUT = args.panel_input
    import torch
    w, h = map(int, args.input_size.lower().split('x')); size = (w, h)
    defect = {'EO': 'crack', 'IR': 'hotspot'}[args.modality]
    rng = np.random.default_rng(args.seed)
    torch.manual_seed(args.seed)
    args.out.mkdir(parents=True, exist_ok=True)

    source = args.train_dir / args.modality
    if args.deploy:
        train_ids = sorted(p.stem for p in (source / 'label').glob('*.json'))  # all train GT
        val_ids = None
    else:
        split = read(args.split); train_ids, val_ids = validate_split(split)
    train_objects = {f: read(source / 'label' / f'{f}.json')['shapes'] for f in train_ids}

    # Positives = defect modules, negatives = solar_panel modules (the ranking task).
    pos_crops, _ = collect(train_objects, source / 'image', size, {defect}, args.gray, args.ir_contrast, args.eo_texture)
    neg_crops, _ = collect(train_objects, source / 'image', size, {'solar_panel'}, args.gray, args.ir_contrast, args.eo_texture)
    print(f'{defect} positives {len(pos_crops)}  panel negatives {len(neg_crops)}', flush=True)
    if not pos_crops:
        raise RuntimeError(f'no {defect} positives in this split')
    if args.far_sim:
        # --far-copies > 1: each copy shrinks to a different panel size drawn from 60-110 px,
        # the spread of wide-range test panels, so the model sees more than one resolution.
        targets = [WIDE_PANEL_PX] if args.far_copies <= 1 else list(rng.uniform(60, 110, args.far_copies))
        for t in targets:
            far_pos, _ = collect(train_objects, source / 'image', size, {defect}, args.gray, args.ir_contrast, args.eo_texture, far=('only', float(t)))
            far_neg, _ = collect(train_objects, source / 'image', size, {'solar_panel'}, args.gray, args.ir_contrast, args.eo_texture, far=('only', float(t)))
            keep = rng.choice(len(far_neg), size=min(len(far_neg), len(far_neg) // 2), replace=False)
            pos_crops += far_pos
            neg_crops += [far_neg[i] for i in keep]
            print(f'far-range simulation @{t:.0f}px: +{len(far_pos)} positives +{len(keep)} negatives', flush=True)
    if args.expand > 0:
        wide_pos, wide_neg = collect_expanded(train_objects, source, size, defect, args, rng)
        pos_crops += wide_pos
        neg_crops += wide_neg
        print(f'expanded framing: +{len(wide_pos)} positives +{len(wide_neg)} negatives '
              f'(factors {args.expand_min}-{args.expand_max}x)', flush=True)
    if args.synth_paste > 0:
        synth = []
        for _ in range(args.synth_paste):
            n = neg_crops[rng.integers(len(neg_crops))]; d = pos_crops[rng.integers(len(pos_crops))]
            synth.append(real_paste(n, d, args.modality, rng))
        pos_crops = pos_crops + synth
        print(f'added {len(synth)} real-paste synthetic positives -> {len(pos_crops)} total', flush=True)
    if args.synth_bank and args.synth_bank.exists():
        bank = np.load(args.synth_bank)  # [N,3,S,S] uint8
        w0, h0 = size
        resized = [cv2.resize(c.transpose(1, 2, 0), (w0, h0)).transpose(2, 0, 1) for c in bank]
        pos_crops = pos_crops + resized
        print(f'added {len(resized)} diffusion synthetic positives -> {len(pos_crops)} total', flush=True)

    extra_pos, extra_neg = [], []
    if args.extra_bank:
        # Outside data stays in its own pools: drawing it at a fixed share keeps the
        # competition panels at least half of every batch however large the outside set is.
        w0, h0 = size
        def lift(a):
            return [np.repeat(cv2.resize(x, (w0, h0), interpolation=cv2.INTER_LINEAR)[None], 3, axis=0) for x in a]
        for bank in args.extra_bank:  # several sources are pooled; each keeps its own crop size until lifted
            eb = np.load(bank)
            extra_pos += lift(eb['pos']); extra_neg += lift(eb['neg'])
        print(f'extra bank {", ".join(b.name for b in args.extra_bank)}: {len(extra_pos)} positives {len(extra_neg)} negatives '
              f'at share {args.extra_share}', flush=True)

    if bool(args.pseudo_positives) != bool(args.pseudo_image_dir):
        ap.error('Pseudo-labelling needs both --pseudo-positives and --pseudo-image-dir')
    n_pseudo = 0
    if args.pseudo_positives:
        # Unlabelled-image positives chosen by an earlier model at a calibrated precision.
        # They are training signal only: no held-out label is read, here or upstream.
        pseudo = {Path(k).stem: v for k, v in read(args.pseudo_positives).items() if v}
        pseudo_crops, pseudo_keys = collect(pseudo, args.pseudo_image_dir, size, None, args.gray)
        pos_crops = pos_crops + pseudo_crops
        n_pseudo = len(pseudo_crops)
        print(f'added {n_pseudo} pseudo positives from {len(pseudo)} images -> {len(pos_crops)} total', flush=True)

    clf = LoraClassifier(args.backbone, size, args.lora_r, args.lora_alpha, args.lora_dropout, full=bool(args.full))
    # Build head once (infer pooled dim from a single forward).
    with torch.autocast('cuda', dtype=torch.bfloat16):
        clf.forward_logits(pos_crops[:1])
    opt = torch.optim.AdamW(clf.trainable_parameters(), lr=args.lr, weight_decay=1e-4)
    bce = torch.nn.BCEWithLogitsLoss()
    npos = max(1, int(round(args.batch_size * args.positive_sampling)))
    nneg = args.batch_size - npos

    clf.model.train(); clf.head.train()
    t0 = time.time()
    for epoch in range(args.epochs):
        running = 0.0
        for _ in range(args.steps_per_epoch):
            ne = min(int(rng.binomial(npos, args.extra_share)), nneg) if extra_pos else 0
            pi = rng.integers(len(pos_crops), size=npos - ne)
            ni = rng.integers(len(neg_crops), size=nneg - ne)
            batch = ([pos_crops[i] for i in pi] + [extra_pos[i] for i in rng.integers(len(extra_pos), size=ne)]
                     + [neg_crops[i] for i in ni] + [extra_neg[i] for i in rng.integers(len(extra_neg), size=ne)])
            if args.augment:
                batch = [geo_photo_aug(c, rng) for c in batch]
            y = torch.tensor([1.0] * npos + [0.0] * nneg, device='cuda')
            with torch.autocast('cuda', dtype=torch.bfloat16):
                logits = clf.forward_logits(batch)
                loss = bce(logits.float(), y)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            running += float(loss)
        print(f'epoch {epoch} loss {running/args.steps_per_epoch:.4f} ({time.time()-t0:.0f}s)', flush=True)

    # Save before applying, so a failure during inference cannot lose the training run.
    if args.save_weights:
        recipe = {k: (str(v) if isinstance(v, Path) else v) for k, v in vars(args).items()}
        clf.save(args.out/'weights', recipe | {'modality': args.modality, 'defect': defect,
                                                   'positives': len(pos_crops), 'negatives': len(neg_crops),
                                        'pseudo_positives': n_pseudo,
                                                   'train_seconds': round(time.time()-t0)})

    # Apply to candidates. LGO: fold val candidates on train images. Deploy: test quad on test images.
    if args.deploy:
        raw = read(args.quad)
        candidates = {Path(k).stem: v for k, v in raw.items()}
        image_dir = args.image_dir
    else:
        raw = read(args.candidates); validate_candidates(raw, val_ids, args.modality)
        candidates = {Path(k).stem: v for k, v in raw.items()}
        image_dir = args.apply_image_dir or source / 'image'
    val_crops, val_keys = collect(candidates, image_dir, size, None, args.gray, args.ir_contrast, args.eo_texture)
    clf.model.eval(); clf.head.eval()
    scores = np.empty(len(val_crops), dtype=np.float32)
    with torch.inference_mode(), torch.autocast('cuda', dtype=torch.bfloat16):
        for s in range(0, len(val_crops), args.batch_size):
            logits = clf.forward_logits(val_crops[s:s + args.batch_size])
            scores[s:s + len(logits)] = torch.sigmoid(logits.float()).cpu().numpy()
    file_ids = np.asarray([f for f, _, _ in val_keys])
    indices = np.asarray([i for _, i, _ in val_keys], dtype=np.int64)
    (args.out / 'applied').mkdir(exist_ok=True)
    np.savez_compressed(args.out / 'applied/scores.npz', scores=scores, file_ids=file_ids, indices=indices)
    if args.also_far_val:
        far_crops, far_keys = collect(candidates, image_dir, size, None, args.gray, args.ir_contrast, args.eo_texture, far=True)
        far_scores = np.empty(len(far_crops), dtype=np.float32)
        with torch.inference_mode(), torch.autocast('cuda', dtype=torch.bfloat16):
            for s in range(0, len(far_crops), args.batch_size):
                logits = clf.forward_logits(far_crops[s:s + args.batch_size])
                far_scores[s:s + len(logits)] = torch.sigmoid(logits.float()).cpu().numpy()
        np.savez_compressed(args.out / 'applied/scores_far.npz', scores=far_scores,
                            file_ids=np.asarray([f for f, _, _ in far_keys]),
                            indices=np.asarray([i for _, i, _ in far_keys], dtype=np.int64))
    (args.out / 'candidates_valid.json').write_text(json.dumps(candidates))
    print('DONE', len(scores), flush=True)


if __name__ == '__main__':
    main()
