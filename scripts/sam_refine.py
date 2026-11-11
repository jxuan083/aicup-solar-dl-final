"""H100-only SAM polygon refinement; importing this module never loads a model.

Examples (run on the GPU host, not the development Mac):
  python -B scripts/sam_refine.py --eval --root . --max-images 5 --report sam.json
  python -B scripts/sam_refine.py --eval --grid --report sam_grid.json
  python -B scripts/sam_refine.py --apply --submission-in in.json \
    --submission-out out.json --image-dir-eo EO/image --image-dir-ir IR/image

Grid: 3 prompts x 2 fits x 2 black-mask settings x 2 IR scales. EO scale
duplicates are collapsed. Embeddings are computed once per image/scale;
decoded masks are shared across fit/black variants. No GT informs refinement.
IR upscaling changes interpolation/postprocessing, not SAM's encoder size.
Requires numpy, opencv-python, shapely>=2, torch, transformers, Pillow.
HF reference: https://huggingface.co/docs/transformers/model_doc/sam2
"""

import argparse
import importlib.util
import itertools
import json
import math
import sys
import time
import warnings
from collections import Counter
from pathlib import Path


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Cannot import {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module  # dataclasses need the registered module
    spec.loader.exec_module(module)
    return module


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, allow_nan=False,
                               indent=2) + "\n", encoding="utf-8")


class SAM:
    def __init__(self, args):
        import torch
        import transformers as hf

        self.torch = torch
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA required: run on the H100 host, not this Mac")
        self.device = torch.device(args.device)
        if self.device.type != "cuda":
            raise ValueError("--device must be cuda or cuda:N")
        self.dtype = getattr(torch, args.dtype)
        available = all(hasattr(hf, n) for n in ("Sam2Model", "Sam2Processor"))
        self.kind = "sam2" if available and args.backend != "sam" else "sam"
        if args.backend == "sam2" and not available:
            raise RuntimeError("Requested Sam2Model/Sam2Processor are unavailable")
        if args.backend == "auto" and not available:
            warnings.warn("Sam2Model/Sam2Processor unavailable; falling back to SAM1")
        prefix = "Sam2" if self.kind == "sam2" else "Sam"
        self.model_id = ("facebook/sam2.1-hiera-large" if self.kind == "sam2"
                         else "facebook/sam-vit-huge")
        try:
            self.processor = getattr(hf, prefix + "Processor").from_pretrained(self.model_id)
            self.model = getattr(hf, prefix + "Model").from_pretrained(
                self.model_id, torch_dtype=self.dtype).to(self.device).eval()
        except Exception as exc:
            raise RuntimeError(f"Loading {self.model_id} failed; check HF access/config and "
                               "installed transformers. No silent model substitution.") from exc
        if not callable(getattr(self.model, "get_image_embeddings", None)):
            raise RuntimeError("HF API mismatch: get_image_embeddings missing")
        self.info = dict(backend=self.kind, model=self.model_id, torch=torch.__version__,
                         transformers=hf.__version__, device=str(self.device), dtype=args.dtype)
        print(json.dumps(self.info), flush=True)

    def sync(self):
        self.torch.cuda.synchronize(self.device)

    def encode(self, rgb):
        self.rgb = rgb
        self.sizes = self.processor(images=rgb, return_tensors="pt")
        if "pixel_values" not in self.sizes or "original_sizes" not in self.sizes:
            raise RuntimeError("HF processor missing pixel_values/original_sizes")
        with self.torch.inference_mode():
            self.embedding = self.model.get_image_embeddings(
                self.sizes["pixel_values"].to(self.device, dtype=self.dtype))
        features = self.embedding if isinstance(self.embedding, (tuple, list)) else [self.embedding]
        if not features or any(not self.torch.is_tensor(x) or x.ndim != 4
                               or x.shape[0] != 1 for x in features):
            raise RuntimeError("HF embedding API mismatch: expected tensor or list of BCHW tensors")

    def masks(self, boxes, points, labels):
        """Yield one best, full working-resolution mask per prompt, in order."""
        torch = self.torch
        kwargs = dict(input_boxes=[boxes], return_tensors="pt")
        if points is not None:
            kwargs.update(input_points=[points], input_labels=[labels])
        # SAM1 processors vary in prompt-only support. Re-preprocess on CPU,
        # but never pass pixel_values to forward or recompute the embedding.
        if self.kind == "sam2":
            inputs = self.processor(original_sizes=self.sizes["original_sizes"], **kwargs)
        else:
            inputs = self.processor(images=self.rgb, **kwargs)
        prompts = {k: v.to(self.device) for k, v in inputs.items()
                   if k in ("input_boxes", "input_points", "input_labels")}
        n = len(boxes)
        if "input_boxes" not in prompts or tuple(prompts["input_boxes"].shape) != (1, n, 4):
            raise RuntimeError("HF API mismatch: input_boxes must have shape [1,N,4]")
        if points is not None:
            if ("input_points" not in prompts or "input_labels" not in prompts
                    or tuple(prompts["input_points"].shape) != (1, n, len(points[0]), 2)
                    or tuple(prompts["input_labels"].shape) != (1, n, len(points[0]))):
                raise RuntimeError("HF API mismatch: batched point/label dimensions")
        with torch.inference_mode():
            output = self.model(image_embeddings=self.embedding, multimask_output=True, **prompts)
            scores, masks = output.iou_scores, output.pred_masks
            if (scores is None or masks is None or scores.ndim != 3 or masks.ndim != 5
                    or tuple(scores.shape[:2]) != (1, n)
                    or tuple(masks.shape[:3]) != tuple(scores.shape)):
                raise RuntimeError("HF API mismatch: expected scores [1,N,K], masks [1,N,K,H,W]")
            if not torch.isfinite(scores).all() or not torch.isfinite(masks).all():
                raise RuntimeError("SAM returned non-finite scores/mask logits")
            best = scores[0].argmax(-1)
            chosen = masks[0, torch.arange(n, device=masks.device), best][None, :, None].float()
            post = dict(original_sizes=self.sizes["original_sizes"], binarize=True)
            if self.kind == "sam":
                if "reshaped_input_sizes" not in self.sizes:
                    raise RuntimeError("HF SAM1 processor missing reshaped_input_sizes")
                post["reshaped_input_sizes"] = self.sizes["reshaped_input_sizes"]
            restored = self.processor.image_processor.post_process_masks(chosen, **post)[0]
            expected = (n, 1, *self.rgb.shape[:2])
            if tuple(restored.shape) != expected or restored.dtype != torch.bool:
                raise RuntimeError(f"HF mask postprocessing mismatch: {restored.shape}, "
                                   f"{restored.dtype}; expected bool {expected}")
            result = restored[:, 0].cpu().numpy()
        return result


def polygon(points, convert):
    import numpy as np
    try:
        if not np.isfinite(np.asarray(points, dtype=float)).all():
            return None
        p = convert(points)
        return p if p.geom_type == "Polygon" and not p.is_empty and p.area > 0 else None
    except (ValueError, TypeError, IndexError):
        return None


def raster(poly, shape):
    import cv2
    import numpy as np
    mask = np.zeros(shape, np.uint8)
    pieces = [poly] if poly.geom_type == "Polygon" else getattr(poly, "geoms", [])
    for p in pieces:
        if p.geom_type != "Polygon" or p.is_empty:
            continue
        cv2.fillPoly(mask, [np.rint(p.exterior.coords).astype(np.int32)], 1)
        for hole in p.interiors:
            cv2.fillPoly(mask, [np.rint(hole.coords).astype(np.int32)], 0)
    return mask.astype(bool)


def overlap(p, q):
    inter = p.intersection(q).area
    return inter / max(p.area + q.area - inter, 1e-9)


def fit_mask(mask, original, allowed, scale, method, args, convert, fit_quad):
    import cv2
    import numpy as np
    area = float(mask.sum())
    if not args.min_area_ratio <= area / original.area <= args.max_area_ratio:
        return None, "mask_area"
    old = raster(original, mask.shape)
    miou = np.count_nonzero(mask & old) / max(np.count_nonzero(mask | old), 1)
    if miou < args.min_iou:
        return None, "mask_iou"
    contours, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not contours:
        return None, "empty"
    contour = max(contours, key=cv2.contourArea)[:, 0, :]
    if len(contour) < 4:
        return None, "contour"
    # Fit only the largest component; sanity checks below cover lost components.
    quad = (fit_quad(contour) if method == "fit_quad" else
            cv2.boxPoints(cv2.minAreaRect(contour.astype(np.float32))))
    quad = np.asarray(quad, dtype=float)
    if quad.shape != (4, 2) or not np.isfinite(quad).all():
        return None, "invalid_quad"
    quad[:, 0] = quad[:, 0].clip(0, mask.shape[1])
    quad[:, 1] = quad[:, 1].clip(0, mask.shape[0])
    p = polygon(quad, convert)
    if p is None or not p.is_valid or not cv2.isContourConvex(quad.astype(np.float32)):
        return None, "invalid_quad"
    if not args.min_area_ratio <= p.area / original.area <= args.max_area_ratio:
        return None, "quad_area"
    if overlap(p, original) < args.min_iou:
        return None, "quad_iou"
    # Refitting may bridge a clipped-out neighbour. Reject such quads as well.
    if p.difference(allowed).area / p.area > args.max_spill:
        return None, "quad_spill"
    return (quad / scale).tolist(), "accepted"


def refine_variants(rgb, objects, mod, configs, sam, args, convert, fit_quad):
    import cv2
    import numpy as np
    from shapely.affinity import scale as scale_poly
    from shapely.ops import unary_union

    if mod == "EO":
        unique, mapping = [], []
        for config in configs:
            effective = dict(config, ir_scale=1)
            if effective not in unique:
                unique.append(effective)
            mapping.append(unique.index(effective))
        if len(unique) < len(configs):
            outputs, counts, times = refine_variants(
                rgb, objects, mod, unique, sam, args, convert, fit_quad)
            return ([outputs[j] for j in mapping], [counts[j] for j in mapping],
                    [times[j] for j in mapping])
    results = [[dict(o) for o in objects] for _ in configs]
    stats, elapsed = [Counter() for _ in configs], [0.0] * len(configs)
    polys = [polygon(o["points"], convert) for o in objects]
    valid = [i for i, p in enumerate(polys) if p is not None
             and 0 <= p.bounds[0] < p.bounds[2] <= rgb.shape[1]
             and 0 <= p.bounds[1] < p.bounds[3] <= rgb.shape[0]]
    for count in stats:
        count.update(objects=len(objects), invalid=len(objects) - len(valid))
    if not valid:
        return results, stats, elapsed
    for factor in sorted({c["ir_scale"] if mod == "IR" else 1 for c in configs}):
        ids = [j for j, c in enumerate(configs) if (c["ir_scale"] if mod == "IR" else 1) == factor]
        sam.sync()
        start = time.perf_counter()
        work = rgb if factor == 1 else cv2.resize(rgb, None, fx=factor, fy=factor,
                                                 interpolation=cv2.INTER_CUBIC)
        fg = (rgb.max(2) > args.black_threshold).astype(np.uint8)
        if factor != 1:
            fg = cv2.resize(fg, (work.shape[1], work.shape[0]), interpolation=cv2.INTER_NEAREST)
        ps = {i: scale_poly(polys[i], xfact=factor, yfact=factor, origin=(0, 0)) for i in valid}
        allowed = {}
        for i in valid:
            p = ps[i]
            region = p.buffer(args.margin * factor, join_style=2)
            neighbours = [q.difference(p) for j, q in ps.items()
                          if j != i and region.intersects(q)]
            allowed[i] = region.difference(unary_union(neighbours)) if neighbours else region
        sam.encode(work)
        sam.sync()
        encode_seconds = time.perf_counter() - start
        for j in ids:
            elapsed[j] += encode_seconds
        for mode in dict.fromkeys(configs[j]["prompt"] for j in ids):
            selected = [j for j in ids if configs[j]["prompt"] == mode]
            for offset in range(0, len(valid), args.batch_size):
                batch = valid[offset:offset + args.batch_size]
                sam.sync()
                start = time.perf_counter()
                boxes, points, labels = [], [], []
                for i in batch:
                    x0, y0, x1, y1 = ps[i].bounds
                    boxes.append([max(0, x0), max(0, y0), min(work.shape[1], x1), min(work.shape[0], y1)])
                    center = ps[i].centroid
                    point = [[center.x, center.y]]
                    if mode == "box+neg":
                        near = sorted((center.distance(q.centroid), k) for k, q in ps.items()
                                      if k != i and not ps[i].covers(q.centroid))[:args.neg_points]
                        point += [[ps[k].centroid.x, ps[k].centroid.y] for _, k in near]
                    points.append(point)
                    labels.append([1] + [0] * (len(point) - 1))
                # Fixed point count per batch avoids SAM1's variable-point padding API.
                width = max(map(len, points))
                for point, label in zip(points, labels):
                    while len(point) < width:
                        point.append(point[0][:])
                        label.append(1)  # redundant positive; never invent a negative
                masks = sam.masks(boxes, points if mode != "box" else None,
                                  labels if mode != "box" else None)
                sam.sync()
                decode_seconds = time.perf_counter() - start
                for j in selected:
                    elapsed[j] += decode_seconds
                    start = time.perf_counter()
                    for k, i in enumerate(batch):
                        mask = masks[k] & raster(allowed[i], work.shape[:2])
                        if configs[j]["black_and"]:
                            mask &= fg.astype(bool)
                        quad, reason = fit_mask(mask, ps[i], allowed[i], factor,
                                                configs[j]["quad"], args, convert, fit_quad)
                        stats[j][reason] += 1
                        if quad is not None:
                            results[j][i]["points"] = quad
                    elapsed[j] += time.perf_counter() - start
        del sam.embedding, sam.rgb, sam.sizes
    return results, stats, elapsed


class Metrics:
    def __init__(self):
        self.totals = [0.0, 0.0, 0, 0]
        self.matches = {k: [0.0, 0] for k in ("overall", "small", "large")}

    def add(self, key, gt, pred, scorer, convert, args):
        gt = [dict(o, label="solar_panel") for o in gt]
        pred = [dict(o, label="solar_panel") for o in pred]
        _, per = scorer.score_tiou({key: gt}, {key: pred}, [key])
        r = per["solar_panel"]
        for j, x in enumerate((r["R"] * r["n_gt"], r["P"] * r["n_pred"], r["n_gt"], r["n_pred"])):
            self.totals[j] += x
        gs = [polygon(o["points"], convert) for o in gt]
        ps = [polygon(o["points"], convert) for o in pred]
        pairs = []
        for i, g in enumerate(gs):
            if g is None:
                continue
            for j, p in enumerate(ps):
                if p is not None and g.intersects(p):
                    value = overlap(g, p)
                    if value >= args.match_iou:
                        pairs.append((-value, i, j))
        used_g, used_p = set(), set()
        for neg, i, j in sorted(pairs):
            if i in used_g or j in used_p:
                continue
            used_g.add(i)
            used_p.add(j)
            size = "small" if gs[i].area <= args.small_area else "large"
            for group in ("overall", size):
                self.matches[group][0] -= neg
                self.matches[group][1] += 1

    def report(self):
        rs, ps, ng, nd = self.totals
        r, p = rs / ng if ng else 0, ps / nd if nd else 0
        return dict(F1=2 * r * p / (r + p) if r + p else 0, R=r, P=p,
                    n_gt=ng, n_pred=nd, matched_iou={k: dict(mean=s / n if n else None, n=n)
                                                   for k, (s, n) in self.matches.items()})


def evaluate(args, configs, sam, geom, convert, fit_quad, scorer):
    import cv2
    root = Path(args.root).resolve()
    dedupe = geom.Config(rectify=False, split=False, dedupe=True, t_iou=.75, t_contain=.9)
    baseline = {m: Metrics() for m in args.modalities}
    metrics = {m: [Metrics() for _ in configs] for m in args.modalities}
    counts = {m: [Counter() for _ in configs] for m in args.modalities}
    seconds = {m: [0.0] * len(configs) for m in args.modalities}
    images, objects, seen, sources, dropped = Counter(), Counter(), set(), [], Counter()
    start = time.perf_counter()
    for fold, mod in itertools.product(args.folds, args.modalities):
        path = root / args.lgo_out / f"fold_{fold}" / mod / "candidates_valid.json"
        sources.append(str(path))
        data = read_json(path)
        # Limit is per fold AND modality, with deterministic lexical selection.
        keys = sorted(data)
        if args.max_images is not None:
            keys = keys[:args.max_images]
        for key in keys:
            parts = Path(key).parts
            if len(parts) != 4 or parts[:3] != ("train", mod, "image"):
                raise ValueError(f"Unexpected validation key: {key}")
            if key in seen:
                raise ValueError(f"Repeated validation image across folds: {key}")
            seen.add(key)
            base = root / "9_16_train_set" / "train" / mod
            gt = read_json(base / "label" / (Path(key).stem + ".json"))["shapes"]
            rgb = read_image(base / "image" / (Path(key).stem + ".jpg"), cv2)
            pred, changes = geom.process_image(data[key], dedupe)
            dropped[mod] += changes["dropped"]
            baseline[mod].add(key, gt, pred, scorer, convert, args)
            outputs, stats, times = refine_variants(rgb, pred, mod, configs, sam, args, convert, fit_quad)
            for j, output in enumerate(outputs):
                metrics[mod][j].add(key, gt, output, scorer, convert, args)
                counts[mod][j].update(stats[j])
                seconds[mod][j] += times[j]
            images[mod] += 1
            objects[mod] += len(pred)
            print(f"fold_{fold}/{mod} {images[mod]} images: {key}", flush=True)
    if not sum(images.values()):
        raise ValueError("No validation images selected")
    rows = []
    for mod in args.modalities:
        for j, config in enumerate(configs):
            if not images[mod]:
                continue
            if mod == "EO" and config["ir_scale"] != configs[0]["ir_scale"]:
                continue  # identical EO scale variants were computed together
            value = metrics[mod][j].report()
            rows.append(dict(modality=mod, config=config, **value,
                             delta_F1=value["F1"] - baseline[mod].report()["F1"],
                             changes=dict(counts[mod][j]), seconds=seconds[mod][j],
                             images_per_second=images[mod] / seconds[mod][j] if seconds[mod][j] else None,
                             objects_per_second=objects[mod] / seconds[mod][j] if seconds[mod][j] else None))
    report = dict(model=sam.info, args=vars(args), sources=sources, images=dict(images),
                  dedupe=dict(t_iou=.75, t_contain=.9, rectify=False, split=False, dropped=dict(dropped)),
                  baseline={m: baseline[m].report() for m in args.modalities}, results=rows,
                  wall_seconds=time.perf_counter() - start,
                  notes=["Validation search is not an unbiased test estimate.",
                         "Matched IoU: greedy one-to-one, threshold --match-iou; unmatched excluded.",
                         "Small uses original GT area <= --small-area pixels squared, before resizing.",
                         "Throughput excludes model loading, scoring and I/O; includes synchronized encoding, prompts and fitting.",
                         "Per-config times charge the shared encoding/decoding in full; do not sum across configs.",
                         "Baseline and refinement use identical images and deduplicated objects.",
                         "--max-images limits each fold/modality separately."])
    write_json(args.report, report)
    for mod in args.modalities:
        print(mod, "baseline", baseline[mod].report(), flush=True)
        for row in sorted((r for r in rows if r["modality"] == mod), key=lambda r: -r["F1"]):
            print(json.dumps(row), flush=True)


def read_image(path, cv2):
    bgr = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if bgr is None:
        raise FileNotFoundError(f"Cannot decode image: {path}")
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


def apply(args, configs, sam, convert, fit_quad):
    import cv2
    data = read_json(args.submission_in)
    result, stats = {}, Counter()
    seconds = 0.0
    for key, objects in data.items():
        parts = Path(key).parts
        mods = [m for m in ("EO", "IR") if m in parts]
        if len(mods) != 1 or Path(key).name in ("", ".", ".."):
            raise ValueError(f"Cannot identify modality/filename: {key}")
        mod = mods[0]
        directory = args.image_dir_eo if mod == "EO" else args.image_dir_ir
        rgb = read_image(Path(directory) / Path(key).name, cv2)
        refined, changes, elapsed = refine_variants(rgb, objects, mod, configs, sam, args, convert, fit_quad)
        result[key] = refined[0]
        stats.update(changes[0])
        seconds += elapsed[0]
        print(f"{key}: {changes[0]}", flush=True)
    write_json(args.submission_out, result)
    print(json.dumps(dict(images=len(result), seconds=seconds, changes=dict(stats))), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--eval", action="store_true")
    mode.add_argument("--apply", action="store_true")
    parser.add_argument("--root", default=str(Path(__file__).resolve().parents[1]))
    parser.add_argument("--lgo-out", default="outputs/lgo-vfm-c4h")
    parser.add_argument("--folds", nargs="+", choices=["A", "B", "C"], default=["A", "B", "C"])
    parser.add_argument("--modalities", nargs="+", choices=["EO", "IR"], default=["EO", "IR"])
    parser.add_argument("--max-images", type=int)
    parser.add_argument("--report")
    parser.add_argument("--submission-in")
    parser.add_argument("--submission-out")
    parser.add_argument("--image-dir-eo")
    parser.add_argument("--image-dir-ir")
    parser.add_argument("--backend", choices=["auto", "sam2", "sam"], default="auto")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--dtype", choices=["float32", "bfloat16", "float16"], default="float32")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--prompt", choices=["box", "box+point", "box+neg"], default="box+point")
    parser.add_argument("--quad", choices=["minrect", "fit_quad"], default="fit_quad")
    parser.add_argument("--black-and", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--black-threshold", type=int, default=0)
    parser.add_argument("--ir-scale", type=int, choices=[1, 2], default=1)
    parser.add_argument("--neg-points", type=int, default=4)
    parser.add_argument("--margin", type=float, default=4.0, help="Dilation in original-image pixels")
    parser.add_argument("--min-area-ratio", type=float, default=.5)
    parser.add_argument("--max-area-ratio", type=float, default=1.5)
    parser.add_argument("--min-iou", type=float, default=.5)
    parser.add_argument("--max-spill", type=float, default=.02)
    parser.add_argument("--match-iou", type=float, default=.5)
    parser.add_argument("--small-area", type=float, default=1024.0)
    parser.add_argument("--grid", action="store_true")
    args = parser.parse_args()
    if args.eval and not args.report:
        parser.error("--eval requires --report")
    if args.apply and (args.grid or not all((args.submission_in, args.submission_out,
                                           args.image_dir_eo, args.image_dir_ir))):
        parser.error("--apply requires submission input/output and both image directories; no --grid")
    if args.apply and Path(args.submission_in).resolve() == Path(args.submission_out).resolve():
        parser.error("Submission output must differ from input")
    if (not all(math.isfinite(v) for v in (args.margin, args.small_area, args.min_area_ratio,
                                         args.max_area_ratio, args.min_iou, args.match_iou,
                                         args.max_spill))
            or args.batch_size < 1 or args.neg_points < 1 or args.margin < 0 or args.small_area <= 0
            or args.max_images is not None and args.max_images < 1
            or not 0 < args.min_area_ratio <= args.max_area_ratio
            or not all(0 <= v <= 1 for v in (args.min_iou, args.match_iou, args.max_spill))
            or not 0 <= args.black_threshold <= 255):
        parser.error("Invalid batch, margin, area, threshold or sanity bounds")
    root = Path(args.root).resolve()
    # Runtime imports only; do not create bytecode for repository dependencies.
    sys.dont_write_bytecode = True
    geom = load_module("_sam_geom", root / "scripts/geom_postprocess.py")
    convert = load_module("_sam_evaluate", root / "src/evaluate.py").to_poly
    fit_quad = load_module("_sam_mask_baseline", root / "src/mask_baseline.py").fit_quad
    scorer = load_module("_sam_scorer", root / "outputs/github-research-1109/aicup_eval.py") if args.eval else None
    values = (itertools.product(("box", "box+point", "box+neg"), ("minrect", "fit_quad"),
                                (False, True), (1, 2)) if args.grid else
              [(args.prompt, args.quad, args.black_and, args.ir_scale)])
    configs = [dict(prompt=p, quad=q, black_and=b, ir_scale=s) for p, q, b, s in values]
    sam = SAM(args)
    if args.eval:
        evaluate(args, configs, sam, geom, convert, fit_quad, scorer)
    else:
        apply(args, configs, sam, convert, fit_quad)


if __name__ == "__main__":
    main()
