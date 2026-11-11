"""Zero-shot VLM diagnostic on GT panels from the fixed validation partition.

Run on the GPU host, e.g.:
  python scripts/vlm_panel_probe.py --modality IR --crop both --out runs/vlm-ir
Dependencies: torch, transformers, pillow, opencv-python, numpy, scikit-learn.
No fitting: validation-optimal thresholds are descriptive, not calibrated.
"""

import argparse
from collections import Counter, defaultdict
import csv
import hashlib
import json
import math
from pathlib import Path
import random
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from defect_linear_probe import rectify, validate_split

import cv2
import numpy as np
from PIL import Image, ImageDraw


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def prompt_text(modality, crop, prompt_id):
    target = "outlined in cyan" if crop == "context" else "shown in this crop"
    target_zh = "青色框標示的" if crop == "context" else "裁切圖中的"
    if modality == "IR":
        subject, defect = "thermal infrared image", "a hotspot (an abnormally hot area)"
        question_zh = f"這是太陽能板的熱紅外影像。{target_zh}目標面板是否有熱點（異常高溫區域）？"
    else:
        subject, defect = "visible-light image", "a crack or broken glass"
        question_zh = f"這是太陽能板的可見光影像。{target_zh}目標面板是否有裂縫或玻璃破損？"
    variants = {
        "en_direct": f"This is a {subject} of a solar panel ({target}). Does this panel have {defect}? Answer Yes or No.",
        "en_inspect": f"Inspect only the target solar panel {target} in this {subject}. Is there visible evidence of {defect}? Answer with exactly Yes or No.",
        "zh_direct": question_zh + "請只用英文 Yes 或 No 回答。",
    }
    return variants[prompt_id]


def sample_panels(args):
    split = read_json(args.split_file)
    _, val_ids = validate_split(split)
    with args.groups_file.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        if not {"frame_id", "group"}.issubset(reader.fieldnames or []):
            raise ValueError("Official groups CSV must contain frame_id and group")
        groups = {}
        for row in reader:
            key, group = row["frame_id"].strip(), row["group"].strip()
            if not key or not group or key in groups:
                raise ValueError(f"Empty or duplicate official frame/group: {row}")
            groups[key] = group
    if set(split["split"]) - groups.keys():
        raise ValueError("Official groups do not cover the fixed split")
    defect = "hotspot" if args.modality == "IR" else "crack"
    pools = {0: defaultdict(list), 1: defaultdict(list)}
    source = args.train_dir / args.modality
    for stem in val_ids:
        path = source / "image" / f"{stem}.jpg"
        if not path.is_file():
            raise FileNotFoundError(path)
        for index, shape in enumerate(read_json(source / "label" / f"{stem}.json")["shapes"]):
            label = shape["label"]
            if label not in {"solar_panel", defect}:
                raise ValueError(f"Unexpected {args.modality} label {label!r} in {stem}")
            points = np.asarray(shape["points"], dtype=np.float32)
            if (points.ndim != 2 or points.shape[1] != 2 or len(points) < 3
                    or not np.isfinite(points).all()
                    or min(cv2.minAreaRect(points)[1]) < 0.25):
                raise ValueError(f"Invalid polygon: {stem}, shape {index}")
            y = int(label == defect)
            pools[y][groups[stem]].append({
                "image": str(path), "index": index, "label": y,
                "gt_label": label, "group": groups[stem], "points": points,
            })
    rng = random.Random(args.seed)
    selected, inventory = [], {}
    for y, count in ((1, args.n_pos), (0, args.n_neg)):
        strata = pools[y]
        total = sum(map(len, strata.values()))
        if count > total:
            raise ValueError(f"Requested {count} class-{y} panels, only {total} in validation")
        names = sorted(strata)
        quotas = {g: count * len(strata[g]) / total for g in names}
        allocation = {g: math.floor(quotas[g]) for g in names}
        # Largest remainder proportional allocation, independently for each class.
        for g in sorted(names, key=lambda g: (-(quotas[g] - allocation[g]), g))[
                :count - sum(allocation.values())]:
            allocation[g] += 1
        for g in names:
            selected.extend(rng.sample(strata[g], allocation[g]))
        inventory[str(y)] = {g: {"available": len(strata[g]), "selected": allocation[g]}
                             for g in names}
    rng.shuffle(selected)
    return selected, inventory


def make_crop(sample, mode, args):
    image = cv2.imread(sample["image"], cv2.IMREAD_COLOR)
    if image is None:
        raise RuntimeError(f"Cannot decode image: {sample['image']}")
    points = sample["points"]
    if mode == "rectify":
        # Preserve the existing canonical 96:160 aspect ratio at higher resolution.
        patch = rectify(image, points, size=(args.min_short_side,
                                             math.ceil(args.min_short_side * 160 / 96)))
        return Image.fromarray(cv2.cvtColor(patch, cv2.COLOR_BGR2RGB))
    height, width = image.shape[:2]
    lo, hi = points.min(axis=0), points.max(axis=0)
    margin = (hi - lo) * args.context_margin
    x0, y0 = np.maximum(0, np.floor(lo - margin)).astype(int)
    x1, y1 = np.minimum([width, height], np.ceil(hi + margin) + 1).astype(int)
    if x1 <= x0 or y1 <= y0:
        raise ValueError(f"Polygon lies outside image: {sample['image']}:{sample['index']}")
    patch = Image.fromarray(cv2.cvtColor(image[y0:y1, x0:x1], cv2.COLOR_BGR2RGB))
    scale = max(1.0, args.min_short_side / min(patch.size))
    patch = patch.resize((math.ceil(patch.width * scale), math.ceil(patch.height * scale)),
                         Image.Resampling.BICUBIC)
    sx, sy = patch.width / (x1 - x0), patch.height / (y1 - y0)
    box = [(max(0, min(patch.width - 1, float(p[0] - x0) * sx)),
            max(0, min(patch.height - 1, float(p[1] - y0) * sy))) for p in (lo, hi)]
    ImageDraw.Draw(patch).rectangle(box, outline=(0, 255, 255), width=2)
    return patch


class VLM:
    def __init__(self, args):
        import torch
        import transformers
        from transformers import AutoModelForImageTextToText, AutoProcessor

        if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
            raise RuntimeError("CUDA with native bf16 support is required; no CPU fallback")
        self.torch = torch
        self.processor = AutoProcessor.from_pretrained(args.model, revision=args.revision)
        tokenizer = self.processor.tokenizer
        tokenizer.padding_side = "left"
        if tokenizer.pad_token_id is None:
            if tokenizer.eos_token_id is None:
                raise RuntimeError("Tokenizer has neither pad_token nor eos_token")
            tokenizer.pad_token = tokenizer.eos_token
        # Use one matched single-token pair, never sum duplicated spelling IDs.
        candidates = []
        for yes, no in (("Yes", "No"), (" Yes", " No"), ("yes", "no"), (" yes", " no")):
            yi = tokenizer.encode(yes, add_special_tokens=False)
            ni = tokenizer.encode(no, add_special_tokens=False)
            if (len(yi) == len(ni) == 1 and yi != ni
                    and not set(yi + ni).intersection(tokenizer.all_special_ids)):
                candidates.append({"yes": yes, "no": no, "ids": [yi[0], ni[0]]})
        if not candidates:
            raise RuntimeError("No usable single-token Yes/No pair in tokenizer")
        self.pair = candidates[0]
        self.model = AutoModelForImageTextToText.from_pretrained(
            args.model, revision=args.revision, dtype=torch.bfloat16,
            attn_implementation=args.attn_implementation,
        ).to("cuda").eval()
        self.metadata = {
            "model": args.model, "requested_revision": args.revision,
            "resolved_revision": getattr(self.model.config, "_commit_hash", None),
            "processor_revision": getattr(tokenizer, "init_kwargs", {}).get("_commit_hash"),
            "gpu": torch.cuda.get_device_name(0), "torch": torch.__version__,
            "transformers": transformers.__version__, "dtype": "bfloat16",
            "attn_implementation": args.attn_implementation,
            "answer_pair": self.pair, "valid_answer_pairs": candidates,
            "score_definition": "softmax([next_logit(Yes), next_logit(No)])[0]",
        }

    def inputs(self, images, text):
        conversations = [[{"role": "user", "content": [
            {"type": "image", "image": image}, {"type": "text", "text": text},
        ]}] for image in images]
        inputs = self.processor.apply_chat_template(
            conversations, tokenize=True, add_generation_prompt=True,
            return_dict=True, return_tensors="pt", padding=True,
        )
        if "attention_mask" not in inputs or not inputs["attention_mask"][:, -1].all():
            raise RuntimeError("Processor did not left-pad: final position must be non-padding")
        return inputs.to("cuda")

    def score(self, images, text):
        t = self.torch
        inputs = self.inputs(images, text)
        with t.inference_mode():
            output = self.model(**inputs, use_cache=False, logits_to_keep=1)
            pair_logits = output.logits[:, -1, self.pair["ids"]].float()
            scores = t.softmax(pair_logits, dim=-1)[:, 0]
        if not t.isfinite(scores).all():
            raise RuntimeError("Nonfinite Yes/No scores")
        return scores.cpu().tolist()

    def reason(self, image, text):
        inputs = self.inputs([image], text + " Then give one short sentence explaining your answer.")
        with self.torch.inference_mode():
            output = self.model.generate(**inputs, max_new_tokens=80, do_sample=False,
                                         pad_token_id=self.processor.tokenizer.pad_token_id)
        return self.processor.tokenizer.decode(
            output[0, inputs["input_ids"].shape[1]:], skip_special_tokens=True).strip()


def metrics(rows):
    from sklearn.metrics import average_precision_score, precision_recall_curve, roc_auc_score

    y = np.asarray([r["label"] for r in rows])
    p = np.asarray([r["p_yes"] for r in rows])
    precision, recall, thresholds = precision_recall_curve(y, p)
    f1 = 2 * precision[:-1] * recall[:-1] / np.maximum(
        precision[:-1] + recall[:-1], np.finfo(float).eps)
    # Highest threshold wins exact F1 ties; PR arrays include complete score ties.
    best = int(np.flatnonzero(f1 == f1.max())[-1])
    return {
        "n": len(rows), "n_positive": int(y.sum()),
        "auc": float(roc_auc_score(y, p)),
        "average_precision": float(average_precision_score(y, p)),
        "best_f1_threshold": float(thresholds[best]), "best_f1": float(f1[best]),
        "recall_at_precision_0_5": float(recall[:-1][precision[:-1] >= 0.5].max(initial=0)),
        "positive_rate": float(y.mean()),
        "predicted_positive_rate_at_0_5": float((p >= 0.5).mean()),
        "predicted_positive_rate_at_best_f1": float((p >= thresholds[best]).mean()),
    }


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="Qwen/Qwen2.5-VL-7B-Instruct")
    parser.add_argument("--revision", default="main", help="HF revision; pin a commit for reproducibility")
    parser.add_argument("--modality", choices=("EO", "IR"), required=True)
    parser.add_argument("--n-pos", type=int, default=150)
    parser.add_argument("--n-neg", type=int, default=300)
    parser.add_argument("--seed", type=int, default=20261019)
    parser.add_argument("--crop", choices=("rectify", "context", "both"), default="both")
    parser.add_argument("--prompts", nargs="+", choices=("en_direct", "en_inspect", "zh_direct"),
                        default=["en_direct", "en_inspect", "zh_direct"])
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--out", type=Path, required=True, help="New or empty output directory")
    parser.add_argument("--generate", action="store_true", help="Reasons for up to 20 distinct panels, first crop/prompt only")
    parser.add_argument("--context-margin", type=float, default=0.5,
                        help="Per-side expansion as fraction of bbox width/height")
    parser.add_argument("--min-short-side", type=int, default=448)
    parser.add_argument("--attn-implementation", default="sdpa")
    parser.add_argument("--train-dir", type=Path, default=ROOT / "9_16_train_set/train")
    parser.add_argument("--split-file", type=Path, default=ROOT / "data/split.json")
    parser.add_argument("--groups-file", type=Path,
                        default=ROOT / "official_kit_1012/SolarDefectDataset_supplement/train_groups.csv")
    args = parser.parse_args()
    if min(args.n_pos, args.n_neg, args.batch_size) <= 0 or args.min_short_side < 448:
        parser.error("n-pos, n-neg, batch-size must be positive; min-short-side must be >=448")
    if not math.isfinite(args.context_margin) or args.context_margin < 0:
        parser.error("context-margin must be finite and nonnegative")
    if len(set(args.prompts)) != len(args.prompts):
        parser.error("Duplicate prompt IDs")
    if args.out.exists() and (not args.out.is_dir() or any(args.out.iterdir())):
        parser.error("--out must be a new or empty directory; refusing to overwrite results")
    return args


def main():
    args = parse_args()
    samples, inventory = sample_panels(args)
    import torch

    torch.manual_seed(args.seed)
    load_start = time.perf_counter()
    vlm = VLM(args)
    torch.cuda.synchronize()
    load_seconds = time.perf_counter() - load_start
    modes = ["rectify", "context"] if args.crop == "both" else [args.crop]
    args.out.mkdir(parents=True, exist_ok=True)
    report = {
        "args": {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
        "model": vlm.metadata, "model_load_seconds": load_seconds,
        "split_sha256": digest(args.split_file), "groups_sha256": digest(args.groups_file),
        "sampling": inventory, "results": [],
        "notes": ["GT polygon panel classification, not detection or competition evaluation.",
                  "Fixed validation only; no model fitting or train panels scored.",
                  "Class-conditional proportional official-group sampling; tiny strata may receive zero quota.",
                  "Best F1 and recall at precision 0.5 are validation oracle diagnostics.",
                  "Precision/AP reflect the sampled prevalence, not natural deployment prevalence.",
                  "Timing includes crop decoding, preprocessing, transfer, forward pass, and score transfer; excludes model load and reason generation.",
                  "Upscaling does not recover missing IR detail; cyan outline is context-mode only."],
    }
    fields = ["image", "index", "label", "gt_label", "group", "crop_mode", "prompt_id", "p_yes"]
    reason_seconds = 0.0
    with (args.out / "samples.csv").open("w", encoding="utf-8", newline="") as csv_file, \
            (args.out / "samples.jsonl").open("w", encoding="utf-8") as jsonl_file, \
            (args.out / "reasons.jsonl").open("w", encoding="utf-8") as reason_file:
        writer = csv.DictWriter(csv_file, fieldnames=fields)
        writer.writeheader()
        for mode in modes:
            for prompt_id in args.prompts:
                text = prompt_text(args.modality, mode, prompt_id)
                rows = []
                torch.cuda.synchronize()
                started = time.perf_counter()
                for start in range(0, len(samples), args.batch_size):
                    batch = samples[start:start + args.batch_size]
                    images = [make_crop(s, mode, args) for s in batch]
                    scores = vlm.score(images, text)
                    for sample, score in zip(batch, scores):
                        row = {k: sample[k] for k in fields[:5]}
                        row.update(crop_mode=mode, prompt_id=prompt_id, p_yes=score)
                        rows.append(row)
                    print(f"{mode}/{prompt_id}: {len(rows)}/{len(samples)}", flush=True)
                torch.cuda.synchronize()
                elapsed = time.perf_counter() - started
                writer.writerows(rows)
                for row in rows:
                    jsonl_file.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
                csv_file.flush()
                jsonl_file.flush()
                result = {"crop_mode": mode, "prompt_id": prompt_id, "prompt": text,
                          **metrics(rows), "seconds": elapsed, "samples_per_second": len(rows) / elapsed}
                report["results"].append(result)
                print(json.dumps(result, ensure_ascii=False, allow_nan=False), flush=True)
                if args.generate and mode == modes[0] and prompt_id == args.prompts[0]:
                    reason_start = time.perf_counter()
                    for sample, row in zip(samples[:20], rows[:20]):
                        reason = vlm.reason(make_crop(sample, mode, args), text)
                        reason_file.write(json.dumps({**row, "reason": reason}, ensure_ascii=False) + "\n")
                        reason_file.flush()
                    torch.cuda.synchronize()
                    reason_seconds = time.perf_counter() - reason_start
    report["reason_generation_seconds"] = reason_seconds
    report["scored_panel_prompt_pairs"] = sum(r["n"] for r in report["results"])
    report["scoring_seconds"] = sum(r["seconds"] for r in report["results"])
    report["samples_per_second"] = report["scored_panel_prompt_pairs"] / report["scoring_seconds"]
    report["sampled_groups"] = dict(Counter(s["group"] for s in samples))
    (args.out / "summary.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        raise RuntimeError(f"VLM probe failed; no samples silently skipped: {exc}") from exc
