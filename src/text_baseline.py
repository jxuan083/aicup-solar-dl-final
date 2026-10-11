"""Scene-held-out and five-fold reason-template evaluation using author BERTScore.

Candidates come only from the training scenes of each split. References in a
held-out scene are used only for scoring, never for template selection. No
language-model training or test-image inspection is performed.
"""
import argparse
from collections import Counter, defaultdict
import hashlib
import importlib.metadata
import json
from pathlib import Path

import numpy as np


def select_templates(train, sentences, matrix):
    """Matrix rows=candidates, columns=references; scene weighting limits duplicates."""
    if not train:
        raise ValueError("No training reasons for this class")
    index = {text: i for i, text in enumerate(sentences)}
    counts = Counter(row["reason"] for row in train)
    candidates = sorted(counts)
    ids = [index[text] for text in candidates]
    instance_weights = np.zeros(len(sentences), dtype=float)
    scene_weights = np.zeros(len(sentences), dtype=float)
    groups = Counter(row["group"] for row in train)
    for row in train:
        j = index[row["reason"]]
        instance_weights[j] += 1 / len(train)
        scene_weights[j] += 1 / (len(groups) * groups[row["group"]])
    frequency = max(candidates, key=lambda text: counts[text])
    instance = candidates[int(np.argmax(matrix[ids] @ instance_weights))]
    scene = candidates[int(np.argmax(matrix[ids] @ scene_weights))]
    return {"frequency": frequency, "instance_medoid": instance, "scene_medoid": scene}


def summarize(rows, values, baseline):
    scenes = defaultdict(list)
    for row, score in zip(rows, values):
        scenes[row["group"]].append(float(score))
    out = {"instances": len(rows), "scenes": len(scenes),
           "mean_raw": float(np.mean(values)),
           "scene_mean_raw": float(np.mean([np.mean(v) for v in scenes.values()])),
           "per_scene_raw": {str(k): float(np.mean(v)) for k, v in scenes.items()}}
    if baseline is not None:
        # Same affine transform as the author's scorer; do not silently clip negatives.
        out.update(mean_rescaled=(out["mean_raw"] - baseline) / (1 - baseline),
                   scene_mean_rescaled=(out["scene_mean_raw"] - baseline) / (1 - baseline))
    return out


def evaluate_partition(train, val, sentences, matrix, baseline):
    if not train or not val:
        return {"status": "insufficient_instances", "train_instances": len(train), "val_instances": len(val)}
    assert not {r["group"] for r in train} & {r["group"] for r in val}
    templates = select_templates(train, sentences, matrix)
    index = {text: i for i, text in enumerate(sentences)}
    scores = {}
    values = {}
    for method, text in templates.items():
        values[method] = [float(matrix[index[text], index[r["reason"]]]) for r in val]
        scores[method] = summarize(val, values[method], baseline)
    return {"status": "evaluated", "train_instances": len(train),
            "train_scenes": len({r["group"] for r in train}), "templates": templates,
            "scores": scores, "values": values}


def collect(train_dir, split):
    rows, missing = [], []
    for file_id in sorted(split["split"]):
        for modality, label in (("EO", "crack"), ("IR", "hotspot")):
            annotation = json.loads((train_dir / modality / "label" / f"{file_id}.json").read_text(encoding="utf-8"))
            for i, shape in enumerate(annotation["shapes"]):
                if shape["label"] != label:
                    continue
                reason = shape.get("reason")
                if not isinstance(reason, str) or not reason.strip():
                    missing.append({"file": file_id, "modality": modality, "instance": i})
                    continue
                rows.append({"file": file_id, "modality": modality, "label": label, "instance": i,
                             "reason": reason.strip(), "group": split["groups"][file_id],
                             "fold": split["fold"][file_id], "partition": split["split"][file_id]})
    return rows, missing


def main():
    from bert_score import BERTScorer
    import torch

    parser = argparse.ArgumentParser()
    parser.add_argument("--train-dir", type=Path, required=True)
    parser.add_argument("--split-file", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--models", nargs="+", default=["bert-base-chinese", "bert-base-multilingual-cased"])
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--batch-size", type=int, default=32)
    args = parser.parse_args()
    torch.set_num_threads(4)
    args.out.mkdir(parents=True, exist_ok=True)
    split = json.loads(args.split_file.read_text(encoding="utf-8"))
    rows, missing = collect(args.train_dir, split)
    corpus = {label: [r for r in rows if r["label"] == label] for label in ("crack", "hotspot")}
    manifest = {"instances": len(rows), "missing_reasons": missing,
                "classes": {label: {"instances": len(items), "unique_reasons": len({r["reason"] for r in items}),
                                    "scenes": len({r["group"] for r in items})} for label, items in corpus.items()}}
    (args.out / "corpus_manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(manifest, ensure_ascii=False), flush=True)
    report = {"scope": "Text-only conditional on known anomaly class; not official leaderboard score",
              "normalization": "Only trim outer whitespace; IDF off; slow tokenizer; no clipping of rescaled scores",
              "split_sha256": hashlib.sha256(args.split_file.read_bytes()).hexdigest(),
              "corpus_sha256": hashlib.sha256(json.dumps(rows, ensure_ascii=False, sort_keys=True).encode()).hexdigest(),
              "versions": {name: importlib.metadata.version(name) for name in ("torch", "transformers", "bert-score", "numpy")},
              "manifest": manifest, "models": {},
              "warnings": ["Competition encoder, layers, IDF, rescaling and multi-reference aggregation unknown",
                           "High raw BERTScore is not proof of diagnosis correctness or official score",
                           "All supplied annotation reasons are evaluated; detection misses and unmatched instances are not included",
                           "Primary deployment model is first CLI model, chosen before observing validation results"]}
    deployment = {"scope": "train-partition-only scene medoid", "model": args.models[0], "templates": {}}
    for model_type in args.models:
        print(f"Loading {model_type}", flush=True)
        scorer = BERTScorer(model_type=model_type, lang="zh", idf=False,
                            rescale_with_baseline=False, use_fast_tokenizer=False, device=args.device)
        try:
            baseline = float(scorer.baseline_vals[2])
        except ValueError:
            baseline = None
        model_report = {"hash": scorer.hash, "layers": scorer.num_layers, "device": args.device,
                        "hf_revision": getattr(scorer._model.config, "_commit_hash", None),
                        "baseline_F1": baseline, "classes": {}}
        for label, items in corpus.items():
            sentences = sorted({r["reason"] for r in items})
            if not sentences or len(sentences) > 500:
                raise ValueError(f"Invalid unique-sentence count for {label}: {len(sentences)}")
            n = len(sentences)
            candidates = [candidate for candidate in sentences for _ in sentences]
            refs = sentences * n
            print(f"{model_type} {label}: {n} unique texts, {n*n} pairs", flush=True)
            # Author implementation deduplicates embeddings within one score() call.
            _, _, f = scorer.score(candidates, refs, batch_size=args.batch_size)
            matrix = f.cpu().numpy().astype(float).reshape(n, n)
            if not np.isfinite(matrix).all() or not np.all(np.diag(matrix) > 0.99):
                raise ValueError("Invalid BERTScore matrix or self-similarity sanity check")
            np.savez_compressed(args.out / f"{model_type.replace('/', '_')}_{label}_matrix.npz",
                                F1=matrix, sentences=np.array(sentences))
            train = [r for r in items if r["partition"] == "train"]
            val = [r for r in items if r["partition"] == "val"]
            fixed = evaluate_partition(train, val, sentences, matrix, baseline)
            folds = {}
            oof_rows = []
            oof_values = defaultdict(list)
            for fold in sorted({r["fold"] for r in items}):
                tr = [r for r in items if r["fold"] != fold]
                va = [r for r in items if r["fold"] == fold]
                result = evaluate_partition(tr, va, sentences, matrix, baseline)
                if result["status"] == "evaluated":
                    oof_rows.extend(va)
                    for method, values in result.pop("values").items():
                        oof_values[method].extend(values)
                folds[str(fold)] = result
            if fixed["status"] == "evaluated":
                fixed.pop("values")
                if model_type == args.models[0]:
                    deployment["templates"][label] = fixed["templates"]["scene_medoid"]
            model_report["classes"][label] = {"fixed_holdout": fixed, "folds": folds,
                                             "oof": {m: summarize(oof_rows, v, baseline) for m, v in oof_values.items()}}
        report["models"][model_type] = model_report
        (args.out / "report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
        (args.out / "deployment_templates.json").write_text(json.dumps(deployment, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"Finished {model_type}", flush=True)
        del scorer
    print("Text experiment complete; no competition submission modified or uploaded", flush=True)


if __name__ == "__main__":
    main()
