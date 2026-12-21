"""Prepare SolarLens photos, embeddings and optional layers (no browser inference).

python eda/build_upload_pack.py ROOT --demo --references --heatmap-source dinov2
python eda/build_upload_pack.py ROOT --ids train/IR/train_0001 --output DIR

ROOT layout, --model, --submission and heat options follow build_inspector_assets.
Without --ids or --demo include all local train/test images. --references also
rebuilds the local map cache and checks 10 originals. See docs/LOG.md.
"""
import argparse
import base64
import csv
import json
import shutil
import zipfile
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from transformers import AutoImageProcessor, AutoModel

from build_inspector_assets import DINO, VIS, Dino, read, save
from dino_vectors import encode

EDA = Path(__file__).resolve().parent


def encoder(model):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    proc = AutoImageProcessor.from_pretrained(model)
    net = AutoModel.from_pretrained(model).to(device).eval()

    def compute(paths):
        for start in range(0, len(paths), 16):
            images = [Image.open(p).convert("RGB") for p in paths[start:start + 16]]
            vectors = encode(images, proc, net, device)
            if vectors.shape != (len(images), 768) or not np.allclose(np.linalg.norm(vectors, axis=1), 1):
                raise ValueError("Expected unit DINOv2-small vectors of length 768")
            yield from vectors
            if start % 160 == 0:
                print(start + len(images), "/", len(paths), flush=True)
    return compute


def references(data, paths, compute, original):
    ids = [d["id"] for d in data if d["id"] in paths]
    if len(ids) < 10:
        raise ValueError("Need at least 10 original photos")
    vectors = np.stack(list(compute([paths[k] for k in ids])))
    sample = np.linspace(0, len(ids) - 1, 10, dtype=int)
    check = np.stack(list(compute([paths[ids[i]] for i in sample])))
    if original.exists():
        meta = original.with_name("meta.csv")
        if meta.exists():
            with meta.open(encoding="utf-8-sig") as f:
                order = {row["id"]: i for i, row in enumerate(csv.DictReader(f))}
        else:
            # embed.py iterates train/test, EO/IR, then sorted JPG paths.
            keys = sorted((d["id"] for d in data), key=lambda k: (k.startswith("test/"), k))
            order = {key: i for i, key in enumerate(keys)}
        matrix = np.load(original)
        if matrix.shape != (len(order), 768):
            raise ValueError("Expected the complete atlas matrix or its matching meta.csv")
        baseline = matrix[[order[ids[i]] for i in sample]]
        print("Against", original)
    else:
        baseline = vectors[sample]
        print("Fresh recomputation ONLY. Original map vectors unavailable.")
    scores = (baseline * check).sum(1) / (np.linalg.norm(baseline, axis=1) * np.linalg.norm(check, axis=1))
    print([ids[i] for i in sample], scores, flush=True)
    if not np.all(scores >= .999):
        raise ValueError("Consistency check failed")
    packed = base64.b64encode(vectors.astype("<f2").tobytes()).decode()
    save(EDA / "embeddings/reference.json", dict(ids=ids, f16=packed))


def choose_demo(data, paths):
    def take(n, split, defect):
        matches = [d["id"] for d in data if d["m"] == "IR" and d["s"] == split
                   and d["id"] in paths and (d["p"] if split == "test" else d["d"] == defect)]
        if len(matches) < n:
            raise ValueError("Insufficient demo images")
        return [matches[i] for i in np.linspace(0, len(matches)-1, n, dtype=int)]
    return take(10, "test", None) + take(3, "train", "defect") + take(2, "train", "normal")


def build(args):
    out = args.output
    if out.exists() and any(out.iterdir()):
        raise ValueError(f"Choose an empty output folder to avoid stale layers: {out}")
    paths = {}
    for split, directory in [("train", "9_16_train_set"), ("test", "9_30_test_set")]:
        base = args.root / directory
        for mod in ["EO", "IR"]:
            for p in sorted(((base if base.exists() else args.root) / split / mod / "image").glob("*.jpg")):
                paths[f"{split}/{mod}/{p.stem}"] = p
    page = (VIS / "solarlens.html").read_text(encoding="utf-8")
    data = json.JSONDecoder().raw_decode(page.split("const DATA = ", 1)[1])[0]["images"]
    ids = choose_demo(data, paths) if args.demo else args.ids or list(paths)
    if not ids or set(ids) - paths.keys():
        raise ValueError(f"Check photo root and IDs: {set(ids) - paths.keys()}")
    compute = encoder(args.model)
    if args.references:
        references(data, paths, compute, args.original)
    pred = read(args.submission) if args.submission else {}
    attention = Dino(args.model) if args.heatmap_source else None
    if attention or args.heatmap_dir:
        source = DINO if attention else (args.heatmap_dir / "SOURCE.txt").read_text(encoding="utf-8-sig").strip()
        if not source:
            raise ValueError("Missing heatmap model name")
        (out / "heat").mkdir(parents=True, exist_ok=True)
        (out / "heat/SOURCE.txt").write_text(source, encoding="utf-8")
    (out / "images").mkdir(parents=True, exist_ok=True)
    records, predictions = {}, {}
    counts = Counter(paths[k].stem for k in ids)
    for key, vector in zip(ids, compute([paths[k] for k in ids])):
        split, mod, stem = key.split("/")
        path = paths[key]
        name = f"{mod}_{stem}" if counts[stem] > 1 else stem
        if name in records:
            raise ValueError(f"Duplicate upload name: {name}")
        official = f"{split}/{mod}/image/{path.name}"
        records[name] = dict(modality=mod, path=official, vector=vector.tolist())
        shutil.copyfile(path, out / "images" / (name + ".jpg"))
        label = path.parents[1] / "label" / (stem + ".json")
        if label.exists():
            (out / "gt").mkdir(exist_ok=True)
            shutil.copyfile(label, out / "gt" / (name + ".json"))
        elif args.demo and split == "train":
            raise ValueError(f"Missing demo GT: {key}")
        if official in pred:
            predictions[official] = pred[official]
        if attention:
            image = Image.open(path).convert("RGB")
            image.thumbnail((1024, 1024), Image.Resampling.LANCZOS)
            attention.attention(image).save(out / "heat" / (name + ".png"))
        elif args.heatmap_dir:
            png = args.heatmap_dir / (key + ".png")
            if png.exists():
                with Image.open(png) as heat, Image.open(path) as image:
                    if heat.mode != "L" or not np.isclose(heat.width/heat.height, image.width/image.height, rtol=.01):
                        raise ValueError(f"Expected aligned grayscale PNG: {png}")
                    heat.save(out / "heat" / (name + ".png"))
    if predictions:
        save(out / "pred.json", predictions)
    save(out / "embeddings.json", records)
    with zipfile.ZipFile(out.with_suffix(".zip"), "w", zipfile.ZIP_DEFLATED) as archive:
        for p in sorted(out.rglob("*")):
            if p.is_file():
                archive.write(p, p.relative_to(out))
    print(len(records), "photos", out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    subset = parser.add_mutually_exclusive_group()
    subset.add_argument("--demo", action="store_true")
    subset.add_argument("--ids", nargs="+")
    parser.add_argument("--references", action="store_true")
    parser.add_argument("--original", type=Path, default=EDA / "embeddings/dinov2_small.npy")
    parser.add_argument("--submission", type=Path)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--heatmap-dir", type=Path)
    group.add_argument("--heatmap-source", choices=["dinov2"])
    parser.add_argument("--model", default="facebook/dinov2-small")
    parser.add_argument("--output", type=Path, default=VIS / "demo_upload")
    build(parser.parse_args())
