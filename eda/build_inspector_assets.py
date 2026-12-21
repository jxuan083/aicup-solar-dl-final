"""Build local SolarLens layers (Pillow, numpy, opencv-python).

python eda/build_inspector_assets.py ROOT [--submission predictions.json]
    [--heatmap-dir DIR | --heatmap-source dinov2] [--model facebook/dinov2-small]

ROOT contains 9_16_train_set/train and 9_30_test_set/test (or train and test).
DIR contains SOURCE.txt and 8-bit grayscale <split>/<modality>/<stem>.png.
DINOv2 requires torch, transformers and scipy>=1.9. No center crop for heatmaps.
Pass --model with --heatmap-dir to compute panel centers independently of
the supplied heatmaps, or reuse the existing output's matching panel index. The full train set is needed for panel reconstruction.
Serve artifacts/visuals over HTTP after building. Each run replaces the asset index.
"""
import argparse
import base64
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

VIS = Path(__file__).resolve().parents[1] / "artifacts/visuals"
DINO = "DINOv2-small · 最後一層 CLS 注意力（暫用的通用 backbone 注意力，非瑕疵決策模型依據）"


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def save(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")


def convert(objects, scale, prediction=False):
    rows = []
    for obj in objects:
        points = np.asarray(obj["points"], dtype=float) * scale
        if len(points) == 2:
            (x, y), (u, v) = points
            points = np.array([[x, y], [u, y], [u, v], [x, v]])
        row = dict(label=obj["label"], points=points.round(3).tolist())
        if prediction:
            # Official submissions have no mandatory confidence field.
            score = obj.get("score", obj.get("confidence"))
            if score is not None and not 0 <= score <= 1:
                raise ValueError(f"Invalid score: {score}")
            row.update(score=score, box=[*points.min(0), *points.max(0)])
        rows.append(row)
    return rows


def rectify(image, points):
    """Same perspective transform as eda/slices.py (which runs on import)."""
    p = np.float32(points)
    if len(p) != 4:
        p = cv2.boxPoints(cv2.minAreaRect(p))
    s, d = p.sum(1), np.diff(p, axis=1).ravel()
    q = p[[s.argmin(), d.argmin(), s.argmax(), d.argmax()]]
    upright = np.linalg.norm(q[1] - q[0]) <= np.linalg.norm(q[3] - q[0])
    w, h = (96, 160) if upright else (160, 96)
    matrix = cv2.getPerspectiveTransform(q, np.float32([[0, 0], [w, 0], [w, h], [0, h]]))
    crop = cv2.warpPerspective(image, matrix, (w, h))
    return crop if upright else cv2.rotate(crop, cv2.ROTATE_90_CLOCKWISE)


def signature(crop):
    return cv2.resize(crop, (24, 40), interpolation=cv2.INTER_AREA).astype("float32")


class Dino:
    def __init__(self, model):
        import torch
        from transformers import AutoImageProcessor, AutoModel

        self.torch = torch
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.processor = AutoImageProcessor.from_pretrained(model, use_fast=False)
        self.net = AutoModel.from_pretrained(model, attn_implementation="eager").to(self.device).eval()

    def attention(self, image):
        # Preserve the whole field of view, aligned to the 14 px patch grid.
        w, h = [max(1, round(v * 32 / max(image.size))) for v in image.size]
        pixels = self.processor(images=image.resize((w * 14, h * 14)), do_resize=False,
                                do_center_crop=False, return_tensors="pt").pixel_values
        with self.torch.inference_mode():
            out = self.net(pixels.to(self.device), output_attentions=True)
            heat = out.attentions[-1][0, :, 0, 1:].mean(0).reshape(h, w).cpu().numpy()
        heat = cv2.resize(heat, image.size, interpolation=cv2.INTER_LINEAR)
        return Image.fromarray(cv2.normalize(heat, None, 0, 255, cv2.NORM_MINMAX, cv2.CV_8U))

    def features(self, crops):
        torch = self.torch
        batches = []
        with torch.inference_mode():
            for start in range(0, len(crops), 64):
                images = [Image.fromarray(c[..., ::-1]) for c in crops[start:start + 64]]
                pixels = self.processor(images=images, return_tensors="pt").pixel_values
                out = self.net(pixels.to(self.device)).last_hidden_state
                features = torch.cat([out[:, 0], out[:, 1:].mean(1)], 1)
                batches.append(torch.nn.functional.normalize(features, dim=1).cpu().numpy())
        return np.concatenate(batches)


def recover_centers(features, members, slices, representatives):
    """Estimate original centers without rerunning platform-dependent KMeans.

    Seed with the nine closest panels. Alternate constrained assignment and
    averaging, enforcing every published source, count and defect count.
    """
    from scipy.optimize import Bounds, LinearConstraint, milp
    from scipy.sparse import coo_matrix

    edges, constraints, rows, cols = [], [], [], []

    def require(indices, lo, hi):
        rows.extend([len(constraints)] * len(indices))
        cols.extend(indices)
        constraints.append((lo, hi))

    by_slice = [[] for _ in slices]
    by_file = {(j, f): [] for j, s in enumerate(slices) for f in s["files"]}
    for i, (stem, label, _, _) in enumerate(members):
        choices = []
        for j, s in enumerate(slices):
            if (j, stem) in by_file and (label == "solar_panel" or s["n_defect"]):
                choices.append(len(edges))
                by_file[j, stem].append(len(edges))
                by_slice[j].append(len(edges))
                edges.append((i, j))
        require(choices, 1, 1)
    for choices in by_file.values():
        require(choices, 1, np.inf)
    for j, s in enumerate(slices):
        require(by_slice[j], s["n"], s["n"])
        bad = [e for e in by_slice[j] if members[edges[e][0]][1] != "solar_panel"]
        require(bad, s["n_defect"], s["n_defect"])
        for i in representatives[j]:
            require([edges.index((i, j))], 1, 1)
    matrix = coo_matrix((np.ones(len(rows)), (rows, cols)), shape=(len(constraints), len(edges)))
    limits = LinearConstraint(matrix, *np.array(constraints).T)
    centers = np.array([features[r[:9]].mean(0) for r in representatives])
    images, groups = np.array(edges).T
    for _ in range(20):
        cost = ((features[images] - centers[groups])**2).sum(1)
        result = milp(cost, integrality=1, bounds=Bounds(0, 1), constraints=limits)
        if not result.success:
            raise ValueError("Cannot reconstruct slice membership: " + result.message)
        chosen = result.x > .5
        # Edges are grouped by panel, with exactly one selected per panel.
        labels = groups[chosen]
        updated = np.array([features[labels == k].mean(0) for k in range(len(slices))])
        if np.array_equal(updated, centers):
            break
        centers = updated
    distances = np.square(centers).sum(1) - 2 * features @ centers.T
    nearest = distances.argmin(1)
    print("Panels consistent with nearest center:", (nearest == labels).sum(), "/", len(labels), flush=True)
    return centers, labels


def panel_grid(out, index, members, groups, slices):
    """Render the same GT quadrilaterals on photo and heat layers."""
    folder = out / "mosaic"
    folder.mkdir(exist_ok=True)
    for j, s in enumerate(slices):
        indices = [i for i in np.flatnonzero(groups == j) if members[i][3] is not None]
        if not indices:
            continue
        cols = min(10, len(indices))
        grid = np.full((((len(indices)+cols-1)//cols)*100, cols*60, 3), 248, np.uint8)
        for pos, i in enumerate(indices):
            color = cv2.applyColorMap(members[i][3], cv2.COLORMAP_VIRIDIS)
            tile = cv2.addWeighted(members[i][2], .45, color, .55, 0)
            y, x = pos//cols*100, pos%cols*60
            grid[y:y+98, x:x+58] = cv2.resize(tile, (58,98), interpolation=cv2.INTER_AREA)
        cv2.imwrite(str(folder / (s["id"] + ".jpg")), grid)
        index.setdefault("grids", {})[s["id"]] = len(indices)


def index_panels(data, panels, index, dino, out):
    """Recover image IDs by comparing rectified GT crops with the embedded JPEGs."""
    rng = np.random.default_rng(0)
    for mod in ("EO", "IR"):
        rows = panels.get(mod, [])
        slices = [s for s in data["slices"] if s["modality"] == mod]
        normal = [r for r in rows if r[1] == "solar_panel"]
        bad = [r for r in rows if r[1] != "solar_panel"]
        n = data["n_normal_sampled"]
        if len(normal) < n or len(bad) != sum(s["n_defect"] for s in slices):
            continue
        members = [normal[i] for i in rng.choice(len(normal), n, replace=False)] + bad
        by_file = {}
        for i, (stem, _, _, _) in enumerate(members):
            by_file.setdefault(stem, []).append(i)
        if set(by_file) != {f for s in slices for f in s["files"]}:
            print(mod, "training sample differs, skipping panel index")
            continue
        signatures = np.array([signature(r[2]) for r in members])
        representatives = []
        for s in slices:
            candidates = [i for f in s["files"] for i in by_file[f]]
            sources, matches = [], []
            for url in s["mosaic"] + s["defect_examples"]:
                raw = np.frombuffer(base64.b64decode(url.split(",")[1]), np.uint8)
                target = signature(cv2.imdecode(raw, cv2.IMREAD_COLOR))
                errors = np.mean((signatures[candidates] - target)**2, axis=(1, 2, 3))
                best = errors.argmin()
                match = candidates[best]
                matches.append(match)
                sources.append(f"train/{mod}/{members[match][0]}" if errors[best] < 100 else None)
            representatives.append(matches)
            index["sources"][s["id"]] = sources
        missing = sum(index["sources"][s["id"]].count(None) for s in slices)
        print(mod, "unmatched panels", missing, flush=True)
        if dino and not missing:
            features = dino.features([r[2] for r in members])
            centers, groups = recover_centers(features, members, slices, representatives)
            panel_grid(out, index, members, groups, slices)
            for s, center in zip(slices, centers):
                index["centers"][s["id"]] = center.tolist()


def build(args):
    page = (VIS / "solarlens.html").read_text(encoding="utf-8")
    data, _ = json.JSONDecoder().raw_decode(page.split("const DATA = ", 1)[1])
    pred = read(args.submission) if args.submission else {}
    out = args.output
    index = dict(images={}, sources={}, centers={})
    source = dino = None
    if args.heatmap_source or args.model:
        try:
            dino = Dino(args.model or "facebook/dinov2-small")
            if args.heatmap_source:
                source = DINO
        except (ImportError, OSError, RuntimeError) as exc:
            print(exc)
            index["heatError"] = "DINOv2 套件或權重無法載入"
    if args.heatmap_dir:
        index.pop("heatError", None)
        source = (args.heatmap_dir / "SOURCE.txt").read_text(encoding="utf-8-sig").strip()
        if not source:
            raise ValueError("Empty heatmap SOURCE.txt")
    if source:
        (out / "heat").mkdir(parents=True, exist_ok=True)
        (out / "heat/SOURCE.txt").write_text(source, encoding="utf-8")

    panels = {}
    if source:
        index["heatSource"] = source
    for item in sorted(data["images"], key=lambda i: i["id"]):
        key, split, mod, stem = (item[k] for k in ("id", "s", "m", "f"))
        if args.ids and key not in args.ids:
            continue
        root = args.root / ("9_16_train_set" if split == "train" else "9_30_test_set")
        folder = (root if root.exists() else args.root) / split / mod
        path = folder / "image" / (stem + ".jpg")
        if not path.exists():
            continue
        layers = index["images"][key] = []
        bgr = cv2.imread(str(path))
        h, w = bgr.shape[:2]
        size = tuple(round(v * 1024 / max(w, h)) for v in (w, h))
        image = Image.fromarray(bgr[..., ::-1]).resize(size, Image.Resampling.LANCZOS)
        jpg = out / "img" / (key + ".jpg")
        jpg.parent.mkdir(parents=True, exist_ok=True)
        image.save(jpg, quality=90)
        label = folder / "label" / (stem + ".json")
        if split == "train" and label.exists():
            gt = read(label)
            scale = np.divide(size, [gt["imageWidth"], gt["imageHeight"]])
            save(out / "gt" / (key + ".json"), convert(gt["shapes"], scale))
            layers.append("gt")
        official = f"{split}/{mod}/image/{path.name}"
        if official in pred:
            save(out / "pred" / (key + ".json"), convert(pred[official], np.divide(size, [w, h]), True))
            layers.append("pred")
        heat = None
        if dino and args.heatmap_source:
            heat = dino.attention(image)
        elif args.heatmap_dir:
            png = args.heatmap_dir / (key + ".png")
            if png.exists():
                with Image.open(png) as raw:
                    if raw.mode != "L":
                        raise ValueError(f"Expected 8-bit grayscale: {png}")
                    heat = raw.resize(size, Image.Resampling.BILINEAR)
        if heat is not None:
            dest = out / "heat" / (key + ".png")
            dest.parent.mkdir(parents=True, exist_ok=True)
            heat.save(dest)
            layers.append("heat")
        if "gt" in layers:
            plane = np.asarray(heat) if heat is not None else None
            for obj in gt["shapes"]:
                crop = rectify(bgr, obj["points"])
                overlay = rectify(plane, np.asarray(obj["points"]) * scale) if plane is not None else None
                panels.setdefault(mod, []).append((stem, obj["label"], crop, overlay))
        if len(index["images"]) % 200 == 0:
            print(key, len(index["images"]), flush=True)
    index_panels(data, panels, index, dino, out)
    manifest = out / "index.json"
    if not dino and manifest.exists() and index["sources"]:
        old = read(manifest)
        if old.get("sources") == index["sources"]:
            index["centers"] = old.get("centers", {})
    save(manifest, index)
    print(len(index["images"]), "images")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--submission", type=Path)
    parser.add_argument("--ids", nargs="+", help="Optional subset of full image IDs")
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--heatmap-dir", type=Path)
    group.add_argument("--heatmap-source", choices=["dinov2"])
    parser.add_argument("--model", help="Hugging Face ID or local path to DINOv2-small")
    parser.add_argument("--output", type=Path, default=VIS / "inspector")
    build(parser.parse_args())
