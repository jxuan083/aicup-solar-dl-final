"""Data-only protocol for the solar-panel Dinomaly experiment (no GPU imports)."""
import hashlib
import json
from pathlib import Path


UPSTREAM_SHA = "1f252be03a918789b19848f0ca37166e7c28dada"


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def partitions(split, seed=1, official_groups=None):
    """Reserve whole training scenes for normal-only threshold calibration."""
    assignments, groups = split["split"], split["groups"]
    if official_groups is not None and groups != official_groups:
        raise ValueError("Fold groups do not match the organizer's complete group mapping")
    if set(assignments) != set(groups):
        raise ValueError("Each image must have exactly one scene assignment")
    if set(assignments.values()) != {"train", "val"}:
        raise ValueError("Expected train and val only")
    train = sorted(k for k, v in assignments.items() if v == "train")
    val = sorted(k for k, v in assignments.items() if v == "val")
    train_groups = {groups[k] for k in train}
    if train_groups & {groups[k] for k in val}:
        raise ValueError("Outer train/validation scene leakage")
    ordered = sorted(train_groups, key=lambda g: hashlib.sha256(f"{seed}:{g}".encode()).hexdigest())
    if len(ordered) < 2:
        raise ValueError("Need at least two training scenes for calibration")
    calibration_groups = set(ordered[:max(1, len(ordered) // 5)])
    fit = [k for k in train if groups[k] not in calibration_groups]
    calibration = [k for k in train if groups[k] in calibration_groups]
    return fit, calibration, val


def records(label_dir, ids, normals_only=False):
    """Stable object IDs use annotation indices, never post-dedupe row positions."""
    result = []
    for fid in ids:
        shapes = json.loads((Path(label_dir) / f"{fid}.json").read_text(encoding="utf-8-sig"))["shapes"]
        for index, obj in enumerate(shapes):
            label = obj["label"]
            if label not in {"solar_panel", "crack"}:
                raise ValueError(f"Unexpected EO label {label!r}")
            if normals_only and label != "solar_panel":
                continue
            result.append({"file_id": fid, "object_index": index, "label": int(label == "crack"),
                           "points": obj["points"], "panels_in_image": len(shapes)})
    return result


def deterministic_limit(rows, limit, seed):
    if not limit or len(rows) <= limit:
        return rows
    return sorted(rows, key=lambda r: hashlib.sha256(
        f"{seed}:{r['file_id']}:{r['object_index']}".encode()).hexdigest())[:limit]


def rectify_panel(image, points, size):
    """Self-contained version of the project's canonical full-panel geometry.

    Kept here so stale desktop/cloud project snapshots cannot silently select
    different crop implementations or incompatible parameter signatures.
    """
    import cv2
    import numpy as np
    points=np.asarray(points,dtype=np.float32)
    if points.ndim!=2 or points.shape[1]!=2 or len(points)<3 or not np.isfinite(points).all():
        raise ValueError("Invalid panel polygon")
    rect=cv2.minAreaRect(points)
    if min(rect[1])<.25:
        raise ValueError("Degenerate panel polygon")
    corners=cv2.boxPoints(rect)
    center=corners.mean(axis=0)
    corners=corners[np.argsort(np.arctan2(corners[:,1]-center[1],corners[:,0]-center[0]))]
    corners=np.roll(corners,-int(np.argmin(corners.sum(axis=1))),axis=0)
    width,height=size,size
    target=np.float32([[0,0],[width-1,0],[width-1,height-1],[0,height-1]])
    patch=cv2.warpPerspective(image,cv2.getPerspectiveTransform(corners,target),(width,height),
        flags=cv2.INTER_LINEAR,borderMode=cv2.BORDER_CONSTANT)
    w,h=np.linalg.norm(corners[1]-corners[0]),np.linalg.norm(corners[3]-corners[0])
    return patch if h>=w else cv2.rotate(patch,cv2.ROTATE_90_CLOCKWISE)


def write_json(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    temporary.replace(path)
