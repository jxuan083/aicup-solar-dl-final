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


def write_json(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    temporary.replace(path)
