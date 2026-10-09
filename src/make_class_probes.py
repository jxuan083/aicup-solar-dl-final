"""Relabel saved automatic polygons to isolate crack/hotspot score weights.

No image processing, inference, or manual test annotation is performed.
Empty reasons intentionally keep text out of this experiment.
"""
import hashlib
import importlib.util
import json
from pathlib import Path


def main():
    root = Path(__file__).resolve().parents[1]
    source = root / "submissions/probe1_mask_panels_all.json"
    data = json.loads(source.read_text())
    assert all("/EO/" in k or "/IR/" in k for k in data)
    spec = importlib.util.spec_from_file_location(
        "official_format", root / "9_16_train_set/make_submission.py")
    validator = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(validator)
    ids = validator.load_test_list(str(root / "9_30_test_set/test_images.csv"))
    assert set(ids) == set(data), "Source must cover the complete test key manifest"
    manifest = {"source_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
                "csv_origin": "Generated from distributed test filenames; not official CSV original",
                "reason": "", "files": []}
    for name, modalities in [
        ("probe4_EO_all_crack.json", {"EO"}),
        ("probe5_IR_all_hotspot.json", {"IR"}),
        ("probe6_EO_crack_IR_hotspot.json", {"EO", "IR"}),
    ]:
        out = {}
        for key, objects in data.items():
            mod = "EO" if "/EO/" in key else "IR"
            out[key] = [{"label": "crack" if mod == "EO" else "hotspot",
                         "points": o["points"], "reason": ""} for o in objects] if mod in modalities else []
            assert [o["points"] for o in out[key]] == (
                [o["points"] for o in objects] if mod in modalities else [])
        target = root / "submissions" / name
        target.write_text(json.dumps(out, ensure_ascii=False))
        errors = validator.check(str(target), ids)
        if errors:
            raise ValueError(errors)
        manifest["files"].append({"name": name, "sha256": hashlib.sha256(target.read_bytes()).hexdigest(),
                                  "images": len(out), "objects": sum(map(len, out.values()))})
    # Combined submission must be the disjoint union of the two single-modality files.
    a, b, both = [json.loads((root / "submissions" / f["name"]).read_text())
                  for f in manifest["files"]]
    assert all(both[k] == a[k] + b[k] for k in data)
    (root / "submissions/class_probe_manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2))
    print(json.dumps(manifest, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
