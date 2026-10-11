"""Change only anomaly reasons on a fixed machine-generated submission.

No images, polygons, class labels, object order, or confidence are modified.
The primary text model is the first model in the predeclared experiment.
"""
import argparse
from copy import deepcopy
import hashlib
import importlib.util
import json
from pathlib import Path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--text-report", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    source = json.loads(args.source.read_text(encoding="utf-8"))
    report = json.loads(args.text_report.read_text(encoding="utf-8"))
    primary = next(iter(report["models"]))
    classes = report["models"][primary]["classes"]
    spec = importlib.util.spec_from_file_location("official_format", root / "9_16_train_set/make_submission.py")
    checker = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(checker)
    ids = checker.load_test_list(str(root / "9_30_test_set/test_images.csv"))
    assert set(source) == set(ids)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    manifest = {"source_sha256": hashlib.sha256(args.source.read_bytes()).hexdigest(),
                "primary_model": primary, "scope": "Reasons only; localization predictions unchanged",
                "official_text_score": None, "files": []}
    for method in ("frequency", "instance_medoid", "scene_medoid"):
        result = deepcopy(source)
        changed = 0
        for key, objects in result.items():
            for obj in objects:
                label = obj["label"]
                if label in ("crack", "hotspot"):
                    text = classes[label]["fixed_holdout"]["templates"][method]
                    changed += int(obj.get("reason") != text)
                    obj["reason"] = text
            for before, after in zip(source[key], objects):
                assert {k: v for k, v in before.items() if k != "reason"} == {
                    k: v for k, v in after.items() if k != "reason"}
        path = args.out_dir / f"v2_text_{method}.json"
        path.write_text(json.dumps(result, ensure_ascii=False), encoding="utf-8")
        errors = checker.check(str(path), ids)
        if errors:
            raise ValueError(errors)
        manifest["files"].append({"name": path.name, "changed_reasons": changed,
                                  "sha256": hashlib.sha256(path.read_bytes()).hexdigest()})
    (args.out_dir / "text_candidate_manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(manifest, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
