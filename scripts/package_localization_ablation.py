"""Create a small, self-verifying ZIP of the full localization ablation outputs."""
import argparse
from datetime import datetime
import hashlib
import importlib.metadata
import json
from pathlib import Path
import zipfile


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024*1024), b""):
            digest.update(block)
    return digest.hexdigest()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--root", type=Path, required=True)
    args = parser.parse_args()
    args.out = args.out.resolve()
    args.root = args.root.resolve()
    files = sorted(p for p in args.out.glob("*.json") if p.name != "archive_manifest.json")
    files += sorted(args.out.glob("*.stdout.log"))
    files += sorted(args.out.glob("*.stderr.log"))
    first_attempt = args.out/"first-attempt"
    if first_attempt.is_dir():
        files += sorted(p for p in first_attempt.rglob("*") if p.is_file())
    files = sorted(set(files))
    payload = {"created_local": datetime.now().astimezone().isoformat(),
               "scope": "Frozen-checkpoint localization ablations on 265 grouped validation images",
               "checkpoint_sha256": sha256(args.root/"outputs/pilot-1012/runs/ir_30_5ep/weights/last.pt"),
               "source_sha256": sha256(args.root/"src/localization_ablation.py"),
               "split_sha256": sha256(args.root/"data/split.json"),
               "ultralytics": importlib.metadata.version("ultralytics"),
               "torch": importlib.metadata.version("torch"),
               "opencv_python": importlib.metadata.version("opencv-python"),
               "files": [{"path": p.relative_to(args.out).as_posix(),
                          "bytes": p.stat().st_size, "sha256": sha256(p)} for p in files]}
    manifest_path = args.out/"archive_manifest.json"
    manifest_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2)+"\n", encoding="utf-8")
    archive = args.out/"localization-ablation-2026-10-12.zip"
    with zipfile.ZipFile(archive, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=8) as bundle:
        for path in [*files, manifest_path]:
            bundle.write(path, arcname=path.relative_to(args.out).as_posix())
    print(json.dumps({"archive": str(archive), "archive_bytes": archive.stat().st_size,
                      "payload_files": len(files), "manifest": payload}, ensure_ascii=False))


if __name__ == "__main__":
    main()
