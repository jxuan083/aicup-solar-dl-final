"""Inline scripts and compact references. Keep private demo layers in ignored output."""
import base64
import json
from pathlib import Path

EDA = Path(__file__).resolve().parent


def b64(path):
    return base64.b64encode(path.read_bytes()).decode()


def render(data, dst, previous=""):
    dst = Path(dst)
    cache = EDA / "embeddings/reference.json"
    original = EDA / "embeddings/dinov2_small.npy"
    if not previous and original.exists():
        # build_solarlens.py preserves the order of the co-generated meta.csv.
        import numpy as np
        matrix = np.load(original)
        if matrix.shape != (len(data["images"]), 768):
            raise ValueError("Atlas matrix must match meta.csv")
        refs = dict(ids=[d["id"] for d in data["images"]],
                    f16=base64.b64encode(matrix.astype("<f2").tobytes()).decode())
    elif cache.exists():
        refs = json.loads(cache.read_text(encoding="utf8"))
    elif "const REFERENCES = " in previous:
        refs, _ = json.JSONDecoder().raw_decode(previous.split("const REFERENCES = ", 1)[1])
    else:
        raise FileNotFoundError("Run build_upload_pack.py with --references first")
    if set(refs["ids"]) - {d["id"] for d in data["images"]}:
        raise ValueError("Reference IDs do not match map")
    html = (EDA / "solarlens_template.html").read_text(encoding="utf8")
    for lib in ("d3", "jszip"):
        notice = (EDA / f"vendor/{lib}.LICENSE").read_text(encoding="utf8")
        script = (EDA / f"vendor/{lib}.min.js").read_text(encoding="utf8")
        html = html.replace(f"/*__vendor/{lib}.min.js__*/", f"/*{notice}*/\n{script}")
    for name in ["demo.css", "demo.js"]:
        html = html.replace(f"/*__{name}__*/", (EDA / name).read_text(encoding="utf-8-sig"))
    html = html.replace("/*__DATA__*/null", json.dumps(data, ensure_ascii=False))
    html = html.replace("/*__REFERENCES__*/null", json.dumps(refs))
    dst.write_text(html, encoding="utf8", newline="\n")

    archive = dst.parent / "demo_upload.zip"
    assets = dst.parent / "inspector"
    if archive.exists() and (assets / "index.json").exists():
        index = json.loads((assets / "index.json").read_text(encoding="utf8"))
        index["embedded"] = {k: "data:image/jpeg;base64," + b64(assets / f"mosaic/{k}.jpg")
                             for k in index.get("grids", {})}
        index["images"] = {}
        bundle = json.dumps(dict(zip=b64(archive), index=index)).replace("</", "<\\/")
        dst.with_name("solarlens-offline.html").write_text(
            html.replace("/*__BUNDLE__*/null", bundle), encoding="utf8", newline="\n")
