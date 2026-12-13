"""Rebuild artifacts/visuals/solarlens.html from eda/solarlens_template.html, reusing the data already embedded
in the current artifacts/visuals/solarlens.html. Use it when only the front-end template changed and
eda/embeddings/ (needed by build_solarlens.py) is not on this machine. No model or feature extraction is run.

    python eda/rebuild_solarlens_from_artifact.py
"""
import json
import os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DST = os.path.join(ROOT, "artifacts/visuals/solarlens.html")
TPL = os.path.join(ROOT, "eda/solarlens_template.html")
KEY = "const DATA = "

page = open(DST, encoding="utf-8").read()
data, _ = json.JSONDecoder().raw_decode(page[page.index(KEY) + len(KEY):])
tpl = open(TPL, encoding="utf-8").read()
assert "/*__DATA__*/null" in tpl, "template has no data placeholder"
open(DST, "w", encoding="utf-8").write(tpl.replace("/*__DATA__*/null", json.dumps(data, ensure_ascii=False)))
print("written", os.path.relpath(DST, ROOT), len(data["images"]), "images", len(data["slices"]), "slices")
