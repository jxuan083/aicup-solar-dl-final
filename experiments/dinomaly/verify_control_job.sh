#!/usr/bin/env bash
set -euo pipefail
ROOT=/cache/solar-dinomaly-1130
OUT="$ROOT/controlled-nn-1201"
export PIP_DISABLE_PIP_VERSION_CHECK=1 OMP_NUM_THREADS=8 MPLBACKEND=Agg PYTHONUNBUFFERED=1
exec > >(tee -a "$OUT/diagnostic.log") 2>&1
python -m pip install -q --retries 4 --timeout 60 -r "$ROOT/code/control-requirements.txt"
python "$ROOT/code/prepare_weights.py" --upstream "$ROOT/upstream"
python "$ROOT/code/render_control.py" --root "$ROOT"
python - <<'PY'
from pathlib import Path
import zipfile
root=Path('/cache/solar-dinomaly-1130')
with zipfile.ZipFile(root/'controlled-nn-1201.zip','w',zipfile.ZIP_DEFLATED) as z:
    for p in (root/'controlled-nn-1201').rglob('*'):
        if p.is_file() and p.suffix in {'.json','.npz','.txt','.log','.jpg'}:
            z.write(p,p.relative_to(root))
print('CONTROL_VERIFIED_AND_EXPORTED',flush=True)
PY
