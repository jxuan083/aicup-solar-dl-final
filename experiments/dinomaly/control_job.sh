#!/usr/bin/env bash
set -euo pipefail
ROOT=/cache/solar-dinomaly-1130
OUT="$ROOT/controlled-nn-1201"
mkdir -p "$OUT"
exec > >(tee -a "$OUT/job.log") 2>&1
export PIP_DISABLE_PIP_VERSION_CHECK=1 OMP_NUM_THREADS=8 MPLBACKEND=Agg PYTHONUNBUFFERED=1
cp /workspace/nn_control.py "$ROOT/code/nn_control.py"
cp /workspace/control-requirements.txt "$ROOT/code/control-requirements.txt"
python -m pip install -q --retries 4 --timeout 60 -r "$ROOT/code/control-requirements.txt"
python "$ROOT/code/prepare_weights.py" --upstream "$ROOT/upstream"
python -m pip freeze > "$OUT/environment.txt"
python "$ROOT/code/nn_control.py" --root "$ROOT"
python - <<'PY'
from pathlib import Path
import zipfile
root=Path('/cache/solar-dinomaly-1130')
with zipfile.ZipFile(root/'controlled-nn-1201.zip','w',zipfile.ZIP_DEFLATED) as z:
    for p in (root/'controlled-nn-1201').rglob('*'):
        if p.is_file() and p.suffix in {'.json','.npz','.txt','.log'}:
            z.write(p,p.relative_to(root))
print('CONTROL_DONE',flush=True)
PY
