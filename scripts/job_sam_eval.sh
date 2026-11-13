#!/bin/bash
# One-shot zb job: SAM box-prompt refinement eval on LGO validation panels vs the dedupe baseline.
# Reads LGO 1110 candidates + GT; writes report to /cache/$RUN. Exits when done.
# Launch: zb launch -k job --image pytorch --gpu h100:1 --ttl 3h --max-restarts 0 \
#   --volume pl-aspire-work:/data --volume qwen38-model-cache:/cache --env CODE=/data/solar-work \
#   --env JOB_B64="$(base64 < scripts/job_sam_eval.sh)" \
#   --run 'echo "$JOB_B64" | base64 -d > /tmp/job.sh && bash /tmp/job.sh'
set -euo pipefail
RUN=${RUN:-solar-sam-eval}
MAXIMG=${MAXIMG:-100}
GRIDFLAG=${GRIDFLAG:-}        # set GRIDFLAG=--grid for the full sweep
OUT=/cache/$RUN
CODE=${CODE:-/data/solar-work}
TRAIN=/data/solar-inference-1109/project/9_16_train_set
mkdir -p "$OUT"
exec > >(tee -a "$OUT/job.log") 2>&1
echo "$(date -u +%FT%TZ) START sam-eval max_images=$MAXIMG grid='$GRIDFLAG' out=$OUT"

export HF_HOME=/cache/hf PIP_DISABLE_PIP_VERSION_CHECK=1
python -m pip install -q --retries 15 --timeout 120 'transformers>=4.56' opencv-python-headless shapely pillow
python -c "import torch, transformers; print('torch', torch.__version__, 'tf', transformers.__version__, 'cuda', torch.cuda.is_available())"

ROOT=/tmp/proj
mkdir -p "$ROOT"
for d in scripts src outputs; do ln -sfn "$CODE/$d" "$ROOT/$d"; done
ln -sfn "$TRAIN" "$ROOT/9_16_train_set"
ln -sfn /data/solar-lgo-1110 "$ROOT/lgo1110"
cd "$ROOT"

python -B scripts/sam_refine.py --eval $GRIDFLAG --root "$ROOT" --lgo-out lgo1110 \
  --modalities EO IR --max-images "$MAXIMG" --report "$OUT/report.json"
echo "$(date -u +%FT%TZ) DONE" | tee "$OUT/DONE"
