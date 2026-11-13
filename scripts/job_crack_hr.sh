#!/bin/bash
# One-shot zb job: frozen C-RADIOv4-H EO crack classifier at a higher input size on LGO folds.
# Reuses LGO 1110 candidates; writes classifier + applied scores to /cache/$RUN; exits when done.
# Launch: zb launch -k job --image pytorch --gpu h100:1 --ttl 3h --workdir STAGE_DIR \
#   --volume pl-aspire-work:/data --volume qwen38-model-cache:/cache \
#   --env SIZE=448x768 --run 'bash /workspace/scripts/job_crack_hr.sh'
# Without --workdir (its S3 mount can time out): --env CODE=/data/solar-work \
#   --env JOB_B64="$(base64 < scripts/job_crack_hr.sh)" --run 'echo "$JOB_B64" | base64 -d > /tmp/job.sh && bash /tmp/job.sh'
set -euo pipefail
SIZE=${SIZE:-448x768}
BACKBONE=${BACKBONE:-c-radio-v4-h}
RUN=${RUN:-solar-crack-${BACKBONE}-$SIZE}
OUT=/cache/$RUN
LGO=/data/solar-lgo-1110
TRAIN=/data/solar-inference-1109/project/9_16_train_set
mkdir -p "$OUT"
exec > >(tee -a "$OUT/job.log") 2>&1
echo "$(date -u +%FT%TZ) START size=$SIZE out=$OUT"

# /data has ~2GB free; keep the 3.9GB C-RADIO download on the 100GB cache volume.
export HF_HOME=/cache/hf PIP_DISABLE_PIP_VERSION_CHECK=1
python -m pip install -q --retries 15 --timeout 120 'transformers>=4.56' timm einops safetensors \
  open_clip_torch opencv-python-headless shapely scikit-learn
python -c "import torch, transformers; print('torch', torch.__version__, 'tf', transformers.__version__, 'cuda', torch.cuda.is_available())"

# Writable project root: code from $CODE (repo copy on a volume or --workdir), data via symlinks.
CODE=${CODE:-/workspace}
ROOT=/tmp/proj
mkdir -p "$ROOT"
for d in scripts src data outputs; do ln -sfn "$CODE/$d" "$ROOT/$d"; done
ln -sfn "$TRAIN" "$ROOT/9_16_train_set"
cd "$ROOT"

for F in A B C; do
  D=$OUT/fold_$F/EO
  mkdir -p "$D"
  if [ -f "$D/applied/scores.npz" ]; then echo "skip $F"; continue; fi
  cp "$LGO/fold_$F/EO/candidates_valid.json" "$D/candidates_valid.json"
  echo "$(date -u +%FT%TZ) TRAIN $F"
  python src/vfm_panel_probe.py --modality EO --split data/lgo/fold_$F.json \
    --candidates "$D/candidates_valid.json" --out "$D/classifier" --epochs 6 --steps-per-epoch 150 \
    --batch-size 128 --positive-sampling .5 --view-mode full --pooling max --loss bce \
    --augmentation standard --backbone "$BACKBONE" --input-size "$SIZE" \
    --feature-batch-size 64 --feature-cache /cache/solar-feature-cache
  python - "$D" <<'PY'
import json, sys
from pathlib import Path
d = Path(sys.argv[1])
(d / 'templates.json').write_text(json.dumps({'templates': {'crack': '太陽能板表面有裂痕。'}}, ensure_ascii=False))
PY
  echo "$(date -u +%FT%TZ) APPLY $F"
  python src/apply_vfm_probe.py --modality EO --partition val --weights "$D/classifier/model.pt" \
    --candidates "$D/candidates_valid.json" --split data/lgo/fold_$F.json \
    --image-dir 9_16_train_set/train/EO/image --templates "$D/templates.json" --out "$D/applied" \
    --feature-cache /cache/solar-feature-cache --batch-size 64
done
echo "$(date -u +%FT%TZ) DONE" | tee "$OUT/DONE"
