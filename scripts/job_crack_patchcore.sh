#!/bin/bash
# One-shot zb job: PatchCore crack anomaly detection on EO over the 3 LGO folds.
set -euo pipefail
RUN=${RUN:-solar-crack-patchcore}
OUT=/cache/$RUN
CODE=${CODE:-/data/solar-work}
TRAIN=/data/solar-inference-1109/project/9_16_train_set
LGO=/data/solar-lgo-1110
mkdir -p "$OUT"
exec > >(tee -a "$OUT/job.log") 2>&1
echo "$(date -u +%FT%TZ) START patchcore out=$OUT"

export HF_HOME=/cache/hf PIP_DISABLE_PIP_VERSION_CHECK=1
python -m pip install -q --retries 15 --timeout 120 'transformers>=4.56' timm einops safetensors open_clip_torch opencv-python-headless shapely
python -c "import torch;print('torch',torch.__version__,'cuda',torch.cuda.is_available())"

# Persist the PatchCore script to the code volume if the launcher passed it.
if [ -n "${PATCHCORE_B64:-}" ]; then
  echo "$PATCHCORE_B64" | base64 -d > "$CODE/src/crack_patchcore.py"
  echo "wrote $CODE/src/crack_patchcore.py"
fi
ROOT=/tmp/proj; mkdir -p "$ROOT"
for d in scripts src outputs data; do ln -sfn "$CODE/$d" "$ROOT/$d"; done
ln -sfn "$TRAIN" "$ROOT/9_16_train_set"
cd "$ROOT"

for F in A B C; do
  D=$OUT/fold_$F/EO
  if [ -f "$D/applied/scores.npz" ]; then echo "skip $F"; continue; fi
  echo "$(date -u +%FT%TZ) FOLD $F"
  python src/crack_patchcore.py \
    --candidates "$LGO/fold_$F/EO/candidates_valid.json" \
    --split data/lgo/fold_$F.json \
    --train-dir 9_16_train_set/train \
    --image-dir 9_16_train_set/train/EO/image \
    --label-dir 9_16_train_set/train/EO/label \
    --out "$D" --input-size 224x384 --bank-size 40000 --agg-q 0.999 --max-normal-images 400
done
echo "$(date -u +%FT%TZ) DONE" | tee "$OUT/DONE"
