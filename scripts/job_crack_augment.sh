#!/bin/bash
# One-shot zb job: crack copy-paste/augmentation classifier over the 3 LGO folds.
# Variants via env: AUG_PER_CRACK, PASTE_COUNT, RUN.
set -euo pipefail
RUN=${RUN:-solar-crack-aug}
MODALITY=${MODALITY:-EO}
AUG_PER_CRACK=${AUG_PER_CRACK:-8}
PASTE_COUNT=${PASTE_COUNT:-1500}
OUT=/cache/$RUN
CODE=${CODE:-/data/solar-work}
TRAIN=/data/solar-inference-1109/project/9_16_train_set
LGO=/data/solar-lgo-1110
mkdir -p "$OUT"
exec > >(tee -a "$OUT/job.log") 2>&1
echo "$(date -u +%FT%TZ) START aug=$AUG_PER_CRACK paste=$PASTE_COUNT out=$OUT"

export HF_HOME=/cache/hf PIP_DISABLE_PIP_VERSION_CHECK=1
python -m pip install -q --retries 15 --timeout 120 'transformers>=4.56' timm einops safetensors open_clip_torch opencv-python-headless shapely
python -c "import torch;print('torch',torch.__version__,'cuda',torch.cuda.is_available())"

ROOT=/tmp/proj; mkdir -p "$ROOT"
cp -r "$CODE/src" "$ROOT/src"
for d in scripts outputs data; do ln -sfn "$CODE/$d" "$ROOT/$d"; done
ln -sfn "$TRAIN" "$ROOT/9_16_train_set"
if [ -n "${AUGMENT_B64:-}" ]; then echo "$AUGMENT_B64" | base64 -d > "$ROOT/src/crack_augment.py"; echo "wrote crack_augment.py (private)"; fi
cd "$ROOT"

for F in A B C; do
  D=$OUT/fold_$F/$MODALITY
  if [ -f "$D/applied/scores.npz" ]; then echo "skip $F"; continue; fi
  echo "$(date -u +%FT%TZ) FOLD $F"
  python src/crack_augment.py --modality "$MODALITY" \
    --candidates "$LGO/fold_$F/$MODALITY/candidates_valid.json" \
    --split data/lgo/fold_$F.json --train-dir 9_16_train_set/train \
    --out "$D" --input-size 224x384 \
    --aug-per-crack "$AUG_PER_CRACK" --paste-count "$PASTE_COUNT" \
    --epochs 6 --steps-per-epoch 150 --feature-cache /cache/solar-feature-cache
done
echo "$(date -u +%FT%TZ) DONE" | tee "$OUT/DONE"
