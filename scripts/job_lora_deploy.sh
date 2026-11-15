#!/bin/bash
# Deploy job: fine-tune hotspot on ALL train data, apply to the test quad candidates.
# Variants via env: BACKBONE INPUT_SIZE LORA_R LORA_ALPHA LR EPOCHS FULL RUN.
set -euo pipefail
RUN=${RUN:-hs-deploy}
MODALITY=${MODALITY:-IR}
BACKBONE=${BACKBONE:-dinov3-l}
INPUT_SIZE=${INPUT_SIZE:-224x384}
LORA_R=${LORA_R:-32}
LORA_ALPHA=${LORA_ALPHA:-64}
LR=${LR:-2e-4}
EPOCHS=${EPOCHS:-12}
FULL=${FULL:-0}
OUT=/cache/$RUN
CODE=${CODE:-/data/solar-work}
PROJ=/data/solar-inference-1109/project
TRAIN=$PROJ/9_16_train_set
QUAD=$PROJ/outputs/submission-1109/${MODALITY}_test_quad.json
IMGDIR=$PROJ/9_30_test_set/test/$MODALITY/image
mkdir -p "$OUT"
exec > >(tee -a "$OUT/job.log") 2>&1
echo "$(date -u +%FT%TZ) DEPLOY run=$RUN bb=$BACKBONE size=$INPUT_SIZE r=$LORA_R lr=$LR ep=$EPOCHS full=$FULL"

export HF_HOME=/cache/hf PIP_DISABLE_PIP_VERSION_CHECK=1
python -m pip install -q --retries 15 --timeout 120 'transformers>=4.56' timm einops safetensors peft open_clip_torch opencv-python-headless shapely scikit-learn
python -c "import torch,peft;print('torch',torch.__version__,'cuda',torch.cuda.is_available())"

# Private per-job src copy.
ROOT=/tmp/proj; mkdir -p "$ROOT"
cp -r "$CODE/src" "$ROOT/src"
for d in scripts outputs data; do ln -sfn "$CODE/$d" "$ROOT/$d"; done
ln -sfn "$TRAIN" "$ROOT/9_16_train_set"
if [ -n "${LORA_B64:-}" ]; then echo "$LORA_B64" | base64 -d > "$ROOT/src/lora_finetune.py"; echo "wrote lora_finetune.py"; fi
if [ -n "${AUGMENT_B64:-}" ]; then echo "$AUGMENT_B64" | base64 -d > "$ROOT/src/crack_augment.py"; echo "wrote crack_augment.py"; fi
cd "$ROOT"

D=$OUT/$MODALITY
python src/lora_finetune.py --modality "$MODALITY" --backbone "$BACKBONE" \
  --train-dir 9_16_train_set/train --deploy 1 \
  --quad "$QUAD" --image-dir "$IMGDIR" \
  --out "$D" --input-size "$INPUT_SIZE" \
  --lora-r "$LORA_R" --lora-alpha "$LORA_ALPHA" --lr "$LR" \
  --epochs "$EPOCHS" --augment 1 --full "$FULL"
echo "$(date -u +%FT%TZ) DONE" | tee "$OUT/DONE"
