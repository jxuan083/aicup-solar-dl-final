#!/bin/bash
# One-shot zb job: LoRA fine-tune a VFM backbone for defect ranking over 3 LGO folds.
# Variants via env: MODALITY BACKBONE INPUT_SIZE LORA_R LORA_ALPHA LR EPOCHS AUGMENT RUN.
set -euo pipefail
RUN=${RUN:-solar-lora}
MODALITY=${MODALITY:-IR}
BACKBONE=${BACKBONE:-dinov3-l}
INPUT_SIZE=${INPUT_SIZE:-224x384}
LORA_R=${LORA_R:-16}
LORA_ALPHA=${LORA_ALPHA:-32}
LR=${LR:-2e-4}
EPOCHS=${EPOCHS:-10}
AUGMENT=${AUGMENT:-1}
FULL=${FULL:-0}
SYNTH=${SYNTH:-0}
OUT=/cache/$RUN
CODE=${CODE:-/data/solar-work}
TRAIN=/data/solar-inference-1109/project/9_16_train_set
LGO=/data/solar-lgo-1110
mkdir -p "$OUT"
exec > >(tee -a "$OUT/job.log") 2>&1
echo "$(date -u +%FT%TZ) START run=$RUN mod=$MODALITY bb=$BACKBONE size=$INPUT_SIZE r=$LORA_R lr=$LR ep=$EPOCHS aug=$AUGMENT"

export HF_HOME=/cache/hf PIP_DISABLE_PIP_VERSION_CHECK=1
python -m pip install -q --retries 15 --timeout 120 'transformers>=4.56' timm einops safetensors peft open_clip_torch opencv-python-headless shapely scikit-learn
python -c "import torch,peft;print('torch',torch.__version__,'cuda',torch.cuda.is_available(),'peft',peft.__version__)"

# Private per-job src copy (never overwrite the shared volume: concurrent jobs race on it).
ROOT=/tmp/proj; mkdir -p "$ROOT"
cp -r "$CODE/src" "$ROOT/src"
for d in scripts outputs data; do ln -sfn "$CODE/$d" "$ROOT/$d"; done
ln -sfn "$TRAIN" "$ROOT/9_16_train_set"
if [ -n "${LORA_B64:-}" ]; then echo "$LORA_B64" | base64 -d > "$ROOT/src/lora_finetune.py"; echo "wrote lora_finetune.py (private)"; fi
if [ -n "${AUGMENT_B64:-}" ]; then echo "$AUGMENT_B64" | base64 -d > "$ROOT/src/crack_augment.py"; echo "wrote crack_augment.py (private)"; fi
cd "$ROOT"

for F in A B C; do
  D=$OUT/fold_$F/$MODALITY
  if [ -f "$D/applied/scores.npz" ]; then echo "skip $F"; continue; fi
  echo "$(date -u +%FT%TZ) FOLD $F"
  python src/lora_finetune.py --modality "$MODALITY" --backbone "$BACKBONE" \
    --candidates "$LGO/fold_$F/$MODALITY/candidates_valid.json" \
    --split data/lgo/fold_$F.json --train-dir 9_16_train_set/train \
    --out "$D" --input-size "$INPUT_SIZE" \
    --lora-r "$LORA_R" --lora-alpha "$LORA_ALPHA" --lr "$LR" \
    --epochs "$EPOCHS" --augment "$AUGMENT" --full "$FULL" --synth-paste "$SYNTH"
done
echo "$(date -u +%FT%TZ) DONE" | tee "$OUT/DONE"
