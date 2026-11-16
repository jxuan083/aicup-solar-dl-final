#!/bin/bash
set -euo pipefail
RUN=${RUN:-hs-diff}; FOLD=${FOLD:-A}; MODALITY=${MODALITY:-IR}; NGEN=${NGEN:-2000}; DSTEPS=${DSTEPS:-4000}
OUT=/cache/$RUN; CODE=${CODE:-/data/solar-work}; PROJ=/data/solar-inference-1109/project
TRAIN=$PROJ/9_16_train_set; LGO=/data/solar-lgo-1110
mkdir -p "$OUT"; exec > >(tee -a "$OUT/job.log") 2>&1
echo "$(date -u +%FT%TZ) DIFF run=$RUN fold=$FOLD mod=$MODALITY ngen=$NGEN dsteps=$DSTEPS"
export HF_HOME=/cache/hf PIP_DISABLE_PIP_VERSION_CHECK=1
python -m pip install -q --retries 15 --timeout 180 'transformers>=4.56' timm einops safetensors peft diffusers opencv-python-headless shapely scikit-learn
python -c "import torch,diffusers;print('torch',torch.__version__,'diffusers',diffusers.__version__,'cuda',torch.cuda.is_available())"
ROOT=/tmp/proj; mkdir -p "$ROOT"; cp -r "$CODE/src" "$ROOT/src"
for d in scripts outputs data; do ln -sfn "$CODE/$d" "$ROOT/$d"; done
ln -sfn "$TRAIN" "$ROOT/9_16_train_set"
[ -n "${DIFF_B64:-}" ] && echo "$DIFF_B64" | base64 -d > "$ROOT/src/diffusion_defect.py"
[ -n "${LORA_B64:-}" ] && echo "$LORA_B64" | base64 -d > "$ROOT/src/lora_finetune.py"
[ -n "${AUGMENT_B64:-}" ] && echo "$AUGMENT_B64" | base64 -d > "$ROOT/src/crack_augment.py"
cd "$ROOT"
BANK=$OUT/fold_$FOLD
echo "--- train DDPM + generate (fold $FOLD train only) ---"
python src/diffusion_defect.py --modality "$MODALITY" --train-dir 9_16_train_set/train \
  --split data/lgo/fold_$FOLD.json --out "$BANK" --size 128 --steps "$DSTEPS" --n-generate "$NGEN"
echo "--- fine-tune with diffusion synth-bank ---"
D=$OUT/fold_$FOLD/$MODALITY
python src/lora_finetune.py --modality "$MODALITY" --backbone c-radio-v4-h --full 1 --epochs 8 \
  --candidates "$LGO/fold_$FOLD/$MODALITY/candidates_valid.json" --split data/lgo/fold_$FOLD.json \
  --train-dir 9_16_train_set/train --out "$D" --synth-bank "$BANK/synth_bank.npy"
echo "$(date -u +%FT%TZ) DONE" | tee "$OUT/DONE_$FOLD"
