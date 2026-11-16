#!/bin/bash
# MIL (whole-module + hi-res tiles) classifier. MODE=lgo (3 folds, validatable) or deploy (test quad).
# env: MODE MODALITY BACKBONE FULL TILE_GRID HIRES EPOCHS LR RUN
set -euo pipefail
RUN=${RUN:-sol-mil}
MODE=${MODE:-lgo}
MODALITY=${MODALITY:-IR}
BACKBONE=${BACKBONE:-c-radio-v4-h}
FULL=${FULL:-1}
TILE_GRID=${TILE_GRID:-2x2}
HIRES=${HIRES:-448x768}
EPOCHS=${EPOCHS:-8}
LR=${LR:-1e-5}
OUT=/cache/$RUN
CODE=${CODE:-/data/solar-work}
PROJ=/data/solar-inference-1109/project
TRAIN=$PROJ/9_16_train_set
LGO=/data/solar-lgo-1110
QUAD=$PROJ/outputs/submission-1109/${MODALITY}_test_quad.json
IMGDIR=$PROJ/9_30_test_set/test/$MODALITY/image
mkdir -p "$OUT"
exec > >(tee -a "$OUT/job.log") 2>&1
echo "$(date -u +%FT%TZ) MIL run=$RUN mode=$MODE mod=$MODALITY bb=$BACKBONE full=$FULL tiles=$TILE_GRID hires=$HIRES ep=$EPOCHS"

export HF_HOME=/cache/hf PIP_DISABLE_PIP_VERSION_CHECK=1
python -m pip install -q --retries 15 --timeout 120 'transformers>=4.56' timm einops safetensors peft opencv-python-headless shapely scikit-learn
python -c "import torch,peft;print('torch',torch.__version__,'cuda',torch.cuda.is_available())"

ROOT=/tmp/proj; mkdir -p "$ROOT"
cp -r "$CODE/src" "$ROOT/src"
for d in scripts outputs data; do ln -sfn "$CODE/$d" "$ROOT/$d"; done
ln -sfn "$TRAIN" "$ROOT/9_16_train_set"
if [ -n "${MIL_B64:-}" ]; then echo "$MIL_B64" | base64 -d > "$ROOT/src/mil_finetune.py"; echo "wrote mil_finetune.py"; fi
if [ -n "${LORA_B64:-}" ]; then echo "$LORA_B64" | base64 -d > "$ROOT/src/lora_finetune.py"; fi
if [ -n "${AUGMENT_B64:-}" ]; then echo "$AUGMENT_B64" | base64 -d > "$ROOT/src/crack_augment.py"; fi
cd "$ROOT"

common="--modality $MODALITY --backbone $BACKBONE --full $FULL --tile-grid $TILE_GRID --hires $HIRES --epochs $EPOCHS --lr $LR --train-dir 9_16_train_set/train"

if [ "$MODE" = "deploy" ]; then
  python src/mil_finetune.py $common --deploy 1 --quad "$QUAD" --image-dir "$IMGDIR" --out "$OUT/$MODALITY"
else
  for F in A B C; do
    D=$OUT/fold_$F/$MODALITY
    [ -f "$D/applied/scores.npz" ] && { echo "skip $F"; continue; }
    echo "$(date -u +%FT%TZ) FOLD $F"
    python src/mil_finetune.py $common --candidates "$LGO/fold_$F/$MODALITY/candidates_valid.json" \
      --split data/lgo/fold_$F.json --out "$D"
  done
fi
echo "$(date -u +%FT%TZ) DONE" | tee "$OUT/DONE"
