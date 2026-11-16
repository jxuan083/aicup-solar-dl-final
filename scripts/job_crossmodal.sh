#!/bin/bash
set -euo pipefail
RUN=${RUN:-xmodal}; MODE=${MODE:-lgo}; MODALITY=${MODALITY:-IR}; BACKBONE=${BACKBONE:-c-radio-v4-h}; FULL=${FULL:-1}; EPOCHS=${EPOCHS:-8}; LR=${LR:-1e-5}
OUT=/cache/$RUN; CODE=${CODE:-/data/solar-work}; PROJ=/data/solar-inference-1109/project
TRAIN=$PROJ/9_16_train_set; LGO=/data/solar-lgo-1110
QUAD=$PROJ/outputs/submission-1109/${MODALITY}_test_quad.json
PRI=$PROJ/9_30_test_set/test/$MODALITY/image
PAIRMOD=$([ "$MODALITY" = IR ] && echo EO || echo IR)
PAIRIMG=$PROJ/9_30_test_set/test/$PAIRMOD/image
mkdir -p "$OUT"; exec > >(tee -a "$OUT/job.log") 2>&1
echo "$(date -u +%FT%TZ) XMODAL run=$RUN mode=$MODE mod=$MODALITY pair=$PAIRMOD bb=$BACKBONE full=$FULL"
export HF_HOME=/cache/hf PIP_DISABLE_PIP_VERSION_CHECK=1
python -m pip install -q --retries 15 --timeout 120 'transformers>=4.56' timm einops safetensors peft opencv-python-headless shapely scikit-learn
ROOT=/tmp/proj; mkdir -p "$ROOT"; cp -r "$CODE/src" "$ROOT/src"
for d in scripts outputs data; do ln -sfn "$CODE/$d" "$ROOT/$d"; done
ln -sfn "$TRAIN" "$ROOT/9_16_train_set"
[ -n "${XMODAL_B64:-}" ] && echo "$XMODAL_B64" | base64 -d > "$ROOT/src/crossmodal_finetune.py"
[ -n "${LORA_B64:-}" ] && echo "$LORA_B64" | base64 -d > "$ROOT/src/lora_finetune.py"
[ -n "${AUGMENT_B64:-}" ] && echo "$AUGMENT_B64" | base64 -d > "$ROOT/src/crack_augment.py"
cd "$ROOT"
common="--modality $MODALITY --backbone $BACKBONE --full $FULL --epochs $EPOCHS --lr $LR --train-dir 9_16_train_set/train"
if [ "$MODE" = deploy ]; then
  python src/crossmodal_finetune.py $common --deploy 1 --quad "$QUAD" --image-dir "$PRI" --pair-image-dir "$PAIRIMG" --out "$OUT/$MODALITY"
else
  for F in A B C; do
    D=$OUT/fold_$F/$MODALITY; [ -f "$D/applied/scores.npz" ] && { echo "skip $F"; continue; }
    echo "$(date -u +%FT%TZ) FOLD $F"
    python src/crossmodal_finetune.py $common --candidates "$LGO/fold_$F/$MODALITY/candidates_valid.json" --split data/lgo/fold_$F.json --out "$D"
  done
fi
echo "$(date -u +%FT%TZ) DONE" | tee "$OUT/DONE"
