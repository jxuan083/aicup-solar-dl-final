#!/bin/bash
set -euo pipefail
RUN=${RUN:-panel-prune}; MODE=${MODE:-lgo}; MODALITY=${MODALITY:-EO}; BACKBONE=${BACKBONE:-c-radio-v4-h}; FULL=${FULL:-1}; EPOCHS=${EPOCHS:-6}
OUT=/cache/$RUN; CODE=${CODE:-/data/solar-work}; PROJ=/data/solar-inference-1109/project
TRAIN=$PROJ/9_16_train_set; LGO=/data/solar-lgo-1110
QUAD=$PROJ/outputs/submission-1109/${MODALITY}_test_quad.json
TESTIMG=$PROJ/9_30_test_set/test/$MODALITY/image
mkdir -p "$OUT"; exec > >(tee -a "$OUT/job.log") 2>&1
echo "$(date -u +%FT%TZ) PANEL-PRUNE run=$RUN mode=$MODE mod=$MODALITY bb=$BACKBONE full=$FULL"
export HF_HOME=/cache/hf PIP_DISABLE_PIP_VERSION_CHECK=1
python -m pip install -q --retries 15 --timeout 120 'transformers>=4.56' timm einops safetensors peft opencv-python-headless shapely scikit-learn
ROOT=/tmp/proj; mkdir -p "$ROOT"; cp -r "$CODE/src" "$ROOT/src"
for d in scripts outputs data; do ln -sfn "$CODE/$d" "$ROOT/$d"; done
ln -sfn "$TRAIN" "$ROOT/9_16_train_set"
[ -n "${PRUNE_B64:-}" ] && echo "$PRUNE_B64" | base64 -d > "$ROOT/src/panel_pruner.py"
[ -n "${LORA_B64:-}" ] && echo "$LORA_B64" | base64 -d > "$ROOT/src/lora_finetune.py"
[ -n "${AUGMENT_B64:-}" ] && echo "$AUGMENT_B64" | base64 -d > "$ROOT/src/crack_augment.py"
cd "$ROOT"
A="--modality $MODALITY --backbone $BACKBONE --full $FULL --epochs $EPOCHS --gt-dir $TRAIN/train --image-dir $TRAIN/train/$MODALITY/image --out $OUT"
if [ "$MODE" = deploy ]; then
  python src/panel_pruner.py $A --deploy 1 --quad "$QUAD" --test-image-dir "$TESTIMG"
else
  python src/panel_pruner.py $A
fi
echo "$(date -u +%FT%TZ) DONE" | tee "$OUT/DONE"
