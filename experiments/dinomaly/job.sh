#!/usr/bin/env bash
# Run inside an isolated one-card job. All model/code downloads stay on the cloud.
set -euo pipefail
ROOT=/cache/solar-dinomaly-1130
FOLDS=${DINOMALY_FOLDS:-0,1,2,3}
RESULTS="$ROOT/${DINOMALY_RUN_TAG:-verified-r3}"
mkdir -p "$ROOT" "$RESULTS"
exec > >(tee -a "$RESULTS/job.log") 2>&1
export PIP_DISABLE_PIP_VERSION_CHECK=1
export OMP_NUM_THREADS=8
export MPLBACKEND=Agg
export PYTHONUNBUFFERED=1
date -u
python -m pip install -q --retries 4 --timeout 60 \
  'timm==0.9.12' opencv-python-headless scikit-learn scikit-image \
  scipy pandas matplotlib pillow ptflops shapely einops colorama 'tabulate==0.9.0'
if [ ! -d "$ROOT/upstream/.git" ]; then
  git clone https://github.com/guojiajeremy/Dinomaly.git "$ROOT/upstream"
fi
if [ "$(git -C "$ROOT/upstream" rev-parse HEAD)" != 1f252be03a918789b19848f0ca37166e7c28dada ]; then
  git -C "$ROOT/upstream" checkout --detach 1f252be03a918789b19848f0ca37166e7c28dada
fi
python "$ROOT/code/prepare_weights.py" --upstream "$ROOT/upstream"
# Keep the existing project snapshot separate from other ongoing experiments.
test -d "$ROOT/project/src"
test -d "$ROOT/project/9_16_train_set/train/EO/image"
cd "$ROOT/upstream"
python -m pip freeze > "$RESULTS/environment.txt"
python "$ROOT/code/run.py" --project "$ROOT/project" --upstream "$ROOT/upstream" \
  --splits "$ROOT/code/splits" --official-groups "$ROOT/code/train_groups.csv" \
  --out "$RESULTS/smoke-official" --folds "${FOLDS%%,*}" --steps 5 \
  --size 224 --batch 4 --max-fit 64 --max-calibration 16 --smoke-eval 8
echo DINOMALY_SMOKE_DONE
# A predeclared short-budget four-fold pilot. Author default is 5000 iterations.
# No outer-fold score is consulted to choose the training duration or a threshold.
python "$ROOT/code/run.py" --project "$ROOT/project" --upstream "$ROOT/upstream" \
  --splits "$ROOT/code/splits" --official-groups "$ROOT/code/train_groups.csv" \
  --out "$RESULTS/pilot500-official" --folds "$FOLDS" --steps 500 \
  --size 392 --batch 16 --max-fit 4096 --max-calibration 512
echo DINOMALY_PILOT_DONE
for fold in ${FOLDS//,/ }; do
  python "$ROOT/code/plot_results.py" --run "$RESULTS/pilot500-official" --fold "$fold" \
    --out "$RESULTS/pilot500-official/fold${fold}_report.png"
done
# Follow the author's 5000-iteration budget after the engineering pilot.
# Keep the same subset/calibration; warmup and cosine follow the selected budget.
python "$ROOT/code/run.py" --project "$ROOT/project" --upstream "$ROOT/upstream" \
  --splits "$ROOT/code/splits" --official-groups "$ROOT/code/train_groups.csv" \
  --out "$RESULTS/full5000-official" --folds "$FOLDS" --steps 5000 \
  --size 392 --batch 16 --max-fit 4096 --max-calibration 512
for fold in ${FOLDS//,/ }; do
  python "$ROOT/code/plot_results.py" --run "$RESULTS/full5000-official" --fold "$fold" \
    --out "$RESULTS/full5000-official/fold${fold}_report.png"
done
echo DINOMALY_FULL_DONE
