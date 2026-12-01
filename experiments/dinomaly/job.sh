#!/usr/bin/env bash
# Run inside an isolated one-card job. All model/code downloads stay on the cloud.
set -euo pipefail
ROOT=/cache/solar-dinomaly-1130
mkdir -p "$ROOT"
exec > >(tee -a "$ROOT/job.log") 2>&1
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
git -C "$ROOT/upstream" checkout --detach 1f252be03a918789b19848f0ca37166e7c28dada
python "$ROOT/code/prepare_weights.py" --upstream "$ROOT/upstream"
# Keep the existing project snapshot separate from other ongoing experiments.
mkdir -p "$ROOT/project"
tar -xzf /data/solar-kfold/src.tgz -C "$ROOT/project"
ln -sfn /data/solar-inference-1109/project/9_16_train_set "$ROOT/project/9_16_train_set"
cd "$ROOT/upstream"
python -m pip freeze > "$ROOT/environment.txt"
python "$ROOT/code/run.py" --project "$ROOT/project" --upstream "$ROOT/upstream" \
  --splits "$ROOT/code/splits" --official-groups "$ROOT/code/train_groups.csv" \
  --out "$ROOT/smoke-official" --folds 0 --steps 5 \
  --size 224 --batch 4 --max-fit 64 --max-calibration 16 --smoke-eval 8
echo DINOMALY_SMOKE_DONE
# A predeclared short-budget four-fold pilot. Author default is 5000 iterations.
# No outer-fold score is consulted to choose the training duration or a threshold.
python "$ROOT/code/run.py" --project "$ROOT/project" --upstream "$ROOT/upstream" \
  --splits "$ROOT/code/splits" --official-groups "$ROOT/code/train_groups.csv" \
  --out "$ROOT/pilot500-official" --steps 500 \
  --size 392 --batch 16 --max-fit 4096 --max-calibration 512
echo DINOMALY_PILOT_DONE
for fold in 0 1 2 3; do
  python "$ROOT/code/plot_results.py" --run "$ROOT/pilot500-official" --fold "$fold" \
    --out "$ROOT/pilot500-official/fold${fold}_report.png"
done
# Follow the author's 5000-iteration budget after the engineering pilot.
# Keep the same data subset and calibration as the pilot, varying duration only.
python "$ROOT/code/run.py" --project "$ROOT/project" --upstream "$ROOT/upstream" \
  --splits "$ROOT/code/splits" --official-groups "$ROOT/code/train_groups.csv" \
  --out "$ROOT/full5000-official" --steps 5000 \
  --size 392 --batch 16 --max-fit 4096 --max-calibration 512
for fold in 0 1 2 3; do
  python "$ROOT/code/plot_results.py" --run "$ROOT/full5000-official" --fold "$fold" \
    --out "$ROOT/full5000-official/fold${fold}_report.png"
done
echo DINOMALY_FULL_DONE
