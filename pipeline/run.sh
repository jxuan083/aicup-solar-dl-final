#!/bin/bash
# End-to-end pipeline: test images in, submission JSON out. Nothing is edited by hand.
#   bash pipeline/run.sh TRAIN_DIR TEST_DIR WORK_DIR [train|infer]
# TRAIN_DIR holds IR/{image,label} and EO/{image,label}; TEST_DIR holds IR/image and EO/image.
# train (default): fine-tune every classifier on all train panels, save weights, score test.
# infer: reuse WORK_DIR/runs/*/weights and only score (what a new test set needs).
set -euo pipefail
TRAIN=$1; TEST=$2; WORK=$3; MODE=${4:-train}
HERE=$(cd "$(dirname "$0")" && pwd); ROOT=$(dirname "$HERE")
mkdir -p "$WORK/scores" "$WORK/runs"
cd "$ROOT"

# Module 1: panel boxes
for M in IR EO; do
  [ -s "$WORK/panels_$M.json" ] || python pipeline/panels.py --test-dir "$TEST" --modality $M --out "$WORK/panels_$M.json"
done

# Optional outside data: PIPELINE_EXTRA=<set>:<share> (see config.EXTRA_DATA), off by default
if [ -n "${PIPELINE_EXTRA:-}" ] && [ ! -s "$WORK/extra_bank.npz" ]; then
  read -r URL SHA <<< "$(python -c 'import sys; sys.path.insert(0,"pipeline"); import config as C; print(C.EXTRA_DATA["url"], C.EXTRA_DATA["sha256"])')"
  curl -sL --retry 5 -o "$WORK/extra.zip" "$URL"
  echo "$SHA  $WORK/extra.zip" | sha256sum -c -
  unzip -qo "$WORK/extra.zip" -d "$WORK/extra"
  python scripts/build_extra_bank.py --root "$WORK/extra/InfraredSolarModules" --positives "${PIPELINE_EXTRA%%:*}" --out "$WORK/extra_bank.npz"
fi

# Modules 2-3: defect classifiers, three seeds each
python - "$WORK" "$MODE" "$TRAIN" "$TEST" "${PIPELINE_EXTRA:-}" <<'PY'
import subprocess, sys, shutil
from pathlib import Path
sys.path.insert(0, "pipeline"); import config as C
work, mode, train, test, extra = Path(sys.argv[1]), sys.argv[2], sys.argv[3], sys.argv[4], sys.argv[5]
for defect, cfg in C.DEFECTS.items():
    m = cfg["modality"]
    add = (["--extra-bank", str(work / "extra_bank.npz"), "--extra-share", extra.split(":")[1]]
           if extra and defect == C.EXTRA_DATA["defect"] else [])
    for seed in cfg["seeds"]:
        run, dst = work / "runs" / f"{defect}_s{seed}", work / "scores" / f"{defect}_s{seed}.npz"
        if dst.exists():
            continue
        if mode == "train":
            subprocess.run(["python", "src/lora_finetune.py", "--modality", m, *C.COMMON, *cfg["flags"], *add,
                            "--seed", str(seed), "--train-dir", train, "--deploy", "1",
                            "--quad", str(work / f"panels_{m}.json"), "--image-dir", f"{test}/{m}/image",
                            "--out", str(run)], check=True)
            shutil.copy(run / "applied/scores.npz", dst)
        else:
            subprocess.run(["python", "pipeline/score.py", "--weights", str(run / "weights"),
                            "--panels", str(work / f"panels_{m}.json"), "--image-dir", f"{test}/{m}/image",
                            "--out", str(dst)], check=True)
        print("done", defect, seed, flush=True)
PY

# Module 4 + output
python pipeline/assemble.py --test-dir "$TEST" --panels-ir "$WORK/panels_IR.json" --panels-eo "$WORK/panels_EO.json" \
  --scores-dir "$WORK/scores" --out "$WORK/submission.json"
