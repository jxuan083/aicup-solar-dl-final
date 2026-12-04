"""Every setting of the end-to-end pipeline, and where each one was chosen.

Nothing here was tuned on the test set: panel settings come from the detector's 265-frame
held-out train split (scripts/panel_settings_sweep.py), defect recipes and thresholds from
the 4-fold scene-held-out validation on train (scripts/kfold_threshold.py). A new test set
runs through the same code with no change.
"""
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

# Module 1: panel boxes (YOLOv8n-seg fine-tuned 2026-10-22 on train).
DETECTOR = {"IR": ROOT / "outputs/full-loc-ir-1022/last.pt", "EO": ROOT / "outputs/full-loc-eo-1022/last.pt"}
NEAR_IMGSZ = 960            # best on close/mid frames (IR 0.9457 / EO 0.9417)
WIDE_PANELS = 30            # a frame with more boxes than this at 960 is a wide (far) frame
WIDE_IMGSZ = (1600, 1408)   # wide frames: box at 1600, corner-mean with 1408 (IR 0.9362 / EO 0.9484)
DEDUPE = dict(t_iou=.75, t_contain=.9)
EDGE = dict(w=.04, penalty=.05, rotation=True, black=True)

# Modules 2-3: one classifier per defect, C-RADIOv4-H full fine-tune on every train panel,
# three seeds whose probabilities are averaged, then one probability threshold.
COMMON = ["--backbone", "c-radio-v4-h", "--full", "1", "--lr", "1e-5", "--epochs", "16",
          "--input-size", "224x384", "--augment", "1"]
DEFECTS = {
    # 4-fold: 3-seed mean probability >= 0.5 -> hotspot F1 0.8139 (fold best 0.5-0.95)
    "hotspot": dict(modality="IR", flags=["--ir-contrast", "1"], seeds=(1, 2, 3), threshold=0.5),
    # 4-fold: 3-seed mean probability >= 0.5 -> crack F1 0.9023 (seed 1 alone 0.8333)
    "crack": dict(modality="EO", flags=["--eo-texture", "1"], seeds=(1, 2, 3), threshold=0.5),
}

# Outside training data as one extra ensemble member (on with PIPELINE_EXTRA=1).
# PVF-10 (Wang et al., Applied Energy 2024; non-commercial research): DJI drone IR crops in a
# palette like the test set's pseudo-colour frames, packed by scripts/build_extra_bank.py.
# 4-fold, hotspot, threshold 0.5: three seeds 0.8139; three seeds + a fourth plain seed 0.8044;
# three seeds + this member 0.8302 (progress.md 2026-12-03).
EXTRA_MEMBER = dict(defect="hotspot", positives="pvf_core", share=0.25, seed=1,
                    gdrive="1SQq0hETXi8I3Kdq9tDAEVyZgIsRCbOah",
                    sha256="5bbedd95fd99b98198fcea84017c9243af8d4e8aeef307a3bd77200919195189")

# Module 4: one cause sentence per defect class.
REASON = {"hotspot": "推測旁路二極體發生異常，導致該區電池串被迫旁通而發熱。",
          "crack": "表層結構出現破裂，模組完整性受損。"}
