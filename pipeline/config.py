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
    # 4-fold: texture-enhanced model probability >= 0.5 -> crack F1 0.8333
    "crack": dict(modality="EO", flags=["--eo-texture", "1"], seeds=(1, 2, 3), threshold=0.5),
}

# Outside training data (off unless PIPELINE_EXTRA=<set>:<share>, e.g. diode:0.25).
# InfraredSolarModules (Raptor Maps, MIT), packed by scripts/build_extra_bank.py; hotspot only.
EXTRA_DATA = dict(defect="hotspot",
                  url="https://raw.githubusercontent.com/RaptorMaps/InfraredSolarModules/master/2020-02-14_InfraredSolarModules.zip",
                  sha256="b82c706bc719b045ac4f8930570d81767a8a170d0998ca3e09283b585db05b5e")

# Module 4: one cause sentence per defect class.
REASON = {"hotspot": "推測旁路二極體發生異常，導致該區電池串被迫旁通而發熱。",
          "crack": "表層結構出現破裂，模組完整性受損。"}
