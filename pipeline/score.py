"""Modules 2-3 inference: score every panel with a saved classifier (no training).

Rebuilds the classifier from what src/lora_finetune.py saved (identity.json, backbone.pt,
head.pt), applies the same input preprocessing the recipe was trained with, and writes the
defect probability of each panel. Needs a CUDA GPU.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import config as C

sys.path.insert(0, str(C.ROOT / "src"))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--weights", type=Path, required=True, help="a run's weights/ folder")
    ap.add_argument("--panels", type=Path, required=True)
    ap.add_argument("--image-dir", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--batch-size", type=int, default=64)
    args = ap.parse_args()

    import torch
    import lora_finetune as L
    saved = torch.load(args.weights / "head.pt", map_location="cpu", weights_only=False)
    identity, recipe = saved["identity"], saved["recipe"]
    L.PANEL_INPUT = recipe.get("panel_input")
    clf = L.LoraClassifier(identity["backbone"], tuple(identity["size"]), recipe["lora_r"],
                           recipe["lora_alpha"], recipe["lora_dropout"], full=identity["kind"] == "full")
    if identity["kind"] != "full":
        raise SystemExit("only full fine-tunes are used by this pipeline")
    clf.model.load_state_dict(torch.load(args.weights / "backbone.pt", map_location="cuda"))
    clf.build_head(identity["pooled_dim"])
    clf.head.load_state_dict(saved["state_dict"])
    clf.model.eval(); clf.head.eval()

    panels = {Path(k).stem: v for k, v in json.loads(args.panels.read_text()).items()}
    crops, keys = L.collect(panels, args.image_dir, tuple(identity["size"]), None,
                            recipe.get("gray", 0), recipe.get("ir_contrast", 0), recipe.get("eo_texture", 0))
    scores = np.empty(len(crops), dtype=np.float32)
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
        for s in range(0, len(crops), args.batch_size):
            logits = clf.forward_logits(crops[s:s + args.batch_size])
            scores[s:s + len(logits)] = torch.sigmoid(logits.float()).cpu().numpy()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.out, scores=scores, file_ids=np.asarray([f for f, _, _ in keys]),
                        indices=np.asarray([i for _, i, _ in keys], dtype=np.int64))
    print(f"scored {len(scores)} panels with {args.weights} -> {args.out}")


if __name__ == "__main__":
    main()
