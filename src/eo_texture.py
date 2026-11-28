"""Texture enhancement for visible-light (EO) frames, the crack-side analogue of ir_contrast.

Per-frame contrast stretching lifted the hotspot ranker's 4-fold score at the deployed
share from 0.513 to 0.572 (mid-range 0.090 -> 0.744): the defect was there, the input
contrast was too low for the model to be confident. Cracks in this dataset are not bright
blocks but small white marks and broken texture on a panel -- visible at full resolution,
nearly lost at the 224x384 crop the model sees. Local contrast equalisation (CLAHE on
lightness) followed by an unsharp high-pass makes those marks and texture breaks stand out
before the crop is taken.
"""
import cv2


def enhance(image, clip=3.0, tiles=8, sigma=3.0, amount=0.8):
    """BGR uint8 frame -> texture-enhanced gray replicated to 3 channels."""
    lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
    light = cv2.createCLAHE(clipLimit=clip, tileGridSize=(tiles, tiles)).apply(lab[:, :, 0])
    blur = cv2.GaussianBlur(light, (0, 0), sigma)
    sharp = cv2.addWeighted(light, 1.0 + amount, blur, -amount, 0)
    return cv2.cvtColor(sharp, cv2.COLOR_GRAY2BGR)
