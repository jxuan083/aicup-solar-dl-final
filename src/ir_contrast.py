"""Per-frame contrast normalisation for IR frames, with the INFERNO colormap undone first.

Mid-range hotspots are a bright stripe that is only slightly brighter than its neighbours in
raw intensity. The fine-tuned ranker puts that panel first inside its frame 12 times out of
16 yet scores it ~0.0004 -- it sees a flat, low-contrast crop and is not confident -- so a
global ranking never reaches it. Stretching each frame over its own intensity range makes
the stripe as obvious as a close-up hot block, and puts frames of every camera distance on
a comparable scale, which is what the budget needs.

200 of the 696 test IR frames are rendered through OpenCV's INFERNO colormap (train has
none). Collapsing those to luminance was tried and hurt (0.949 -> 0.672): INFERNO is not
monotonic in luminance. The proper inverse maps each pixel back to its LUT index, which
recovers the original 0-255 intensity; the stretch is applied after that.
"""
import cv2
import numpy as np

_INFERNO = cv2.applyColorMap(np.arange(256, dtype=np.uint8).reshape(-1, 1),
                             cv2.COLORMAP_INFERNO).reshape(256, 3).astype(np.int32)  # BGR


def is_pseudocolor(image, threshold=2.0):
    """Pseudo-colour frames carry a large R-B spread; grayscale IR carries none."""
    b, r = image[:, :, 0].astype(np.int16), image[:, :, 2].astype(np.int16)
    return float(np.abs(r - b).mean()) > threshold


def invert_inferno(image):
    """Recover intensity from an INFERNO frame by nearest LUT entry, via a quantised cache."""
    q = (image.astype(np.int32) >> 2)  # 64 levels per channel keeps the cache small
    code = (q[:, :, 0] << 12) | (q[:, :, 1] << 6) | q[:, :, 2]
    uniq, inv = np.unique(code.ravel(), return_inverse=True)
    centres = np.stack([(uniq >> 12) & 63, (uniq >> 6) & 63, uniq & 63], axis=1) * 4 + 2
    d = ((centres[:, None, :] - _INFERNO[None, :, :]) ** 2).sum(axis=2)
    return np.argmin(d, axis=1).astype(np.uint8)[inv].reshape(image.shape[:2])


def normalise(image, low_pct=1.0, high_pct=99.5, background=8, gamma=1.0):
    """Gray IR frame (BGR uint8) stretched over its own non-background intensity range."""
    gray = invert_inferno(image) if is_pseudocolor(image) else image.max(axis=2)
    fg = gray[gray > background]
    if fg.size < 100:
        out = gray
    else:
        lo, hi = np.percentile(fg, [low_pct, high_pct])
        if hi - lo < 1:
            out = gray
        else:
            unit = np.clip((gray.astype(np.float32) - lo) / (hi - lo), 0, 1)
            out = (np.power(unit, gamma) * 255.0).astype(np.uint8)
            out[gray <= background] = 0  # keep the black mask black
    return np.repeat(out[:, :, None], 3, axis=2)


def normalise_by_distance(image, n_panels):
    """Close/mid frames: clip the darkest 10% and raise to gamma 2, which doubled how far a
    mid-range stripe stands out in the 255-setting screen (z 3.29 -> 6.03). Wide frames are
    left raw: their hotspot is a DARK cell, and that same gamma flattened it (z 0.85 -> 0.51)."""
    if n_panels > 30:
        return image
    return normalise(image, low_pct=10.0, high_pct=99.9, gamma=2.0)
