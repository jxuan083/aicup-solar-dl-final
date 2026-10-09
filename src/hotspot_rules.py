"""Small, auditable calibration rules; no neural-network training."""
import math


def average_precision(labels, scores):
    """Tie-aware PR area; tied scores enter together, not in annotation order."""
    positives = sum(labels)
    if not positives:
        return None
    ordered = sorted(zip(scores, labels), reverse=True)
    tp = fp = 0
    ap = 0.0
    i = 0
    while i < len(ordered):
        j = i
        gained = 0
        while j < len(ordered) and ordered[j][0] == ordered[i][0]:
            gained += ordered[j][1]
            j += 1
        tp += gained
        fp += j - i - gained
        ap += gained / positives * tp / (tp + fp)
        i = j
    return ap


def metrics(labels, scores, threshold):
    tp = sum(y and s >= threshold for y, s in zip(labels, scores))
    fp = sum(not y and s >= threshold for y, s in zip(labels, scores))
    fn = sum(y and s < threshold for y, s in zip(labels, scores))
    tn = len(labels) - tp - fp - fn
    return {"tp": tp, "fp": fp, "fn": fn, "tn": tn,
            "f1": 2 * tp / max(2 * tp + fp + fn, 1),
            "recall": tp / max(tp + fn, 1),
            "fp_per_1000_normal": 1000 * fp / max(fp + tn, 1),
            "ap": average_precision(labels, scores)}


def calibrate(labels, scores):
    """Choose F1 threshold on training scenes only; ties favor fewer false positives."""
    if not labels or not any(labels) or all(labels):
        raise ValueError("Calibration requires both normal and hotspot instances")
    if not all(math.isfinite(s) for s in scores):
        raise ValueError("Nonfinite calibration score")
    # Sweep unique scores in O(n log n), including the predict-none baseline.
    ordered = sorted(zip(scores, labels), reverse=True)
    tp = fp = 0
    positives = sum(labels)
    best = (0.0, 0, max(scores) + 1.0)
    i = 0
    while i < len(ordered):
        j = i
        while j < len(ordered) and ordered[j][0] == ordered[i][0]:
            tp += ordered[j][1]
            fp += 1 - ordered[j][1]
            j += 1
        threshold = ordered[i][0]
        candidate = (2 * tp / max(positives + tp + fp, 1), -fp, threshold)
        if candidate > best:
            best = candidate
        i = j
    return best[2]


def choose_rule(rows):
    """Select feature+threshold on the provided calibration rows, never on validation."""
    labels = [r["hotspot"] for r in rows]
    results = {}
    for rule in ("M0", "M1", "M2", "M3"):
        scores = [r["scores"][rule] for r in rows]
        threshold = calibrate(labels, scores)
        results[rule] = {"threshold": threshold, **metrics(labels, scores, threshold)}
    # Earlier/simpler rule wins an exact tie.
    rule = max(results, key=lambda k: (results[k]["f1"], -results[k]["fp"]))
    return {"rule": rule, "threshold": results[rule]["threshold"]}, results
