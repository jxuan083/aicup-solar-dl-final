"""Build a self-contained diagnostic dashboard for the frozen localization ablation.

Usage:
  python eda/localization_dashboard.py --archive /path/to/localization-ablation-2026-10-12.zip

The output is an exploratory visualization of the previously inspected validation
set. It is not an independent estimate of competition performance.
"""
from __future__ import annotations

import argparse
import json
import zipfile
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
TEMPLATE = Path(__file__).with_name("localization_dashboard_template.html")
OUTPUT = Path(__file__).with_name("localization_dashboard.html")
ARMS = [
    ("A_full640_quad", "整張 640"),
    ("B_tile320_quad", "重疊切圖 320"),
    ("B_tile384_quad", "重疊切圖 384"),
    ("B_tile256_quad", "重疊切圖 256"),
    ("E_full1024_quad", "整張 1024"),
    ("E_full640_conf010_quad", "整張 640・低信心門檻"),
]
DENSITY_LABELS = {
    "sparse_under20": "稀疏（每張 <20 片）",
    "medium_20to49": "中密度（20–49 片）",
    "dense_50plus": "密集（≥50 片）",
}
SIZE_LABELS = {
    "small_under16px": "小面板（短邊 <16 px）",
    "medium_16to32px": "中面板（16–32 px）",
    "large_32pluspx": "大面板（≥32 px）",
}


def aggregate_image_bins(images: dict, arm_images: dict) -> list[dict]:
    """Compute per-image macro metrics and uncertainty-ready bin summaries."""
    bins: dict[str, list[dict]] = {}
    for key, diag in images.items():
        n = int(diag["n_gt"])
        bucket = "0–9" if n < 10 else "10–19" if n < 20 else "20–29" if n < 30 else "30–49" if n < 50 else "50–69" if n < 70 else "70+"
        row = {"key": key, "n_gt": n, "bucket": bucket, "scene": str(diag.get("scene", "?"))}
        for arm, values in arm_images.items():
            v = values[key]
            row[arm] = {
                "precision": v["tp"] / max(1, v["tp"] + v["fp"]),
                "recall": v["tp"] / max(1, v["tp"] + v["fn"]),
                "tiou": float(v["tiou"]),
                "merged": int(v["merged_predictions"]),
                "misses": int(v.get("uncovered_bestIoU_under01", 0)),
                "bad_geometry": int(v.get("poor_geometry_or_conflict", 0)),
            }
        bins.setdefault(bucket, []).append(row)
    order = ["0–9", "10–19", "20–29", "30–49", "50–69", "70+"]
    result = []
    for bucket in order:
        rows = bins.get(bucket, [])
        if not rows:
            continue
        result.append({"bucket": bucket, "images": len(rows), "gt": sum(r["n_gt"] for r in rows),
                       "mean_gt": sum(r["n_gt"] for r in rows) / len(rows),
                       "arms": {arm: {metric: sum(r[arm][metric] for r in rows) / len(rows)
                                      for metric in ("precision", "recall", "tiou")}
                                for arm, _ in ARMS}})
    return result


def build(archive: Path) -> dict:
    with zipfile.ZipFile(archive) as z:
        report = json.loads(z.read("report.json"))
        diagnostics = {arm: json.loads(z.read(f"{arm}_diagnostics.json"))["images"]
                       for arm, _ in ARMS}
    keys = sorted(diagnostics[ARMS[0][0]])
    if any(set(diagnostics[arm]) != set(keys) for arm, _ in ARMS):
        raise ValueError("Per-image diagnostic IDs differ between method arms")
    images = diagnostics["B_tile256_quad"]
    arm_values = {arm: diagnostics[arm] for arm, _ in ARMS}
    arm_summary = {}
    for arm, label in ARMS:
        overall = report["arms"][arm]
        per_density = overall.get("by_image_density", {})
        density = {}
        for k, v in per_density.items():
            density_images = [d for d in diagnostics[arm].values() if d["density"] == k]
            density[k] = {"images": len(density_images), "gt": v["n_gt"],
                           "precision": v["precision"], "recall": v["recall"],
                           "f1": v["F1"], "tiou": sum(d["tiou"] for d in density_images) / max(1, len(density_images)),
                           "merged": v["merged_predictions"],
                           "misses": v["uncovered_bestIoU_under01"],
                           "bad_geometry": v["poor_geometry_or_conflict"]}
        arm_summary[arm] = {
            "label": label,
            "tiou": overall["tiou"]["F1"],
            "precision": overall["count_metrics"]["precision"],
            "recall": overall["count_metrics"]["recall"],
            "count_f1": overall["count_metrics"]["F1"],
            "density": density
        }
    # Derive camera scale from original pixel dimensions and GT polygons. In this
    # dataset the source images have one canonical resolution; box size remains a
    # useful observed scale/footprint measure, not a claim about physical distance.
    size_strata = {}
    for arm, _ in ARMS:
        by_size = report["arms"][arm].get("recall_by_gt_short_side", {})
        size_strata[arm] = {k: v["recall"] for k, v in by_size.items()}
    points = [{"key": key, "n_gt": d["n_gt"], "scene": str(d["scene"]),
               "recall": d["tp"] / max(1, d["n_gt"]), "tiou": d["tiou"]}
              for key, d in images.items()]
    scene_rows: dict[str, list[dict]] = {}
    for d in images.values():
        scene_rows.setdefault(str(d["scene"]), []).append(d)
    by_scene = {}
    for scene, rows in scene_rows.items():
        gt = sum(r["n_gt"] for r in rows)
        tp = sum(r["tp"] for r in rows)
        pred = sum(r["n_pred"] for r in rows)
        by_scene[scene] = {"images": len(rows), "gt": gt,
                           "recall": tp / max(1, gt), "precision": tp / max(1, pred),
                           "tiou": sum(r["tiou"] for r in rows) / len(rows)}
    return {
        "arms": arm_summary,
        "density_labels": DENSITY_LABELS,
        "size_labels": SIZE_LABELS,
        "density": arm_summary["B_tile256_quad"]["density"],
        "size": size_strata,
        "points": points,
        "bins": aggregate_image_bins(images, arm_values),
        "by_scene": by_scene,
        "n_images": len(keys), "n_gt": report["arms"]["B_tile256_quad"]["n_gt"],
        "date": report["manifest"]["date"], "metric": report["metric"],
        "weight_sha256": report["manifest"]["weight_sha256"],
        "split_sha256": report["manifest"]["split_sha256"],
        "arms_order": [arm for arm, _ in ARMS],
        "diagnostic_note": "密度由每圖GT數分組；面板像素短邊是影像內觀測尺寸，可能受距離與裁切影響，不能單獨當作實際相機距離。",
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args()
    data = json.dumps(build(args.archive), ensure_ascii=False, separators=(",", ":"))
    html = TEMPLATE.read_text(encoding="utf-8").replace("/*__DATA__*/null", data)
    args.output.write_text(html, encoding="utf-8")
    print(f"wrote {args.output} ({len(data):,} bytes of data)")


if __name__ == "__main__":
    main()
