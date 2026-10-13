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
PREVIEW = Path(__file__).resolve().parents[1] / "artifacts/visuals/localization-overview.svg"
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


def write_preview(data: dict, path: Path) -> None:
    """Write a lightweight SVG summary that GitHub can display in README."""
    path.parent.mkdir(parents=True, exist_ok=True)
    width, height = 1120, 500
    colors = {"ink": "#20231f", "muted": "#656b64", "line": "#e3e6df", "blue": "#326bd1",
              "orange": "#de7138", "green": "#25876a", "bg": "#ffffff", "soft": "#f5f6f2"}
    esc = lambda s: (str(s).replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;"))
    out = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
           '<rect width="100%" height="100%" rx="18" fill="#f4f5f1"/>',
           f'<text x="34" y="48" font-family="Arial,sans-serif" font-size="25" font-weight="700" fill="{colors["ink"]}">定位診斷｜密度與面板可見尺度</text>',
           f'<text x="34" y="74" font-family="Arial,sans-serif" font-size="13" fill="{colors["muted"]}">固定權重・265 張 scene-held-out IR 驗證圖・11,795 片 GT｜離線幾何代理，不是競賽分數</text>']
    cards = [(24, 100, 520, 360), (560, 100, 536, 360)]
    for x, y, w, h in cards:
        out.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="13" fill="{colors["bg"]}" stroke="{colors["line"]}"/>')
    out += [f'<text x="46" y="133" font-family="Arial,sans-serif" font-size="17" font-weight="700" fill="{colors["ink"]}">每張圖面板數分層｜256px 切圖召回</text>',
            f'<text x="46" y="154" font-family="Arial,sans-serif" font-size="12" fill="{colors["muted"]}">分組內 GT pooled recall；右側標示圖片數與面板數</text>']
    density_rows = [
        ("稀疏｜每張 &lt;20", "sparse_under20", colors["green"]),
        ("中密度｜20–49", "medium_20to49", colors["orange"]),
        ("密集｜≥50", "dense_50plus", colors["blue"]),
    ]
    for i, (label, key, color) in enumerate(density_rows):
        v = data["density"][key]
        y = 204 + i * 77
        out.append(f'<text x="48" y="{y}" font-family="Arial,sans-serif" font-size="14" fill="{colors["ink"]}">{label}</text>')
        out.append(f'<rect x="48" y="{y+12}" width="340" height="18" rx="5" fill="{colors["soft"]}"/>')
        out.append(f'<rect x="48" y="{y+12}" width="{340*v["recall"]:.1f}" height="18" rx="5" fill="{color}"/>')
        out.append(f'<text x="400" y="{y+27}" font-family="Arial,sans-serif" font-size="14" font-weight="700" fill="{color}">{v["recall"]:.1%}</text>')
        out.append(f'<text x="462" y="{y+27}" font-family="Arial,sans-serif" font-size="11" fill="{colors["muted"]}">{v["images"]} 張・{v["gt"]:,} 片</text>')
    out.append(f'<rect x="44" y="410" width="480" height="40" rx="6" fill="#fff3e9"/>')
    out.append(f'<text x="54" y="427" font-family="Arial,sans-serif" font-size="11" font-weight="700" fill="{colors["orange"]}">中密度 13 張全在 scene 5；密集組 134 張有 130 張也在 scene 5。</text>')
    out.append(f'<text x="54" y="442" font-family="Arial,sans-serif" font-size="10" fill="{colors["muted"]}">低召回可能混有場景／佈局效應，不能直接當成密度造成。</text>')
    out += [f'<text x="582" y="133" font-family="Arial,sans-serif" font-size="17" font-weight="700" fill="{colors["ink"]}">面板可見像素尺度｜三種重疊切圖召回</text>',
            f'<text x="582" y="154" font-family="Arial,sans-serif" font-size="12" fill="{colors["muted"]}">以標註多邊形短邊分組；不等同實際相機距離</text>']
    size_keys = ["small_under16px", "medium_16to32px", "large_32pluspx"]
    labels = ["小｜短邊 &lt;16 px", "中｜16–32 px", "大｜≥32 px"]
    size_arms = [("B_tile320_quad", "320 px", colors["blue"]),
                 ("B_tile384_quad", "384 px", colors["orange"]),
                 ("B_tile256_quad", "256 px", colors["green"])]
    for j, (band, label) in enumerate(zip(size_keys, labels)):
        y = 199 + j * 77
        out.append(f'<text x="584" y="{y}" font-family="Arial,sans-serif" font-size="13" fill="{colors["ink"]}">{label}</text>')
        for i, (arm, arm_label, color) in enumerate(size_arms):
            val = data["size"][arm][band]
            yy = y + 8 + i * 14
            out.append(f'<rect x="730" y="{yy}" width="260" height="9" rx="3" fill="{colors["soft"]}"/>')
            out.append(f'<rect x="730" y="{yy}" width="{260*val:.1f}" height="9" rx="3" fill="{color}"/>')
            out.append(f'<text x="1000" y="{yy+9}" font-family="Arial,sans-serif" font-size="11" fill="{colors["muted"]}">{val:.0%}</text>')
    legend = [("320 px", colors["blue"]), ("384 px", colors["orange"]), ("256 px", colors["green"])]
    for i, (label, color) in enumerate(legend):
        x = 590 + i * 125
        out.append(f'<rect x="{x}" y="428" width="10" height="10" rx="2" fill="{color}"/><text x="{x+16}" y="437" font-family="Arial,sans-serif" font-size="11" fill="{colors["muted"]}">{label}</text>')
    out.append(f'<text x="32" y="482" font-family="Arial,sans-serif" font-size="11" fill="{colors["muted"]}">同一驗證集已被檢視，圖表供錯誤分析；點開 README 中的連結可查看每圖散點、場景與失敗型態。</text>')
    out.append('</svg>')
    path.write_text('\n'.join(out), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--preview", type=Path, default=PREVIEW)
    args = parser.parse_args()
    result = build(args.archive)
    data = json.dumps(result, ensure_ascii=False, separators=(",", ":"))
    html = TEMPLATE.read_text(encoding="utf-8").replace("/*__DATA__*/null", data)
    args.output.write_text(html, encoding="utf-8")
    write_preview(result, args.preview)
    print(f"wrote {args.output} ({len(data):,} bytes of data) and {args.preview}")


if __name__ == "__main__":
    main()
