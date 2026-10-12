"""Export illustrative cases using frozen predictions; no fitting or test labels."""
import argparse
import base64
from collections import Counter
import json
from pathlib import Path

import cv2

from evaluate import score_image
from hotspot_baseline import classify, extract
from mask_baseline import predict_image


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--test-pred", type=Path, default=Path("outputs/hotspot-1011/candidate_submission.json"))
    args = parser.parse_args()
    split = read("data/split.json")
    model = read("outputs/hotspot-1011/model.json")
    val = read("outputs/hotspot-1011/val_candidate.json")
    test = read(args.test_pred)
    eo = read("outputs/mask_baseline_train.json")
    selections = [
        ("train", "EO", "train_0001", "訓練集：裂縫答案"),
        ("train", "IR", "train_0001", "訓練集：熱點答案"),
        ("val", "EO", "train_0007", "驗證集：裂縫尚未辨識"),
    ]
    val_cases = {}
    for key, predictions in sorted(val.items()):
        file_id = Path(key).stem
        gt = read(f"9_16_train_set/train/IR/label/{file_id}.json")["shapes"]
        if not any(o["label"] == "hotspot" for o in gt):
            continue
        rec, _ = score_image(gt, predictions)
        kind = "matched" if any(v > 0 for v in rec["hotspot"]) else "missed"
        val_cases.setdefault(kind, file_id)
    for kind, caption in [("missed", "驗證集：熱點沒有配對"), ("matched", "驗證集：熱點有配對")]:
        if kind in val_cases:
            selections.append(("val", "IR", val_cases[kind], caption))
    gray = next(k for k, objects in sorted(test.items()) if "/IR/" in k and any(o["label"] == "hotspot" for o in objects))
    skipped = read("outputs/hotspot-1011/test_skipped_unknown_palette.json")
    # Skipped manifest consists of dictionaries with a key, or plain image keys.
    pseudo = skipped[0]
    if isinstance(pseudo, dict):
        pseudo = pseudo["key"]
    selections.extend([
        ("test", "IR", Path(gray).stem, "測試集：灰階熱點預測，無答案"),
        ("test", "IR", Path(pseudo).stem, "測試集：偽色尚未處理，無答案"),
    ])
    cases = []
    for partition, modality, file_id, caption in selections:
        is_test = partition == "test"
        dataset = "test" if is_test else "train"
        base = "9_30_test_set/test" if is_test else "9_16_train_set/train"
        key = f"{dataset}/{modality}/image/{file_id}.jpg"
        image = cv2.imread(f"{base}/{modality}/image/{file_id}.jpg")
        if image is None:
            raise FileNotFoundError(key)
        if is_test:
            gt = None
            predictions = test[key]
        else:
            assert split["split"][file_id] == partition
            gt = read(f"{base}/{modality}/label/{file_id}.json")["shapes"]
            if modality == "EO":
                predictions = eo[key]
            elif partition == "val":
                predictions = val[key]
            else:
                objects = predict_image(f"{base}/{modality}/image/{file_id}.jpg")
                predictions = classify(objects, extract(image, objects, model["direction"]), model, model["reason"])
        height, width = image.shape[:2]
        scale = min(1, 600 / width)
        thumb = cv2.resize(image, (round(width * scale), round(height * scale)), interpolation=cv2.INTER_AREA)
        success, jpeg = cv2.imencode(".jpg", thumb, [cv2.IMWRITE_JPEG_QUALITY, 84])
        assert success
        def compact(objects):
            return [{"label": o["label"], "points": o["points"], "reason": o.get("reason", "")} for o in objects]
        focus = [o for o in (gt if gt is not None else predictions) if o["label"] != "solar_panel"]
        zoom = None
        if focus:
            points = [p for o in focus for p in o["points"]]
            x0, y0 = [min(p[i] for p in points) for i in (0, 1)]
            x1, y1 = [max(p[i] for p in points) for i in (0, 1)]
            pad = max(x1 - x0, y1 - y0) * .12 + 8
            left, top = max(0, x0-pad), max(0, y0-pad)
            right, bottom = min(width, x1+pad), min(height, y1+pad)
            zoom = [left, top, right-left, bottom-top]
        cases.append({"partition": partition, "modality": modality, "file": file_id, "caption": caption,
                      "width": width, "height": height, "image": "data:image/jpeg;base64,"+base64.b64encode(jpeg).decode(),
                      "gt": compact(gt) if gt is not None else None, "pred": compact(predictions), "zoom": zoom,
                      "counts_gt": dict(Counter(o["label"] for o in gt)) if gt is not None else None,
                      "counts_pred": dict(Counter(o["label"] for o in predictions)),
                      "scene": split["groups"].get(file_id) if not is_test else None})
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps({"scope": "Illustrative examples, not a random performance estimate; approximate matching",
                                    "test_prediction_source": str(args.test_pred), "cases": cases}, ensure_ascii=False), encoding="utf-8")
    print(json.dumps([{k:v for k,v in c.items() if k not in ("image", "gt", "pred")} for c in cases],ensure_ascii=False))


if __name__ == "__main__":
    main()
