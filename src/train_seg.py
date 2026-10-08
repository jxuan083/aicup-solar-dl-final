"""Train a single-class ("panel") YOLO11-seg model on the scene-grouped split.

    python src/train_seg.py --model yolo11s-seg.pt --imgsz 1024 --epochs 40 --name panel_s1024
"""
import argparse
import os

from ultralytics import YOLO

WORK = os.environ.get("AICUP_WORK", os.path.expanduser("~/work/aicup2026_solar"))

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="yolo11s-seg.pt")
    ap.add_argument("--imgsz", type=int, default=1024)
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--device", default="mps")
    ap.add_argument("--name", default="panel_s1024")
    ap.add_argument("--fraction", type=float, default=1.0)
    a = ap.parse_args()
    YOLO(a.model).train(
        data=os.path.join(WORK, "yolo_panel/data.yaml"), imgsz=a.imgsz, epochs=a.epochs, batch=a.batch,
        device=a.device, project=os.path.join(WORK, "runs"), name=a.name, exist_ok=True, seed=0, deterministic=False,  # MPS 的 scatter/index_put 沒有 deterministic 實作
        workers=4, fraction=a.fraction, patience=15, plots=True,
        # mask_ratio=2 + overlap_mask=False 在遠拍圖（約 90 片/張）會吃到 27GB、M5 24GB 會 swap（101 s/it），
        # 改回預設；邊界精度交給推論時的黑色遮罩貼齊
        mask_ratio=4, overlap_mask=True, max_det=300,
        # 空拍俯視：上下翻轉合理；色彩擾動應付 test EO 偏亮與反光
        flipud=0.5, fliplr=0.5, degrees=5, hsv_h=0.02, hsv_s=0.5, hsv_v=0.5, mosaic=1.0, close_mosaic=5,
    )
