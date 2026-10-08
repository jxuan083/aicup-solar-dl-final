# IR hotspot 複製到 EO crack 的短版驗證

日期：2026-10-08。使用者提出「IR 比較好判斷，可否把答案複製到 EO」，並要求試用。這輪在 Mac CPU 只做 JSON 標註幾何對照，沒有影像模型、GPU 或訓練，也没有改 test。原始 JSON 在 `outputs/ir_transfer_annotation_check.json`（產物不進 git），可用 `src/check_ir_transfer.py` 重現。

## 測的是什麼

- 使用 **GT IR hotspot** 當來源、**GT EO panel polygons** 當完美面板候選，不是實際 detector 輸出，也不是 official TIoU。標註幾何的 oracle 診斷比實際系統理想化。
- 三種轉換：原座標照貼、按影像解析度縮放、兩邊 GT 面板聯集的 bbox 做 x/y 線性映射。第三種只是假設相同 FoV 的粗對齊，不是真正 registration。
- 各用固定 IoU threshold 0.1／0.25／0.5 做幾何一對一配對；選配對時不看 EO 的 crack label。被 IR hotspot 對到的 EO panel 才標為 crack；再對照 EO GT 類別，計算 binary panel precision／recall／F1。
- 相同 frame ID 不等於同一片面板。此試驗不驗證物理對應的正確性，不能用 TP 比例宣稱 hotspot 與 crack 的因果關係。

## 覆蓋與限制

1,046 對中有 30 對含非凸 polygon。此短版只實作凸多邊形 clipping，明確排除這 30 對，避免算法失效卻繼續算。剩餘 1,016 對，EO 29,364 片／345 crack，IR 26,278 片／439 hotspot；只有 304 對的 EO/IR 面板數相同。結果不能視為全資料集分數。

沿用 `data/split.json`，scene val 可評估部分只有 **9 個 crack**；recall 波動很大，不據此調 threshold。全體結果含 train，不能當泛化成績。要進一步驗證需有足夠獨立 crack 場景的 OOF。

## 實測結果

| 轉換 | IoU門檻 | 全體TP | 全體FP | 全體FN | 全體P | 全體R | 全體F1 | val命中/GT | valFP |
|---|---|---|---|---|---|---|---|---|---|
| raw_coordinates | 0.1 | 0 | 225 | 345 | 0.000 | 0.000 | 0.000 | 0/9 | 80 |
| raw_coordinates | 0.25 | 0 | 18 | 345 | 0.000 | 0.000 | 0.000 | 0/9 | 16 |
| raw_coordinates | 0.5 | 0 | 0 | 345 | 0.000 | 0.000 | 0.000 | 0/9 | 0 |
| image_size | 0.1 | 202 | 229 | 143 | 0.469 | 0.586 | 0.521 | 1/9 | 143 |
| image_size | 0.25 | 72 | 214 | 273 | 0.252 | 0.209 | 0.228 | 0/9 | 136 |
| image_size | 0.5 | 0 | 70 | 345 | 0.000 | 0.000 | 0.000 | 0/9 | 52 |
| panel_union_bbox | 0.1 | 209 | 228 | 136 | 0.478 | 0.606 | 0.535 | 1/9 | 143 |
| panel_union_bbox | 0.25 | 209 | 213 | 136 | 0.495 | 0.606 | 0.545 | 1/9 | 128 |
| panel_union_bbox | 0.5 | 176 | 141 | 169 | 0.555 | 0.510 | 0.532 | 1/9 | 80 |

## 判斷與下一步

- 原座標複製完全無法命中：兩台相機座標系不同。
- 解析度縮放不能處理 FoV 差異；面板 bbox 粗對齊在全體有關聯訊號（threshold .25：TP209、FP213，P≈.495、R≈.606），但 val TP1／FP128，尚不可部署。
- 即使用 GT hotspot 與完美 EO panel candidates，仍有大量誤標，因此 **不將直接轉移作為競賽提交策略**。這沒有證明精確配準後的融合無效；它只排除了三種粗轉換作為可靠捷徑。
- 下一個無訓練驗證：小樣本自動配準，檢查同物理面板的 matching precision／coverage；不要用 EO crack label 選配準。若多個 row/column alignment 同樣合理，標成 ambiguous 並 abstain。
- 若配準不足，改 OOF IR scene hotspot 訊號輔助 EO，而非將每個 hotspot 強制變 crack；加入 IR 場景置換／dropout 對照。這是方案建議，沒有新增模型結果。
- test 沒有標註，異常比例未知；不假設沿用 train 的 1–2%。全正常策略也不能因 class imbalance 的高 accuracy 當成高競賽分數。

## 重現

```bash
python src/check_ir_transfer.py --train-dir 9_16_train_set/train --split-file data/split.json --out outputs/ir_transfer_annotation_check.json
```

輸出 SHA256：`9ea7b25d430f6cf322f2b6e562db5a4f408fb225efbc91522fb08e9b76a23911`。腳本有已知相交正方形的 IoU=1/3 sanity check；這不是全面幾何測試，非凸資料須換可靠幾何庫後補跑。
