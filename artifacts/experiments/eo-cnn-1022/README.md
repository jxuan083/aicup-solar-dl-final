# H100 EO CNN 實測（2026-10-22）

使用 1 張 NVIDIA H100 80GB HBM3，MobileNetV3-small 整網路微調，固定 train / val 場景不變。總計 3-fold OOF 與最終重訓約 207 秒（包含裁切、推論與評分，不含環境安裝、上傳）。來源程式與測試 commit `1722e99`。

| 指標 | 原 DINO EO 分類器 | 本輪 CNN |
|---|---:|---:|
| 同框 crack TIoU F1 | 0.155742 | 0.721242 |
| 預測 crack 框數 | 98 | 13 |
| GT-crop 分類 F1 | 0.137405 | 0.782609 |

- 新舊 265 張 EO 圖的 11,942 個自動框座標與順序完全相同，只改分類。此輪不改定位模型。
- CNN 自動框 crack 匹配為 TP 8、FP 5、FN 1，見 `matching_diagnostics.json`；舊 DINO 為 TP9／FP89／FN0。這輪主要降低誤報，代價是漏掉一個 crack。
- CNN GT-crop val 為 TP 9、FP 5、FN 0；GT-crop 與自動框診斷須分開解讀。
- 6 epochs × 150 steps，batch 128，學習率 3e-4，正樣本抽樣比例 25%，預訓練 BN running statistics 固定。每折與最終訓練皆用相同配方，未依 val 選 epoch。
- 門檻 0.9899863600730896 只以 train-scene OOF F1 選出；OOF F1 為 0.170667（TP 32、FP 0、FN 311，15,425 片中 343 個 crack）。OOF 與目前 val 差異大，反映場景／樣本與模型校正差異，不能只報漂亮的 val 數字。
- 現有 val 歷史上已多次查看，僅 9 個 crack、集中兩個場景。本輪結果是開發候選，不是未觸及的獨立測試證據，更不是競賽平台分數。
- 沒有推論競賽 test、產生正式提交或更換 IR 分類器。後續需以其他獨立場景檢查誤報與穩健性。
- `report.json`：完整本地評分；`selection.json`：訓練 OOF 門檻、場景與配方；`*_history.json`：每 epoch loss；`*_scores.npz`：OOF 與 val scores；`EO_val_predictions.json`：固定 val 預測；`provenance.json`：權重雜湊與路徑。
- 權重保存在遠端持久磁碟，以及本機忽略目錄 `outputs/eo-cnn-1022/model.pt`。大型裁切 cache 留在遠端，不提交 Git。
