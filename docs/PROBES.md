# 公式探測提交

準備與格式驗證：2026-10-08。尚未上傳，沒有 Public 分數。

| 順序 | 檔案（Final/submissions） | 有預測的模態 | 物件數 |
|---|---|---|---|
| 1 | probe1_mask_panels_all.json | EO＋IR | 10,127 |
| 2 | probe2_mask_panels_EO_only.json | EO | 5,537 |
| 3 | probe3_mask_panels_IR_only.json | IR | 4,590 |

三份都涵蓋 1,392 image keys，全標 solar_panel，沒有異常文字。所有框來自既有自動 mask baseline；EO-only／IR-only 只是固定規則的模態消融，不挑選或人工修改 test 框。IR-only 可用 `python src/make_probe_ir.py` 重建；此步只轉換已存 JSON，沒有執行推論／評分。

## 能知道與不能知道的事

- 同一批預測的模態對照可測「移除 EO 或 IR 會掉多少 Public 分」，以及正常面板 baseline 的實際分數；不同模態的貢獻也含其資料量／難度／偵測品質，不可直接當作權重。
- 若有分項定位／文字分數，務必保留；這比單一總分更有資訊。
- 可以檢查分數與某些 aggregation 假設是否相容，不能從總分唯一還原公式；Public subset 不公開、沒有 test GT，train 推估不是 test 預言。
- `probe_expected_scores.json` 只含原兩份 train 代理估計，且假設空文字配對 T=0；不要把它稱 official expected score。第三份沒有新增 train 估計，以免啟動本機評分。
- 三份沒有異常預測，不能測 BERTScore 模型、文字正規化或異常配對。空配對如何計分尚待官方 kit。

## 上傳與記錄

順序 1→2→3。每次都記提交時間、提交 ID、實際 Public 總分、平台若提供的定位／文字分項、錯誤訊息及備註，再比較分數差。沒有明確收益時不再耗提交額度。每日最多三次，實際上傳前要確認當日剩餘次數。

目前三份均通過資料集官方 make_submission.py --check（使用依 test 檔名產生的 test_images.csv）。沒有正式官方 CSV 原檔，格式驗證基準的來源需如實保留。

| 檔案 | SHA256 |
|---|---|
| `probe1_mask_panels_all.json` | `3acc1adaf3954298adb3874fc3d61148b1a57941cb1fc856899744c588e56d03` |
| `probe2_mask_panels_EO_only.json` | `ee779477cd2fd7ea05cd4e5045b666cc7a43dc6c5240186c51993fd7371e28a6` |
| `probe3_mask_panels_IR_only.json` | `d7c1ea6fe78b155076434b140d95512cd2ecf0d884d5df1addf0644cd9d82133` |

## 2026-10-09 狀態

使用者確認 10/08 忘記上傳。三份仍未提交，沒有 Public 分數；今天上傳前確認當日剩餘次數。此次比較只針對 EO／IR aggregation，取色／鄰域熱差的新方案尚未產生預測，不混入這組對照。
