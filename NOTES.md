# AI CUP 2026 太陽能板瑕疵檢測 — 工作筆記

競賽頁：https://www.aidea-web.tw/topic/3c8ec48b-0dff-4b14-9b5e-d91bbb98c699
提交截止 2026-12-04 23:59（每日 3 次，以最後一次有效提交計 Private）。報名截止 11-16。

## 評分
Score = 0.7·F1_TIoU + 0.3·F1_TEXT（BERTScore-F1，只算已配對的異常實例）。Baseline 0.6523。
類別整合方式、EO/IR 是否分開算：官方 evaluation kit 未公布 → 用探測提交確認（見下）。

## 已確認的資料事實（EDA，`eda/`）
- 瑕疵框＝整片面板；99% 框是 4 點。
- **黑色背景＝所有 GT polygon 聯集以外**（train 驗證：框外 100% 純黑）→ 非黑區域即答案範圍。
- train 內近重複極多（最近鄰相似度中位 0.987），test→train 僅 0.90 → CV 必須依場景分組。
- 照片分近拍（每張 5–10 片）與遠拍（約 90 片）；EO 遠拍 0 個 crack。
- test IR 有 200/696 張偽色熱像，train 全灰階。

## 本地評分器（`src/evaluate.py`）
TIoU 依 Liu et al. CVPR 2019 實作，輸出 micro / macro / 分模態 四種假設。
Sanity：GT vs GT 0.998；角點抖動 σ=2px → micro 0.858，σ=5px → 0.681（貼合度極敏感）。

## 版本紀錄
| 版本 | 方法 | train micro | train macro | 備註 |
|---|---|---|---|---|
| mask_baseline v0 | 非黑連通塊 → 4 點擬合，全標 solar_panel | 0.533 | 0.179 | EO 52%、IR 33% 面板是獨立連通塊；配對到的平均 TIoU≈0.96 |

## 探測提交（確認計分規則）
預估總分（0.7×定位，無瑕疵→文字 0；train 估計）：

| 假設 | probe1 全部 | probe2 只 EO |
|---|---|---|
| micro（全部混算） | 0.373 | 0.281 |
| macro（三類平均） | 0.125 | 0.095 |
| 分模態後平均 micro | 0.366 | 0.219 |
| 分模態後平均 macro | 0.185 | 0.110 |

判讀：probe1 分辨 micro vs macro；probe2 分辨 EO/IR 是否分開算。
實際 Public 分數：probe1 = （待填）、probe2 = （待填）

## 下一步
1. 依探測結果確定評分器的主要指標。
2. 切開黏在一起的面板：instance segmentation（YOLO11-seg + SAHI），外緣再用黑色邊界貼齊。
3. 瑕疵分類器（面板拉正裁切；EO 參考同組 IR）。
4. reason：BERTScore medoid 搜尋。
5. 依場景分組的 GroupKFold。
