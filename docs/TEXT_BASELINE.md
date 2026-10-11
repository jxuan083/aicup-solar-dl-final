# 文字基線實測（2026-10-11）

最新平台回報：v2 instance已提交，总分0.0643389、文字／hotspot皆0，比probe1低0.0006245。下文「尚未上傳」「優先比較」是提交前歷史紀錄，目前撤回加分首選，詳見PUBLIC_V2_REVIEW.md。

## 已完成與範圍

文字已在Windows桌機獨立 `.text-venv` 下載模型、跑BERTScore與場景折外驗證；無模型訓練。Mac只產生JSON、檢查格式。主模型預先指定 `bert-base-chinese`，多語模型為敏感度檢查，不能用驗證最佳模型宣稱官方規格。

796筆異常原因無缺漏：crack 352筆／49種句／10場景，hotspot 444筆／80種句／15場景。採既有5折場景分組；各折代表句只從其train場景選，另外保留固定val。每笔與每場景平均都記錄，避免連續影像重複句主導結論。

本測試條件是已知正確異常類別，未包含漏檢、誤檢或定位配對損失。因此不是平台F1_TEXT、不是總分預測，也不能把原因相似度當成真實故障診斷。

## 主模型第一輪結果

BERTScore 0.3.13（hash內作者版本字串0.3.12）、transformers 4.48.3、torch 2.7.1+cpu；中文模型8層，revision `8f23c25b06e129b6c986331a13d8d025a92cf0ea`；IDF關閉、slow tokenizer，只trim原因外側空白。使用作者 `BERTScorer.score()`，其同一次呼叫會快取重複句embedding，不自製近似計分。

五折OOF原始F1：

| 類別／方法 | 每筆平均 | 每場景平均 |
| --- | ---: | ---: |
| crack 高頻句 | 0.76959 | 0.73524 |
| crack 每筆加權代表句 | 0.76780 | 0.75850 |
| crack 場景等權代表句 | 0.76945 | 0.76276 |
| hotspot 高頻句 | 0.74677 | 0.73495 |
| hotspot 每筆加權代表句 | 0.77868 | 0.75186 |
| hotspot 場景等權代表句 | 0.74196 | 0.72839 |

hotspot每筆加權代表句相對高頻句有改善；場景等權不是一定較好。crack單一固定val只有9筆／2場景，不足以單獨支持方案。OOF用於策略探索，仍需要下一輪未參與策略選擇的場景或平台對照，不能當完全獨立最終估計。

作者中文baseline F1=0.5475578308。若啟用作者rescale，每筆平均：crack三方法0.49075／0.48679／0.49044，hotspot0.44030／0.51084／0.42967。原始約0.78並不代表官方會給0.78；官方encoder、layers、IDF、rescale與聚合未知，這是目前重要不確定性。

## 可提交比較檔

固定來源 `submissions/v1_IR_contrast_conservative.json`，1392張／10127物件，其中95 hotspot、0 crack。三份只改reason，框座標、順序、label與其他欄位逐一assert相同，官方格式checker全通過。

- `v2_text_frequency.json`：與v1內容與SHA完全相同，不必重複提交。
- `v2_text_instance_medoid.json`：95筆改為「推測為模組板破裂造成導電路徑受損及局部電阻增加，進而產生異常發熱。」；SHA256 `69e5f43d0935c33bc656bce65661638517de48f4b9b32104f3b0a89791afa87d`。
- `v2_text_scene_medoid.json`：95筆改為「推測旁路二極體發生異常，導致該區電池串被迫旁通而發熱。」；SHA256 `f920dad00adca3aa5e767d098167616802cead9e2f37dec1934081a579c51f18`。目前OOF弱於instance方案，作比較而非首選。

優先比較v1與instance版本，定位輸入完全一致，可觀察文字分項；尚未上傳，無新Public分數。文字提升仍受95個hotspot實際配對數限制，EO crack尚未檢出，不能靠文字模板單獨達0.85。

另在桌機檢查目前val IR預測：144 GT hotspot、34預測hotspot，依本地IoU≥0.5／同類greedy配對僅2對。此數字只診斷覆蓋率，不是官方文字計分分母；即使原因相似度高，漏檢與幾何仍是更大瓶頸。摘要 `outputs/desktop-text-1011/detection_coverage_proxy.json`。

## 重現與來源

程式 `src/text_baseline.py`、`src/make_text_candidates.py`；桌機runner `scripts/windows_text.ps1`、排程 `AICUP-Solar-Text-20261011`。主模型報告 `outputs/desktop-text-1011/report.json`、JSON hashes `submissions/text_candidate_manifest.json`。原始矩陣與模型快取留桌機；第二模型已於2026-10-11 15:59:39（台灣時間）完成，兩模型報告已取回。

作者API／rescale說明：[BERTScore官方repo](https://github.com/Tiiiger/bert_score)、[scorer實作](https://github.com/Tiiiger/bert_score/blob/master/bert_score/scorer.py)、[句向量快取實作](https://github.com/Tiiiger/bert_score/blob/master/bert_score/utils.py)。CPU輪子安裝：[PyTorch官方歷史版本](https://pytorch.org/get-started/previous-versions/)。官方比賽計分參考既有SCORING.md；本次沒有取得官方encoder設定。

## 多語模型敏感度檢查完成（2026-10-11）

`bert-base-multilingual-cased` 9層、revision `3f076fdb1ab68d5b2880cb87a0886f315b8146f8`、baseline F1=0.6280345321；其他設定同主模型。hotspot OOF instance代表句原始0.81071／rescaled0.49111，高頻句0.78830／0.43087；場景原始平均0.79009 vs 0.77766。crack三方法每筆原始0.81600／0.80854／0.82070，rescaled0.50534／0.48528／0.51798。

此結果支持「hotspot代表句在條件文字測試優於高頻句」對兩個encoder都成立；仍不支持平台文字可計分，不能用較高raw值改选官方模型。實際v2平台T=0，先處理異常配對，見PUBLIC_V2_REVIEW.md。桌機任務狀態SUCCEEDED，沒有模型訓練；本次未再生成或上傳候選。
