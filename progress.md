# 太陽能板瑕疵競賽進度

更新：2026-10-22。完整實測：[第一輪追分報告](reports/追分實驗_2026-10-19.md)。以下本地代理均不是平台分數。

## 已完成

- Windows RTX 5080 已可執行，EO／IR 各 1,046 張訓練圖完整；固定 781 train／265 val、66／15 場景不變。
- DINOv2-small 的答案框與自動框特徵、EO／IR 分類、完整 530 張 val 端到端對照完成。
- 同框三類 macro TIoU：全正常 0.255880 → 雙模態 DINO 0.342880 → EO DINO＋IR 融合 0.423744。
- IR 同框熱點：舊亮度規則 0.077188 → DINO 0.107008 → train OOF 選出的融合模型 0.352152。
- IR boosting 開發 val 為 0.430185，但 train OOF 未勝出，保留為待確認候選。
- EO DINO 自動框 TP9／未匹配預測89／FN0，crack TIoU 0.155742；優先降低誤報。
- 定位診斷：EO 舊框覆蓋 9／9 個 crack；IR 新框只配對 83／144 個 hotspot。
- 全標註定位重跑與 10/12 原模型張量／預測完全相同，是重現。已修正未來 pilot 預設，避免後來加入的 normal-only 匯出策略排除瑕疵面板。
- 10/19 原始結果、模型與程式碼均已 commit；未新增平台提交。

## 2026-10-20 續跑結果與目前狀態

- EO HOG／統計／DINO 融合三組已完成並封存至 `artifacts/experiments/eo-texture-fusion-1020/`。train OOF 選出的融合版自動框 crack TIoU 0.154297、99 個 crack 預測，沒有勝過原 DINO 0.155742、98 個預測；不採用。
- EO 原 DINO 誤報集中於 scene40（42）、scene5（30），其餘 17 個分布在五個場景；案例聯絡圖已保存。目視顯示有同型面板、反光與跨面板候選，不能僅憑此宣稱模型已學到或沒學到裂痕。
- 下一個實驗為小型 CNN 微調；MobileNetV3-small 官方預訓練權重已下載、雜湊核對並傳至桌機，但尚未開始 CNN 訓練。已讓共用 crop helper 支援 128×224，原 DINO 預設尺寸不變，6 個相關測試通過。
- 使用者已重新授權啟用 H100。新 volume `pl-solar-work` 50GB 已 Bound，啟動 GPU 被平台回覆 quota 不足；當前 CLI 租戶 `leo83068` 的 allocation 為空。沒有雲端 workload。待確認購買租戶／平台配額，詳細見 [CLOUD.md](docs/CLOUD.md)。

## 視覺化論文範圍調整（2026-10-20）

- 來源：使用者本次回饋「感覺論文有點太多篇，記錄一下」。狀態：已記錄，待精簡，尚未決定保留篇數或名單。
- 老師指定從 VIS 2025 conference 或 IEEE Xplore 找論文；目前 SolarLens 頁面列有 5 篇引用與實作對照，5 篇是現有選題範圍，不能當成老師規定的篇數。
- 後續優先保留與實際視覺化功能最直接相關的核心論文，避免為涵蓋每篇而增加功能；其餘是否改列延伸閱讀，待選定範圍後處理。
- 本次僅記錄回饋，未刪除引用或變更視覺化頁面。

## 2026-10-22 H100 與 ASPIRE

- H100 已實際啟動並通過 CUDA 矩陣運算，配額不再阻擋。太陽能首輪的 `pl-solar-h100` 單卡容器已在結果與權重取回後結束，`pl-solar-work` 持久 volume 保留；目前改為 ASPIRE 雙卡容器。
- EO 1,046 張影像／標註完整上傳且分塊 SHA256 通過；CNN 程式新增場景 OOF 隔離與裁切對齊 3 個測試，H100 上全部通過。
- EO MobileNetV3-small 已在 H100 完成訓練與 265 張 val 評估（約 207 秒）。同框 crack TIoU 0.155742 → 0.721242，crack 預測 98 → 13 個（自動框 TP8／FP5／FN1，舊版 TP9／FP89／FN0）；GT-crop TP9／FP5／FN0、F1 0.782609。門檻只以 train-scene OOF 選出，OOF F1 0.170667；與 val 差異大，且 val 僅 9 個 crack／兩個場景，仍屬開發候選，非平台分數。結果已取回 `artifacts/experiments/eo-cnn-1022/`，權重另存 `outputs/eo-cnn-1022/model.pt` 與持久 volume；未推論競賽 test。
- 使用者授權直接安裝 ASPIRE 並使用兩卡。`pl-aspire-h100` 已運行 2 張 H100，專用 `pl-aspire-work` 100 GB，期限至 2026-10-22 21:39。LIBERO、SAM3 程式、PyRoki、GraspNet、cuRobo 已裝好；雙卡 CUDA、NVIDIA EGL RGB-D／動作、真實 IK、抓取候選推論與官方 doctor 通過。尚未跑完整 ASPIRE 任務，唯一已知前置阻擋是帳號 `jxuan083` 的 SAM3 權重授權待作者審核。原「缺 EGL／必須 8 卡／cu126」結論已過時。最新版進度與可重現證據在 `/Users/pl/work/aspire/progress.md`，配置與證據均已 commit。

## 接續順序

1. EO CNN 同框比較已完成並改善；下一步用獨立場景檢查誤報與穩健性，不依既有 val 微調門檻。ASPIRE 仍是同等重要項目，先補 EGL／圖形驅動檢查、確認 SAM3 授權與最新版任務配置。
2. 根據 IR 未有效配對的 61 個熱點，拆解漏框原因，再決定訓練場景／尺度與定位模型的投入。
3. 新候選先驗證跨場景與偽色分支，再跑競賽 test、官方格式檢查與正式提交；尚未做到。

共用記憶倉庫目前有其他未提交變更，依同步規則未修改其 memory；專案最新狀態以本檔與實驗報告為準。
