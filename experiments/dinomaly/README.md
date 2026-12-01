# 裂痕研究：Dinomaly 移植與 noisy bottleneck 消融

日期：2026-11-30。目的：期末報告的論文實驗；目前不產生或改動競賽提交檔。

## 問題與假說

部分熱點經影像調色後容易觀察；EO 裂痕訊號則微弱，肉眼也難以辨認。
研究問題是：只用正常面板學習特徵重建，是否能辨識標成 `crack` 的面板？
異常分數也可能受反光、髒污、格線、場景差異影響，因此不能預先宣稱它能辨認裂縫。

主論文：Jia Guo et al., **Dinomaly: The Less Is More Philosophy in Multi-Class
Unsupervised Anomaly Detection**, CVPR 2025, pp. 20405–20415。

- 論文：https://openaccess.thecvf.com/content/CVPR2025/html/Guo_Dinomaly_The_Less_Is_More_Philosophy_in_Multi-Class_Unsupervised_Anomaly_CVPR_2025_paper.html
- 作者程式：https://github.com/guojiajeremy/Dinomaly
- 固定版本：`1f252be03a918789b19848f0ca37166e7c28dada`（Apache-2.0，保留雲端原始 repo 授權）

直接匯入作者的 ViTill、DINOv2-registers Base/14 encoder、8 層 linear-attention
decoder、bMlp、StableAdamW、hard-mining cosine loss、scheduler 與 anomaly map 函數。
不是只用相近架構重新命名，也不宣稱重現原論文 MVTec 分數。

## 固定實驗協議

1. 使用本目錄 `splits/ck_fold0..3.json`：依官方 12 個連拍組，以影像數平衡分為四折，
   不使用瑕疵標籤分折。每次執行都逐影像比對官方 CSV，拒絕自建群組替換。
   舊的 `/data/solar-kfold/kfold.tgz` 四折只隔離 81 個自建群組，仍跨越官方組，
   不作本研究的泛化驗證。新四折影像數為 305／288／226／227。
2. 外層 train 的 20% 場景另留作 calibration。只取其正常面板，預先固定以
   異常分數第 99 百分位作門檻。外層 val 不選門檻、訓練長度或 checkpoint。
3. 剩餘 train 場景只以 `solar_panel` GT 裁圖訓練，`crack` 不參與 fitting。
4. 用外層 val 全部正常／裂痕 GT 面板裁圖評估，先隔離辨識能力與定位誤差。
   annotation index 跟著物件保存，不以刪框後的列號對回舊分數。
5. `full`：bottleneck dropout=0.2；`no_noise`：只將這個 dropout 改為 0。
   相同 seed、訓練資料、decoder、優化器與 batch 順序。
6. 同一驗證集分別測原圖、原生面板短邊退化至 85px／42px。退化先在原圖
   尺度完成，再送模型；此為合成尺度診斷，不能當作真實遠景 crack 的驗證。
7. 報 AUROC、Average Precision、固定 calibration 門檻下 P/R/F1；保存逐物件分數、
   資料 manifest、SHA256、訓練曲線與影像／異常熱圖。沒有裂縫像素 GT，不報 pixel IoU。
   無正例的折照樣保留，報誤報數與正常板誤報率；AUROC/AP 記為 undefined，
   不假造 0／1，也不把這折從誤報統計中刪除。

## 與作者設定的差異

- 資料改為本賽 EO 面板裁圖，從 multi-class benchmark 改為 panel-level normal/crack。
- 保留完整面板，resize 到 392²，不採用作者 448→392 中央裁切，以免刪掉邊緣訊號。
- 初輪固定 **500 iterations**、batch 16、每折最多 4096 正常 fit panels，
  calibration 最多 512 panels；這是 **short-budget pilot**，作者範例為 5000 iterations。
  loss 的 hard-mining ramp 也會因短訓練而未走完，不將 pilot 輸贏解讀成方法的最終效果。
- CUDA smoke 為 5 iterations、224²、batch 4、64 fit／16 calibration／每類最多 8 val panels。
  它只驗證工程鏈路，分數不作研究結論。
- 訓練門檻只使用 normal calibration；原程式 benchmark 的最佳 F1 並非此處的部署門檻。

## 執行與產物

Mac 僅生成／檢查程式與傳送 metadata，不下載第三方模型 repo／權重，不跑競賽推論。

- H100 job：`solar-dinomaly-1130`，1 GPU，TTL 6h，max restarts 0。
- 雲端獨立目錄：`/cache/solar-dinomaly-1130/`；原資料只讀取。
- Windows smoke：`E:\AI\solar-dinomaly-1130`，獨立環境沿用既有 CUDA 套件。
- `pilot500-official/fold{0..3}/{full,no_noise}/metrics.json`：各折各臂結果。
- pilot 工程驗收後自動接 `full5000-official/`：作者的 5000 步預算，同一 normal subset、
  calibration 與四折，避免把短訓練的輸贏當成方法結論。兩階段均輸出每折報告圖。
- 同目錄 `protocol.json`、`training.jsonl`、`*_scores.npz`、`*_examples.json`、`*.jpg`。
- `summary.json` 會在每個完整 arm 完成後更新；`DONE.json` 才表示整輪完成。
- 不使用競賽 test，不自動上傳平台，不覆寫現役 submission／模型。

檢查：`uv run --with numpy --with scikit-learn python -m unittest discover -s experiments/dinomaly -p 'test_*.py'`。
14 項測試涵蓋資料隔離、權重快取與結果回收；全部以合成資料測試，不在 Mac 執行競賽影像推論。

下一階段：兩種訓練預算完成後，補多種子，以及同一 GT-crop
協議下的監督式 C-RADIO baseline。比較時揭露監督式模型使用正例標籤、
Dinomaly 只使用正常資料；不得將訓練訊息量不同的比較解讀成純架構勝負。

## 已完成初測（2026-11-30）

RTX5080、seed1、500 steps、官方 G04 留出（2368 panels，其中 310 crack），兩臂資料及程式 hash 已核對。

| 方法 | Native AP | 85px AP | 42px AP | Native 固定門檻 TP / FP |
|---|---:|---:|---:|---:|
| full | 0.83392 | 0.73159 | 0.47026 | 5 / 0 |
| no_noise | 0.83457 | 0.75322 | 0.44669 | 19 / 0 |

這是一折短預算結果：有排序訊號、縮小時 AP 下降；noise 未見一致優勢。
正常資料校準的門檻漏掉大部分裂痕，不能直接部署，也尚未與同協議監督模型比較。
不是測試集／Public 成績，不是真實遠景的量測。

結果：[first_fold_pilot.json](../../artifacts/experiments/dinomaly-1130/first_fold_pilot.json)
與 [報告圖](../../artifacts/experiments/dinomaly-1130/fold0_report.png)。

## 2026-12-01 續跑修復

- 11/30 兩次雲端工作先後因缺少 colorama、Meta 權重下載 TLS EOF 失敗；不列作完成結果。
- 已在 CPU helper 下載完整 encoder，SHA256 與已完成桌機實驗一致。
- `prepare_weights.py`：驗證既有快取，下載重試，校驗完成後才原子替換，保留 TLS 憑證檢查。
- `job.sh`：依 DINOMALY_FOLDS 與 DINOMALY_RUN_TAG 隔離平行工作，固定相同樣本及訓練設定。
- H100 工作 `solar-dinomaly-1201-a`（fold 0、2）及 `solar-dinomaly-1201-b`（fold 1、3），各一張 GPU、TTL6h。
- `watch_results.py` 監看兩組工作，成功後以短期 CPU helper 從持久 volume 回收，避免 GPU pod 結束後無法拿檔。
- `export_results.py` 重新核算 AP、AUROC、99th-percentile 門檻與誤報數；要求四折兩臂及兩種預算共 48 組條件完整才標為 complete。
- AP 僅在有兩類的折計算；跨折彙整使用有正例折的 macro AP，不混合不同模型的原始分數計算 pooled AP。
- 只回收 JSON、逐片分數與報告圖片；模型權重留在雲端。
- 完成結果以 `outputs/dinomaly-1201/verified-1201-report.json` 的 complete 欄位為準。

訓練預算比較的限制：500 與 5000 步沿用 runner 的 warmup/cosine 排程，warmup 分別為 50／100 步，cosine 曲線亦隨總步數改變；差異不可解讀為只增加步數的單一因素因果效果。每種預算內兩臂排程相同。
