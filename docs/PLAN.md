# 計畫

> 目前目標：總分約0.85（2026-10-11使用者指定），並通過程式碼與技術文件審查（Colab可重現）。
> 建立：2026-10-08。計畫有變動時在文末「變更紀錄」追加，不覆蓋舊內容。

## 1. 分數拆解與目標

`Score = 0.7·F1_TIoU + 0.3·F1_TEXT`。Baseline 0.6523，2026-10-08 Public 第一名 0.8768。

| 項目 | 目前 | 目標 | 主要槓桿 |
|---|---|---|---|
| F1_TIoU（定位與類別） | scene-val代理0.212696；非Public | ≥ 0.90（工程目標） | 切開黏住的面板；四角貼合度（偏 2px 就掉到 0.86） |
| F1_TEXT（文字） | Public探測0；新候選文字未評估 | ≥ 0.75（工程目標） | 各類別最佳句；異常要先配對成功才有分 |
| 異常分類 | 未做 | 先建立可信的單模態 baseline | 同時看 class-aware TIoU、異常 recall 與文字配對 coverage |

優先順序原則：**先驗證幾何與評分，再建立定位、分類、文字 baseline；依場景外端到端收益安排投入**。

## 2. 流程架構（目標版本）

```
影像 ─┬─ 非黑遮罩（現有資料外緣線索，非內部分界真值）
      │
      ├─ 面板核心分割（U-Net，借用 DBNet／PSENet 內縮標籤）
      │       └─ 二值核心聯集 → CC；需驗證一塊對一片
      │
      ├─ watershed 擴張（限制在非黑區域內）→ 每片面板候選區域（精度待 oracle）
      │       └─ 擬合四邊形（逐邊最小平方＋交點）
      │
      ├─ 面板分類（透視校正裁切 → 正常／瑕疵）
      │       ├─ EO crack：先單模態，再融合 OOF IR 場景 hotspot 訊號
      │       └─ IR hotspot：RGB＋色表增強；已確認 LUT 才反查
      │
      └─ reason：折內搜尋類別／子群代表句，折外 BERTScore 驗證
```

非黑聯集不提供內部分界，watershed 的定位能力待 P2 驗證。此路線是自訂核心解碼，並非完整 DBNet。分開量化幾何、分類、文字，最後檢查端到端配對 coverage。現有評分器是代理指標，不等於競賽官方 kit。

## 3. 階段與驗收門檻

每一階段結束都要有遠端計算的離線分數與評分器版本，過了門檻才進下一階段。泛化驗收一律用 `data/split.json` 的場景分組 val（或 5-fold OOF）。

| 階段 | 內容 | 驗收門檻 | 狀態 |
|---|---|---|---|
| P0 基礎建設 | EDA、代理評分器、mask baseline、場景分組 | 固定 split manifest 全圖分母；sanity／作者程式差異記錄；scene 稽核 | 既有完成；評分修正待遠端核驗 |
| P1 規則確認 | probe 僅作弱證據；取得官方 kit／明確回覆 | 官方確認配對、類別／模態整合、文字模型與分母 | 待官方確認 |
| P2 解碼上限 | A GT raster 擬合；B 二值核心 CC；C watershed；分層及擾動 | 指定代理模式定位 F1 ≥0.97；seed recall ≥99.5%、合併／碎裂各 <0.5%（工程目標） | 程式／spec 已準備；尚無遠端結果 |
| P3 面板核心模型 | U-Net（512 切塊、全解析度）預測核心 | 同版本 val 純定位 F1 ≥0.90；另報 class-aware F1、漏檢與小／border 層 | |
| P4 文字 | BERTScore 最佳句搜尋（bert-base-chinese 與多語模型都測） | 折內選句、折外高於固定代表句；報模型 hash 與 matched-defect coverage | |
| P5 異常分類 | 單模態 → OOF IR 場景 late fusion；配準驗收後才 panel fusion | 場景外 PR-AUC／固定 FP recall 提升；折內調門檻；場景不足不強用五折 | |
| P6 衝分 | 偽色處理、TTA、ensemble、pseudo-label、邊界精修（SAM 系） | 每項都要在 val 上有正向貢獻 | |
| P7 凍結與交件 | Colab 重現腳本、權重、環境、技術報告 | 乾淨環境從頭跑出相同提交 | |

### P2 實驗拆解（研究建議，尚未產生分數）

A：每片 GT polygon raster→contour→四線擬合，隔離像素座標／擬合誤差；比較 minAreaRect，不預設固定 0.5px 補償。B：`r=0.4/0.6/0.8` 內縮後合成二值 union，再做 CC；不得把 GT instance ID 送入解碼。比較原解析度／1/4 stride 與空核心 fallback 比例。C：同一批 CC 比較 flat、負 union-distance、image-gradient watershed，`watershed_line=False/True`；使用同一 fitter。A 不達標先修擬合，B 不達標改核心尺度／解析度，C 不達標比較 learned boundary 或 PSENet 多尺度擴張。

EO／IR、touching／isolated、尺度四分位、真影像碰邊分層，列定位 F1、recall、合併／碎裂及角點誤差；另做 ±1px 位移、侵蝕／膨脹、漏／split seed 壓力測試。tile 與真圖邊界分開：原圖生成標籤再裁切，overlap 機率回原圖融合後 CC／解碼。幾何 oracle 全部標 panel；借用 GT 類別的 oracle 要標記完美分類假設，不能稱端到端成果。全 train oracle 是診斷，shrink 與門檻選擇使用 train/val 隔離。

### 偽色與融合的最小消融

IR 先比較原 RGB、灰階＋rank、RGB＋palette/gamma 增強；保留未改動與已見／未見合成 palette val。同底圖變體留在同一 scene fold，先固定非黑遮罩。已知 LUT 反查附 residual／confidence，只估相對 index；普通灰階 rank 不保證熱順序。比較 scene scalar＋panel rank，避免逐片正規化抹掉整片異常熱度。

EO 先單模態，再使用折外 IR predictor 的場景 top-k／密度 late fusion；加入 IR dropout／別場景置換，不用 GT hotspot。只有自動 registration＋匹配通過驗收的 subset 才做逐片融合。每 fold 列異常 scene 數，少於可支持的折數時改 repeated group holdout；分類門檻、medoid、pseudo-label 均在折內建立。詳細來源與回饋見 [研究報告](../reports/太陽能%20面板%20核心分割%20計畫審查.md)。

## 4. 時程（到 2026-12-04）

| 期間 | 重點 |
|---|---|
| 10/08–10/12 | P1 上傳探測；P2 上限實驗；P4 文字代表句（BERTScore 推論也放遠端） |
| 10/13–10/26 | P3 面板核心模型（Windows RTX5080）；第一份「面板＋文字」正式提交 |
| 10/27–11/16 | P5 異常分類；**11/16 前完成報名與隊伍確認** |
| 11/17–11/30 | P6 衝分 |
| 12/01–12/04 | P7 凍結；最後一次提交只交 CV 最穩的版本，不交實驗版 |
| 12/09–12/16 | 交報告與程式碼 |

## 5. 提交策略
- 每天 3 次，全部記錄在 `NOTES.md` 的提交紀錄表（日期、檔案、內容、本地預估、Public 實際）。
- Public 只用來確認格式、判讀規則、檢查「本地分數與 Public 是否同方向」，**不用來調參**（Public 只是部分 test，且最後只看最後一次提交）。
- 每次提交前：官方 `make_submission.py --check` 必須通過。
- 最後 3 天不交未驗證的東西；若中途交過實驗版，最後一定交回穩定版。

## 6. 算力與環境
- **預設所有實驗运算在 Windows RTX5080 執行**（2026-10-09停止使用zCLOUD）。2026-10-11已複驗SSH，專案環境正配置；Mac只編輯、生成檔案及合成測試，不自動改在Mac CPU／MPS跑資料實驗。
- GPU 訓練用Windows RTX5080／CUDA；Colab保留作為P7審查的可重現驗收。
- CLI `zb v0.1` 已安裝，登入與 API 連線已確認，`zb gpus` 列出 h100（PER NODE=8；此數字不是剩餘配額）。
- `workdir` 唯讀掛載於 `/workspace`，上傳上限 1 GiB；資料使用 persistent volume，結果寫入 `/outputs`。操作見 `CLOUD.md`。
- 歷史本機產物在 `~/work/aicup2026_solar/`，不繼續在此跑實驗。

## 7. 風險與對策
| 風險 | 影響 | 對策 |
|---|---|---|
| 主辦方更換資料集，拿掉「依 GT 塗黑」的特性 | 外緣貼齊失效 | 面板核心模型自己也要能預測外緣；遮罩只當加分項 |
| 計分規則與假設不同（例如每類平均） | 異常類別權重大增 | 取得官方 kit／回覆；probe 不能唯一確認公式，先保留四種假設 |
| test 偽色 IR（200 張） | 模型在 29% IR 上失效 | 先比較原 RGB／灰階／palette 增強；已確認 LUT 才反查，灰階 rank 不還原熱順序 |
| 本地 val 與 test 分布不同 | 調出錯的門檻 | 場景分組切分；比對本地與 Public 的變化方向 |
| EO crack 肉眼難辨、資料少且集中 | 分類不穩 | 先單模態；OOF 場景 IR 融合＋置換／dropout；以異常配對與文字 coverage 決定投入 |
| 網路慢（約 190 KB/s） | 下載模型與套件耗時 | 提前在背景下載；能用已快取的就用 |
| 審查無法重現 | 失去名次 | 固定 seed、版本、權重；P7 在乾淨 Colab 從頭跑一次 |

## 8. 待確認問題
1. 類別整合方式（micro／macro）與 EO/IR 是否分開 → 官方 kit 或主辦方明確回覆；probe 只作弱證據。
2. BERTScore 用哪個模型、是否 rescale → 等官方 evaluation kit。
3. 官方 `test_images.csv` 與 evaluation kit 是否在登入後的下載區。
4. 隊伍組成與報名（11/16 截止）。

## 變更紀錄
- 2026-10-08：初版。面板模型由 YOLO11-seg 實例分割改為 DBNet 式「核心＋擴張」（理由見 `LOG.md` 第 13 段）。

- 2026-10-08：依使用者決策，運算預設由本機／Colab 改為 zCLOUD；Colab 僅保留交件重現用途。

- 2026-10-08：依原始文獻與評分器靜態審查修訂：P2 拆 A/B/C 與核心擾動；P1 不再以 probes 唯一確認規則；純定位／class-aware 評分分開，歷史分數附版本。灰階不視為溫度還原，EO／IR 優先 OOF 場景 late fusion；文字改折外驗證，降低未重現論文性能數字的證據權重。全部為研究與待驗建議，沒有新增實測。
- 2026-10-08：遠端啟動受阻：空 allocation／usage 不代表有 H100 配額，H100 no-queue 回覆 insufficient GPU quota；資料上傳 finalize 被 upstream rejected。程式與 spec 已準備，尚無 oracle 分數；詳見 CLOUD.md。

- 2026-10-08：依使用者決策，第一步改為官方公式／scoring contract 查證與切入點分析，見 `SCORING.md`；配對與 aggregation 不用代理實作補成官方規格。訓練由可驗證的具體假設驅動。

- 2026-10-09：三份Public分項支持正常類別约1/3權重，異常不可忽略；第二輪probe4～6已完成，待提交。使用者要求同步開始衝分：先做IR無訓練亮斑／鄰板基線，場景分組校正和自動框端到端驗證，改善後才導出候選；程式與遠端spec已備，但GPU配額再次不足。細節見SCORE_PUSH.md；不是已完成實測。

- 2026-10-09：使用者停止使用zCLOUD；不再重試配額或上傳。後續採Windows RTX5080，待接通環境；既有程式可移植，Mac不自動承接資料運算。

- 2026-10-11：按共用memory更正WindowsSSH早在10/09已接通，當日重新複驗成功；獨立配置Python3.12與IR基線任務，不再以缺連線當阻擋。

- 2026-10-11：第一輪IR無訓練基線在Windows完成，保留全部test幾何，95 IR改hotspot。完整530張scene val三類定位代理0.205544→0.212696，正常略降但hotspot增益較大；官方格式通過、尚未提交。M0保守門檻recall6.25%，不代表分類完成；下一步驗證跨場景門檻與色表，詳見IR_BASELINE.md。

## 0.85目標與三條工作線（2026-10-11）

工作拆EO（定位＋crack）、IR（定位＋hotspot）、文字（异常原因）；EO與IR共享面板定位底座。計分不是三條等權，而是0.7定位＋0.3文字；三類等權仍是平台分項支持的推論。

以L≥0.90、T≥0.75為工程目標，代數總分≥0.855；也可用L=T=0.85到0.85。若三類等權成立，任何一類永遠零，即使另兩類與文字完美，總分上限0.766667，所以EO crack不能留到最後。文字零的全局上限只有0.7。以上是目標預算，不是性能保證。

IR v1只增加約0.005的離線總分代理，是保守baseline而非0.85主線。目前主要缺口是幾何定位、EO裂縫與IR召回。先在桌機執行IR-only GT核心定位oracle，檢驗解碼上限；該測試不訓練神經網路，GT seeds不能用於test，IR高分也不代表EO或正式模型高分。其結果用於決定定位方案是否值得投入；訓練尺度／門檻仍須在train場景選擇。

- 2026-10-11：IR-only 265圖oracle完成，GT直接0.998630、mask0.276557、最佳flat r=.8為0.953969，未達0.97工程門檻。先診斷raster／fitting／watershed損失，不以GT種子高分宣稱模型達標。原始報告outputs/desktop-oracle-ir-1011/report.json；EO尚未跑。

- 2026-10-11：依「文字先拉跟測試」完成主模型下載與場景OOF，不訓練文字模型；候選只改95個hotspot原因。hotspot每筆代表句優於高頻句但文字分受漏檢／配對制約，先比較固定幾何v1/v2 instance。多語敏感度測試仍進行，詳見TEXT_BASELINE.md。

- 2026-10-11 16:21:40：v2平台總分0.0643389，異常與文字皆0，低於probe1。撤回v2作加分首選；先驗證異常配對／召回與定位，不再以條件BERTScore推主預測。原預估0.22保留供稽核，回報見PUBLIC_V2_REVIEW.md。

- 2026-10-11：Claude獨立意見已讀取並審查，下一步先稽核同模態val/test自動框與亮度特徵分布、GT-crop到自動框的校準落差，再重演模態代理與折外配對。診斷不等於新模型結果；尚未执行。詳見CLAUDE_REVIEW_V2.md。

- 2026-10-12：使用者同意先小量pilot，沿用原scene split、不重切。已启动IR30張／val20張／5epoch桌機背景任務；先驗證方法①，環境下載中、尚无結果。SAM3／Poly-DETR可執行限制見LOCALIZATION_PILOT.md。

- 2026-10-12 16:59：定位小量試驗＋全265 IR val完成；30圖5ep last＋前景quad幾何代理0.31339 vs baseline0.27656，仍有漏框大缺口，優先分尺度／場景診斷，不直接擴大全量或提交。文字線依使用者交由Claude處理。
