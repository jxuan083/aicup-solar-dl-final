# 工作紀錄（時間順序）

每筆記錄：做了什麼 → 為什麼 → 結果 → 決策。數字都可由對應腳本重現。

---

## 2026-10-08

### 1. 初步 EDA（`eda/visualize.py`，圖 01–08）
- 做了什麼：統計類別數、每張面板數、物件大小、瑕疵位置、train vs test 像素分布、抽樣疊框。
- 結果：
  - EO：solar_panel 29,553、crack 352；IR：solar_panel 26,257、hotspot 444。
  - 有 crack 的 EO 影像 258 張（25%），有 hotspot 的 IR 428 張（41%），兩者皆有 214 張。
  - 背景都被塗黑（EO 約 50–58% 像素為黑）→ 像素統計改為只算面板區域。
  - test EO 面板較亮（train 132.7 vs test 152.1）。
  - **test IR 有 200/696 張偽色熱像，train 0 張**（飽和度門檻 30）。
- 決策：偽色 IR 列為最大 domain shift。

### 2. 讀取競賽規則（`9_16_train_set/make_submission.py`、競賽頁）
- 提交格式：`{"test/EO/image/test_001.jpg": [{"label", "points", "reason"}]}`；沒有 confidence 欄位 → 多送的框都算進 Precision 分母。
- 評分：`0.7·F1_TIoU + 0.3·F1_TEXT`；TIoU 會懲罰框太鬆或太緊；文字只算已配對的異常。
- 「最後一次提交計分」→ 最後幾天不能交實驗版。
- 驗證「瑕疵框是否等於整片面板」：瑕疵面積／同圖面板面積中位數 EO 1.05、IR 0.98；99% 以上是 4 點。→ 任務本質是面板偵測＋逐片分類。

### 3. 文獻調查（詳見 `docs/literature.md`）
- 太陽能板：CVPRW 2025 Corley et al.（先偵測面板再判瑕疵的 cascade）、IEEE Access 2025 Pinho et al.（RGB＋熱像 early fusion）、arXiv 2512.06504（對色表不敏感的熱像特徵）、REVL-PV。
- 評分：TIoU 原論文公式已取得並實作。
- IEEE VIS 2025：Embedding Atlas、AttributionScanner、VISTA、VisMoDAl、DifficultyEyes、OW-CLIP（另一堂視覺化課也可用）。
- 偵測方法：SAM3 vs YOLO11（YOLO 找得到但邊界不貼，嚴格 IoU 下掉 48–50 點）、SAM 3、SAMRefiner、DPText-DETR、DBNet++。

### 4. 影像 embedding 分析（`eda/embed.py`、`eda/embed_plot.py`、`eda/nn_examples.py`，圖 09–11）
- 做了什麼：DINOv2-small（CLS＋平均 patch，L2 normalize）→ 各模態分別做 UMAP；計算每張影像的最近鄰相似度。
- 卡關：網路約 190 KB/s，torch 127 MB 下載中途遇到 DNS 失敗；第二次漏裝 pillow。最後成功。
- 結果：
  - train 內最近鄰相似度中位 EO 0.987／IR 0.975；>0.95 的比例 EO 98%、IR 75%。
  - test→train 只有 EO 0.904／IR 0.864；test 在 train 有 >0.95 近重複的只有 14%／11%。
  - 檔名順序是打亂的，相鄰編號不是連拍。
  - 一開始隨機抽的範例剛好抽到 train 最不像的 5%，造成誤解 → 改成取第 25／50／75 百分位的典型例子。
- 決策：驗證集必須依場景分組（GroupKFold）。

### 5. 標註與遮罩的關係（`eda/label_coverage.py`）
- 做了什麼：把所有 GT polygon 畫成遮罩，跟影像的黑色區域比對。
- 結果：框外像素 100% 純黑（≤10），框內純黑 EO 0%、IR 約 0.1%。前景沒被框到的比例 0%。
- 決策：主辦方是依 GT 塗黑背景 → 非黑區域≈答案範圍 → 外緣可直接貼齊。風險：主辦方可能更換資料集，所以 pipeline 要兩種情況都能跑；技術報告須如實說明。

### 6. Polygon 統計與白話報告（`eda/polygon_stats.py`、`eda/report.py`，圖 13–16、`eda/report.html`）
- 結果：
  - 頂點數：4 點 99.1%（EO）／99.2%（IR）；非 4 點多為邊上多一點或貼邊被切。
  - 位置：正常面板集中畫面中央；瑕疵集中在少數位置（EO crack 有 35% 落在右上格）。
  - 近拍 vs 遠拍（>40 片／張）：EO 近拍 797 張、遠拍 249 張；**EO 遠拍 0 個 crack**；IR 遠拍有 187 個 hotspot。
  - 75% 面板長邊水平，傾斜多在 3° 內。
- 修正：第一版面積直方圖在 log bin 上用 density，會壓扁大面板 → 改成「佔該類 %」；傾斜角 0°／180° 同方向 → 改成方向＋偏離角。
- 使用者回饋「圖表不清晰」→ 改做單頁報告（每段一句結論＋九宮格／長條／實例照片）。

### 7. 本地評分器（`src/evaluate.py`）
- 實作：TIoU 依 Liu et al. 2019；一對一貪婪配對、需同類別、IoU<0.5 記 0；輸出 micro、macro、分模態 micro／macro。
- Sanity：GT vs GT 0.998（GT 本身相鄰框有微小重疊被 Ot 罰）；角點抖動 σ=2px → micro 0.858；σ=5px → 0.681；只交完美正常面板 → micro 0.991、macro 0.333、分模態 macro 0.499。
- 結論：貼合度極敏感，這也解釋了 baseline 0.65 與第一名 0.88 的差距。

### 8. 無模型 mask baseline（`src/mask_baseline.py`）
- 方法：非黑（max channel >10）4-連通塊 → approxPolyDP 找 4 角 → 每邊用最小平方法重擬合直線、相鄰邊求交 → 往外推 0.5 px（像素中心 → 邊界）。
- 先量：EO 有 52.4%、IR 有 32.7% 的 GT 面板本身就是一個獨立連通塊（IoU>0.9）；平均每塊含 1.7／2.0 片。
- 結果（train 全部）：micro 0.533、macro 0.179；EO solar_panel R 0.505 P 0.842；IR R 0.321 P 0.630。配對到的面板平均 TIoU ≈0.96。
- Bug：近乎平行的邊求交點會飛出去，test_222 出現超出範圍的座標 → 加上「修正後的角離原近似角太遠就退回」＋座標夾在影像內。

### 9. 規則探測提交（`src/make_probes.py`）
- 目的：官方沒公布類別怎麼合併、EO/IR 是否分開 → 用能事先算出分數的提交反推。
- probe1（全部只交 solar_panel）預估：micro 0.373／macro 0.125／分模態 micro 0.366／分模態 macro 0.185。
- probe2（只交 EO）預估：0.281／0.095／0.219／0.110。
- 兩份都通過官方 `--check`。`test_images.csv` 由程式依 test 資料夾產生（官方檔未取得）。
- 狀態：待使用者上傳。

### 10. 公開排行榜觀察
- 2026-10-08 Public 第一名 0.8768。反推：若文字分 0.85 → 定位分約 0.889；文字分 1.0 → 定位分至少 0.824。
- 推論（未證實）：較可能是 micro 混算；第一名可能也利用了黑色遮罩貼齊。

### 11. 場景分組切分（`src/prepare_yolo.py`）
- v1：相似度 >0.95 的連通分量 → 鏈式串接，最大群 365 張（35%），val 只剩遠拍、0 個 crack。✗
- v2：average linkage、cut 0.08 → 192 群，但 val→train 相似度 0.967，比 test（0.90）簡單太多。✗
- 掃 cut 0.08／0.12／0.15／0.2／0.25：瑕疵集中在少數大場景，「val 難度接近 test」與「各 fold crack 平均」無法兼得。
- 採用：**cut 0.12、StratifiedGroupKFold（依近拍/遠拍×有無 crack×有無 hotspot 分層）、fold 0 當 val**。81 個場景；val 265 張；val→train 相似度 EO 0.927／IR 0.891（test 0.904／0.864）；val crack 只有 9 → 瑕疵分類器之後改用 5-fold OOF。
- iCloud 資料夾刪除不穩定 → 訓練資料改放 `~/work/aicup2026_solar/`。

### 12. YOLO11-seg 面板模型（`src/train_seg.py`、`src/infer_seg.py`）— 已暫停
- 設計：單一類別 panel、imgsz 1024；推論時每個實例與非黑連通塊取交集再擬合四邊形；偽色 IR 先轉灰階。
- Smoke test（5% 資料、1 epoch）：**101 s/it，記憶體 26.8 GB > M5 24 GB 而 swap**。原因：`mask_ratio=2`＋`overlap_mask=False` 在遠拍圖（約 90 片／張）每片都配高解析 mask。驗證時出現大量 NMS 超時警告。
- 修正：改回 `mask_ratio=4`、`overlap_mask=True`、`deterministic=False`（MPS 無 deterministic 實作）→ 約 6 s/it，每 epoch 約 20 分鐘。
- 啟動 25 epoch（預估 9 小時），跑到第 1 epoch 9% 時依使用者指示停止。

### 13. 方法檢討 → 改走 DBNet 式「核心＋擴張」
- YOLO 實例分割的問題：
  1. 問題定義錯：外緣已由遮罩給定，只缺相鄰面板的分界線，卻讓模型重新找每片面板且 mask 粗糙。
  2. 遠拍約 90 片小物件正是 YOLO 弱項（NMS 超時、記憶體爆）。
  3. 回饋迴圈 9 小時，且沒先量方法上限。
  4. M5 訓練太慢。
- 新方案：U-Net 語意分割預測「內縮的面板核心」→ 每個核心連通塊＝一片面板（無數量上限、無 NMS）→ watershed 擴張且限制在非黑區域內（外緣自動貼齊）→ 擬合四邊形。這是場景文字偵測（TIoU 的發源領域）處理緊貼物件的標準做法（DBNet／PSENet 類）。
- 下一步：先跑「理想上限」實驗（GT 內縮核心＋watershed），上限接近 1 才開始訓練。

### 14. 運算移至 zCLOUD（2026-10-08）
- 使用者決策：「基本上都希望不要本地跑」。EDA、評分、上限實驗、訓練與推論預設遠端；本機負責編輯、提交與查看結果。
- `zb v0.1` macOS arm64 已安裝並通過 SHA256 校驗；登入/API 正常，GPU 類型為 h100。
- 官方 CLI 文件確認：`-w` 等到 RUNNING；任務完成須用 `zb wait NAME --for SUCCEEDED`。`workdir` 唯讀、上限 1 GiB，預設 `.gitignore` 會排除原始資料。
- 新增 `docs/CLOUD.md` 記錄資料 volume、可寫工作目錄與 outputs 回收流程。尚未建立 volume、上傳資料或啟動運算；下一步仍是 P2 理想上限實驗。

### 15. 遠端 oracle 準備與啟動失敗（2026-10-08）
- 使用者授权：無人在用時上傳執行；另要求研究計畫並記錄回饋。租戶 workload 一開始為空，其他租戶不可見。
- 新增 `src/oracle_core.py`：場景分組 val 265 對、GT 二值核心 CC、兩種 watershed、三種 shrink ratio；所有 label collapse 為 panel，明確是幾何上限，不是分類／文字模型結果。
- 程式不透過 evaluate.py CLI 的 gt∩dt 自動篩選，明確以全部 val keys 評分，避免漏圖片被忽略；既有 evaluator 仍為近似，待官方 kit。
- 本機只 AST 語法檢查與 CLI dry-run，未跑資料分析／評分；遠端 synthetic test 和全 val 尚未跑。
- 新建 5 GB data volume；volume put 538.30 MiB 與 workdir snapshot 538.42 MiB 上傳皆在 finalization 遭 upstream 拒絕。
- direct CPU smoke job 成功建立但 NodeAffinity 無可排程節點，已刪除。H100 no-queue direct job 回覆 insufficient GPU quota。最後 workload 空，GPU未占用。
- 規格改 H100 且 queue=false，避免配額不足時留下待執行任務；對此叢集 CPU-only scheduling 不可用。
- 研究產物在 `research_notes/太陽能 面板 核心分割 計畫審查/`，報告在 `reports/太陽能 面板 核心分割 計畫審查.md`；依來源修正 PLAN/literature，未將假設當實測。

### 16. IR→EO annotation-only transfer（2026-10-08）
- 使用者要求試用IR複製EO；Mac CPU完成短版JSON幾何對照，無模型／訓練／test修改。結果與oracle限制見 `IR_TRANSFER.md`。1,016對，30非凸pair排除；scene val僅9 crack。
- 原座標TP0；粗bbox對齊P.495/R.606（全體）、valTP1/FP128。直接複製暫排除，不能推論精確配準或輔助融合也無效。

### 17. 多尺度取色研究與待提交狀態（2026-10-09）
- 昨日三份probe未上傳，沒有Public分數；取色方案不混入模態計分探測。
- 新增熱像鄰域比較報告與三份來源筆記，更新literature；區分cell、panel與像素窗口，明確標示radiometric／顯示色碼限制及小樣本文獻弱證據。
- 提議板內、近2片、6／12片與可比鄰居四組無訓練對照；參數折內校正、場景外驗證。本輪未新增運算、訓練或上傳。

### 18. 類別探測檔完成與IR加分基線（2026-10-09）
- 依使用者指示完成probe4～6，自動保留既有座標、空reason，官方checker全部通過；未提交。
- 新增標準化規則校正、IR多尺度特徵、train-only代表句與場景val端到端導出門檻；獨立commits保存程式與cloud spec。
- 只運行JSON生成／格式檢查與合成程式測試，不在Mac運行競賽資料或模型；正式試驗受GPU配額阻擋。10/09重試無資料H100 launch仍不足，workload空。

### 19. 停止採用zCLOUD（2026-10-09）
- 使用者明確要求不再使用zCLOUD。更新目前預設為Windows RTX5080，後續不再查配額、重試上傳或提交cloud job。
- 保留cloud specs、CLI、volume與失敗記錄；未執行刪除資源。Windows環境／連線待接通，Mac仍僅編輯與合成程式測試。

### 20. Windows第一輪IR實測完成（2026-10-11）
- 查共用memory更正「未接通」錯誤，SSH複驗成功；project-isolated Python3.12.13／三個固定依賴建立，97MB IR包hash一致，資料只傳一次。
- Windows排程任務完成7個合成測試、全train IR特徵、scene-val自動框驗證與test候選；修正Windows cp950 JSON編碼，變更分別commit。
- 完整EO＋IR 530圖定位代理0.205544→0.212696；正常−0.000723、hotspot+0.022179。候選95 hotspot、10,032正常，全部座標保留，EO不變、未知偽色200圖不改。
- 官方格式檢查遠端／本機皆通過；正式候選v1_IR_contrast_conservative.json已取回，尚未提交。原始結果與限制見IR_BASELINE.md；沒有GPU訓練／Public新成績。

### 21. 文字模型下載與折外測試（2026-10-11）
- 桌機獨立CPU文字環境，中文BERT主模型完成796筆標註的五折場景OOF；選句train-only、額外場景等權平均。hotspot instance代表句0.77868原始／0.51084 rescaled，非平台分數。
- 三份固定幾何reason-only候選通過checker；frequency等同v1，instance／scene各換95筆原因；沒有上傳。10個合成測試已通過。
- 多語模型仍下載，結果將補；目前結果與API來源保存TEXT_BASELINE.md。

### 22. 上傳前分數預測（2026-10-11）
- 使用者要求先估再傳，固定v2 instance總分0.22、L約0.096、T0.51；情境範圍0.065～0.31，非信賴區間。以probe1校正定位代理，文字分母／正規化明示假設。
- 預測文件FORECAST_V2_TEXT.md與機器可讀hash紀錄已保存；無新Public結果，待六項分數回來校正，不事後覆寫原預測。

### 23. 整理單一上傳檔（2026-10-11）
- 使用者指出檔案很亂：原v2為一行JSON。新增submissions/UPLOAD_NOW/submit.json，每張圖／物件分行、座標維持同列；資料結構逐項equal，官方格式檢查通過。
- 此檔只改排版與檔名，與v2 instance評分輸入相同，原預估0.22不變；原檔與上傳前預測不覆寫。

### 24. v2平台失敗與校正（2026-10-11）
- 使用者回報16:21:40提交：總分0.0643389／L0.09191／T0／normal0.27573／hotspot0／crack0，72/72；比probe1低0.0006245。
- 預估0.22022明顯失準：條件文字分依賴有效配對，不能當主預測；正常類倍率無法直接校正hotspot。保存原預測與原始結果，不事後覆寫。
- 停止推薦只換文字的同框候選，先修異常分類與幾何配對；本次無新增訓練或上傳。

### 25. Claude獨立評審（2026-10-11）
- 使用者要求呼叫Claude，實際透過Claude Code唯讀stdin評審，回覆已保存CLAUDE_REVIEW_V2.md。指出條件文字分估計錯誤與GT-crop／自動框特徵域差異；建議先稽核分布，再檢查聚合與場景OOF配對。
- Codex逐項標示採納／保留：單探針不能識別全部公式，T0.51的0.85目標仍代數可行但需要L0.9957，GT與自動框數量不可直接比較。不再提交同框只換文字；未新增訓練或平台提交。

### 26. 真實影像答案／預測對照（2026-10-12）
- 依使用者要求分train／scene-val／test，桌機匯出7個用途明示的EO／IR範例，含GT框、保留驗證預測與test v2實際候選；test無答案明確標示，不作正確性宣稱。
- src/export_visual_cases.py只匯出與套用凍結規則，不擬合或修改test；兩張EO範例影像補傳桌機，其餘IR資料沿用。報告含原圖／GT／預測並排、異常區域放大與答案疊圖。
- 例train_0005（val IR）GT正常96＋hotspot1，預測正常60、無hotspot；放大可見異常面板框有覆蓋但類別為正常。train_0284是既有代理配對成功範例。用途選例，不當整體統計。
- fragment與data保存outputs/visual-cases-1012；7例切換、放大／疊圖、360px無水平溢出與JS無錯誤已檢查。沒有訓練或新增平台提交。

### 27. 逐片定位與幾何驗證文獻（2026-10-12）
- 依使用者要求查SOTA：取得2026-09 Clustering-LSD內輪廓摘要、2025 Kozák大小／排列／交點圖原文與作者公開PV權重、Corley同table方向修正原文。
- 區分逐片與陣列、透視與旋轉矩形、導航丟半片與本賽保留半片；建議先板縫＋局部幾何驗證，再比較已有PV權重。尚未採用、下載或新增實驗；來源與限制MODULE_GEOMETRY_RESEARCH.md。

## 2026-10-12

### 16. SolarLens：依論文設計的連動視覺化（`eda/slices.py`、`eda/build_solarlens.py`、`eda/solarlens_template.html`）
- 起因：使用者指出先前直接用 Embedding Atlas 預設值開起來「不像論文」。確實：未設定上色、關掉了密度分群與自動標籤，且面板版只是依照片座標擺放，不是 embedding。
- 做法（D3.js 單頁，`eda/solarlens.html` 為產物、不進 git）：
  - 影像地圖（Embedding Atlas 式）：DINOv2 UMAP、train／test 密度等高線、DBSCAN 密度分群＋自動摘要標籤（張數、test 比例、瑕疵比例、偽色）、hover 縮圖、框選列出照片；上色可切換 split／瑕疵／與 train 相似度／偽色。
  - 外觀切片（AttributionScanner 的 Attribution Mosaic 式，資料版）：面板透視校正裁切 → DINOv2 特徵 → 每模態 KMeans 24 群；每格顯示最接近群中心的 9 片、瑕疵比例條；點選後地圖標出該群來源照片。正常面板每模態抽 3,000 片、瑕疵全取（比例偏高於全體，頁面有註明）。
- 發現：
  - 未訓練的 DINOv2 特徵就能把瑕疵面板分得很乾淨：EO-5（124 片中 121 crack）、EO-9（210 中 196）、IR-10（100 中 99）、IR-7（119 中 115）。
  - EO 兩個 crack 切片的面板外觀都是深色、明顯格線的同一類面板；淺色面板的切片幾乎沒有 crack → **可能是「面板型號≈瑕疵」的捷徑**，不一定是學到裂痕。
  - 影像地圖上 EO 瑕疵 98% 的群（172 張）全為 train，附近沒有 test → test 可能少有這類面板，test 的 crack 比例與外觀可能和 train 很不同。
- 待辦：分類器訓練後，把切片的「瑕疵比例」換成「模型錯誤率」，即完整的 AttributionScanner 流程；同一系統可作資訊視覺化課期末專題。
- 環境：建立 `~/work/aicup2026_solar/.venv-viz`（從已快取套件釘版本，避免慢網路重新下載）。

### 28. 擴大方法比較與無模型能力估計（2026-10-12）
- 使用者要求不以支持其幾何想法為前提，擴查SAM3官方、2026-08 PV提示研究與2026-03 Poly-DETR。記錄GT框提示／陣列像素任務限制，未拿論文分數當本賽能力。
- 完全無額外模型實測能力约0.065；純幾何下一版0.10僅主觀目標，正常類需約0.429且未驗證。正常-only上限約0.233，不代表所有規則法上限。不啟動下載或訓練。

### 29. 第一個GPU小量定位任務已啟動（2026-10-12）
- 使用者重新授權桌機試跑。排程AICUP-Solar-PilotIR-20261012已啟動，獨立CUDA環境正在下載3GiB套件；作者34MB模型包已傳輸核對並設ready。
- IR 30 train／20 held-out val、5 epochs，先測預訓練與微調last，再比較native／quad／foreground裁切；規則baseline同keys，無test／提交。抽樣2測試通過。
- 此時尚無訓練結果，不把RUNNING當完成；SAM3核准未確認，Poly-DETRrepo實際僅README，前述可直接測的說法修正。入口與狀態LOCALIZATION_PILOT.md。

### 17. 訓練資料總覽頁（`eda/overview.py` → `eda/overview.html`）
- 使用者需求：一份讓人一看就知道「訓練資料有什麼、答案長怎樣、通常在哪、重複照片怎麼來的、test 差在哪」的全貌頁。
- 七段，每段先給結論：一組資料（EO/IR 對照＋答案 JSON）、照片種類（近拍/遠拍）、答案的框與類別（裁切範例＋數量）、原因文字（主旨、常見句、IR 三種成因）、位置（12×8 熱圖）、重複照片、test 差異。
- 重複照片新分析（EO，DINOv2）：89% 照片在 train 有 >0.97 近重複；重複群中位 27 張（最大 171）；近重複對畫面平移中位 82 px（約 4%）、面板數相同 70%、crack 標註不同僅 3%、檔名編號差中位 256。>0.98 近重複比例：有 crack 92% vs 無 crack 68%；遠拍 87% vs 近拍 70%。→ 成因：無人機懸停／緩慢移動連拍，檔名被打散；352 個 crack 實際來自少數幾片真實壞面板。
- IR hotspot 原因成因分類（關鍵詞規則）：破裂／破損 174、隱裂或電性異常 171、旁路二極體／整串 38、其他 61。

### 18. 分數決策儀表板（`eda/dashboard.py` → `eda/dashboard.html`）
- 使用者回饋：總覽頁像簡報；視覺化應該是幾張有標題的數據圖，讓人看出「大比例在哪、先搶哪邊的分」。
- 新分析（train，mask baseline，micro 假設）：
  - 面板佔比：EO 遠拍 39.7%、IR 遠拍 34.3%、EO 近拍 13.1%、IR 近拍 12.8% → 遠拍 74%。
  - 可再拿的分數（0.7 × 漏掉的 recall）：IR 遠拍 +0.181（recall 25%）、EO 遠拍 +0.140（50%）、EO 近拍 +0.046、IR 近拍 +0.045；文字 +0.300（尚未交任何瑕疵）。
  - 角點偏移 σ → micro：0px 0.998、0.5px 0.960、1px 0.925、2px 0.858、3px 0.795、5px 0.680、8px 0.544。
  - 瑕疵：EO 近拍 352、EO 遠拍 0、IR 近拍 257、IR 遠拍 187。
- 五張圖：①滿分 1.0 的組成 ②已拿到 vs 還沒拿到（依可再拿排序）③角點誤差→分數 ④瑕疵分布 ⑤原因文字組成。
- 決策：定位先攻遠拍（尤其 IR 遠拍）的面板切分；文字 0.3 需先有瑕疵偵測，但最佳句搜尋可先做。
- IR 原因成因分類改為互斥規則（二極體 > 隱裂／電性異常 > 破裂破損），總覽頁同步。
- 圖 4 改版（使用者要求）：透明條＝該類總數、實心條＝含瑕疵，可切換照片數／面板數。照片：EO 近拍 258/797（32.4%）、EO 遠拍 0/249、IR 近拍 241/806（29.9%）、**IR 遠拍 187/240（77.9%）**。面板：EO 近拍 352/7,409、IR 近拍 257/7,260、IR 遠拍 187/19,441。

### 19. EO 遠拍為何沒有 crack／test 偽色從哪來
- EO 遠拍 249 張中，對應 IR 有 hotspot 的 190 張（76%）；這些 hotspot 的原因 164 筆是「隱裂／電性異常」、26 筆其他，沒有寫「破裂」。EO 遠拍單片面板中位 77×54 px（近拍 274×329 px）。→ 遠拍 EO 解析度太低看不到裂痕，標註者也沒標；遠拍的問題是隱裂，只在熱影像看得到。
- **test 的 200 張偽色 IR 正好等於 EO 地圖上那群「200 張 · 全為 test」（100% 重合）** → 是一個 train 完全沒有的新場地／新架次，熱像用了不同的色表輸出。這批 IR 每張連通塊中位 10（其他 test IR 為 3）。

### 20. 偽色 IR 能不能直接轉黑白
- 抽 40 張偽色 test IR、12 萬前景像素，對 matplotlib 色表做最近色比對：inferno 中位色差 18.4（最接近），hot 22.4，jet 59.7、turbo 47.8（彩虹類不符）。
- inferno 的亮度沿色表單調遞增；像素灰階亮度與反查色表位置的 Spearman 0.989 → **轉灰階不會打亂熱的排序**。
- 但色表位置分布偏高（5/50/95 百分位 = 103/208/255）→ 顯示範圍被壓縮、高溫端飽和；轉灰階後整體偏亮、熱點與周圍差異被吃掉。
- 決策：推論時「灰階轉換＋依 train IR 做直方圖匹配」；訓練時隨機套色表增強；hotspot 判斷改重「相對鄰板」。色差 18 表示不是標準 inferno，只能說排序正確，不能宣稱還原溫度。

### 21. 偽色轉灰階方法比較（`eda/pseudocolor_convert.py`，圖 17）
- 比較四種：(a) 一般亮度灰階、(b) inferno 色表反查（最近色→索引）、(c) (b)＋前景直方圖匹配到 train IR、(d) (a)＋把前景 2–98% 範圍線性拉伸到 train IR 的 2–98%。
- 結果（目視＋前景亮度分布）：(b) 整片過亮，因實際色表非標準 inferno（色差 18），大量像素被歸到最高索引；(c) 255 處尖峰無法拉開，產生塊狀白斑，最差；(a) 已接近 train 外觀但整體偏亮；**(d) 分布與 train IR 最重疊、熱點清楚、無白斑 → 暫定採用**。
- 理論上最佳是用「確切色表」反查回純量，再做正規化；本資料色表未知，用錯的 LUT 反而更差。最終以下游任務判斷：在 val 上把 train IR 套上偽色模擬，比較面板切分與 hotspot 指標。

### 22. 有白斑的轉換反而更好抓熱點（`eda/pseudocolor_sim.py`）
- 使用者問：有白斑的 (c) 會不會其實更好抓答案？→ 用有標註的 train IR 驗證。
- 方法：160 張含 hotspot 的 train IR（hotspot 面板 167、正常 6,935）；灰階 → 前景 5% 分位映到色表 100、90% 分位映到 255（約 10% 飽和）→ inferno RGB → JPEG q90 → 各方法轉回 → 每片面板算「局部熱點對比 = p99 − 中位數」與「比鄰板熱 = 面板中位數 − 全圖面板中位數」→ AUC（hotspot vs 正常）。
- 結果（局部對比／比鄰板／合併）：原始灰階 0.998／0.451／1.000；(a) 0.770／0.442／0.862；(b) 0.702／0.437／0.740；**(c) 0.968／0.444／0.966**；(d) 0.773／0.442／0.868。
- 結論：
  1. **(c) 直方圖對齊雖有白斑，熱點可分性最好**（0.77 → 0.97），因為把擠在高溫端的亮度重新拉開。第 21 段依「像不像 train」選 (d) 是錯的判準，改以「抓不抓得到答案」為準。
  2. **「比鄰板熱」無效（連原始灰階都 0.45）**：hotspot 面板整片並不比鄰板熱，熱點是面板內的局部亮點。推翻先前「靠相對鄰板判斷」的假設，hotspot 特徵應看面板內局部對比。
- 限制：模擬用標準 inferno 與 10% 飽和假設；特徵為手寫統計而非模型。下一步：train 與 test 都套同樣的分布對齊後，以模型在 val 上驗證。
- 補充（`eda/pseudocolor_cases.py`，圖 18）：在固定召回率下的誤抓（每抓到 1 片 hotspot 順便誤抓幾片正常面板）：召回 50% → (a) 3.6、(c) 0.4、(d) 3.2；召回 80% → (a) 32.0、(c) 2.7、(d) 31.7；召回 95% → (a) 37.2、(c) 5.2、(d) 37.3。(c) 在每個門檻都最好；(d) 與 (a) 幾乎相同（線性拉伸不改變面板內的相對順序）。
- 案例檢視：(c) 分數最高的熱點全是同一片遠拍面板的重複照片（重複灌高表現）；誤抓多為有亮斑的正常面板（反光或漏標）；**漏抓的是「整片大面積發熱」型 hotspot**，局部對比特徵抓不到。→ hotspot 分類需同時用「局部亮點」與「整片亮度」兩種訊號，驗證時分開統計兩型的召回。

### 23. 黑白熱影像要不要也做增強（`eda/gray_enhance_sim.py`）
- 同 160 張含 hotspot 的 train IR、同一組面板特徵，不經偽色。
- AUC／保留 80% 熱點需留面板比例／保留 95% 需留：原始黑白 0.998／2.1%／3.2%；全域直方圖等化 0.785／56.8%／75.7%；CLAHE 0.970／7.7%／10.3%。
- 結論：**黑白不要轉，原圖最好**。偽色的高溫端被壓扁，(c) 拉開才有幫助；黑白的高溫端本來就分得開，等化反而把熱點與周圍壓在一起。
- 流程定案：熱影像先自動判斷是否偽色（飽和度門檻 30，train 0/1,046、test 200/696，兩群不重疊）→ 偽色用 (c)，黑白用原圖。
- 偽色 (c) 的候選縮減：保留 95% 熱點只需留約 14% 面板（(a) 需 85%）；(c) 的白斑不全是答案（反光、偏熱正常面板、可能漏標），定位為第一段篩選，第二段由模型判斷，並另加「整片亮度」訊號補整片發熱型。
- 注意：train 近重複會讓上述比例偏樂觀，需以場景分組 val 驗證。

### GPU定位pilot路徑修正與重跑（2026-10-12 16:53）
- CUDA環境／RTX5080實際運算已通過；首次trial於15:40因Ultralytics imread不接受WindowsPath失敗。修str路徑與config目錄，2測試通過，修正各自commit。
- first-attempt日誌已保留，16:53:53同任務使用SkipInstall重跑，已進localization-pilot。沒有新增資料或比賽提交，尚無新微調結果。

### 24. 原因文字：BERTScore 最佳句與文字視覺化（`eda/reason_text.py`，儀表板圖 7–8）
- 文獻：Word Tree（TVCG 2008）、LLM Comparator（TVCG 2024）、Embedding Atlas（VIS 2025）、Kucher & Kerren 文字視覺化分類（PacificVis 2015）等，見 `docs/literature.md`。
- BERTScore 設定：bert-base-chinese（本機快取 google-bert/bert-base-chinese）、第 8 層、raw F1、不做 rescale（官方設定未公布）。候選＝該類所有不同寫法，參考＝該類全部答案（依出現次數加權），**leave-one-out**（不和自己那一筆比，否則常見寫法被灌高）。
- 結果：
  - crack（352 筆、49 種寫法）：最佳「該模組板破損，裂縫波及內部導電結構。」0.799；隨機交一句平均 0.771；最差 0.661（「…外部撞擊造成的表面破損」）。
  - hotspot（444 筆、80 種）：最佳「研判為模組內部隱裂或電性異常，使局部電阻上升而產生異常發熱。」0.798；平均 0.755；**依成因子群挑句（假設成因判對）0.825**；最差 0.674（二極體／電池串類）。
- 視覺化：圖 7 Word Tree（jieba 斷詞；可切類別與起點詞；單一路徑合併成片語、每層最多 6 支、d3.cluster 每葉一行避免重疊）；圖 8 候選句排行（平均分數點＋分數分布 25–75%／10–90%，依成因上色）＋交句策略比較。
- 決策：文字先採「每類固定交最佳句」；IR 若能判斷成因可再 +0.027（raw F1 尺度）。注意 raw F1 的差距看起來小，官方若做 rescale 差距會放大。

### GPU定位pilot完成、完整val啟動（2026-10-12 16:54）
- 5epoch小量训练27.34秒、peak allocated1425MiB，20圖357 GT。baseline幾何代理0.27062，預訓練quad0.34181，微調quad0.42367／foreground quad0.42967。後者175候選，仍漏板；非Public、非class-aware三類。
- 兩權重同三variant完整265 IR val評估已啟動，冻结last與門檻，不重訓或讀test；初trial與詳細限制LOCALIZATION_PILOT.md。

### 25. 影像裡有沒有「成因」的線索？（`eda/reason_retrieval.py`）
- 起因：使用者質疑固定交一句是走捷徑、沒有真的判斷。
- 方法：每片瑕疵面板（透視校正裁切 → DINOv2）只能從**別的場景群**找最像的瑕疵面板，借用它的原因或成因；BERTScore 設定同第 24 段。
- 結果：
  - hotspot（444 片、15 個場景群）：成因命中率 **65.3%**（一律猜最多的成因 38.5%）；分項：隱裂／電性異常 81%、二極體／整串 76%、破裂破損 68%、其他 15%。
  - BERTScore：固定交最佳一句 0.798；直接借最像面板的原句 0.796；**影像判斷成因 → 交該成因最佳句 0.812**；成因全對上限 0.824。
  - crack（352 片、10 群）：原因只有一種意思，借句 0.781 < 固定句 0.799 → crack 沒有成因可判斷，固定句即可。
- 結論：IR 熱影像裡**確實有成因資訊**，連沒訓練過的 1-NN 都比猜多數高 27 個百分點；「看圖判斷成因再選句」比固定一句高，也更接近根因分析的本意。下一步以分類器（IR＋EO 面板特徵、場景分組 CV）取代 1-NN。

### 完整IR定位驗證完成（2026-10-12 16:59）
- 265圖／11795GT全部納入，凍結last與先前pilot SHA一致。baseline0.27656、預訓練quad0.14290、30圖5epoch後quad0.30122、前景裁切quad0.31339，3104候選。
- 正向訊號延續但仍漏框嚴重；作者權重直接用不佳，20圖0.430高於full val，不以小批分數宣稱性能。完整任務約93秒，無重訓／test／提交；詳細LOCALIZATION_PILOT.md。

### 偽色 IR 熱點：論文查證與 scene-held-out 前處理對照（2026-10-15）
- 使用 Claude Sonnet 搜尋論文，再抽查原始論文／官方頁。未找到 PV 熱像上直接驗證未知偽色反轉或 CDF matching 的研究；圖表 colormap inversion 與跨電廠 domain adaptation 是旁證，不等於這個方法已被證實。
- 固定 781 train / 265 val scene split；參考 CDF、M0 門檻都只由 train 建立。全 265 val 圖納入（121 張無 hotspot），四個處理法在共同 11,794 個 GT 面板上比較；144 個 hotspot。只診斷分類前處理，沒有自動框／平台分數。
- 原灰階 AUC/AP/F1：0.9951 / 0.5343 / 0.0994；固定門檻 recall 6.25%，FP/千正常板 2.40。偽色模擬 + palette inversion + train-only CDF：AUC/AP/F1 0.9880 / 0.6914 / 0.2790；recall 95.14%，FP/千正常板 60.17。高召回伴隨約 25 倍誤報，不採為提交方案。
- 模擬為 OpenCV Inferno LUT 近似先前 matplotlib 色表；即使 scene-held-out 也只驗證已知合成轉換，不代表未知實際 palette。舊 0.968 是 160 張含 hotspot 圖、GT 完整面板、跨 scene 且 ties 未正確處理的 AUC，不能當成現況或平台成績。
- 下一步先檢查 200 張真實偽色圖的色帶、色彩曲線與 palette 群；確認可逆後再測多種 LUT／門檻穩健性。詳見 `reports/PSEUDOCOLOR_HOTSPOT_VALIDATION_2026-10-15.md`。

### SolarLens 視覺呈現改版（2026-12-13，只改前端，未動模型）
- 外觀切片由 24 格捲動清單改為 treemap：面積＝面板數、顏色（紫色 sequential）＝群內瑕疵比例；點選後在下方列出 9 片代表面板與瑕疵範例，可鍵盤操作。
- 配色：瑕疵改為紫色，與 test 橘色分開；「與 train 相似度」由橘色漸層改灰階，避免與 test 類別色混淆。
- 雙向連動：地圖框選後，treemap 每格底部細條與文字顯示「來源照片被框到的比例」。
- 單位說明：註明地圖一點＝一張照片、切片一格＝一群面板。
- 連動可讀性（同日第二版）：兩個視圖共用一個綠色「連動色」；選取或滑過切片時，地圖只把來源照片亮成綠色、其餘照片與等高線／標籤淡化；滑過照片點，右邊框出它的面板所在的群；框選時無關的群淡化。地圖上方加一列狀態說明與「看照片 ↓」「清除」按鈕。
- 上手與圖說（依期末公告「每張圖要有圖名、圖例、簡短說明」）：四張圖編號為圖 1 影像地圖、圖 2 外觀切片、圖 3 選取的照片、圖 4 切片細節，各自補圖名、圖例與一句說明；頁首加可收起的「三步驟上手」；上方切換按鈕加滑過提示。
- 新增 `eda/rebuild_solarlens_from_artifact.py`：沿用 `artifacts/visuals/solarlens.html` 內嵌的資料重套模板（不需 `eda/embeddings/`）；未改模板時重建結果與原檔逐位元相同。
- 尚未處理：瑕疵比例仍為抽樣比例（偏高）；原圖上畫 GT 框的細節視圖需要 train 標註檔，這台電腦沒有。

### SolarLens 圖層檢視（2026-12-15）

- 延續 12/13 版的紫色瑕疵、灰階相似度、綠色連動與圖說。圖 1 照片點、圖 3 縮圖及圖 4 代表／瑕疵面板可開啟圖 5。支援同切片 ← →、多重歸屬切換、Esc 回總覽保留選取、URL hash 復原。無切片的照片依同模態、同資料集的未分群照片瀏覽。
- Canvas 提供原圖亮度、對比、gamma、IR 灰階／偽色、GT 多邊形、預測框、熱圖、比較線與獨立控制。GT 與預測同開時依信心高到低，同類別外接框 IoU ≥ 0.5 一對一配對顯示 TP／FP／FN，僅供視覺檢查，不等同官方 TIoU。官方提交格式沒有必填分數，支援額外的 score 或 confidence，未提供時標示缺分並保留該框。
- 兩頁共用切片標註、不同線型外框、localStorage 與 JSON 匯出／匯入。原頁沒有面板來源 ID 或群中心，依 eda/slices.py 抽樣與透視校正，比對 483 個面板縮圖。用 DINOv2 面板特徵及原群的來源照片、面板數、瑕疵數、代表面板約束重建 48 個中心，並用 cosine 排出每個虛假切片最接近的三個未標切片。中心是估計值，未取得原始 KMeans 指派與中心，不能保證完全一致。
- 用 python eda/rebuild_solarlens_from_artifact.py 重套模板。另以 python eda/build_inspector_assets.py <資料根目錄> --heatmap-source dinov2 --model <本機 DINOv2-small 目錄> 產生 inspector/index.json、img、gt、heat 與 heat/SOURCE.txt。可加 --submission <提交檔>，或改用 --heatmap-dir <含 SOURCE.txt 與分層灰階 PNG 的目錄>。用 python -m http.server 8000 --bind 127.0.0.1 --directory artifacts/visuals 開啟 /solarlens.html。交付時 HTML 需附 inspector/ 資產，排除 qa/，競賽資料未納入 Git。
- 本機覆蓋全 48 群、2,092 張 train（EO／IR 各 1,046）及 696 張 test IR（200 張偽色）。已核對 2,788 對長邊 1024 縮圖與同尺寸 8-bit 灰階熱圖。熱圖為暫用的 DINOv2-small 最後一層 CLS 對 patch 的多頭平均注意力。仍缺 test EO、真實模型預測、決策模型 Grad-CAM／attention rollout。test 無 GT。未變更原有抽樣瑕疵比例。
- 透過本機 HTTP 與 Playwright Chromium 驗證地圖與面板入口、框選和連動、換圖與復原、圖層和比較線、IR、三色表、門檻、標註存取和建議、缺資料提示。離線測試以本機 D3 7.9.0 回應原 CDN 請求。預測只以 inspector/qa/ 的獨立 fixture 測試，未放進正常展示。最終測試零 console error，四張截圖存於同目錄。

### SolarLens 第二階段 · 離線上傳與八步展示（2026-12-15）

- 依現行方案 B，網頁不執行模型。以含 torch、transformers 4.48.3、numpy、Pillow、OpenCV、SciPy 的本機 Python 執行 `python eda/build_upload_pack.py ROOT --demo --references --model MODEL --heatmap-source dinov2`。ROOT 是含 9_16_train_set 與 9_30_test_set 的資料根目錄，MODEL 為本機 DINOv2-small。可指定 `--ids train/IR/train_0001 ...`、空白的 `--output DIR`、`--submission FILE` 或改用 `--heatmap-dir DIR`（含 SOURCE.txt 和 split/modality/stem.png）。embeddings.json 以不含副檔名的照片名稱索引，每筆包含 modality、競賽路徑 path 及 vector。只有提交檔中有對應路徑的項目才會進 pred.json。本次沒有真實提交檔，示範包沒有預測。
- 以 eda/dino_vectors.py 共用 eda/embed.py 的 AutoImageProcessor 與 AutoModel 路徑。讀取原始 RGB 照片，串接 CLS 384 維與 patch token 均值 384 維後 L2 正規化。參考庫為 train EO／IR 各 1,046、test IR 696，共 2,788 張。保留原地圖 3,484 張與所有座標，缺原圖的 696 張 test EO 不參與近鄰計算。HTML 內的 float16 小端序矩陣為 4,282,368 bytes，Base64 為 5,709,824 bytes，含 ID 的參考 JSON 為 5,771,880 bytes。
- 本機未找到原建圖 dinov2_small.npy。從參考資料依順序等距選 10 張（train EO 0001／0310／0620／0930、train IR 0193／0503／0813、test IR 076／386／696），另開一批由原圖重算，比對本次新算的未量化向量，最低 cosine 1.000000。僅證實本機同流程重算一致，無法驗證與歷史建圖向量 cosine ≥ 0.999。若有原矩陣可用 --original 指定，優先依同目錄 meta.csv 對齊 ID。
- 落點為同模態 cosine 前 15 名，以非負分數加權平均原圖的 u、v。示範照片本來就在圖中，保留自身匹配，不代表未見過的新樣本表現。面板切片和照片向量單位不同，另取有切片資訊的 15 張同模態訓練近鄰，依 cosine 投票，每張票重均分給該張所屬切片。綠框和檢視器標明為估計，不修改原切片統計。拼貼來自重建的面板分群，依 GT 四邊形同步透視校正照片與熱圖。熱圖為暫用 DINOv2-small 最後一層 CLS 注意力，不能當作瑕疵決策模型的 Grad-CAM。
- `python eda/build_inspector_assets.py ROOT --heatmap-source dinov2 --model MODEL` 可重建圖層與拼貼。再執行 `python eda/rebuild_solarlens_from_artifact.py`，內嵌 D3 7.9.0、JSZip 3.10.1 和授權聲明。受追蹤的 artifacts/visuals/solarlens.html 僅因本私有 repo 這個檔案原已包含同批私有競賽照片縮圖，才例外內嵌參考向量。原圖、熱圖、GT、示範 ZIP、離線整包、獨立向量與 QA 全部 gitignore，禁止公開。
- 完整版由 `python -m http.server 8000 --bind 127.0.0.1 --directory artifacts/visuals` 提供 /solarlens.html?demo=1，保留 inspector/ 與 demo_upload.zip 同層。另產生不進 Git 的 solarlens-offline.html，直接開檔即可用內嵌的同一份 ZIP、切片中心和拼貼跑完展示及檢視上傳照片，未封入全部舊照片的高解析圖層。展示的範例標註和清單退出後還原。匯出僅含有熱圖的 ID，同一批限相同來源模型，優先列出該切片的上傳照片。CoRM 保留前 20% 熱區，後續雜訊及重訓由深度學習 repo 離線執行。
- 共 48 群 6,796 片拼貼，逐群核對 n，舊圖層索引、483 個代表／範例來源與 48 個中心和重建結果一致。受原群樣本數、來源與瑕疵數約束，EO 3,304/3,352 片、IR 3,345/3,444 片的重建指派符合最近中心，未取得原始 KMeans 指派。示範包 10 張 test IR 偽色、3 張 train IR hotspot、2 張 train IR 正常，37 檔共 2,749,473 bytes，重建兩次內容相同，ZIP 2,533,117 bytes。拼貼 11,344,756 bytes。主頁 14,589,529 bytes，單檔版 33,924,923 bytes。
- 本機靜態 HTTP + Playwright 無頭 Chromium 封鎖一切站外請求。執行 node eda/demo_qa.cjs http://127.0.0.1:8275 驗證選檔與原生拖放資料夾／ZIP、內建備援、缺選配層、動畫與回退、15 張同模態前 15 名加權座標、地圖與切片、上傳照片圖層、拼貼、標註與再訓練 JSON 下載。兩個解析度 1366×768、1920×1080 各 8 步及每步縮窄 50px 再放大，紅框四邊距目標 6px，無遮卡，按鍵與按鈕可前後切換，Esc 退出。另測 file:// 單檔版封鎖所有後續請求仍可跑完。23 張截圖在 inspector/qa/demo-*.png。另測同名跨 EO／IR 的 ZIP、上傳點擊、主頁框選與雙向連動、圖層控制與標註回歸。TP／FP／FN 只用隔離 QA fixture，沒有驗證真實瑕疵預測、決策熱圖或執行 CoRM。最終測試零 console error。

### SolarLens 展示模式改為導覽真實功能（2026-12-15）

- 依使用者指正，展示模式只做導覽，不代點、不還原。上傳照片的落點在第 3 步後常駐地圖，退出後保留，只有按「只看原始資料」才清除。原本第 4 步起會隱藏落點。
- 地圖上方列出各上傳照片的落點切片與張數（估計，可點選跳到該群）；treemap 相關格子除綠色虛框外，加註「上傳 n 張」文字。
- 切片標為「虛假」即自動加入 CoRM 再訓練清單，改標即移出，移除「加入再訓練」按鈕；匯入標註時同步清單。標註於展示模式中也存入 localStorage。
- 驗證：Mac 本機 Chrome（Playwright channel chrome）1366×768 跑 offline 單檔 8 步，每步 15 個上傳落點都在，第 7 步手動標虛假後第 8 步清單有 IR-20，退出後標註、清單、落點保留，零 console error。demo_qa.cjs 尚未依新行為更新。
- 已知限制：solarlens-offline.html 不含 3,484 張舊照片的圖層，圖 5 點舊照片會顯示缺資料；完整展示需以 HTTP 開啟並附 inspector/（img、heat、gt、mosaic，約 485 MB）。
