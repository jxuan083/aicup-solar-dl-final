# AI CUP 2026 太陽能板瑕疵檢測 — 工作筆記（總覽）

## 2026-11-30 裂痕論文實驗：Dinomaly（進行中）

- 使用者動機：熱點調色後較易觀察，EO 裂痕肉眼也難辨，希望用論文提供不同辨識方法，
  同時形成期末報告的實作、消融與尺度實驗。主論文為 Dinomaly（CVPR 2025）。
- 實驗與操作入口：[experiments/dinomaly/README.md](experiments/dinomaly/README.md)。
  作者碼固定 SHA，正常板訓練，完整模型對照只關閉 bottleneck dropout 的版本。
- 查核發現：既有 81 個自建群組四折仍跨越官方連拍組。本實驗改用官方 12 組完全隔離，
  並強制逐影像核對 CSV。不能將自建群組四折描述成官方連拍組完全隔離。
- RTX 5080 已完成兩臂真 CUDA smoke（只作工程驗收），以及第一折 full 的 500 步 pilot。
  G04 完整留出：2368 面板、310 crack；native AP 0.8339，85px 0.7316，42px 0.4703。
  固定 normal-calibration 99% 門檻只抓到 5/310（recall 1.61%，0 FP），顯示排序與
  門檻跨場景轉移須分開評估；不可宣稱已能可靠部署、贏過現役模型或真實遠景驗證有效。
- 第一折兩臂 pilot 已完成：no-noise native AP 0.8346、85px 0.7532、42px 0.4467，
  native 固定門檻抓到 19/310、0 FP。單一種子短訓練未見 noise 的一致優勢。
  結果與報告圖在 `artifacts/experiments/dinomaly-1130/`。
- H100 `solar-dinomaly-1130` 已排隊：四折 500 步後自動接
  5000 步作者訓練預算、兩臂及報告圖，1 卡／TTL 6h。結果持久化 `/cache/solar-dinomaly-1130/`。
- Mac 僅編輯與取回結果；第三方 repo／權重只放雲端、桌機；不動競賽提交檔。

> 這份是「目前狀態」。計畫（目標、架構、階段門檻、時程、風險）在 [`docs/PLAN.md`](docs/PLAN.md)，完整的時間順序紀錄在 [`docs/LOG.md`](docs/LOG.md)，文獻在 [`docs/literature.md`](docs/literature.md)。
> 最新入口更新：2026-10-20。下方舊紀錄保留歷史；請先讀 [progress.md](progress.md) 與[追分實驗](reports/追分實驗_2026-10-19.md)。

## 2026-10-20 最新進度

同框完整 530 張 val 的三類 TIoU 本地代理為 0.423744（EO DINO＋train OOF 選出的 IR 融合），全判正常為 0.255880。IR 熱點同框由舊規則 0.077188 升至 0.352152；EO 已配對 9 個 crack，但誤報 89 個，正在跑紋理／視覺融合。沒有新平台提交。

續跑：EO 紋理／視覺融合完成，crack 自動框代理 0.154297，未勝過原 DINO 0.155742，不採用。使用者重新授權 H100，但 API 的租戶 allocation 為空，啟動被拒；新 50GB volume 已 Bound。CNN 微調尚未開始，詳見 [progress.md](progress.md) 與 [CLOUD.md](docs/CLOUD.md)。

定位標註稽核已更正：10/12 原模型已包含異常面板，all-panel 重跑完全重現，不是新提升。後來加入的 normal-only 匯出策略已改為明確選用。

## 競賽基本資訊
- 競賽頁：https://www.aidea-web.tw/topic/3c8ec48b-0dff-4b14-9b5e-d91bbb98c699
- 時程：報名截止 2026-11-16；結果提交 2026-09-30 ～ **2026-12-04 23:59**；12-09 公布 Private；12-09～12-16 交報告與程式碼（須能在 Colab 重現）。
- 提交：每日 3 次；Public／Private 共用；**以截止前最後一次有效提交計 Private**（不取最高分）。
- 規則重點：可用外部資料／預訓練模型（報告須寫名稱、來源、授權、用途）；**禁止人工標註或修改測試資料與預測**；隊伍 1–5 人。
- 評分：`Score = 0.7·F1_TIoU + 0.3·F1_TEXT`；Baseline 0.6523；2026-10-08 Public 第一名 0.8768。
  - F1_TIoU：TIoU（Liu et al., CVPR 2019），涵蓋 Normal 與異常類別；類別整合方式、EO/IR 是否分開 → 官方 kit 未公布。
  - F1_TEXT：BERTScore-F1，只算已配對的異常實例；模型與正規化方式未公布。

## 資料（`9_16_train_set/`, `9_30_test_set/`）
- train 1,046 對 EO（1920×1080）＋ IR（640×512），LabelMe polygon；test 696 對，無標註。EO 與 IR 視野不同、像素不對齊。
- 類別：`solar_panel`（正常）／`crack`（只在 EO）／`hotspot`（只在 IR）；異常附中文 `reason`。

## 已確認的關鍵事實
| # | 事實 | 證據 | 影響 |
|---|---|---|---|
| 1 | 瑕疵框＝整片面板（面積比同圖面板中位數 ≈1.0），99.1–99.2% 框是 4 點 | `eda/polygon_stats.py`、圖 13 | 任務＝面板偵測＋逐片分類 |
| 2 | **黑色背景＝所有 GT polygon 聯集以外**（框外 100% 純黑） | `eda/label_coverage.py` | 外緣可直接用遮罩貼齊 |
| 3 | 所有可見面板都有標，含被切到的半片（碰邊 EO 7%、IR 15%） | 同上 | 要全部框 |
| 4 | train 內近重複極多（最近鄰相似度中位 EO 0.987／IR 0.975），test→train 只有 0.904／0.864 | `eda/embed_plot.py`、圖 10–11 | 隨機切 val 會高估 → 依場景分組 |
| 5 | 照片分近拍（5–10 片）與遠拍（約 90 片，單片 0.2%）；**EO 遠拍 22,496 片面板中 0 個 crack** | `eda/report.py` | 小面板要高解析度；EO 遠拍可考慮直接判無 crack（需驗證） |
| 6 | 瑕疵極少：crack 352／hotspot 444，約佔 1–2%；位置集中在少數場景 | 圖 01、14 | 需不平衡處理、位置增強 |
| 7 | EO crack 肉眼放大仍難辨，83% 有 crack 的 EO 對應 IR 有 hotspot | 圖 16、01 | EO 判斷要融合 IR |
| 8 | test IR 有 **200/696 張偽色熱像**，train 0 張 | 圖 08 | 推論前轉灰階或色表反查 |
| 9 | reason 是範本改寫（EO 49 種、IR 80 種） | `eda/visualize.py` | BERTScore medoid 搜尋 |
| 10 | 角點偏 2px → micro TIoU 掉到 0.858；偏 5px → 0.681 | `src/evaluate.py` sanity | **貼合度是最大分數槓桿** |

## 程式碼地圖
| 檔案 | 用途 |
|---|---|
| `src/evaluate.py` | 本地 TIoU F1 評分器（micro／macro／分模態四種假設） |
| `src/mask_baseline.py` | 無模型 baseline：非黑連通塊 → 擬合 4 點 |
| `src/make_probes.py` | 產生規則探測提交＋各假設預估分數 |
| `src/prepare_yolo.py` | 場景分群（DINOv2＋average linkage）＋ StratifiedGroupKFold ＋ YOLO-seg 資料集 |
| `src/train_seg.py` / `src/infer_seg.py` | YOLO11-seg 面板模型訓練／推論（已暫停，見下） |
| `eda/*.py` | EDA 與視覺化；`eda/report.html` 為白話報告頁 |
| `9_16_train_set/make_submission.py` | 官方格式檢查（需 `9_30_test_set/test_images.csv`，由 `make_probes.py` 產生） |

運算預設：**Windows RTX 5080**（2026-10-09 使用者停止採用 zCLOUD）。Mac 只做編輯、檔案生成與合成程式檢查，不自動跑競賽資料實驗／訓練。Windows SSH 已接通並於2026-10-11複驗；專案獨立環境已配置並完成第一輪IR實測；操作入口見 [`docs/SCORE_PUSH.md`](docs/SCORE_PUSH.md)。zCLOUD 記錄僅保留歷史用途，不再查配額、重試或提交任務。

歷史本機工作目錄：`~/work/aicup2026_solar/`（既有 YOLO 資料集、runs、權重與 log；保留作為歷史產物）。

## 版本與分數
| 版本 | 方法 | 評估集 | micro | macro | 備註 |
|---|---|---|---|---|---|
| mask_baseline v0 | 非黑連通塊 → 4 點擬合，全標 solar_panel | train 全部 | 0.533 | 0.179 | 配對到的面板平均 TIoU ≈0.96；EO 52%、IR 33% 面板是獨立連通塊 |

## 提交紀錄
| 日期 | 檔案 | 內容 | 預估（micro／macro／分模態 micro／分模態 macro） | Public 實際 |
|---|---|---|---|---|
| 2026-10-09 | `submissions/probe1_mask_panels_all.json` | mask baseline，EO＋IR，只有 solar_panel | 歷史代理估計，非官方 | 0.0649634 |
| 2026-10-09 | `submissions/probe2_mask_panels_EO_only.json` | 同上但 IR 全空 | 歷史代理估計，非官方 | 0.0414104 |
| 2026-10-09 | `submissions/probe3_mask_panels_IR_only.json` | 同上但 EO 全空 | 未新增代理估計 | 0.0318205 |

## 下一步（依優先順序）
1. **解碼上限實驗**：先 GT raster→擬合隔離量化誤差，再二值核心 CC→watershed；按小面板、碰邊分層並測核心擾動。詳見 `docs/PLAN.md` P2。
2. 若上限接近 1：訓練 DBNet 式「面板核心」語意分割（U-Net，512 切塊）取代 YOLO 實例分割。
3. 首輪probe已提交；第二輪probe4～6已完成並格式驗證，待10/10。探測與正式加分候選分開。
4. 瑕疵分類器（面板透視校正裁切；EO 融合同組 IR；5-fold OOF）。
5. reason：折內選代表句、折外 BERTScore 驗證，並報 matched-defect coverage。
6. 運算改用 Windows RTX 5080，SSH與專案環境已接通；Colab 用於最終可重現驗收。

## zCLOUD 執行狀態（2026-10-08）
- 已準備 `src/oracle_core.py`、`.zbignore`、`cloud-oracle.yaml`。實驗只量幾何定位：GT/預測類別均視為 panel，GT 核心先合併成二值再找連通塊，不保留 GT instance ID。
- 265 對場景分組 val；比較 r=0.4/0.6/0.8 × flat/distance watershed、同 val mask baseline 與 GT direct ceiling。輸出每圖分數／最差 20 圖／missing core 等診斷。
- **實驗尚未執行，沒有分數。** Python 語法及 CLI spec dry-run 通過；synthetic touching-panel checks 設為遠端執行前檢查，尚未運行。
- 一開始租戶工作負載為空。`zb gpus -o json` 的 allocation/usage 均為空物件；h100 PER NODE=8 不是帳號可用配額。
- `aicup-solar-data` volume（5 GB）建立成功、Bound。`volume put` 與 workdir snapshot 都上傳到暫存區 100%，但後續 API 被 upstream 拒絕；**無法確認資料已成功安裝到 volume**。
- 無上傳的 CPU smoke job 可建立，但所有節點 NodeAffinity 排程失敗；已刪除。H100 `--no-queue` 啟動直接回覆 **insufficient GPU quota**，沒有建立 job。
- 最後 `zb status -o json` 為空；沒有留下運算中的 workload。volume 保留，平台回報 allow_delete=false，未嘗試刪除。
- 下一步：在平台確認此租戶 GPU allocation（或登入有配額的租戶），排除上傳 finalization 的 upstream rejection，再執行 oracle。沒有改在本機跑。

## 計畫研究回饋（2026-10-08）
- 完整報告：[`reports/太陽能 面板 核心分割 計畫審查.md`](reports/太陽能%20面板%20核心分割%20計畫審查.md)。原始來源紀錄在 `research_notes/太陽能 面板 核心分割 計畫審查/`；已修訂 PLAN／literature。
- 核心＋watershed 是自訂解碼，不是 DBNet 官方流程。黑色遮罩提供外緣聯集，不保證內部分界；訓練前先把 raster／fitting／核心拓撲／擴張誤差拆開。
- `src/evaluate.py` 是近似代理，與 TIoU 作者程式不完全一致；歷史分數不當成官方分數。既有 CLI 的 gt∩dt 自動篩選可能忽略漏圖片，待修；oracle 使用全部 val keys。
- 偽色 RGB→灰階（含後續 rank）不保證熱順序；先做色表增強消融，確認 LUT 才反查。EO／IR 優先 OOF 場景 late fusion，逐片融合須先驗證配準與 FoV。
- 文字 medoid 需折內選、折外驗證；部分文獻性能／資料集相容性不足，已在 literature 降權。以上是研究回饋，沒有新增實測。

## 優先順序調整（2026-10-08）
- 使用者決策：先寫清官方公式，再找優化切入點；減少盲目訓練。已查證總公式與未定義細節，見 [`docs/SCORING.md`](docs/SCORING.md)。先補齊 scoring contract，再做最小幾何消融。

- 2026-10-08：三份模態探測提交已準備並重新格式驗證，1,392 keys 全涵蓋；尚未上傳。步驟、限制與 hashes 見 `docs/PROBES.md`。

## IR→EO 轉移試驗（2026-10-08）
- 依使用者要求做無訓練、annotation-only 短版 CPU 對照。`src/check_ir_transfer.py`／[`docs/IR_TRANSFER.md`](docs/IR_TRANSFER.md)。GT hotspot＋GT EO 面板候選，非模型成果／官方分數。
- 1,016 對可評估（非凸 polygon 30 對明確排除）。原座標轉移 TP=0；panel-bbox 粗對齊 threshold .25，全體P=.495/R=.606，但 scene val 只有9 crack，TP1/FP128。不能直接複製進提交。下一步精確配準診斷或 OOF 場景融合；不以此結果調threshold。
- test 異常比例未知，不假設與train相同；訓練集約98%正常指的是單片面板，不是整張圖片。

## 2026-10-09 提交狀態
- 使用者確認昨日未上傳；三份EO/IR probe仍待提交，沒有Public分數。先比較模態計分，新取色／鄰域方案另行驗證，不混入本輪探測。

## 多尺度取色研究（2026-10-09）
- 報告：[`reports/太陽能 熱像 鄰域比較 方法.md`](reports/太陽能%20熱像%20鄰域比較%20方法.md)；來源筆記在 `research_notes/太陽能 熱像 鄰域比較 方法/`。
- 文獻支持板內／鄰板／陣列比較，沒有固定「放大兩格再判斷」流程。2／6／12片是待驗設計；RGB色碼不能直接視為攝氏或可靠熱順序。
- 下一個低成本方案是場景分組的M0～M3無訓練對照，先用GT裁切隔離定位誤差；取色與熱區只判整板，不替代提交polygon。本輪僅研究，未執行新實驗或提交。

## 首批平台分項成績（2026-10-09）
- probe1總分0.0649634／定位0.09280／正常0.27841；probe2總分0.0414104／定位0.05915／正常0.17747。兩份文字、crack、hotspot皆零；probe2排名67/67。詳見docs/PROBES.md。
- 分項支持三類macro平均，但只識別正常類別約1/3係數；類別內逐圖／micro、模態聚合仍未知。全部猜正常不能依98%單片正常率取得高分，異常辨識必須納入計畫。probe3尚未取得成績。

- 2026-10-09 17:03:23：probe3總分0.0318205、定位0.04545、正常0.13637，其他分項零、排名67/67。三份皆已提交；正常分數不可相加（0.31384≠0.27841），不支持固定權重且空預測記零的簡單逐圖／模態平均；pooling F1仍是相容假設，非已證實公式。

## 開始正式加分工作（2026-10-09）
- `src/make_class_probes.py`已產生probe4～6，官方格式檢查通過；1,392 keys、5,537／4,590／10,127 objects，座標不变、文字留空。明細與hash見docs/PROBES.md。
- 新增`src/hotspot_rules.py`、`src/hotspot_baseline.py`及`cloud-hotspot.yaml`。訓練場景校正M0～M3門檻，val場景與自動框端到端驗證；改善三類代理分數才輸出候選。無神經網路訓練，EO未加crack，未知偽色IR保留正常。
- 灰階white-hot是明示工程假設，不是已驗證攝氏；train-only高頻reason暫代文字，未宣稱BERTScore最佳。
- 10/09再次無資料GPU smoke launch仍回覆insufficient GPU quota；workload空。完整實驗未跑，沒有正式加分JSON或分數。已詢問Windows5080遠端連線資訊，不自行改在Mac跑資料實驗。
- 下一步與可執行指令：docs/SCORE_PUSH.md。

## 停用zCLOUD路線（2026-10-09）
- 使用者明確要求不再使用zCLOUD；不再查配額、重試上傳或啟動workload。既有cloud specs與CLOUD.md僅保留歷史記錄。
- 下一個運算環境為Windows RTX5080，尚未接通；不因此改在Mac跑資料實驗。現有IR基線不依賴zCLOUD，可直接在Windows／WSL環境執行。
- 未刪除CLI、登入設定或既有volume；本次是工作路線調整，非資源刪除。

## Windows連線記錄校正（2026-10-11）
- 使用者提醒查memory。`~/.agents/memory/reference_desktop_compute.md`已記錄10/09完成Tailscale＋SSH，先前「尚未接通」是未查共用記憶造成的過期敘述。
- 10/11重新SSH成功、nvidia-smi確認RTX5080／16303MiB，當時使用2860MiB、GPU利用率0%。
- 桌機專案目錄：`C:\Users\user\agent-workspace\projects\aicup-solar`。僅傳IR train／test與必要程式的97,119,164-byte archive，SHA256核對後才解壓。
- 現有python指令的uv trampoline失效，故建立project-isolated Python3.12與.venv，不修改Hermes或其他專案環境。運算runner為scripts/windows_hotspot.ps1，具逐步日誌／job-state.json／無改善不導出門檻。

## IR加分候選已完成（2026-10-11）
- Windows原生Python3.12.13獨立venv完成，桌機7個合成測試通過；完整train／val與test推論已在桌機跑完。
- 新候選：`submissions/v1_IR_contrast_conservative.json`；1,392 keys／10,127框位置完全保持probe1，EO不變，95個IR改hotspot並補train-only高頻reason。200張未知偽色保持正常，官方格式檢查通過，尚未提交。
- 530張scene val完整EO＋IR對照：三類定位代理0.205544→0.212696；正常0.616632→0.615910、hotspot0→0.022179、crack仍0。定位權重換算離線增益0.005007，非Public預言。
- M0訓練門檻60.25；GT-crop val recall6.25%，AP0.53249，鄰域未優於板內。是小幅保守基線，不代表已解決分類。
- 完整紀錄docs/IR_BASELINE.md，結果outputs/desktop-hotspot-1011；原始features與資料留在桌機。下一步不再以未接通當阻擋，不使用zCLOUD。

## 0.85與三線主線（2026-10-11）
- 使用者要求目標總分約0.85，工作拆EO／IR／文字三條；共享定位底座。L≥0.90與T≥0.75作工程目標（總分0.855），不是分數承諾。
- 若三類等權成立，任何類別零分時總分最多0.766667；文字零時總分最多0.7。EO crack與文字必須納入主線，不能只靠95個hotspot微調。
- 新增Windows IR-only幾何oracle runner，排程任務AICUP-Solar-OracleIR-20261011；原始結果將存outputs/oracle-ir-1011。純幾何GT種子診斷，非模型、非提交分數；EO完整oracle仍需傳EO圖片。

## IR定位上限診斷結果（2026-10-11）
- Windows完成265張IR scene val的GT核心oracle，原始摘要outputs/desktop-oracle-ir-1011/report.json。
- 全類別collapse為panel：GT直接代理0.998630、mask baseline0.276557；flat r=.4/.6/.8為0.951976/0.952786/0.953969；distance為0.791969/0.845551/0.884584。最佳flat r=.8未達工程gate0.97。
- 僅IR、GT種子診斷，不是訓練模型或正式分數。純定位缺口仍大；下一步拆GT raster擬合與watershed誤差，再決定模型。val最佳shrink只用於上限診斷，不直接當訓練選参。

## 文字第一輪實測（2026-10-11）
- Windows完成中文BERTScore，796筆原因無缺漏，五折場景OOF；hotspot每筆代表句原始0.74677→0.77868、場景平均0.73495→0.75186。rescale後0.44030→0.51084，不能當官方F1_TEXT。
- 三份reason-only JSON官方格式通過，定位／label完全不變；frequency與v1同SHA，不重複提交。優先v2_text_instance_medoid.json，95個原因變更，尚未上傳。
- 多語模型敏感度檢查仍下載；來源與限制見docs/TEXT_BASELINE.md。

## v2 Public回報（2026-10-11 16:21:40）
- v2 instance總分0.0643389，L0.09191，T／crack／hotspot皆0，normal0.27573，72/72。比probe1降低0.0006245，平台最佳仍probe1。
- 原0.22點預估錯誤，條件BERTScore0.51不可直接當平台文字分，正常倍率套hotspot失敗。不推薦再提交只換句子的同框版本；先修異常配對與定位。
- 原預測不覆寫，回報與反饋見docs/PUBLIC_V2_REVIEW.md與docs/results/2026-10-11_v2_text_instance.json。


## Agent 管理權重更新的論文與適用性（2026-11-09）

- 使用者要求查「讓agent調整權重」的論文。候選為 MIT SEAL《Self-Adapting Language Models》（https://arxiv.org/abs/2506.10943）：LLM產生self-edit訓練資料與更新指令，內層SFT更新權重、外層RL以更新後任務表現學習self-edit策略；論文以語言模型知識吸收與少樣本任務驗證，不能直接當本影像任務有效的證據。
- 更貼近本競賽的工程路線為 AIDE《AI-Driven Exploration in the Space of Code》（https://arxiv.org/abs/2502.13138）：agent搜尋ML程式與實驗方案。可由agent控制資料增強、loss、架構、超參數與評估，實際神經網路權重由H100上的梯度下降更新；這與agent逐一生成所有權重不同。
- 本輪先產生最新凍結模型的提交基準；後續自動優化以train-scene OOF選擇、固定外層val診斷，避免依競賽test或Public榜反覆調參。尚未啟動SEAL重現或額外自動訓練搜尋。


## 2026-11-09：視覺底座與驗證重構研究完成，尚未實作

- 決策稿：`reports/太陽能板 視覺模型 微調 重構.md`；詳細證據：`research_notes/太陽能板 視覺模型 微調 重構/`。主實驗建議 C-RADIOv4-H＋EO／IR 分開 LoRA／head，DINOv3-L 強對照；定位器獨立重建，不以 VLM 排名代替 TIoU 證據。新架構及新訓練尚未執行。
- 前置工作：重建 `kit_mirror_20261012` 評分與手算 fixtures；原官方 kit 尚未取得。鏡像 12 組與本地 ID 對上，但分組來源未官方認證；裂痕只分布三組，需外層場景隔離及折內定位／裁圖／校準／原因庫。舊0.8100不能繼續當繳交選模依據。
- 同場 repo 可借評分與資料邏輯，未見已訓練權重或明確 root license。AnomalyVFM 使用 RADIOv2.5-L；HF no_grad wrapper 不可直接拿來 LoRA 訓練。全板標籤不可冒充缺陷像素遮罩。
- Qwen3.8-27B BF16 官方權重匯入：CPU 下載因無網路失敗並移除；GPU 可連 HF，惟共享模型磁碟僅1GB，改用 S3＋100GB cache＋H100、TTL2h 背景匯入。此刻新匯入剛啟動，尚未確認註冊、部署或實圖推論；操作結果由主工作流程續記。Qwen 定位為成因／文字支線。
- 下一步依序完成 evaluator 契約、分組基準、固定分類器的定位對照、frozen vs LoRA 底座實驗，再比較文字支線；鎖定 recipe 後才全資料訓練及產 test，不承諾官網分數。


### 2026-11-09：Qwen 匯入最終狀態更正

- S3 匯入 `import-qwen3-8-27b-vision-bf16-0ee6` 排到 node19，但 S3 PV 掛載逾時（FailedMount）而停在 PENDING，模型下載從未開始；已停止並刪除，`zb status` 為空，目前沒有 GPU workload。自訂模型數仍為0，未完成匯入／註冊／部署／視覺 smoke test。
- CPU helper 先前因無法連外失敗；一般 GPU box 可連 HF（HTTP200），共享模型磁碟僅1GB。專用100GB cache `qwen38-model-cache` 已建立並保留。
- 下一次重試先驗證 S3 掛載正常，或具備至少70GB共享空間且CPU節點可連外下載。平台修復尚未完成；已選定官方 BF16 revision 不等於已取得模型。詳細事實存 `research_notes/太陽能板 視覺模型 微調 重構/import_status.json`。

## 2026-12-01 裂痕論文完整實驗完成

Dinomaly 官方群組四折、兩臂、500/5000步共16組訓練及48組評估全部完成並獨立核算。
5000步原圖：full macro AP0.714958、recall5.11%、FP600；no_noise macro AP0.643197、recall29.83%、FP394（正常29553片、裂痕352片）。AP僅平均有正例三折，誤報含四折。
full 的排序較好，但固定normal-calibration門檻下 no_noise 的召回與誤報較好；不能以AP代替部署效果。
參見 artifacts/experiments/dinomaly-1201/study_report.json、study_summary.png 及 presentation/docx_preview/太陽能板裂痕研究_期末報告完整版.docx。
Word 20頁28圖，保留初測與完整實驗的區別；無像素GT、無同協議監督模型對照、不把模擬縮小當真實遠景量測。

## 2026-12-03 裂痕論文方法對照

依使用者只改操縱變因的要求，補同一DINOv2、相同物件manifest與評分／校準管線的整片正常樣板NN，不增加監督標籤、換骨幹或調外層門檻。四折原圖macro AP：Dinomaly full5000=0.714958、NN=0.210127；TP18/4（352裂痕）、FP600/463（29553正常）。三個正例折Dinomaly AP皆高，告警不能宣稱全面改善。
`artifacts/experiments/dinomaly-control-1203/`保存核算JSON與圖；原始逐片分數、11個已重算核對案例在`outputs/dinomaly-control-1203/`。Word追加方法固定表、四折配對結果、漏檢與誤報的正常參考樣板。研究仍限單種子、整片標籤與三個正例驗證折。
