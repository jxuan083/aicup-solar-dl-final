# AI CUP 2026 太陽能板缺陷辨識｜Deep Learning Final

截至 **2026-10-14（台灣時間）** 的專案紀錄：程式、研究、資料切分、真實實驗結果、提交紀錄、失敗分析與視覺化。目標總分約 **0.85**；目前尚未達成。

## 先看資料長什麼樣

訓練集與驗證集有人工標註框；競賽測試集沒有公開答案。藍框是太陽能板，橘框是 hotspot，紅框是 crack。點圖可進入[互動案例頁](artifacts/visuals/preview.html)，查看其他例子與答案／預測對照。

[![訓練、驗證與測試集影像範例；只有前兩者顯示標準答案](artifacts/visuals/dataset-examples.png)](artifacts/visuals/preview.html)

資料量：train 1,046 組 EO／IR、validation 265 組、test 696 組（1,392 張影像）。test 圖只展示影像本身，沒有用預測代替標準答案。

### BBoxing：按影像密度看定位效果

密度是依每張 GT 面板數作事後分組：低密度 <20 片（118 張／773 片）、中密度 20–49 片（13 張／505 片）、高密度 ≥50 片（134 張／10,517 片）。切圖從 256px 再放大後，逐圖平均 TIoU F1 由 **0.627** 升至 192px 的 **0.725**、128px 的 **0.732**；縮到 96px 則降至 **0.652**。高密度組的逐圖平均由 256px 的 **0.509** 升至約 **0.684**（192／128px），但低密度與高密度的最佳尺寸不完全相同。這些是已被檢視過的 validation 上的離線幾何代理，不是競賽分數；13 張中密度圖全部來自 scene 5，不能當成獨立密度因果結論。逐框放大重檢已完成第一輪，沒有勝過固定 128px 切片。

下圖可點開互動 dashboard，繼續看逐圖分布、面板像素尺度與拍攝場景差異。

[![BBoxing 密度分層與面板可見尺度](artifacts/visuals/localization-overview.svg)](eda/localization_dashboard.html)

總體分數儀表板另有[互動版](artifacts/visuals/dashboard.html)，新增 validation 低／中／高密度的圖片比例與 GT 面板比例；高密度只占 50.6% 圖片，卻占 89.2% 面板標註。

逐框放大實驗把每張圖最多 4／8 個低信心框從原圖裁切、放大 2 倍重檢，並和同數量、同尺寸的均勻 crop 配對。候選框策略的逐圖平均為 **0.466／0.465**，加在固定 128px 後為 **0.725／0.722**，都未超過固定切片的 **0.732**；因此先停止這種簡單逐框重跑。研究下一個「粗掃熱圖／候選不確定性＋固定網格保底」方向，見[策略研究](reports/太陽能板自適應放大策略.md)與[逐框裁切實驗報告](reports/逐框自適應裁切實驗_2026-10-13.md)。

粗掃 ROI 的低預算分數在舊 validation 有正向趨勢，但場景 bootstrap 區間跨 0。固定總 crop 數跨圖片重分配後，K=8 在 265 張舊 validation 比均勻分配高 0.015，K=16 高 0.019；然而 12 個模型沒看過的新場景中，K=8 低 0.008，K=16 只高 0.004 且區間跨 0。現階段不採用跨圖動態派送；固定 128px 全切仍是 **0.732**。完整比較與限制見[固定預算重分配報告](reports/固定總crop預算跨圖重分配實驗_2026-10-14.md)。

先看 [實驗方法樹](docs/EXPERIMENT_TREE.md)：框框三個模型分支、每一層的比較、目前走哪條，以及 IR 偽色／文字旁枝。最新放大倍率實驗顯示 **128px 重疊切圖**的逐圖平均幾何代理為0.732，256px為0.627；[完整方法、分層結果與下一步自適應放大研究](docs/LOCALIZATION_ABLATION.md)。這不是競賽平台分數。

## 現況先看這裡

| 項目 | 已完成／實測 | 限制 |
| --- | --- | --- |
| 平台最佳已提交成績 | **0.0649634**，probe1 | 正常面板基線；crack、hotspot、文字分皆 0 |
| 最新已提交成績 | **0.0643389**，v2_text_instance_medoid | 比 probe1 低 0.0006245；原先預估約 0.22 失準，保留原預測供核對 |
| 面板定位 | 作者 YOLOv8n 熱像權重，30 張 IR／30 個訓練場景微調 5 epochs | 只測方法①；SAM、Poly-DETR 尚未執行 |
| 完整 IR 驗證 | 265 張、11,795 個 GT；幾何代理從 **0.27656 → 0.31339** | 所有類別合併成面板；不是平台三類 F1_TIoU 或總分，仍漏框嚴重 |
| IR 異常分類 | 規則基線、GT-crop 診斷、完整 val 評估完成 | 本地 144 個 GT hotspot 僅 2 個有效同類配對；平台 hotspot 仍 0 |
| EO 裂痕 | 資料分析、框與研究已整理 | 尚未完成有效裂痕偵測模型 |
| 文字 | BERTScore 場景折外基線完成；Claude 正在做原因文字與影像成因研究 | 已知異常類別／GT 框的文字相似度不等於平台 F1_TEXT |
| 執行環境 | Windows RTX 5080，CUDA 12.8 真實執行成功 | Mac 用於整理、分析與報告；zCLOUD 已停用，相關舊文件只保留歷史 |

官方記錄的總分式：`0.7 × F1_TIoU + 0.3 × F1_TEXT`。文字 encoder、正規化、完整配對及聚合细節仍未取得；本地 evaluator 是近似診斷工具。三次探針不能推回全部隱藏公式。

## 資料與驗證

- 訓練資料：1,046 組 EO／IR 配對；競賽 test：696 組、1,392 張，沒有公開答案。
- 固定場景切分：**781 組 train／265 組 val，66／15 個場景**，另有 5-fold 分組。已冻结，沒有重新切分。
- EO 為 1920×1080、IR 為 640×512，視野與座標不能直接複製。
- 異常 GT 通常框整片模組，不只框熱點或裂縫。
- 200 張 test IR 為偽彩色，train 沒有同類分布；相關反轉調色盤與 CLAHE 分析仍需獨立場景驗證。

切分原件與雜湊：[split.json](artifacts/splits/split.json)、[快照 manifest](artifacts/manifest.json)。禁止為了提高驗證分數重新切分，也不要用 test 選門檻。

## 最新定位實驗

30 張 train、20 張小批 val 的第一輪 5 epochs **訓練 27.34 秒**，峰值 GPU allocated 約 1,425 MiB。固定最後一個 epoch，再對全部 265 張 IR val 評估，完整任務約 **93 秒**。

| 完整 val 方法 | 幾何 TIoU 代理 |
| --- | ---: |
| 原 mask 基線 | 0.276557 |
| 作者權重直接用＋四邊形 | 0.142899 |
| 小量微調＋四邊形 | 0.301224 |
| 小量微調＋前景裁切＋四邊形 | **0.313386** |

小批 20 張最高 0.42967，完整 val 降到 0.31339；不能只報小批結果。最高方法僅產生 3,104 個候選，對比 11,795 個 GT，下一步先分解漏框原因，再決定增加資料或訓練量。前景裁切會產生額外碎片，尚未建立完整尺寸／方向一致性驗證層。

[完整說明](docs/LOCALIZATION_PILOT.md)｜[小批報告](artifacts/experiments/desktop-pilot-1012/report.json)｜[完整 val 原始報告](artifacts/experiments/desktop-pilot-fullval-1012/report.json)

上方是定位分層 dashboard 預覽；可[直接開啟互動頁](eda/localization_dashboard.html)。[產生程式](eda/localization_dashboard.py)，互動頁和 README 預覽圖可由 Release ZIP 重建：

```bash
python eda/localization_dashboard.py \
  --archive /path/to/localization-ablation-2026-10-12.zip \
  --zoom-sweep artifacts/experiments/localization-zoom-sweep-1013 \
    artifacts/experiments/localization-zoom-sweep-1013-96 \
  --adaptive-crop artifacts/experiments/localization-adaptive-crop-1013 \
  --coarse-roi artifacts/experiments/localization-coarse-roi-1014 \
  --global-budget artifacts/experiments/localization-global-budget-1014 \
  --unseen-global-budget artifacts/experiments/localization-global-budget-unseen-1014
```

面板像素尺寸只作影像內可見尺度代理；目前沒有足夠相機中繼資料，不能據此斷言實際拍攝距離。

原始 full-val 報告的 `metric` 字串誤寫「same 20 keys」，實際 manifest 與計算納入 **265 張**；程式已修正，歷史原始檔保留不覆寫。

已驗證的微調權重在 [GitHub Release](https://github.com/jxuan083/aicup-solar-panel-final/releases/tag/snapshot-2026-10-12)。[權重 metadata／SHA256](artifacts/model_release.json)。作者預訓練權重來源與下載雜湊也保留，使用時遵循作者條款。

## 文字線的最新進度

兩種研究要分開解讀：

1. **固定場景折外文字基線**：hotspot 每筆加權代表句，中文 BERTScore raw F1 0.77868、作者 rescaled 約 0.51084；另一 encoder 做敏感度檢查。這是在已知正確異常類別下計分，不含定位漏檢。[報告](docs/TEXT_BASELINE.md)
2. **Claude 影像成因探索**：以 GT 面板裁切做 DINOv2、跨場景 1-NN，hotspot 成因命中率 65.3%，多數類基線 38.5%；按預測成因選句 raw F1 約 0.812，固定句約 0.798。這是探索結果，尚未成為自動框端到端驗證；固定最佳句以完整語料探索，不能當獨立測試分數。[紀錄第 24–25 段](docs/LOG.md)｜[程式](eda/reason_retrieval.py)

平台最新文字仍 **0**。先取得有效異常配對，才有條件把文字提升轉成平台分數。保存探索結論不代表已確認影像可可靠推斷所有真實故障原因。

## 已提交與未提交檔案

所有候選都封存於 [artifacts/submissions](artifacts/submissions)，**不是現在建議直接再上傳的清單**。

| 檔案 | 狀態 | 平台總分 |
| --- | --- | ---: |
| probe1_mask_panels_all.json | 2026-10-09 已提交 | 0.0649634 |
| probe2_mask_panels_EO_only.json | 2026-10-09 已提交 | 0.0414104 |
| probe3_mask_panels_IR_only.json | 2026-10-09 已提交 | 0.0318205 |
| v2_text_instance_medoid.json | 2026-10-11 已提交 | 0.0643389 |
| probe4／5／6 | 只生成，未提交 | — |
| v1、v2 frequency、v2 scene medoid | 候選／對照，未有平台回報 | — |

v2 frequency 與 v1 完全相同，不必重複提交。GPU 微調版本尚未跑競賽 test，也未生成新的提交檔。

[平台失敗分析](docs/PUBLIC_V2_REVIEW.md)｜[原預測](docs/FORECAST_V2_TEXT.md)｜[原始平台結果](docs/results/2026-10-11_v2_text_instance.json)｜[計分研究](docs/SCORING.md)

## 專案目錄

| 路徑 | 內容 |
| --- | --- |
| [src/](src/) | 定位、異常規則、近似評分、文字基線與提交產生程式 |
| [scripts/](scripts/) | Windows 訓練與驗證 PowerShell runners |
| [tests/](tests/) | 切分、特徵、規則與文字選句檢查 |
| [docs/](docs/) | 計畫、研究、實測、失敗分析與跨 Agent 對齊 |
| [eda/](eda/) | 資料探索程式、圖表與頁面模板 |
| [reports/](reports/)／[research_notes/](research_notes/) | 方法比較與文獻來源 |
| [artifacts/experiments/](artifacts/experiments/) | 桌機實際執行的原始報告、設定與矩陣 |
| [artifacts/visuals/](artifacts/visuals/) | 已生成的儀表板、總覽、案例對照 HTML 快照 |
| [artifacts/eda/](artifacts/eda/) | 偽彩色、增強、文字與資料切片結果 |

HTML 請下載後以瀏覽器開啟；GitHub 預覽顯示原始碼。部分圖表使用 CDN，需要網路。`preview.html` 是訓練／驗證／測試案例對照；框線樣式一致，但其中預測是**舊基線**，不是新微調模型。

## 重現與執行約束

原始主辦方訓練／test 圖片、完整標註資料包、套件環境、模型下載快取和大型 embedding 未放 Git。競賽資料須自行從授權來源取得，還原至 `9_16_train_set/train/` 與 `9_30_test_set/test/`。本 repo 含少量分析圖片與報告範例，因此先設為 **private**；目前沒有授權將競賽資料公開再散布。

固定切分還原至 `data/split.json`；執行時將需要的 `artifacts/experiments/*` 快照還原至對應 `outputs/desktop-*` 路徑。這些快照是唯讀紀錄，不會自動寫回或啟動任務。

已實測 GPU 環境：Windows 11、Python 3.12.13、torch 2.7.1+cu128、torchvision 0.22.1+cu128、ultralytics 8.3.230、numpy 2.2.6、opencv-python 4.12、shapely 2.1。各 runner 記錄環境安裝與工作路徑；目前尚未把所有實驗整合成單一安裝指令。

微調权重下載後放至 `outputs/pilot-1012/runs/ir_30_5ep/weights/last.pt`；作者熱像權重放至 `outputs/pilot-1012/models/YOLOv8n_pv_module_thermo.pt`，在已準備環境的 Windows 桌機執行：

```powershell
powershell -ExecutionPolicy Bypass -File scripts/windows_pilot_fullval.ps1 -RootDir C:\path\to\aicup-solar
```

重跑會重新生成評估結果，不修改封存的 artifacts。不要拿只有 GT 種子才可執行的 oracle 結果當成 test 可用方法。

## 接下來的工作

1. 固定同一份場景 val，按面板大小、近／遠拍及場景拆解定位漏框與碎片。
2. 比較增加少量 train、圖塊切分與幾何驗證，選擇確實提升完整 val 的方案；再考慮大訓練。
3. 取得更可靠的 IR hotspot／EO crack 配對，驗證文字策略的端到端收益。
4. SAM 與直接角點模型先評估算力及導入成本，目前沒有它們的實測成績。
5. 新提交必須先記錄預估與依据，再對照平台分項；原預測與失敗結果都保留。

歷史紀錄：[LOG.md](docs/LOG.md)。未標示為新平台回報的分數皆為離線研究，不構成 0.85 的承諾。
