# AI CUP 2026 太陽能板瑕疵與成因｜Deep Learning Final

潘振軒 112306034。現況更新：2026-12-04。最新上傳 **0.8312**（133／366，2026-12-04，`pipeline/run.sh` 原版輸出；面板 0.903、熱點 0.539、裂痕 0.834、文字 1.0）。

## SolarLens 視覺化（資訊視覺化期末）：下載即可開

頁面、圖層（`inspector/`）、示範上傳包都已在 repo 內（`layer-inspector` 分支），不需要跑模型或下載資料。

```bash
git clone -b layer-inspector https://github.com/jxuan083/aicup-solar-panel-final.git
cd aicup-solar-panel-final
python3 -m http.server 8000 --bind 127.0.0.1 --directory artifacts/visuals
# 瀏覽器開 http://127.0.0.1:8000/solarlens.html（加 ?demo=1 直接進展示模式）
```

- **完整版（報告用）**：上面的 HTTP 方式。所有照片在圖 5 都有原圖、GT、熱圖。不能直接雙擊 `solarlens.html`，瀏覽器會擋掉讀取 `inspector/`。
- **單檔版（備援）**：直接雙擊 `artifacts/visuals/solarlens-offline.html`，不需伺服器、不需網路，可跑完上傳與 8 步展示；但圖 5 只有示範上傳照片有圖層，舊照片會顯示缺資料。
- **操作流程**：按「載入內建示範」（或拖入 `artifacts/visuals/demo_upload.zip`）→「開始分析」看特徵擷取動畫 → 落點常駐在圖 1，上方列出落點切片 → 點切片看圖 2／圖 4／熱圖拼貼 → 把切片標為「虛假」會自動進 CoRM 再訓練清單 → 匯出 `retrain_request.json`。「展示模式」只是紅框導覽同一套功能，操作結果退出後保留。
- **切片編號**：`IR-20`＝IR 面板 KMeans（K=24，DINOv2 768 維特徵）的第 20 群；EO、IR 各 24 群。
- **熱圖來源**：目前是 DINOv2-small 注意力（過渡用），不是瑕疵模型的 Grad-CAM；畫面上有標示。
- 改前端後：`python eda/rebuild_solarlens_from_artifact.py` 重建兩個 HTML（需 `demo_upload.zip` 與 `inspector/index.json` 在 `artifacts/visuals/`）。
- 本 repo 為私有，競賽資料僅供組內使用，不要公開或上傳到其他地方。

## 重現：一條指令從測試影像到上傳檔

```bash
bash pipeline/run.sh TRAIN_DIR TEST_DIR WORK_DIR [train|infer]
# 例：bash pipeline/run.sh 9_16_train_set/train 9_30_test_set/test /tmp/work train
# 加外部資料成員（PVF-10）：PIPELINE_EXTRA=1 bash pipeline/run.sh ...（PVF_ZIP=本機 zip 可略過下載）
```

| 模組 | 做法 | 程式 |
|---|---|---|
| 一、面板框 | YOLOv8-seg（比賽資料微調）；偽色紅外線先還原灰階；遠景 1600／1408 兩尺寸取角點平均 | `pipeline/panels.py` |
| 二、熱點 | C-RADIOv4-H 全參數微調，紅外線每張圖拉對比，3 種子機率平均 ≥ 0.5 | `src/lora_finetune.py`、`pipeline/score.py` |
| 三、裂痕 | 同骨幹，可見光紋路強化，3 種子機率平均 ≥ 0.5 | 同上 |
| 四、成因句 | 熱點、裂痕各一句固定成因句 | `pipeline/assemble.py` |

- 所有設定與門檻都在 `pipeline/config.py`，全部由訓練集 4 折（依官方拍攝組別切分）決定，沒有依測試集調整；新的測試集照同一套程式跑。
- `train`：重新訓練全部模型並存權重（H100 從頭約 1 小時 45 分，含套件安裝與面板偵測）；`infer`：讀 `WORK_DIR/runs/*/weights` 只做推論。
- 2026-12-03 在 H100 從頭完整跑過，存權重重跑推論與訓練當下判定一致率 ≥ 99.996%（`progress.md` 同日紀錄）。
- 外部資料：PVF-10（Wang et al., Applied Energy 2024，非商業研究免費，GitHub wangbobby1026/PVF-Dataset），只作為熱點的第 4 個 ensemble 成員；4 折 0.8139 → 0.8302（對照：多加一個普通種子 0.8044）。

## 4 折結果（門檻 0.5，F1）

| 項目 | 熱點 | 裂痕 |
|---|---:|---:|
| 我的方法（部署組合，3 種子） | 0.814（加 PVF-10 0.830） | 0.902 |
| PatchCore（Roth 2022，各自最佳門檻） | | 0.177 |
| Attention MIL（Ilse 2018） | 0.530 | |
| VLM 零樣本 Qwen2.5-VL-7B | 0.167 | |
| EO＋IR 跨模態融合 | 0.771 | |
| Dinomaly（Guo 2025，AP，作者原版程式） | | AP 0.715 |
| C-RADIO 3 種子＋DINOv3-L（跨骨幹 ensemble） | 0.812 | 0.913（未採用：與種子起伏同級） |

完整實驗紀錄：[progress.md](progress.md)；期末簡報：`presentation/final_deck/`；proposal：`proposal/`。

---

## 歷史紀錄（2026-10～11 月，數字為當時狀態）

> 最新平台回報（2026-11-09）：**0.1287978，194/204，文字0分**。本地舊代理0.8100不能當官網能力證據；[原始結果](docs/results/2026-11-09_best_development.json)與[同賽GitHub／公開模型查核](research_notes/github_2026-11-09/summary.md)。以下較早實驗數字保留為歷史。

# AI CUP 2026 太陽能板缺陷辨識｜Deep Learning Final

截至 **2026-10-20（台灣時間）** 的專案紀錄。目標總分約 **0.85**；目前尚未達成。

最新已完成：同框完整 530 張 val 的三類 TIoU 本地代理，全判正常為 **0.255880**，加入 EO DINO＋IR 視覺／熱像統計融合後為 **0.423744**。IR 熱點同框由舊規則 **0.077188 → 0.352152**；EO 抓到 9／9 個裂痕，但有 89 個未匹配預測，正在測降低誤報。**這些不是競賽總分，平台仍無新提交。** [最新進度](progress.md)｜[完整實驗與限制](reports/追分實驗_2026-10-19.md)。下方 10/15 以前的實驗保留作歷史比較。

## 定位實驗一頁看懂

[![定位實驗摘要：全圖候選、128px 切片結果與密度分布](artifacts/visuals/readme-localization-brief.svg)](eda/localization_dashboard.html)

**目前基線是全圖 640 候選＋128px 全覆蓋重疊切片**：265 張 IR validation 的逐圖平均幾何代理為 **0.732**。密集影像約占一半，卻包含 **89.2%** 的面板標註；這是優先改善密集場景的理由，不代表密度本身已被證明是唯一原因。圖表中的低／中／高密度是依 GT 事後分組，中密度只有 13 張且全來自同一場景。點圖可進入[互動定位 dashboard](eda/localization_dashboard.html)，查看逐圖分布、物件尺度與場景差異。

這些數字是已檢視過的 validation 上的**離線幾何代理，不是競賽分數**。逐框放大沒有勝過固定切片；跨圖動態分配也未在模型沒看過的新場景穩定提升。細節見[固定預算重分配報告](reports/固定總crop預算跨圖重分配實驗_2026-10-14.md)、[逐框裁切報告](reports/逐框自適應裁切實驗_2026-10-13.md)與[實驗方法樹](docs/EXPERIMENT_TREE.md)。

### 幾何驗證層首輪消融

在同一份 265 張預測上，以 train-only 尺寸／形狀範圍做硬篩選，逐圖平均由 **0.732** 微降至 **0.731**；再加低信心候選的鄰近尺寸／方向一致性，升至 **0.748**。後者的場景等權逐圖差值為 **+0.031**（95% CI **[+0.008, +0.060]**），但 TP 少 56、FP 少 251，表示主要收益是減少誤框並付出少量 recall。這是已反覆檢視過的開發 validation，仍需在新場景確認，暫不視為已泛化的提升。方法、分項指標與限制見[幾何驗證層實驗報告](reports/幾何驗證層消融實驗_2026-10-15.md)；[研究版 ablation 設計](reports/太陽能板定位消融設計.md)說明下一個全圖／tiles-only 對照。

## 資料範例

訓練集與驗證集有人工標註框；競賽測試集沒有公開答案。藍框是太陽能板，橘框是 hotspot，紅框是 crack。下圖只在 train／validation 顯示標準答案；test 僅顯示影像本身，沒有用預測代替答案。點圖可看[其他影像與答案／預測對照](artifacts/visuals/preview.html)。

[![訓練、驗證與測試集影像範例；只有前兩者顯示標準答案](artifacts/visuals/dataset-examples.png)](artifacts/visuals/preview.html)

資料量：train 1,046 組 EO／IR、validation 265 組、test 696 組（1,392 張影像）。更多分層結果見[定位方法消融](docs/LOCALIZATION_ABLATION.md)；總體分數儀表板另有[互動版](artifacts/visuals/dashboard.html)。

## 現況先看這裡

| 項目 | 已完成／實測 | 限制 |
| --- | --- | --- |
| 平台最佳已提交成績 | **0.1287978**，2026-11-09候選 | 排名194/204；F1_TEXT=0，crack0.02898／hotspot0.00843 |
| 最新已提交成績 | **0.1287978**，submit_best_2026-11-09 | 本地proxy0.8100無法代表官網；暫停依該proxy推薦提交 |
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
