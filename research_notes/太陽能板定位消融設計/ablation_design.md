# 太陽能板定位：推論切片與幾何驗證層的消融設計

## 如何把「全圖／128px 切片」和幾何驗證層拆成可歸因的比較？

### Takeaway
把定位推論模式與幾何驗證層視為兩個可切換元件，使用同一組已凍結權重、相同 scene-grouped validation 和相同合併規則的 2×2 因子設計。這會同時回答切片本身是否有效、驗證層本身是否有效，以及驗證層是否只在切片輸出上有效；不要用「全圖＋切片」混合流程來代替這四格，因為混合流程無法歸因。

### Cited Findings
- SAHI 的原始研究把切片推論定位為小物件／遠距物件的通用推論管線；在 VisDrone 與 xView 上，作者報告僅切片推論相對原本 detector 的 AP 提升，另把 slicing-aided fine-tuning 作為另一個可分離的元件。這支持把「切片推論」與其他流程元件分開測。 [Source](https://arxiv.org/abs/2202.06934)
- COCO 的官方 evaluator 對每張 image、類別、area range、max detections 個別匹配 detection 與 ground truth，並能累積成 AP/AR；它的預設會同時彙報 IoU 0.50:0.95、0.50、0.75、大小區間與不同 maxDet。 [Source](https://github.com/cocodataset/cocoapi/blob/master/PythonAPI/pycocotools/cocoeval.py)
- ABLATOR 的原始論文將消融實驗描述為理解方法效益所必需的實驗，並以多個模型、超參數、訓練超參數與資料前處理組合來評估各因素。該來源沒有規定本專案的特定表格，但支持使用顯式因素組合，而非每次只改一串混雜設定。 [Source](https://proceedings.mlr.press/v224/fostiropoulos23a.html)

### Inferences
- **固定資料與模型**：先凍結 train/validation scene split、權重 checkpoint、類別、confidence threshold、NMS/跨 tile 去重 IoU、輸出座標系與後處理順序；四格只允許改下列 A、B。這是本專案為了可歸因所作的實驗設計推論，不是上述來源直接規定的設定。
- **2×2 主實驗**（每個格子跑同一 15 個 validation scenes 的全部影像）：

  | ID | A：定位推論 | B：幾何驗證 | 用途 |
  | --- | --- | --- | --- |
  | F0 | 一張完整影像一次推論 | 關 | 全圖基準 |
  | F1 | 一張完整影像一次推論 | 開 | 驗證層在全圖輸出的效果 |
  | T0 | 固定 128px、固定 overlap、覆蓋全圖；跨 tile 合併後去重 | 關 | 切片本身效果 |
  | T1 | 同 T0 | 開 | 目前候選完整流程 |

- **主效應與交互作用以 scene 為單位計算**。對每個 scene 先算其 image-macro 分數，令 \(m_{F0,s},m_{F1,s},m_{T0,s},m_{T1,s}\) 為 scene \(s\) 的分數：
  - 切片主效應：\(\Delta_A = mean_s[(m_{T0,s}-m_{F0,s}+m_{T1,s}-m_{F1,s})/2]\)。
  - 驗證層主效應：\(\Delta_B = mean_s[(m_{F1,s}-m_{F0,s}+m_{T1,s}-m_{T0,s})/2]\)。
  - 交互作用（驗證層是否特別幫助切片）：\(\Delta_{AB}=mean_s[(m_{T1,s}-m_{T0,s})-(m_{F1,s}-m_{F0,s})]\)。
  - 同時逐 scene 畫四條 paired line；若 \(\Delta_{AB}\) 的區間跨過 0，就不能說「驗證層特別適合切片」。
- **全圖＋切片是下一階段、不是主消融的一格**。只有 T1 的改善已經穩定後，才新增 H0/H1（global proposal 後局部 128px refinement，驗證層關/開）。它必須另和 T0/T1 比，且把 proposal 失敗、未覆蓋面積、實際 tile 數記錄下來；否則 H 的成果混合了全圖候選、切片與驗證三種原因。
- **驗證層必須只從 training annotations 擬合**：例如寬高比、面積、矩形度、同一影像中的尺寸分布、面板排布方向等規則的參數只從 train split 估計；validation 只能套用。先凍結規則與閾值，再跑四格。若為了 validation 結果反覆調閾值，這次 validation 已成為 model-selection 資料，應保留最後完全未觸碰的 scene holdout 或重新做 nested scene split。
- 另外記錄每個候選框被哪條規則拒絕、拒絕前後 TP/FP/FN 及其 confidence；這會把「分數變好」拆成減少 FP、增加 FN，或單純改變輸出數量。這是針對幾何 filter 的診斷設計推論。

### Gaps
- 目前沒有官方競賽 evaluator 的完整公式與測試標註，因此此消融只能先用本地標註的面板定位指標做決策；不能把本地幾何代理的增量直接宣稱為排行榜增量。
- 尚不清楚目前 detector 的固定輸入尺寸、128px overlap、NMS 及驗證規則細節；實作前需要把它們寫入單一 config 與 run manifest，否則四格仍可能意外不同。

## 要報什麼指標，才能分開看「逐片框」與「一張圖有沒有處理好」？

### Takeaway
主分數應用官方競賽相容的指標優先；在本地沒有完整官方公式時，至少同時報物件層級與影像層級的 matched 結果。只報將所有面板 pooled 在一起的 IoU/F1，會讓面板數很多的 scene 支配結果，也無法回答使用者關心的「一張一張給分」問題。

### Cited Findings
- COCOeval 提供 bbox/segmentation 選擇、IoU 0.50 至 0.95 的閾值、每張影像的匹配結果（包括 matched detection/ground truth 與 detection scores），並支援自訂 `imgIds`、`areaRng` 與 `maxDets`。 [Source](https://github.com/cocodataset/cocoapi/blob/master/PythonAPI/pycocotools/cocoeval.py)
- COCO 的官方 detection evaluation 頁面列出 `areaRng`（all/small/medium/large）及 `maxDets`（1/10/100）作為 evaluator 的可報告設定。 [Source](https://cocodataset.org/#detection-eval)
- 在有限影像樣本的分割評估中，指標估計不可避免含雜訊，信賴區間寬度取決於測試樣本量和逐影像分數的離散程度；該研究因此主張均值之外也報告區間。 [Source](https://arxiv.org/abs/2307.10926)

### Inferences
- **每格每次 run 都輸出同一張結果表**，並將「bbox」與「mask」分開，不能將兩者混算：

  | 層級 | 必報指標 | 回答的問題 |
  | --- | --- | --- |
  | 物件／框 | AP50、AP75、AP50:95；precision、recall、F1@預先凍結的 matching IoU；平均 matched-box IoU；TP/FP/FN | 有沒有找齊、框邊界是否夠準、filter 是否刪掉正確框 |
  | 影像 | 每張圖的 box-F1 或官方等價 TIoU/F1；再做 image-macro mean、median、P10/P90 | 平均一張圖處理得如何；不讓密集圖主導 |
  | scene | scene 內 image-macro，最後對 15 scene 等權平均 | 同場景相近畫面不被當成獨立樣本 |
  | 分層診斷 | 依面板密度、面板 pixel area、場景／拍攝距離 proxy 報 image-macro 與 TP/FP/FN | 切片在哪些影像類型才有收益 |

- IoU 0.50 與 0.75 要一起列：前者看「找到」、後者較接近「框邊緣是否貼準」。AP50:95 可作穩健物件級摘要；若競賽用的是 TIoU，則把它列為主要 endpoint，AP 系列只作診斷。
- 逐圖 primary endpoint 應先寫明 zero-GT/zero-pred 的處理。建議沒有 GT 且沒有 prediction 的影像給 1；只有其中一方存在給 0，並另外報告這類影像數。這是本專案為可重現性採用的定義，並非 COCO 預設。
- 密度分層的切點必須由 train annotations 或影像解析度正規化後的預先規則制定，不可看完四格結果後再找最漂亮的分組。每層同時列 `n_scenes/n_images/n_objects`，避免極少數 dense scene 產生不可靠結論。

### Gaps
- 尚未確認官方的 TIoU 是匹配後逐物件、逐圖平均，或有額外類別／文字權重；在取得完整規則前，任何自訂 box-F1 都只能稱為 proxy。
- 若 annotation 是四邊形／polygon 而不是 axis-aligned bbox，AP/IoU 實作必須採用相同幾何表示；目前未確認標註格式。

## 只有 15 個 validation scenes 時，如何公平比較、對齊推論預算並量化不確定性？

### Takeaway
把 scene 當獨立抽樣單位，同一 scene 的四個結果配對；對每個 paired delta 用 scene-level bootstrap percentile 95% CI，並把 15 個 scene 的原始差值全列出。15 個 scene 的區間通常會寬，應把它解讀為效果大小與不確定性，而非只用單次平均分數宣告勝負。

### Cited Findings
- 階層資料中的低層觀測並不獨立；一項階層 bootstrap 研究指出，將非獨立低層資料當成獨立樣本的傳統檢定可嚴重膨脹假陽性，而按階層依序 resample 的 bootstrap 能維持預期 Type-I error 並保留較多 power。 [Source](https://arxiv.org/abs/2007.07797)
- 影像評估研究明確指出有限測試集上的性能估計有雜訊，區間寬度受樣本數和逐影像分數離散程度影響；低變異下，約 100–200 個樣本才可期望約 1% 寬的區間，困難任務甚至需要更多。 [Source](https://arxiv.org/abs/2307.10926)
- COCOeval 會先按每張影像計算 matching、再累積；其可設定 `maxDets`，因此輸出上限本身是公平比較中必須凍結的 evaluator 參數。 [Source](https://github.com/cocodataset/cocoapi/blob/master/PythonAPI/pycocotools/cocoeval.py)

### Inferences
- **配對與 bootstrap 程序**：對每個對比（T0−F0、F1−F0、T1−T0、T1−F0，以及三個 factorial effects）先取得 15 個 scene delta。以 replacement 抽 15 個 scene、每次重算「scene 等權平均 delta」，重複 B=10,000 次；報 point estimate、2.5/97.5 percentile、`P(delta > 0)`，和 15 個 raw delta。不要 bootstrap 265 張影像，因為同一 scene 影像相關。
- **小樣本決策規則**：若 95% CI 完全大於 0、而且 15 scene 中多數為正，稱為「本 validation 上有一致正向證據」；若跨 0，寫「不確定」，並保留結果而非調閾值追分。這是保守的專案決策規則，避免把 15 個 scene 的噪聲說成提升。
- **不採用單一 t-test／ANOVA 作主要證據**：四格的 image 分數具 bounded、可能偏態且 scene 內相關；bootstrap paired effect 直接回答本專案的差值。可額外以 15 個 delta 的雙側 Wilcoxon signed-rank 作敏感度分析，但不把 p 值當唯一結論；若列多個 endpoint／密度層，標示它們為 secondary/exploratory，避免多重比較挑結果。
- **推論預算要先定義，再對齊**：四格必須使用同一 GPU、batch size、precision、warm-up、模型權重、輸出最多 `maxDets`、NMS 及同一張原始影像。每張圖記錄 model forwards、送入 model 的總 pixels、wall-clock latency、峰值 VRAM、輸出候選數。切片的 128px、overlap、edge padding 與 tile traversal 順序固定。
- 「全圖一次」和「全覆蓋 tile」本來就有不同計算量，不能把它們宣稱為完全相同預算。應做兩個正交報告：(1) **固定品質設定**：照各方法自然設定跑，報效果與成本；(2) **固定成本設定**：預先給每圖同樣 max GPU-ms 或總 input pixels，讓 tile grid／候選選擇在預算內，並報未覆蓋率。若 full-frame 因原圖太大要 resize，也記錄有效縮放倍率；這才是真正的 matched-budget 比較。
- 若先只需低成本篩選，最小可行順序是：跑 F0/T0（先判斷切片）、再跑 F1/T1（再判斷 filter），一律保存同樣的 per-image JSON；但任何中途選定的 filter 閾值都必須從 train-only 統計來，不能看 F0/T0 的 validation 分數後再調。

### Gaps
- 15 scene 是否涵蓋高密度、遠距、斜拍、低對比等目標情境尚未清楚。即使 bootstrap 對這 15 scene 正向，也無法證明會泛化到未出現的情境；目前先前的新 scene sample 沒有 dense frame 時，尤其不能泛化宣稱。
- 若同一 scene 的影像數高度不平衡，scene-equal macro 與 image-macro 會給出不同結論；兩者都應報，但 primary endpoint 要在實驗前固定。
