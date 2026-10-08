# IR 偽色域偏移與 EO／IR 瑕疵分類融合審查

研究日期：2026-10-08。範圍限於偽色熱像、跨模態分類與可執行的小型消融；未在本機執行資料運算。專案背景依 [NOTES.md](../../NOTES.md)、[PLAN.md](../../docs/PLAN.md) 的既有 EDA：train 無偽色，test 有 200/696 偽色 IR；EO／IR 同場景但 FoV 與像素不對齊。這些是專案既有結論，本輪未重新驗算。

## 1. 偽色轉灰階能否恢復溫度？

### Takeaway

**不能把一般 RGB→灰階當成溫度還原。信心高。** 優先嘗試已確認色表的反查與訓練色表增強；灰階僅作為比較基線。沒有原始輻射資料、色表及顯示尺度時，最多估計顯示強度或相對順序，不應稱為攝氏溫度。

### Cited Findings

- FLIR 說明灰階、iron、rainbow 是不同的溫度顯示色表；rainbow 的亮暗會交替。因此亮度與溫度未必單調。— [FLIR：The secret to a good thermal image，§2](https://www.flir.com/contentassets/b6112afa642447c0b424d933ce112f62/secret-to-good-thermal-image.pdf/)
- OpenCV 的 RGB→灰階計算為 `Y = 0.299R + 0.587G + 0.114B`，運算本身只描述 RGB 亮度，沒有熱輻射或色表逆映射。— [OpenCV color conversions](https://docs.opencv.org/4.x/de/d25/imgproc_color_conversions.html)
- FLIR 顯示方式包含 Temperature Linear、Histogram Equalization、Signal Linear、Digital Detail Enhancement；同一份熱資料可能經不同映射後顯示。— [FLIR Report Studio：Color distribution](https://support.flir.com/docdownload/assets/web/27eh/en-us/T505473.xml-ch10.html)
- 真正的 radiometric JPEG 可嵌入逐像素溫度資料；這與一般解碼取得的 RGB 畫面不同。— [FLIR：Radiometric JPEG images](https://flir.custhelp.com/app/answers/detail/a_id/1729)

### Inferences

- **色表反查（信心中高）**：若知道 LUT `C(t)`，用 RGB 最近色（可先比較 RGB 與 Lab 距離）求 `argmin_t distance(pixel,C(t))`，輸出 `[0,1]` LUT index。JPEG 壓縮、重複色、飽和區與畫面增強會使逆映射不唯一，需同時記錄色差殘差與不確定遮罩；不要直接輸出攝氏溫度。其限制由色表及顯示方式所決定。— [FLIR color distribution](https://support.flir.com/docdownload/assets/web/27eh/en-us/T505473.xml-ch10.html)
- **rank normalization（信心高於直接灰階，但效果待驗）**：在非黑前景內對可信的 scalar 或 LUT index 做百分位排名，能消除單調對比映射；對普通灰階做 rank 無法修復 rainbow 已經顛倒的溫度順序。這是數學推論，不是本競賽實測結果。— [OpenCV 灰階公式](https://docs.opencv.org/4.x/de/d25/imgproc_color_conversions.html)、[FLIR rainbow 描述](https://www.flir.com/contentassets/b6112afa642447c0b424d933ce112f62/secret-to-good-thermal-image.pdf/)
- **兩種 normalization 都保留作 ablation**：逐片正規化可突出局部熱點，卻會抹除「整片比鄰居更熱」；建議保留場景 scalar 與 panel rank 雙通道，或裁切時帶鄰居背景。Corley 等指出單片 crop 無法利用鄰近面板溫度，支持這個風險判斷。— [Corley et al.，§1、§3](https://arxiv.org/html/2503.02128v1)
- **訓練色表增強（信心中）**：把既有 IR 灰階顯示強度當作 surrogate scalar，隨機套 whitehot、blackhot、iron、rainbow，再以同一標籤訓練 RGB 模型；同時隨機調整單調 gamma／contrast。這是在顯示域模擬偏移，不能宣稱拿到原始溫度。方法靈感有文獻，但本資料效果必須消融。— [Lysyi et al.，§2.1–2.2](https://arxiv.org/html/2512.06504)

### Gaps

- 未確認 test 用的是哪一套 LUT、是否反相、是否有 radiometric metadata、色階、溫度範圍、直方圖等化或 MSX 增強。先在遠端做 metadata／色表匹配診斷；未知 palette 不自動套任一 LUT。
- 非黑遮罩應在任何色表／gamma 轉換前固定，之後明確還原黑背景；否則 blackhot 或 normalization 可能改變目前依賴的前景判斷。這是本 pipeline 的實作建議，不是已測結果。
- 合成 palette val 只能測表示偏移；test 偽色可能還伴隨相機、場景與攝影條件改變，合成分數不能等同 Private 分數。

## 2. 既有熱像融合文獻是否可直接支持本計畫？

### Takeaway

**「先面板再分類」有強於「直接 EO＋IR panel fusion」的證據。信心高。** arXiv 2512.06504 的題名與方法確實存在，但性能數字存在 benchmark 相容性疑問；將它保留為方法靈感，不作已驗證效果承諾。

### Cited Findings

- Corley et al. 的大型系統採 table→panel→anomaly cascade，強調資料地理多樣性，並使用全圖／局部正規化。它支持先定位再異常判定，不代表 U-Net 核心＋watershed 必勝，也不提供本賽事精確 polygon TIoU 的證據。— [Aerial Infrared Health Monitoring，§3](https://arxiv.org/html/2503.02128v1)
- Lysyi et al. arXiv 2512.06504 確有四種熱色表一致性 loss 與 gated RGB fusion，並報 PVF-10 mAP50=0.903；§2.6 又描述 YOLO11m-seg，與前述 EfficientNet-B1 encoder 的銜接不充分。報出的最高分包含重新拍攝（re-acquisition），不是靜態 palette 模組單獨的分數。— [論文原文 §2.2、§2.6、Table 2](https://arxiv.org/html/2512.06504)
- 原 PVF-10 作者資料庫明確描述 **5,579 張熱紅外單面板裁切影像，8 座電廠、10 種 fault classification 類別**，並提供 classification scripts；未在 README 說明 RGB 配對、bbox、GPS 時序或可重新拍攝協定。— [PVF-10 作者 repository](https://github.com/wangbobby1026/PVF-Dataset)
- Pinho et al. 的論文與 mAP50 約 95% 主張可由作者機構的 publication page 確认，其主要方法是 early fusion。— [INESC TEC 作者出版頁](https://www.inesctec.pt/index.php/en/publications?id=9901&reference=people)、[DOI](https://doi.org/10.1109/ACCESS.2025.3570815)
- Bommes et al. 明確把 PV 異常分類視為跨電廠 domain adaptation，反對僅在同分布測試。該研究說明新場景泛化不能以一般隨機拆分準確率推估。— [Progress in Photovoltaics 原始論文](https://onlinelibrary.wiley.com/doi/full/10.1002/pip.3518)

### Inferences

- **2512.06504 性能證據信心低**：熱像 classification benchmark 與其 RGB＋thermal detection／re-acquisition 評估之間缺少可追溯資料轉換說明；這足以降權，尚不足以斷言論文造假。原先 literature.md 的「跨色表方法帶來 12–15%」不應直接用來安排時間或估計本賽事收益。— [原文實验](https://arxiv.org/html/2512.06504)、[資料作者說明](https://github.com/wangbobby1026/PVF-Dataset)
- **Pinho 的數字不能直接轉移（信心高）**：作者方法以對齊後影像做 early fusion，本專案 EO／IR FoV 不一致；一個 scene ID 不等於一對相同物理面板。先完成對應關係驗證，才有資格使用 panel-level fusion。— [作者機構說明](https://www.inesctec.pt/index.php/en/publications?id=9901&reference=people)、[專案資料事實](../../NOTES.md)

### Gaps

- IEEE DOI 正文在本次 web fetch 無法取得；ResearchGate 有作者論文全文鏡像可讀，包含 homography、畸變校正與像素誤差敏感性的敘述，但本報告不把鏡像數字當獨立驗證。需透過機構／出版社取得正文再補記 registration 細節。
- 未找到 2512.06504 可核驗的完整訓練 code、配對 benchmark、re-acquisition 測試 protocol 或權重；不把宣稱分數列為重現通過。

## 3. 如何以最小遠端消融決定偽色處理與融合投入？

### Takeaway

**先在 zCLOUD 做固定場景 split 的單模態＋偽色 stress test，再比較 scene-level late fusion；panel fusion 暫列有條件實驗。信心中高。** 不用先重寫大型融合架構。

### Cited Findings

- ModDrop 的原始研究以隨機丟棄模態，保留各模態表徵並提高對缺失／有噪聲輸入的穩健性；其任務是手勢辨識，不能直接保證 PV 瑕疵收益。— [Neverova et al.，ModDrop](https://arxiv.org/abs/1501.00102)
- Corley 指出利用鄰居熱度作參考的重要性；Bommes 指出跨電廠 domain shift，使場景外驗證與 context ablation 有明確必要性。— [Corley](https://arxiv.org/html/2503.02128v1)、[Bommes](https://onlinelibrary.wiley.com/doi/full/10.1002/pip.3518)

### Inferences

以下皆為**建議實驗，尚未執行**。所有計算在 zCLOUD；小型 pilot 固定一個已有場景分組 fold、seed、crop 尺寸、backbone、訓練 budget。先用 GT panel crop 隔離 classifier，再用同一批 OOF 預測 polygon 驗一次端到端影響，避免把定位退化誤認為分類問題。

| ID | 訓練／推論表示 | 回答的問題 |
|---|---|---|
| T0 | 原 IR RGB（灰階資料以三通道承接） | 現況基線 |
| T1 | 普通灰階＋rank | 直接灰階是否傷害 rainbow |
| T2 | 原始顯示 scalar＋panel rank 雙通道，保留 scene normalization | 局部熱點與整片偏熱是否互補 |
| T3 | RGB＋隨機 thermal palette／gamma 增強 | 增強能否提高未知 palette 泛化 |
| T4 | T3＋同一 scalar 的不同 palette embedding 一致性 | 是否值得加入 consistency loss |
| T5 | 經確認 LUT 反查的 scalar，附 residual／confidence | inverse palette 是否優於直接 RGB |

- Val 同時保留「未改動」、「已見 palette 合成」、「未見 palette 合成」三份，合成只對已固定的前景區域施作；同一底圖及其所有變體只能在同一 fold。T5 在合成資料上可比較逆映射恢復誤差與像素 rank correlation；沒有可信 LUT 的真實 test 畫面不宣稱反查成功。
- 除 hotspot PR-AUC、F1、precision／recall 外，固定相同 false-positive budget 比較 recall；按場景、近拍／遠拍、palette 分層。門檻僅在訓練 fold 內調整，再鎖定評估 fold。信賴區間以場景為單位，而非把大量相關 panel 視作獨立樣本。
- 先跑 T0／T1／T3；只有未見 palette 表現有明顯改善且原始 val 不明顯退步，才投入 T4。T2、T5 是診斷與表示比較，不假設必須全部上正式模型。最終採用需跨多個場景 fold 同方向，不能只看單一 pilot。

**EO crack 融合 pilot：**

| ID | 方法 | 必備對照 |
|---|---|---|
| F0 | EO panel 單模態 classifier | 正常／crack；近拍／遠拍分層 |
| F1 | EO crop＋IR scene-level 訊號 late fusion | IR 預測 hotspot 最大值／top-k／密度，不用 GT hotspot |
| F2 | F1＋IR branch dropout | 隨機遮掉 IR context、置換成別場景 IR，測是否盲信共現 |
| F3 | EO／IR 真正同片 crop fusion | 僅在自動 registration＋匹配可信的 subset 執行，保留缺失 flag 與 EO fallback |

- F1 的 IR 特徵必須來自 OOF hotspot predictor；訓練 fold IR predictor 不得見到該 OOF 圖的標籤。若使用同一 image pair 的 GT hotspot 給 EO crack 分類器，就把推論時不存在的資訊偷渡進去了。
- 「83% crack 圖同組 IR 有 hotspot」只是 image-level co-occurrence，不能當 panel-level 對應或因果關係；F1 是場景先驗，逐片輸出仍需 EO 證據。保留「有 hotspot 但無 crack」負例及場景置換對照，避免全部面板跟著判異常。— [專案 EDA 結論](../../NOTES.md)
- F3 前先用非語意面板角點／排列估計 registration，於訓練標註可核验對應的 subset 量匹配精度、overlap coverage 與殘差；test 全自動處理，不人工建立標註。FoV 沒有 overlap、匹配不確定或畸變過大時保留 unmatched，不强制全數一對一。
- 列為驗收門檻：F1／F2 必須在場景外 EO crack PR-AUC 及固定 FP 的 recall 提升，IR 置換後預測不能崩潰或所有 panel 同步變異常。融合沒有穩定收益就維持單模態；不預設 co-occurrence 一定有用。上述是由 domain shift 與 modality robustness 文獻導出的工程建議。— [Bommes](https://onlinelibrary.wiley.com/doi/full/10.1002/pip.3518)、[ModDrop](https://arxiv.org/abs/1501.00102)

### Gaps

- 異常只有少數場景，5 folds 是否每折都有充分 crack／hotspot 未確認；若不成立，改用重複分組 holdout 並報每折異常場景數，不能默認 5-fold 有效。
- 目前競賽評分的 micro／macro 與類別權重仍未確認；分類 ablation 要同報 class-aware TIoU 與分類指標，避免以大量正常面板掩蓋異常漏檢。
- 本次沒有實測任何 variant 的提升量或 GPU 花費，不能保證上述方法提高 Public／Private。
