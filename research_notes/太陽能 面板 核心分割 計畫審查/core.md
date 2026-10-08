# 面板內縮核心、擴張與四邊形擬合審查

研究日期：2026-10-08。範圍：PLAN.md 的 P2／P3；只查原始論文、作者官方實作與函式庫文件，未執行本機實驗。以下門檻與消融是研究建議，並非已有實測結果。

## 1. DBNet／PSENet 是否支持目前方案？

### Takeaway

內縮核心很適合把相接實例的「計數與分離」轉成語意分割，但「單尺度核心＋非黑聯集＋watershed」是專案自訂組合，不能稱作完整 DBNet。原始方法沒有證明它能還原每片面板的精確內部分界；P2 的必要性很高。

### Cited Findings

- DBNet 作者的標籤程式使用 `d = A × (1 − r²) / L`，預設 `r=0.4`，再以 Pyclipper 做負 offset。短尺寸小於 8 像素或內縮結果為空的實例會被忽略；polygon 先裁到影像範圍。這些是文字任務的預設，並非太陽能板最佳值。[DB 官方標籤程式](https://github.com/MhLiao/DB/blob/master/data/processes/make_seg_detection_data.py)
- DBNet 官方解碼為核心輪廓後 `unclip`，距離是核心自身的 `A_core × unclip_ratio / L_core`；四點輸出再用 `minAreaRect`。官方程式沒有 watershed。[DB 官方解碼程式](https://github.com/MhLiao/DB/blob/master/structure/representers/seg_detector_representer.py)
- PSENet 預測多個尺度的巢狀 mask，從最小核心的 connected components 開始，按尺度逐步 BFS 擴張；相撞像素採先到先得，使用四鄰接。標籤同樣以面積／周長公式內縮。[PSENet 原論文 §3.3–3.4](https://arxiv.org/html/1903.12473v2#S3.SS3)
- 官方 PSENet 實作的 `pse.pyx` 有多尺度 queue、四鄰接與 `min_area` 過濾，而非影像梯度 watershed。[PSENet 官方擴張程式](https://github.com/whai362/PSENet/blob/python3/models/post_processing/pse/pse.pyx)
- 太陽能原始研究 Corley 等人的流程將陣列分割、旋轉面板偵測、異常偵測分開；對緊貼面板選旋轉 Faster R-CNN，並以同一陣列平均方向校正角度。這支持分階段與陣列幾何先驗，但沒有支持目前核心解碼的精度。[原論文 §3](https://arxiv.org/html/2503.02128v1#S3)

### Inferences

- 報告應寫「借用 DBNet／PSENet 的 polygon 內縮標籤，搭配 U-Net 與自訂 marker watershed」，避免把學到 threshold map 的 DBNet、DB unclip、PSENet 多尺度擴張混為一談。
- `r` 不等於保留下來的精確邊長比或面積比。由官方公式推算，正方形邊長 `s` 有 `d=s(1-r²)/4`，內縮後邊長為 `s(1+r²)/2`；`r=0.4` 時為 `0.58s`，面積約 `0.3364A`，不是 `0.16A`。這是幾何推導，非實驗結果。
- 無梯度的 watershed 相當於依擴張距離競爭；核心不是面板完整邊界的充分資訊。相鄰面板尺寸不同、透視不同或其中一片只剩半片時，核心間的距離分界未必等於 GT 分界。非黑背景只能約束整個 union 外緣。
- 論文的 semantic PV IoU 不等同本競賽逐片 TIoU。既有 literature.md 的「Generalized deep learning model...」公開摘要只確認 Mask2Former 的語意分割優勢；未取得全文，尚無法確認其中「PV 專用 polygonization」說法，不宜作為已證實方法依據。[出版商摘要](https://www.sciencedirect.com/science/article/abs/pii/S0038092X24002330)

### Gaps

- 沒有找到已驗證「GT shrunk cores＋非黑 union watershed」在此競賽可達 0.97 的原始來源；這個數字是專案驗收目標。
- 目前沒有直接證據顯示 U-Net 比 YOLO11-seg 更高分；oracle 只能測解碼可行性，不能保證學習核心的實際召回。

## 2. 精確邊界、裁切面板與小面板有哪些陷阱？

### Takeaway

先把 rasterization／擬合誤差與擴張誤差分開。碰邊、小核心、切塊邊界需要獨立診斷，不能只看總 micro 分數，也不能照搬 OCR 的小物件忽略規則。

### Cited Findings

- scikit-image 的 watershed 依地形值排序，平手時依入列時間；`mask` 只限制可標記區域。`watershed_line=True` 會留下 1 像素零標籤線，且相鄰 markers 時可能無法形成完整分界。[官方 watershed 文件](https://scikit-image.org/docs/stable/api/skimage.segmentation.html#skimage.segmentation.watershed)
- OpenCV `minAreaRect` 是最小外接旋轉矩形；`approxPolyDP` 用最大曲線距離控制簡化；`fitLine` 可選 L2、Huber 等距離損失。三者的幾何目標不同，均不直接最大化 TIoU。[OpenCV 形狀函式文件](https://docs.opencv.org/4.x/d3/dc0/group__imgproc__shape.html)

### Inferences

- 在透視視角下，真面板常是一般四邊形，旋轉矩形的直角限制可能製造系統誤差。應將 `minAreaRect` 保留作對照／失敗 fallback，以四條獨立直線交點為主候選；每條邊做 orthogonal TLS／Huber 擬合，避免 `y=ax+b` 的垂直線問題。
- Raster contour 描述的是離散像素；GT polygon 是連續座標。不要先假設一律往外補 0.5 像素：以同一 `fillPoly→contour→fit` 流程測原始 GT，才知道本專案的座標慣例與偏移。除直接 contour 點外，可比較像素單元邊界／half-grid 表示；角點與補償保持 float，最後輸出格式允許時才保留小數。
- 影像碰邊與 tile 碰邊應分開。對真影像碰邊面板，預測的是可見 GT 區域；不能盲目外推完整面板。對人為 tile 裁切，先在原圖建立核心與標籤再裁片，避免每片重新內縮造成不一致；推論以 overlap 與中心有效區／機率融合後，回原圖再做 connected components 與解碼。
- tiny object 的關鍵不是 H100 算力，而是原解析度下核心能否存活與輸出步距。不可直接採用 DBNet 的 `<8px` ignore；需記錄短邊／核心面積分布，再比較全解析度 head 與 1/4-resolution head。若 offset 導致空核心，以較小 offset 保留有效核心；必須報告 fallback 比例，而不是以 GT centroid ID 偷渡理想實例資訊。
- 用 `watershed_line=False` 作主要 baseline，另測 True，因為遺失一整圈像素對小面板比例上更敏感。這是依演算法語意的風險推論，影響大小待遠端實測。

### Gaps

- 目前尚未獨立查看此專案所有原始 polygon 的退化、相互重疊、裁切多邊形點數與亞像素座標統計；不能承諾所有實例都能用四邊形無損重建。
- 512 切塊是否足夠取決於原解析度的小面板尺寸、overlap 與輸出 stride；單靠 patch size 無法定論。

## 3. P2／P3 應如何消融與設門檻？

### Takeaway

先用三層 oracle 分出「量化擬合失真」「核心拓撲失真」「擴張失真」。如果單尺度解碼失敗，優先比較多尺度 expansion 或學到內部邊界，而不是直接堆 TTA／SAM。

### Cited Findings

- PSENet 的多尺度逐步擴張保留中間尺度約束，原論文以此處理相接文字實例；可作單尺度解碼失敗的具體備案。[PSENet 原論文](https://arxiv.org/html/1903.12473v2#S3.SS3)
- scikit-image 提供 gradient/marker watershed 與 random walker；後者依加權圖的擴散機率分派標籤，文件說明通常較慢但適用 noisy boundary／holes。[官方 segmentation 文件](https://scikit-image.org/docs/stable/api/skimage.segmentation.html#skimage.segmentation.random_walker)

### Inferences

所有列出的數字均為建議驗收值與掃描範圍，須以遠端結果決定，不是文獻最佳值。

| 實驗 | 固定內容／對照 | 回答的問題與建議 gate |
|---|---|---|
| A：純擬合上限 | 每片原始 GT polygon → instance raster → contour／四線擬合；不需核心或 watershed | 若連這條也未達定位 TIoU F1 0.97，先修座標／擬合，不能把問題歸給模型 |
| B：可實現的核心 topology | GT polygon offset → **二值 union** → connected components；`r=0.4/0.6/0.8`，全解析度與 1/4 stride raster | 報告漏核心、兩片核心黏合、一片裂成多塊；建議全解析度 seed recall ≥99.5%、合併／碎裂率各 <0.5%，不足就改 shrink 或 head |
| C：真正解碼 oracle | B 的 connected-component labels → 非黑 union 內擴張 → 同一 fitter；不得把 GT instance ID 直接交給解碼 | 比較 flat watershed、negative union distance watershed、image gradient watershed；目標仍 0.97，不能把嚴重差距歸類為訓練問題 |
| D：分層診斷 | EO／IR；touching／isolated；image-border／interior；GT 面積四分位；不改 class／reason | 至少報每層 instance recall、F1_TIoU、平均角點誤差（以循環／逆序最佳匹配）、pairwise contamination；總 micro 達標但 border 或小物件明顯低落，仍保留风险 |
| E：可學性敏感度 | 對核心做小幅平移、侵蝕／膨脹、漏 seed／split seed 的固定擾動；不使用 test 標註 | 若 ±1px 即大幅掉分，P3 應加 boundary／多尺度 head；perturbation 是壓力測試，不能取代真模型 val |

- 建議三條備案按成本排序：① gradient／learned boundary elevation；② PSENet 式 3-scale kernels（例如 `r=0.4,0.7,1.0`）＋逐步 BFS；③ 核心／中心 offset 回歸配合 polygon corner head。前兩者可沿用目前 U-Net，多一至數個輸出 channel；第三者增加訓練與幾何複雜度，應待 oracle 明確指出根因才做。
- 梯度方法可能被面板內部電池格線與 IR hotspot 干擾，所以必須與 flat geometry baseline 比較；不是有梯度就一定好。相同陣列方向正則化可作可選精修，但不能強迫透視四邊形變成矩形。[Corley 等人的陣列方向校正](https://arxiv.org/html/2503.02128v1#S3)
- 選 shrink ratio 用場景分組 train/val；完整 train oracle 可診斷方法上限，但不得將掃完整 train 的最優參數當作 val 泛化結果。小／border 層至少各列樣本量。
- P3 val 的 0.90 gate 應同時報告「全標正常的純定位」和「正確類別的 end-to-end」。否則 abnormal 類別錯配會混入定位方法評估，無法判讀核心是否成功。

### Gaps

- 以上尚未取得遠端實測；現階段結論是「方向可试，先證實解码上限」，不是「模型路线已胜出」。
- 官方 TIoU 整合方式尚未確認；每次研究對照需維持專案現有四種假設輸出，不能把 semantic mIoU 或 IoU50 mAP 拿來替代競賽分數。
