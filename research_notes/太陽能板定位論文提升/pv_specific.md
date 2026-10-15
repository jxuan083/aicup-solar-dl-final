# 太陽能板／PV 特定的定位與幾何先驗證據（2026-10-15）

## 哪些定位或驗證元件有直接的 PV 論文證據？

### Takeaway
最直接、且與密集 IR 單片面板定位同域的證據，是「先做每片面板的 instance mask，再把瑕疵搜尋限制在該 mask」與「用 mask 是否接近四邊形做相對幾何品質檢查」。這支持把現有 full-frame + 128px tiles 的候選結果加上**相對四邊形一致性 gate**；它不支持以 train 集的固定寬高／長寬比硬刪候選。

### Cited Findings
- Bommes 等人在 UAV 熱 IR 影片中以 Mask R-CNN 對每片 PV module 輸出獨立的 axis-aligned box 與 binary mask；其訓練資料為 4 個電站的 862 張影格、26,612 片模組，且只標註完整可見的模組。[Bommes et al., 2021](https://onlinelibrary.wiley.com/doi/full/10.1002/pip.3448)
- 同一研究在其 held-out validation 得到 AP 90.01%、平均 IoU 門檻 F1 90.51%；作者因此沒有再做 segmentation 後處理。這是已經有強 mask 模型時「先學出 instance，再做下游任務」有效的同域證據，不是可直接套用的分數基準。[Bommes et al., 2021](https://onlinelibrary.wiley.com/doi/full/10.1002/pip.3448)
- Bommes 等人為了從斜視 IR 影格抽取單片模組，會對每個 predicted mask 擬合最小周長四邊形、用 homography 拉正成矩形；若 mask 與該四邊形的 IoU 小於 0.9，就視為可能錯誤並濾掉。這是**尺度不變的矩形一致性檢查**，與目前絕對 shape gate 失效的情況不同。[Bommes et al., 2021](https://onlinelibrary.wiley.com/doi/full/10.1002/pip.3448)
- 同一團隊的下游流程明確將面板 segmentation mask 作為 anomaly detector 的 search window；作者指出此兩階段做法能縮小搜尋區域並降低 thermal anomaly 的 false positives。[Muller et al., 2022](https://pmc.ncbi.nlm.nih.gov/articles/PMC8838495/)
- 在 thermal-UAV 面板偵測中，Vega Díaz 等人將 14-bit TIF 經 sigmoid normalization 轉成 8-bit 三通道輸入，通道分別保留原圖、bilateral-filter 版本與 gamma-corrected 版本，並以 Mask R-CNN 偵測單一 solar-panel 類別。這是 thermal 對比／邊界強化再進 learned instance segmentation 的直接 PV 證據。[Vega Díaz et al., 2020](https://www.mdpi.com/1424-8220/20/21/6219)
- 另一個 PV thermal 流程先用 module/background segmentation，再在 module 內做 adaptive local intensity analysis；其研究也明說 module frame 較冷，故計算內部參考溫度時排除外圈 grid cells。這直接支持瑕疵的特徵與決策應在「已定位面板的內部」計算，而非把全圖色溫門檻混在一起。[Tsoumas et al., 2026](https://www.mdpi.com/2673-9941/6/4/49)

### Inferences
- 可做的低成本 ablation 是：由現有模型產生面板 mask／輪廓（若輸出格式支援），對每個候選計算 `IoU(mask, fitted_quadrilateral)`，只掃這個相對門檻；與 baseline 配對回報 TP、FP、FN、image-macro TIoU。這比重新使用固定尺寸篩選更接近同域做法。
- 若目前只保有 axis-aligned boxes，四邊形 IoU gate 不能可靠地由 box 反推；應先比較「直接換 instance-segmentation 模型」和「由影像邊緣在 box 內擬合四邊形」的成本，後者在熱像低對比時風險較高。
- 瑕疵模型應把面板定位輸出當 ROI／遮罩，並在面板內用相對於本片或鄰近面板的溫度／紋理差異判斷；這是一個可獨立於 box-score 的第二層實驗。

### Gaps
- 找到的同域研究沒有在「只有 box 標註、密集小面板、單張獨立影像」設定下，報告 quadrilateral gate 對 recall、precision 與 TIoU 的消融結果。
- 原始競賽標註是否提供可訓練 instance masks／polygons 尚未由論文回答；這決定能否直接使用相對四邊形 gate。

## 這些方法依賴哪些資料或拍攝條件？

### Takeaway
幾何先驗不是無條件可泛化：同域 IR 證據顯示，方向、可見性、面板型式、視角與反射會改變結果。訓練／驗證切分必須按 scene、電站或拍攝群組做，且要含高密度與不同尺度影像，否則不應把單一 validation 的 gate 提升視為泛化改善。

### Cited Findings
- Bommes 等人跨電站測試發現：把 portrait 面板訓練用資料拿掉、而測試 plant C 的 landscape 面板時，若沒有隨機 ±90° rotation augmentation，AP 會降低 2.1% 到 43.7%。這直接說明 orientation／layout shift 是 PV module segmentation 的主風險。[Bommes et al., 2021](https://onlinelibrary.wiley.com/doi/full/10.1002/pip.3448)
- 該研究的高分 training split 是在 4 個電站內取 60 張 validation frames；將工具套到 7 個電站後，整體只抽到 87.8% 模組，且個別電站的抽取率從 60.3% 到 100%。因此同一研究內的 validation AP 與跨場景 operational recall 不可混為一談。[Bommes et al., 2021](https://onlinelibrary.wiley.com/doi/full/10.1002/pip.3448)
- Bommes 等人的 sun-reflection filter 假定同一模組在連續影片中有多張 patch，利用最大溫度與其座標對時間的偏離偵測反射；該假定不成立於單張互不相連的競賽影像。[Bommes et al., 2021](https://onlinelibrary.wiley.com/doi/full/10.1002/pip.3448)
- 以 structure-from-motion 擴充的同團隊流程可處理 nadiral／non-nadiral videos，且可有多排入鏡；但仍指定晴空、日照大於 700 W/m²，並使用 16-bit 轉 Celsius、每張 min-max normalization 和 histogram equalization。這些是其 IR 成功條件，不能假定彩色偽色 PNG 或未知相機設定能複製。[Bommes et al., 2022](https://onlinelibrary.wiley.com/doi/abs/10.1002/pip.3564)
- Deitsch 等人的 PV cell-grid 方法在 EL 影像中靠 busbar／cell border 的 ridge，聯合估計 coherent grid 與 lens distortion，再 rectification；作者明確指出學習式方法需要與測試資料具統計代表性的標註資料。這說明規律 grid 先驗成立時可以強化幾何，但其直接資料模態是高解析 EL、非低解析 aerial IR。[Deitsch et al., 2021](https://publications.rwth-aachen.de/record/821062/files/821062.pdf)

### Inferences
- 目前的 73/27 或其他 hold-out 切分應先檢查同一航線、同一原始大圖或相鄰影像是否跨 train/validation；若有，改成 scene-group split 才能測 gate 是否真的移植到新場景。
- 以尺度、密度、朝向、裁切比例和可見的面板數分層，至少保留一組未參與 gate 選擇的 confirmation scenes；現有 unseen set 沒有 dense images 時，不能驗證密集切片策略。
- 對於只有單張的資料，不採用「跨幀 tracking、時間 median、反射濾除」這類影片專屬元件；可保留的是逐張 mask–quadrilateral 一致性與逐張 ROI 內的瑕疵分析。

### Gaps
- 本次檢索沒有找到與本競賽相同解析度、偽色風格、單張密集 IR 資料的公開 benchmark，因而無法把任何論文閾值或 reported AP 直接當作本資料預期分數。
- 若沒有原始 radiometric 16-bit temperatures，論文中的絕對／相對溫度處理只能轉成像素值或局部 rank 特徵，仍需以 held-out scenes 實測。

## 哪些方向值得做、但尚未被目前資料直接證明？

### Takeaway
最值得先測的是「模型候選 → mask/四邊形相對一致性驗證 → 固定 128px tiles 補漏」；不該直接採用的，是以全局密度動態分配 tile、直接移植 EL cell-grid Hough、或只靠 SAM／語意 segmentation。這些方向各有 PV 鄰近證據，但尚沒有針對本資料的密集 IR instance-TIoU 證據。

### Cited Findings
- PVSAM 在多來源高解析 remote-sensing 影像中以 multi-scale prompt 強化不同尺度的 PV，並以 edge-pyramid prompt 強化多層邊界；其任務是 PV detection/semantic segmentation，來源不是 thermal IR 密集單片實例標註。[Liu et al., 2026](https://www.sciencedirect.com/science/article/pii/S0306261925018677)
- Solar-Mamba 報告以 grid-aware scanning、shape-aware branch 和 region/edge 混合 loss 處理 remote-sensing PV segmentation 的邊界與規律幾何；但它是 2026 年的 semantic PV segmentation 工作，尚不是本任務的 IR instance-localization 驗證。[Wu et al., 2026](https://www.sciencedirect.com/science/article/abs/pii/S0306261926009499)
- Sovetkin 與 Steland 對 EL 面板提出 specialized Hough transform 和 CUSUM，能在背景干擾、rotation、perspective distortion 下抽取 cell grid；方法利用的是清楚的 cell-level 週期線條與單片 module 圖像。[Sovetkin & Steland, 2019](https://doi.org/10.3233/ICA-180588)
- Li 等人以監督式 regression 預測相機角度再校正 outdoor PV module 的 perspective distortion，報告優於其比較方法；其輸入是「已經單片化」的 outdoor PV module images，並非先在密集整張 IR 圖中分開每片。[Li et al., 2024](https://www.sciencedirect.com/science/article/abs/pii/S0927024824004197)
- 近期 PV defect work 將 module 的規則 grid 視為 prior，利用水平方向、垂直方向和局部 grid consistency 強化微小瑕疵；其問題是單片 module defect detection，不是全圖 panel localization。[Zhang et al., 2026](https://www.mdpi.com/2079-9292/15/20/4657)

### Inferences
- **優先 A：相對四邊形驗證層。** 先保持全圖候選與 128px full coverage 不變；只在候選層新增相對 mask/quad 一致性，做 threshold sweep 與 per-scene paired bootstrap。它能驗證「驗證層是否減 FP 而沒犧牲太多 FN」，不用先重訓。
- **優先 B：small-object retraining ablation。** 若有可用 masks，將 128px 或 256px overlapping tiles 納入訓練、同時保留整圖，並按 scene split 比較 `full-only`、`tiles-only`、`full+tiles`。這條與多尺度 PV evidence 方向一致，但 tile size、overlap 與推論融合目前仍屬本資料待驗證。
- **優先 C：以定位 ROI 分開訓練瑕疵。** 對每片拉正後的 ROI 做 crack/hotspot，而不是在全圖搜尋；之後才能判斷定位的 0.732 proxy 能如何轉成官方三個 TIoU 分項。
- **暫緩：直接上 Hough/cell-grid 或 SAM。** EL 的 cell lines、已切出的單片與 aerial IR 整圖差距很大；SAM/PVSAM 與 Solar-Mamba 的邊界多尺度概念可做模型設計參考，但目前沒有證據能取代有標註微調的 instance model。
- **暫緩：全局密度驅動的 tile allocation。** 檢索到的 PV 論文支持多尺度特徵，沒有直接證據支持在固定總 tile budget 下，先靠全局模型決定哪裡加密切片；它應視為一般電腦視覺假說，以固定 full-coverage tiles 為基準另做 ablation。

### Gaps
- 沒有找到公開 PV-IR instance study 同時消融「full frame、固定重疊 tile、候選導向 tile、幾何 gate」四個元件；現有方法的最佳組合不能由文獻直接決定。
- 目前沒有證據證明 local low-confidence neighborhood filter 會跨 scene 有效；它必須保留為 train-calibrated candidate，直到經密集未見場景 confirmation。
