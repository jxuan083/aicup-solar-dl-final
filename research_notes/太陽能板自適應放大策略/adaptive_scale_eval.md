# 太陽能板自適應放大：無標註推論決策與公平評估（查詢日期：2026-10-13）

## 如何在不看標註答案下決定每張圖／每區域的偵測尺度？

### Takeaway
將「是否放大、放哪裡、放大多少」設為只讀取原圖與第一輪低解析推論輸出的 gating policy；不要從驗證／測試圖的 GT 框推導區域或倍率。實務上先用低成本全圖掃描產生候選區，再以密度、候選框尺寸、低分數／高熵與跨尺度不一致等訊號排序，在預先固定的像素或延遲預算內選擇局部高解析 crop。

### Cited Findings
- AutoFocus 是可直接參考的 coarse-to-fine 推論設計：在較粗尺度預測與類別無關的「FocusPixels」，將其包成矩形 FocusChips，只有這些區域進入更細尺度；原論文報告 FocusPixels 可維持高召回且通常只覆蓋整張圖的一小部分。[AutoFocus（ICCV 2019）](https://openaccess.thecvf.com/content_ICCV_2019/papers/Najibi_AutoFocus_Efficient_Multi-Scale_Inference_ICCV_2019_paper.pdf)
- 同一篇 AutoFocus 論文指出，COCO 中小物件雖約占 40% instances，卻只占每圖約 0.3% 面積；這正是「先粗掃、再局部放大」可節省運算的動機，但不代表太陽能板資料具有相同比例，必須在本資料的保留驗證集量測。[AutoFocus（ICCV 2019）](https://openaccess.thecvf.com/content_ICCV_2019/papers/Najibi_AutoFocus_Efficient_Multi-Scale_Inference_ICCV_2019_paper.pdf)
- 空拍偵測的 DMNet 以預測 density map 表示物件分布，將高值像素合併為候選區後裁切，再融合整圖和 crops 的偵測；其 crop 閾值也用來抑制低品質密度圖造成的雜訊視窗。[Density Map Guided Object Detection（CVPRW 2020）](https://openaccess.thecvf.com/content_CVPRW_2020/papers/w11/Li_Density_Map_Guided_Object_Detection_in_Aerial_Images_CVPRW_2020_paper.pdf)
- CDMNet 進一步主張粗粒度 density map 可同時描述分布、聚集物件、量化尺度並減少計算，且以 cluster region 將物件調整到合理尺度；這與高解析太陽能板影像中的非均勻區域很相近。[Coarse-Grained Density Map Guided Detection（ICCVW 2021）](https://openaccess.thecvf.com/content/ICCV2021W/VisDrone/html/Duan_Coarse-Grained_Density_Map_Guided_Object_Detection_in_Aerial_Images_ICCVW_2021_paper.html)
- AdaZoom 以 region 的尺度與分布生成可變形狀、可變焦距的 focus regions，並用不同放大倍率做偵測；它證明「單一全圖倍率」並不是唯一可行的選項，但其 policy reward 由物件分布建構，因而訓練階段需要標註，不能在保留測試集用 GT 選倍率。[AdaZoom](https://arxiv.org/abs/2106.10409)
- 偵測器的輸出可包括類別分布與 box；機率式偵測中的 label entropy、box corner variance 分別可作為類別與定位不確定性訊號。比較結果顯示 Deep Ensemble 在 SSD 與 Faster R-CNN 的兩類不確定性品質皆優於 MC Dropout，但代價是多模型前向推論。[Benchmarking Sampling-based Probabilistic Object Detectors（CVPRW 2019）](https://openaccess.thecvf.com/content_CVPRW_2019/papers/Uncertainty%20and%20Robustness%20in%20Deep%20Visual%20Learning/Miller_Benchmarking_Sampling-based_Probabilistic_Object_Detectors_CVPRW_2019_paper.pdf)
- 偵測 confidence 本身會隨 box 尺寸與位置而失準；多變量校準方法專門把 box 的位置與尺度納入，因此未經校準的 confidence 不應直接當成跨尺度可比較的「漏檢風險」分數。[Multivariate Confidence Calibration（CVPRW 2020）](https://openaccess.thecvf.com/content_CVPRW_2020/html/w20/Kuppers_Multivariate_Confidence_Calibration_for_Object_Detection_CVPRW_2020_paper.html)
- 更根本的限制是 false negative 沒有對應的 detection confidence；CVPR 2023 的校準論文明確將其排除於以 precision 為基礎的 confidence calibration，因為根本沒有輸出分數。[Bridging Precision and Confidence（CVPR 2023）](https://openaccess.thecvf.com/content/CVPR2023/papers/Munir_Bridging_Precision_and_Confidence_A_Train-Time_Loss_for_Calibrating_Object_CVPR_2023_paper.pdf)

### Inferences
- 建議的最小可行 policy：先把全圖縮到基礎尺寸 $s_0$，保留 **NMS 前** top-K candidate（含低於最終顯示門檻但高於極低 proposal 門檻者）。對每個網格／候選區計算 `(a) candidate/proposal density、(b) 預估框邊長接近模型最小有效像素的比例、(c) 類別 entropy、(d) box 定位方差或 ensemble disagreement、(e) 原尺度與 1.25× 快速 preview 的候選一致性`；這些均在推論時可觀測，且沒有存取該圖 GT。密度引導與 coarse-to-fine 的可行性有上述空拍與 AutoFocus 證據；entropy／定位方差的使用須採機率式偵測或 ensemble。[AutoFocus](https://openaccess.thecvf.com/content_ICCV_2019/papers/Najibi_AutoFocus_Efficient_Multi-Scale_Inference_ICCV_2019_paper.pdf) [DMNet](https://openaccess.thecvf.com/content_CVPRW_2020/papers/w11/Li_Density_Map_Guided_Object_Detection_in_Aerial_Images_CVPRW_2020_paper.pdf) [Miller et al.](https://openaccess.thecvf.com/content_CVPRW_2019/papers/Uncertainty%20and%20Robustness%20in%20Deep%20Visual%20Learning/Miller_Benchmarking_Sampling-based_Probabilistic_Object_Detectors_CVPRW_2019_paper.pdf)
- 令 crop 邊長為 $L$、其低解析 preview 中候選物件的中位邊長為 $\hat d$，可在 **train/validation 已鎖定** 的目標輸入像素範圍 $[d_{min},d_{max}]$ 內選倍率 $z=\operatorname{clip}(d_{target}/\hat d,z_{min},z_{max})$。若沒有可靠候選框，就以 density／texture ROI 採固定兩三檔倍率，而不要虛構精確物件大小；此設計只是將 AdaZoom 的「依區域尺度給可變倍率」簡化為可審計規則。[AdaZoom](https://arxiv.org/abs/2106.10409)
- 排程分數不應只用「低 confidence」。可用 `priority = 1[有 proposal] × (density 或 smallness) × (uncertainty 或 cross-scale disagreement)`，並保留一個小比例（如依驗證集調定的 5–10%）給 deterministic coverage tiles／隨機探索 tiles；這是針對無輸出 FN 的防護，而非文獻宣稱的保證。因 box size confidence bias 已被實證，confidence 應先在 validation 做按 box-size／position 的校準，或只當眾多訊號之一。[Box Size Confidence Bias（WACV 2023）](https://openaccess.thecvf.com/content/WACV2023/html/Gilg_The_Box_Size_Confidence_Bias_Harms_Your_Object_Detector_WACV_2023_paper.html) [BPC calibration 的 FN 限制](https://openaccess.thecvf.com/content/CVPR2023/papers/Munir_Bridging_Precision_and_Confidence_A_Train-Time_Loss_for_Calibrating_Object_CVPR_2023_paper.pdf)
- crop 要加 context padding、映射回原座標後與全圖結果一起做 class-aware NMS／WBF；DMNet 的實作也是先分別偵測整圖與 crops、合併 boxes 後 NMS。邊界附近的候選框應保留或和相鄰 crop 重疊，否則裁切可製造 FN／重複框。[DMNet](https://openaccess.thecvf.com/content_CVPRW_2020/papers/w11/Li_Density_Map_Guided_Object_Detection_in_Aerial_Images_CVPRW_2020_paper.pdf) [AutoFocus](https://openaccess.thecvf.com/content_ICCV_2019/papers/Najibi_AutoFocus_Efficient_Multi-Scale_Inference_ICCV_2019_paper.pdf)

### Gaps
- 尚無針對此太陽能板資料的證據，能指定最佳 \(d_{target}\)、grid size、padding、K、倍率集合、density 閾值或 exploration 比例；它們必須僅以訓練／validation split 決定並凍結，不能從 test GT 回推。
- 若目前模型只保留 NMS 後的高分框，將無法建立「弱 proposal／跨尺度不一致」訊號；需確認可否取得 logits、pre-NMS boxes 或另加 lightweight ROI head。

## 計算成本、訊號可靠性與失敗風險該如何處理？

### Takeaway
自適應放大的價值應以「同等預算下的召回／AP 增益」衡量，並同時揭露最壞個案成本；它不是免費的 TTA。最危險的錯誤是把高 confidence 或沒有候選框解讀成「沒有太陽能板」：這只能說模型沒有提出警訊，不能證明未偵測物件不存在。

### Cited Findings
- 傳統全影像金字塔的多尺度測試雖能提升準確率，但 FPN 論文指出其推論時間可約增加四倍；FPN 的 top-down/lateral feature pyramid 以較小額外成本建立多尺度特徵，並非等同於多次把整張影像重跑。[Feature Pyramid Networks（CVPR 2017）](https://arxiv.org/pdf/1612.03144)
- M2Det 的 COCO 報告顯示其 single-scale AP 41.0、multi-scale inference AP 44.2，但其數字來自特定模型、資料與硬體，不能外推成任何太陽能板模型的預期增益。[M2Det](https://arxiv.org/abs/1811.04533)
- AutoFocus 在 COCO 報告與 multi-scale baseline 相同 mAP 下約 2.5× faster；將 pyramid processed pixels 降 5× 時則有約 1% mAP drop。它可作為「full multi-scale」與「selection policy」應同時比較的參考上下界。[AutoFocus（ICCV 2019）](https://openaccess.thecvf.com/content_ICCV_2019/papers/Najibi_AutoFocus_Efficient_Multi-Scale_Inference_ICCV_2019_paper.pdf)
- DMNet 明確指出低品質 density map 在低閾值下會產生散布雜訊，導致不想要的孤立 crop；過小 crop 再 resize 也會模糊，令偵測器表現變差。[DMNet](https://openaccess.thecvf.com/content_CVPRW_2020/papers/w11/Li_Density_Map_Guided_Object_Detection_in_Aerial_Images_CVPRW_2020_paper.pdf)
- 物件偵測 FN 不只來自「沒有 proposal」；錯類別、被預測為 background、以及 NMS 因 confidence 排序不當而壓掉正確 box，都可能造成 FN。[Why Object Detectors Fail（CVPRW 2022）](https://openaccess.thecvf.com/content/CVPR2022W/VDU/papers/Miller_Why_Object_Detectors_Fail_Investigating_the_Influence_of_the_Dataset_CVPRW_2022_paper.pdf)
- 模型 confidence 對 object size／position 有條件偏差，且該偏差會損害偵測效能；因此即使候選框 confidence 高，也不宜用作「該區沒有漏檢物」的負向證據。[Box Size Confidence Bias（WACV 2023）](https://openaccess.thecvf.com/content/WACV2023/html/Gilg_The_Box_Size_Confidence_Bias_Harms_Your_Object_Detector_WACV_2023_paper.html)

### Inferences
- 每張圖的理想 cost ledger 應記錄：`base full-image pixels/FLOPs + Σ crop pixels/FLOPs + selector/head cost + merge cost`，另外報 GPU latency 的 mean、p50、p95、p99、最大值與 peak VRAM。單報平均 FPS 會掩蓋高密度影像觸發大量 crop 的尾端延遲；這是由 AutoFocus／DMNet 都以減少細尺度處理區域作為效率來源所推得的必要量測。[AutoFocus](https://openaccess.thecvf.com/content_ICCV_2019/papers/Najibi_AutoFocus_Efficient_Multi-Scale_Inference_ICCV_2019_paper.pdf) [DMNet](https://openaccess.thecvf.com/content_CVPRW_2020/papers/w11/Li_Density_Map_Guided_Object_Detection_in_Aerial_Images_CVPRW_2020_paper.pdf)
- 對每張圖設硬上限 `max_crops`、`max_upsampled_pixels` 或 `max_ms`；超限時依固定 priority、固定 tie-break 規則截斷並記錄被截斷量。如此才能把主張界定為固定資源下的選擇，而不是讓自適應方法在困難圖多花任意算力。
- 以 detector ensemble 或 MC dropout 算不確定性會增加前向次數；若資源緊，先試單模型的 pre-NMS entropy、candidate density、跨「基礎尺度 vs 一個 cheap preview」不一致，並在 validation 驗證這些訊號能否預測「加 crop 後的增益」。Deep Ensemble 優於 MC Dropout 是品質觀察，不是保證其成本／效益在本專案最好。[Miller et al.](https://openaccess.thecvf.com/content_CVPRW_2019/papers/Uncertainty%20and%20Robustness%20in%20Deep%20Visual%20Learning/Miller_Benchmarking_Sampling-based_Probabilistic_Object_Detectors_CVPRW_2019_paper.pdf)
- 可在 validation 以 oracle 分析量化訊號的上限：固定產生所有候選 tiles，事後用 GT 計算「哪個 tile 若放大最能補回 FN」，再與 label-free priority 的 top-B overlap／regret 比較。這個 oracle **只能用於診斷 selector 的可達上限，絕不能部署或用來調 test policy**；最終 test 僅執行已凍結的 label-free policy。

### Gaps
- 文獻提供的速度數字基於 COCO、Titan X Pascal 或各自系統設定，不能替代本機 GPU、batch=1、影像解析度與 I/O 下的端到端 profiling。[AutoFocus（ICCV 2019）](https://openaccess.thecvf.com/content_ICCV_2019/papers/Najibi_AutoFocus_Efficient_Multi-Scale_Inference_ICCV_2019_paper.pdf)
- 沒有任何 confidence 校準方法能從「完全沒有 detection」直接產生可靠的 FN confidence；需以 coverage tiles、獨立 proposal/density head，或人工複核高風險場景來補洞。[Bridging Precision and Confidence（CVPR 2023）](https://openaccess.thecvf.com/content/CVPR2023/papers/Munir_Bridging_Precision_and_Confidence_A_Train-Time_Loss_for_Calibrating_Object_CVPR_2023_paper.pdf)

## 如何公平驗證自適應縮放，避免以標註或算力取得不公平優勢？

### Takeaway
評估單位必須是從未參與模型、校準或 policy 選擇的影像／場址群組；在同一批 locked test images、同一 detector checkpoint、同一後處理與明確相等的算力預算下，比較固定尺度、全多尺度與自適應策略。報告整體與小目標的 AP/AR、漏檢和成本分布，才能判斷選擇器真的把有限算力導向有用區域。

### Cited Findings
- COCO 官方 detection evaluation 使用 AP@[IoU=.50:.05:.95] 作主指標，並分別回報 small／medium／large AP，以及不同 max detections 下的 AR；其 test annotation 隱藏於 evaluation server，但使用相同 evaluation code，說明保持同一 evaluator 對公平比較的重要性。[COCO Detection Evaluation](https://cocodataset.org/dataset/detection-eval.htm)
- COCO 的 small 定義是物件面積小於 \(32^2\) pixels、medium 為 \(32^2\) 至 \(96^2\)、large 大於 \(96^2\)。太陽能板資料可沿用這些切點作可比較補充，也應依實際任務另報以原圖 pixel 面積或物理尺寸定義的 bins，避免 COCO cutoffs 與感測器解析度不匹配。[COCO Detection Evaluation](https://cocodataset.org/dataset/detection-eval.htm)
- AutoFocus 將自己與「完整 multi-scale baseline」比較，並同時報 mAP 與 images/sec／processed pixels；這種 accuracy + resource 的配對是選擇式多尺度推論較公平的基準。[AutoFocus（ICCV 2019）](https://openaccess.thecvf.com/content_ICCV_2019/papers/Najibi_AutoFocus_Efficient_Multi-Scale_Inference_ICCV_2019_paper.pdf)
- 空拍 density-crop 方法會把 crop detection 與原圖 detection 合併再 NMS；因此比較不同 cropping policy 時，融合與 NMS 必須固定，否則增益可能來自後處理而非尺度選擇。[DMNet](https://openaccess.thecvf.com/content_CVPRW_2020/papers/w11/Li_Density_Map_Guided_Object_Detection_in_Aerial_Images_CVPRW_2020_paper.pdf)

### Inferences
- **切分：**先以資料來源群組切分（同一屋頂／場址、同一航次或連續影片切勿跨 split），再在 train groups 訓練 detector 與 selector；用 validation groups 選所有 hyperparameters（倍率集合、$d_{target}$、門檻、B、padding、NMS、confidence calibration），並把 config/checkpoint/seed 凍結一次後才碰 test groups。若資料量有限，採 group-aware K-fold nested CV：內層選 policy，外層只給最終估計；這能避免近乎重複的鄰近影像洩漏造成假性增益。
- **配對比較：**test 每張影像都跑所有方法，使用相同 checkpoint、相同前處理與坐標變換、同一 post-processing、同一 confidence threshold，並把預測映回原圖後只呼叫一次相同 COCO evaluator。方法至少含：(1) 單一基礎全圖、(2) 固定網格 tiles，(3) full multi-scale／密集多尺度（accuracy 上界），(4) random 或 uniform-budget crops（檢驗是否只是多花算力），(5) 所提 label-free adaptive policy。COCO 同時提供 AP/AR 與 size breakdown，適合承載這組主比較。[COCO Evaluation](https://cocodataset.org/dataset/detection-eval.htm)
- **等預算而非只等方法名稱：**把 adaptive 的 `total processed pixels`、max crops、最大倍率、batch、GPU、warm-up、precision mode、I/O 設定固定或列出。固定網格與 random baseline 要配到同樣的平均（最好也報同樣上限）upscaled pixels；另保留 full multi-scale 作「成本不受限」上界。FPN 已指出完整 image pyramid 的時間可大幅提高，故只比 AP 會把運算換來的提升誤稱為 selection 提升。[FPN](https://arxiv.org/pdf/1612.03144) [AutoFocus](https://openaccess.thecvf.com/content_ICCV_2019/papers/Najibi_AutoFocus_Efficient_Multi-Scale_Inference_ICCV_2019_paper.pdf)
- **報告指標：**主表報整體 AP@[.50:.95]、AP50、AP75、AR@固定 maxDets、每類別 AP、small/medium/large AP 與 AR；另依本資料自訂「小板」bins 報 **recall/false-negative rate**。每法加 mean/p50/p95 latency、平均／p95 processed pixels、crops/image、VRAM。COCO 的 size AP/AR 定義能讓尺度收益可被檢查，而總 AP 單獨可能掩蓋小目標改善是否以中大目標退步換來。[COCO Evaluation](https://cocodataset.org/dataset/detection-eval.htm)
- **不確定性訊號的驗證：**在 validation，而非 test，將區域依 priority 分成 deciles；事後以 GT 計算每 decile 的「baseline FN 率」與「加放大後的 recall gain」，畫 reliability／gain curve，並計算高 priority top-B 的 lift 相對 random。若高 priority 不富集 FN 或 gain，表示它不是有效 crop selector，即使最終 AP 偶有上升。由於 FN 沒有 confidence，這個檢驗應以 GT 的事後分析做評估，不能把 GT 注入推論規則。[BPC calibration 的 FN 限制](https://openaccess.thecvf.com/content/CVPR2023/papers/Munir_Bridging_Precision_and_Confidence_A_Train-Time_Loss_for_Calibrating_Object_CVPR_2023_paper.pdf)
- **不確定性與統計：**回報每張圖的 paired AP/recall contribution 或以 group 為 resampling unit 的 bootstrap 95% CI，並列出各 test group 結果與失敗案例。這是對資料群組相關性與場址 domain shift 的審計設計；CI 寬或只在單一場址變好時，結論應限縮為探索性而非泛化主張。

### Gaps
- 本研究未找到太陽能板專用公開 benchmark／協議能規定這個任務的 scale bins、算力預算或 group key；專案必須在實驗前把這些定義寫入 evaluation manifest，並公布 seed、policy config、每圖成本紀錄與所有 test 預測。
- 若 test 標註量太少，AP/AR 對少數難圖可能高度不穩定；應保留圖層級或場址群組的 raw 結果和 bootstrap CI，而不以單一 mAP 宣告勝負。
