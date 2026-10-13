# 太陽能板缺陷檢測的主動式放大（active zoom）策略

研究日期：2026-10-13

## 結論先行

「整張先看、再放大可疑區」是已有研究支持的 coarse-to-fine inference 範式：先以低解析、低成本模型找出**可能因解析度不足而漏檢或誤判**的區域，再只對原始高解析影像中的少數 crop 執行細檢。最貼近此專案的是 AutoFocus 的 FocusPixel/FocusChip 思路；若要把「放大後預期能增加多少正確率」也納入決策，Dynamic Zoom-in Network 的 accuracy-gain map 是更完整的參考。

重點釐清：這些方法在**推論**時都只讀取影像、粗模型的 feature / objectness / class score、以及已選過的區域；不會讀取 GT。GT 只可用於離線訓練 FocusPixel、zoom indicator 或 reward，並用於驗證集衡量「選區是否覆蓋真缺陷」。若資料量不足，也能先以純推論可觀測訊號做規則式 selector，不需另訓練選區網路。

## 相關原始研究

| 方法 | 測試時如何決定下一個區域（不使用 GT） | 與專案的關係 | 重要限制 |
|---|---|---|---|
| [AutoFocus（ICCV 2019）](https://arxiv.org/abs/1812.01600) | 粗尺度網路輸出 class-agnostic **FocusPixels** 機率圖；將高分像素合併、擴張為矩形 **FocusChips**，只對 chip 跑下一個更細尺度。 | 最直接的「全圖低解析 → 高解析 crop」藍圖。可將 FocusPixel 改為「小缺陷／可疑紋理」熱圖。 | FocusPixel 分支需以框標註離線訓練；粗層完全沒活化的缺陷不會被放大。 |
| [Dynamic Zoom-in Network（CVPR 2018）](https://arxiv.org/abs/1711.05187) | R-net 由粗偵測結果預測每個位置的 **accuracy gain (AG) map**；Q-net 連續選擇預期收益高且成本低的 zoom region，並把已選區從 state 扣除。 | 適合固定推論預算，例如每張最多放大 3 個區或最多處理原圖 25% 面積。可把「收益」定義成缺陷可辨識性改善，而非只看 objectness。 | 訓練 reward 用 GT 比較 coarse/fine detector 正確度；原論文是行人／大圖，需在太陽能板資料重新訓練及校正成本權重。 |
| [AZ-Net：Adaptive Object Detection Using Adjacency and Zoom Prediction（CVPR 2016）](https://arxiv.org/abs/1512.07711) | 從整張圖開始，對當前 region 的 CNN features 輸出 **zoom indicator**；高分才遞迴切分，同時輸出附近物件的 adjacency boxes。 | 很適合「先定位到面板／串列，再切到可能有裂紋、熱斑的子區」的樹狀搜尋。 | 原始實作依賴舊 Caffe；遞迴切分容易累積漏召回，且對狹長或非方形缺陷要調整 region aspect ratio。 |
| [Active Object Localization with Deep RL（ICCV 2015）](https://arxiv.org/abs/1511.06015) | agent 從目前 bounding box 的 CNN feature 與 action history 選擇平移、縮放、改變比例或觸發 detection 的 action。作者報告單一 instance 僅分析 11–25 個 region。 | 可視為「按步把視窗移到異常處」的概念驗證，適用於單一目標的精細定位。 | 對多個、稀疏、未知類型的缺陷不如一次產生多個 chips 實用；RL 的 reward 設計與訓練不穩定性增加專案風險。 |
| [ClusDet（ICCV 2019）](https://arxiv.org/abs/1904.08008) | CPNet 從輸入預測 object-cluster regions，ScaleNet 估尺度，將 scale-normalized cluster crop 交給細 detector。 | 對無人機／遠距離拍攝的大片太陽能場很相關：小目標稀疏且空間分布不均時，用群集區取代 uniform tiles。 | 假設目標有群集先驗；孤立單一裂紋未必受益。CPNet 仍須以標註訓練。 |
| [QueryDet（CVPR 2022）](https://arxiv.org/abs/2103.09136) | 先在低解析 FPN feature 預測小目標粗位置，再只在對應位置稀疏計算高解析 feature／detection head。 | 若可改 detector 本體，這是避免反覆 crop + 模型前向傳播的 feature-level 版本；論文在 COCO 報告高解析推論平均 3.0× 加速，VisDrone 2.3×。 | 不是原圖 crop；須改 FPN detector 與稀疏卷積流程，不適合先快速驗證產品想法。 |

### 原論文可直接支持的機制

- **AutoFocus**：作者將小物件所在 feature-map cell 標為 FocusPixel；測試時由預測的高分 FocusPixels 產生緊湊 FocusChips，細尺度 detector 僅處理這些 chip。論文報告相對其 multi-scale baseline 同等 mAP 時約 **2.5×** 更快；若容許 1% mAP 落差，影像金字塔處理像素可降 **5×**。[論文 PDF](https://openaccess.thecvf.com/content_ICCV_2019/papers/Najibi_AutoFocus_Efficient_Multi-Scale_Inference_ICCV_2019_paper.pdf)；[作者實作（SNIPER/AutoFocus）](https://github.com/mahyarnajibi/SNIPER)。
- **Dynamic Zoom-in Network**：AG map 的每個像素表示「把該像素納入高解析 zoom region，預期可增加多少偵測正確度」；Q-net 的 state 同時含尚未分析區的預測 gain 與既有選區歷史，以避免重複放大。原文在高解析 YFCC100M 行人集報告約 70% 像素量與超過 50% 偵測時間的減少。[CVPR 開放版 PDF](https://openaccess.thecvf.com/content_cvpr_2018/papers/Gao_Dynamic_Zoom-In_Network_CVPR_2018_paper.pdf)。
- **AZ-Net**：每個 anchor region 的 zoom indicator 決定是否繼續切分；該決定來自該 region 特徵，故測試時的 anchors 隨影像內容改變。論文主張平均使用比固定 anchor 方法少兩個數量級的 anchors，仍與當時 Faster R-CNN 精度相近。[CVPR 開放版 PDF](https://openaccess.thecvf.com/content_cvpr_2016/papers/Lu_Adaptive_Object_Detection_CVPR_2016_paper.pdf)；[作者程式庫](https://github.com/luyongxi/az-net)。
- **ClusDet**：針對 aerial image 的小而稀疏、非均勻目標，CPNet 先提 cluster crop，ScaleNet 再估合適尺度，最後才偵測；其資料域（VisDrone、UAVDT、DOTA）與航拍太陽能場的空間問題較接近一般 COCO。[ICCV 開放版 PDF](https://openaccess.thecvf.com/content_ICCV_2019/papers/Yang_Clustered_Object_Detection_in_Aerial_Images_ICCV_2019_paper.pdf)。

## 可落地的推論策略：只用影像與模型輸出選區

以下是第一版建議。它不需要在推論時讀任何 GT，也不必先做 RL；所有門檻在 validation set 固定後再套用到 test / production。

```text
原始高解析影像 I
  1. 整張縮小為 I_coarse，跑便宜的 detector / segmenter 一次。
  2. 從粗輸出建候選區 C：
       a. 小尺寸、但 objectness 或 anomaly score 高的 box；
       b. 分數介於 low / high threshold 的「看起來像、但不確定」box；
       c. 若有 segmentation / attention / RPN objectness map，取高分連通區；
       d. 將相鄰 boxes / hot spots 做 clustering，避免每一個 box 各跑一次。
  3. 每個 C 映回原圖，加 padding 後裁 I（不是把 I_coarse 插值放大）。
  4. 依 value-per-cost 排序，在面積／張數預算內選 top-K crops；對每 crop 跑 fine detector。
  5. 將 coarse + fine boxes 映回原圖座標，以 class-aware NMS 或 WBF 合併；保留來源與尺度供除錯。
```

一個不依賴 GT 的候選區分數可寫為：

\[
S(C)=\max_{b\in C}[\alpha\,o_b+\beta\,u_b+\gamma\,q_b]
       -\lambda\frac{\operatorname{area}(C)}{\operatorname{area}(I)}
       -\eta\,\operatorname{overlap}(C,\mathcal{Z}).
\]

- \(o_b\)：粗模型的 objectness / anomaly probability；\(u_b\)：不確定性；\(q_b\)：小目標優先項（例如原圖映回後預估邊長小於 fine detector 的舒適尺度時升分）；\(\mathcal{Z}\)：已選 zoom regions。
- 若 detector 只輸出最大類別信心，\(u_b\) 可先用 `1 - max_class_prob` 或「介於 \(\tau_{low}\) 與 \(\tau_{high}\) 的可疑分數」；若取得完整 class distribution，則用 entropy。也可用 test-time augmentation / MC dropout 的 boxes 不一致度，但會增加粗階段成本。
- 合併相近候選區後，以 `S(C) / area(C)` 排序通常比只排 `S(C)` 更適合有推論像素預算的情境。當最高值不再為正、已選 K 個區、或累積 crop 面積達預算時停止。

### 太陽能板專案的具體對應

| 專案元件 | coarse-to-fine 對應 | 第一版選擇 |
|---|---|---|
| 全圖先看 | peripheral / coarse detector；輸出面板、串列、可疑缺陷 boxes 或 anomaly heatmap。 | 固定較短邊輸入、保留原圖座標與縮放比例。 |
| 判定「值得放大」 | AutoFocus 的 FocusPixel 或 Dynamic Zoom 的 AG map 的簡化版。 | 以 small/high-objectness、uncertain、heatmap hotspot 三類訊號的聯集，調低門檻以優先 recall。 |
| 放大 | 在**原始影像**裁 crop，再 resize 到 fine detector 的輸入。 | crop 對每一側加 context padding；對面板邊緣以 reflect/constant padding，避免截斷缺陷。 |
| 細檢 | higher-resolution detector / defect classifier / segmentation。 | fine 模型可與 coarse 權重相同但輸入較大；若資料足夠，專門以 crop 訓練通常更合理。 |
| 結果整合 | AutoFocus 的 focus stacking。 | 將所有 fine output 逆映射到原圖，class-aware NMS/WBF；不能因 fine crop 未檢出就直接刪掉可信的 coarse 大目標。 |

對於「面板本身清楚、缺陷很小」的任務，選區器不應只問「此處是否有已被辨識的缺陷」，而應問「此處是否含有**疑似異常、卻因目前解析度不能可靠判斷**的訊號」。因此，coarse detector 的中度分數、pixel anomaly map、紋理／邊緣異常與標準面板格線的偏離，通常都應能觸發 crop；這是比只取 high-confidence detection 更安全的設定。

## 訓練、驗證與失敗模式

### GT 的正確使用邊界

1. **推論階段**：只可用輸入影像、模型 logits / probabilities / feature maps、已選區及計算預算。GT 不存在也不應作為條件。
2. **離線訓練**：可用 defect / object boxes 把「哪些 coarse cell 應被放大」做成 selector 標籤；這正是 AutoFocus、AZ-Net、ClusDet 的做法。Dynamic Zoom 的 gain reward 也以 GT 評估 fine 相對 coarse 的改善。
3. **validation**：以 GT 計算 selector 的 *region recall@budget*，即「真缺陷中心或足夠 IoU 被任一 selected crop 覆蓋的比例」。先達到接近全圖 tiled inference 的 recall，再比較 speed；只報最終 mAP 會掩蓋 selector 漏掉的缺陷。

### 必須量測的消融與指標

| 問題 | 指標 / 對照 |
|---|---|
| selector 是否在省算力前先保住缺陷？ | region recall@K、region recall@面積預算、最小缺陷尺寸分桶的 recall。 |
| 精度是否真的改善？ | fine-only、coarse-only、coarse+fixed tiles、coarse+active zoom 的 AP / defect recall / F1。 |
| 效率是否成立？ | 每張 fine crops 數、累積 crop area / 原圖 area、實際 end-to-end latency、峰值 GPU memory。不要只報 detector FLOPs。 |
| 不確定性門檻可否泛化？ | 依拍攝高度、光照、反射、污漬、面板型號分層報告 precision/recall，並檢查 score calibration。 |
| 邊界與重複框？ | crop boundary 缺陷的 recall，與 merge 前後 duplicate / false-positive 數。 |

### 主要限制與保護措施

- **不可逆的 coarse false negative**：粗階段未產生任何候選，細階段永遠看不到該處。選區門檻要為高 recall 而設；對每 N 張做 full-tile audit，或保留少量覆蓋全圖的探索 tile，量測漏檢風險。
- **裁原圖才能增加有效解析度**：把已縮小影像再插值放大不會產生新的感測資訊；必須從原始未縮小影像裁切。若原圖本來就低於缺陷可辨識的 Nyquist 尺度，任何 zoom selector 都無法補回細節。
- **crop 會失去上下文並截斷目標**：必須加 padding／overlap，並在原圖座標做合併。均勻切片雖較浪費，卻是 selector 失敗時的可靠 baseline；可用 [SAHI 論文](https://arxiv.org/abs/2202.06934) 作固定 slicing 基線與工程實作參考。
- **資料域轉移**：反光、陰影、積灰、熱斑與微裂紋可能在粗圖都呈現相似紋理；selector 的分數會失校。不要以未校正的 confidence 作唯一放大門檻。
- **RL 並非第一選**：Dynamic Zoom 與 active localization 證明 sequential selection 可行，但 selector 漏召回、reward 設計和訓練成本都更高。先以可解釋的 top-K region score 建立 fixed-tile 對照，確認「可疑區確實稀疏」後，才值得學 AG map / Q policy。

## 建議的實驗順序

1. 建立原圖等面積／有 overlap 的 fixed-tile inference，作 recall 和速度上界基線。
2. 做同一 coarse + fine 模型的 active selector：先只用 coarse boxes（small + uncertain），top-K = 1、3、5 與 10/20/40% 面積預算。
3. 加入 anomaly / segmentation heatmap 連通區；比較每一項對 region recall@budget 的邊際貢獻。
4. 若規則 selector 在低面積預算仍漏掉過多缺陷，再訓練 FocusPixel/zoom-indicator head；其訓練標籤直接由既有 defect boxes 依 coarse scale rasterize。
5. 只有在需逐次挑選、區域高度重疊、且 latency 預算很緊時，再評估 Dynamic Zoom 的 AG-map + sequential policy。

## 來源與參考資料

1. Najibi, Singh, Davis, [*AutoFocus: Efficient Multi-Scale Inference*](https://arxiv.org/abs/1812.01600), ICCV 2019；[CVF PDF](https://openaccess.thecvf.com/content_ICCV_2019/papers/Najibi_AutoFocus_Efficient_Multi-Scale_Inference_ICCV_2019_paper.pdf)；[官方程式庫](https://github.com/mahyarnajibi/SNIPER)。
2. Gao et al., [*Dynamic Zoom-in Network for Fast Object Detection in Large Images*](https://arxiv.org/abs/1711.05187), CVPR 2018；[CVF PDF](https://openaccess.thecvf.com/content_cvpr_2018/papers/Gao_Dynamic_Zoom-In_Network_CVPR_2018_paper.pdf)。
3. Lu, Javidi, Lazebnik, [*Adaptive Object Detection Using Adjacency and Zoom Prediction*](https://arxiv.org/abs/1512.07711), CVPR 2016；[CVF PDF](https://openaccess.thecvf.com/content_cvpr_2016/papers/Lu_Adaptive_Object_Detection_CVPR_2016_paper.pdf)；[作者程式庫](https://github.com/luyongxi/az-net)。
4. Caicedo, Lazebnik, [*Active Object Localization with Deep Reinforcement Learning*](https://arxiv.org/abs/1511.06015), ICCV 2015；[CVF PDF](https://openaccess.thecvf.com/content_iccv_2015/papers/Caicedo_Active_Object_Localization_ICCV_2015_paper.pdf)。
5. Yang et al., [*Clustered Object Detection in Aerial Images*](https://arxiv.org/abs/1904.08008), ICCV 2019；[CVF PDF](https://openaccess.thecvf.com/content_ICCV_2019/papers/Yang_Clustered_Object_Detection_in_Aerial_Images_ICCV_2019_paper.pdf)。
6. Yang, Huang, Wang, [*QueryDet: Cascaded Sparse Query for Accelerating High-Resolution Small Object Detection*](https://arxiv.org/abs/2103.09136), CVPR 2022；[CVF paper page](https://openaccess.thecvf.com/content/CVPR2022/html/Yang_QueryDet_Cascaded_Sparse_Query_for_Accelerating_High-Resolution_Small_Object_Detection_CVPR_2022_paper.html)；[官方程式庫](https://github.com/ChenhongyiYang/QueryDet-PyTorch)。
7. Akyon, Altinuc, Temizel, [*Slicing Aided Hyper Inference and Fine-tuning for Small Object Detection*](https://arxiv.org/abs/2202.06934), ICIP 2022；[官方 SAHI 程式庫](https://github.com/obss/sahi)。
