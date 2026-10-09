# 自動取色、面板內與鄰板對比（2026-10-09）

## 1. Canva 式取色能不能用來判斷 IR 熱點？

### Takeaway
可以把「取色」變成自動且不需訓練的統計特徵，但要量整個區域與空間分布。單一 RGB／HEX 色碼沒有通用的溫度含義，未知色表不能直接宣稱「紅色就是熱」。

### Cited Findings
- FLIR 手冊指出 palette 將表觀溫度／輻射訊號區間映射成顏色，rainbow 甚至交替明暗；level/span 與自動縮放也會改顯示。相機接收物體放射與環境反射，亮點未必是物體自身升溫。— [FLIR 原廠手冊 §3.3、3.5](https://support.flir.com/docdownload/assets/web/4jau/en-us/T506155.xml.html)
- FLIR 的 histogram equalization 改變色階但不改底層溫度資料；只有 temperature-linear 模式的色階中點直接對應溫度區間中點。— [FLIR 顯示模式說明](https://www.flir.com/en-asia/support-center/instruments2/what-happens-when-i-select-histogram-equalization-as-the-image-presentation-in-flir-tools/)
- `rgb2gray` 計算亮度；`rgb2lab` 轉 sRGB 至 CIE Lab；`deltaE` 提供顏色差異度量。這些是色彩轉換與色差函式，沒有溫度校正功能。— [scikit-image 官方 API](https://scikit-image.org/docs/stable/api/skimage.color.html)
- 本專案紀錄 train 全為灰階、test IR 有 200/696 張偽色，且黑背景對應標註區域之外。這是既有 EDA 結果，本輪未重算。— [專案 NOTES](../../NOTES.md)

### Inferences
- 部署為程式掃像素與 patch，人工 Canva 取色最多用來理解範例，不能進入 test 預測修改流程。
- **灰階分支**：先確認 white-hot／black-hot 方向；方向未知時保留高端與低端異常分數，不預設亮就是熱。
- **已知偽色色表分支**：建立按冷→熱排序的 LUT `c[k]`；每像素求 `k*=argmin_k distance(rgb,c[k])`，以 `s=k*/(K−1)` 表示顯示序位。RGB 距離先做快版；Lab ΔE 做對照。這是本研究提出的逆映射實作，不是已驗證本資料的方法。JPEG 混色／邊界／壓縮可使像素偏離 LUT，應允許近似匹配但記錄殘差、最佳與次佳差距，不做 exact HEX equality。
- LUT 殘差低也不保證方向正確或 LUT 唯一：需要 palette 名稱、色條或來源資訊佐證；不可以由「目前最紅區」自行定義熱端。
- **未知色表分支**：輸出 Lab／RGB 局部色差、色彩直方圖與不確定性，暫停具方向的「熱」解讀。可交給後續學習模型或保持未判定，不強行轉灰階套 white-hot 門檻。
- 無 radiometric plane 和可靠尺度時只稱「亮度差／色表序位差」，不可寫成 Δ°C。即使反查成功，auto span／histogram equalization 仍讓跨圖絕對差值不可直接比較；優先同圖局部 rank。

### Gaps
- 未檢查原檔 metadata，不能確認是否保留 radiometric plane；有 `.jpg` 副檔名不構成已知／未知 radiometric 的證據。
- 未確認 200 張偽色色表數量、方向、是否附色條；因此尚不能指定 universal LUT。

## 2. 用面板自身，還是更大周圍區域，當比較基準？

### Takeaway
兩個基準應並存：單板內部找「一小塊與同板不同」，相近鄰板找「整片與同排不同」。黑色區域已被抹掉，直接取矩形周圍環帶會產生錯誤參照。

### Cited Findings
- Duan & Ma（ISPRS 2024）以紅外平均值先過濾，再做 Otsu 二值化與形態學；使用 R-JPEG 16-bit 資料。檢出的兩個亮點經 IV 測試，一個故障、另一個無明顯異常，論文也指出小亮點判斷較弱。這支持 classical screening，但不證明亮點必然是瑕疵。— [原論文 §2.2、§3.3、Table 1](https://isprs-annals.copernicus.org/articles/X-1-2024/59/2024/isprs-annals-X-1-2024-59-2024.pdf)
- FLIR 強調小物件須充分覆蓋量測區域，失焦與小像素物體可能使量測偏差；反射是需要避開的干擾來源。— [原廠手冊 §3.4](https://support.flir.com/docdownload/assets/web/4jau/en-us/T506155.xml.html)
- 本專案 EO／IR 不像素對齊，視野不同；非黑遮罩包含面板聯集之外的資訊已消失。— [專案 NOTES](../../NOTES.md)

### Inferences

下列公式是**本次提出的可運算特徵與驗證方案**，尚未在本資料實測；不是把分位數宣稱成某篇論文定義。

1. 建立每板可靠內部 `P`：由預測 panel polygon/mask 內縮，排除邊框與人工黑色邊界。黑背景用遮罩幾何排除；不要以 `s>0` 排除所有暗像素，因真正冷端也可能很暗。最小內部像素／有效 patch 數不足時 abstain，內縮距離按面板短邊比例縮放，避免小板完全消失。
2. 基本像素統計使用 `P` 的全覆蓋；大板也可規則網格取 patch median＋Q95，但保留每格位置和有效像素占比。不要單點取色，也不要把板放大後當成增加了真實熱像解析度。
3. 同板基準 `b_self=median(s[P])`，離散度 `d_self=1.4826·median(|s−b_self|)`。局部對比 `D_self=Q95(s[P])−b_self`；同時保留 Q99 與 top-patch contrast，因 <5% 面積的小熱點可能不改變 Q95。
4. 鄰板集合 `N` 只取同張 IR、同排／相近方向與尺寸的完整面板內部。每板先取 median，`b_neigh=median({median(s[P_j]):j∈N})`，讓大板不因像素多而支配基準；整板對比 `D_neigh=median(s[P])−b_neigh`。沒有可靠鄰板、視角不一致或多板一起異常時給 low-confidence，不借全圖黑背景補數。
5. 熱候選 `H={x∈P:s(x)>b_ref+k·d_ref}`，`b_ref/d_ref` 分別使用 self 與 neighbor 版本；分母近零時用量化尺度 floor 而不是無限放大。記錄 `A_hot=|H|/|P|`、最大連通區占比、區域數、形狀緊緻度、長寬比、所在格、邊緣帶占比。`k` 是需驗證的參數，不是固定熱點物理門檻。
6. 另外留色彩直方圖（固定 Lab bins 或 LUT index bins）與鄰板 histogram 距離，作為未知 palette 的異色 screening；同圖比較仍要看 illumination／reflection，不能把色差直接解讀成熱差。
7. 可疑反射／邊界建立 **suspect mask 特徵**：連續跨多板的長亮帶、邊緣集中、飽和、大片平滑同色區。保留其面積與對比，不直接全刪；真正 hotspot 也可能飽和或碰邊。僅憑顯示 IR 無法保證區分反射與自熱。
8. 三條便宜 baseline：A 自板 robust outlier；B 鄰板整板偏移；C 同／鄰板雙基準＋Otsu/連通區形態。先不訓練網路，將輸出候選熱區聚合成 **整板 hotspot 標籤**，定位 polygon 繼續沿用面板偵測；熱區不是競賽整板 polygon 的替代物。

### Gaps
- 「同排鄰板」需要幾何圖建構與品質門檻；尚未確認目前四邊形對小板／斜板足夠穩定。
- 反射 masks 只提出候選規則，沒有文獻證明它們能在這個裁黑資料集準確判定反射。
- 可用 EO 作同板輔助時必須先解決配準；同檔名 IR/EO 不能直接以同像素位置比對。

## 3. 少數 hotspot 要怎麼決定門檻與驗收，才能比較便宜規則和模型？

### Takeaway
稀有異常需要 PR 與實際 FP 數，而不是看 accuracy。提高 threshold 只代表換 operating point，不是 F1/TIoU 自動要求高 threshold；門檻要用獨立場景驗證決定。

### Cited Findings
- scikit-learn 的 PR 文件以各 threshold 展示 precision／recall tradeoff，適用嚴重不平衡類別；AP 與 trapezoidal PR-AUC 不同。— [官方 PR 範例](https://scikit-learn.org/stable/auto_examples/model_selection/plot_precision_recall.html)
- `precision_recall_curve` 可接受 probability 或未 threshold 的 decision scores，所以上述未校準異常分數同樣可畫 PR。— [官方 API](https://scikit-learn.org/stable/modules/generated/sklearn.metrics.precision_recall_curve.html)
- threshold 是獨立決策步驟；預設 0.5 不一定合適，應依目標指標調整，且不可用同一份 fit 資料調 threshold。— [官方 threshold 指南](https://scikit-learn.org/stable/modules/classification_threshold.html)

### Inferences
- 在固定 scene-grouped folds 逐板取得 out-of-scene 分數；規則超參數與 palette-match 接受門檻在內層 train/val 選，外折只評估。最終總 OOF 可供決定部署 threshold，但不能把在同一 OOF 上最高點當作無偏最終泛化估計。
- 比較 feature A/B/C 與模型時使用同一批面板／場景、同一定位、同一 reason，報告 AP、完整 PR，以及 **相同 FP/1,000 normal panels** 下的 recall；再看 FP/image，避免面板多的遠拍主導。保留每 fold 與近遠拍結果。
- 官方 scorer 能用後，把 classification threshold sweep 與 end-to-end 0.7定位＋0.3文字分一起看。文字需異常配對，因此「異常少→一律保守」不是充分理由。
- 灰階實資料驗證；train 灰階套 known LUT、JPEG 壓縮與不同 span 做合成 robustness 測試，只能檢查演算法穩健性，不代表真實 200 張未知 palette test 已被驗證。
- unknown palette／有效像素不足的 abstention 要回報 coverage 與其對 end-to-end 的代價；不能只留可解讀圖片報高分。

### Gaps
- 全文未能取得 `Thermal and chromatic analysis for scalable photovoltaic hotspot detection`（403）及新的 MDPI local-intensity workflow（429）；未以搜尋片段宣稱其完整方法或分數，避免用它們替本特徵方案背書。
- 尚無本資料實測 PR、適用 threshold 或計算耗時；本工作只有研究和記錄，全部實驗依使用者偏好交由遠端。
