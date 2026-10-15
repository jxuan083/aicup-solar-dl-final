# 幾何驗證層：規律太陽能板定位的消融依據

## 哪些幾何訊號值得放進「mask → 四邊形」流程？

### Takeaway
最直接且同域的證據支持把「mask 與其最小外接四邊形的吻合度」當作候選品質訊號；它能抓到不似面板的破碎或不規則 mask。尺寸、長寬比與鄰近網格也可作為輔助訊號，但不能直接沿用單一全域硬門檻，因為拍攝尺度、朝向與場景布局會改變它們的分布。

### Cited Findings
- Bommes et al. 的 UAV 熱紅外 PV 模組流程以 Mask R-CNN 產生每片的二值 mask；為處理透視，他們對每個 mask 擬合最小周長外接四邊形，再用單應性映射成矩形 patch。若 mask 與該四邊形的 IoU 小於 0.9，作者將它視為大概率錯誤並濾除。這是「mask→四邊形」後以 rectangularity 驗證候選的直接同域先例。 — [Bommes et al., 2021](https://onlinelibrary.wiley.com/doi/full/10.1002/pip.3448)
- 同一研究的模型只標註與訓練「完整可見」的模組；因此其 0.9 門檻不是部分遮擋、邊界裁切或密集切片資料的通用常數。 — [Bommes et al., 2021](https://onlinelibrary.wiley.com/doi/full/10.1002/pip.3448)
- 在七座 PV 廠的資料上，模組的尺寸、方向與技術不同；拿掉 ±90° 旋轉增強後，未見 landscape 朝向廠區的 AP 下降範圍為 2.1%–43.7%。這表示絕對 width、height、aspect ratio 的全域先驗容易把正確但不同拍攝／朝向的面板誤刪。 — [Bommes et al., 2021](https://onlinelibrary.wiley.com/doi/full/10.1002/pip.3448)
- 研究也明確指出，以二值閾值、形態學等手刻先驗為主的 PV 偵測需大量人工調參，對未見影像泛化不佳；這是把幾何規則放在模型輸出後、並以驗證集量化其增益的理由。 — [Bommes et al., 2021](https://onlinelibrary.wiley.com/doi/full/10.1002/pip.3448)
- 對有列狀結構的 PV 場景，Bommes et al. 以 RANSAC 反覆擬合 mask 中心點的線，從前景列保留候選；但該方法依賴「欲處理列為最前列」與近水平／垂直的取景假設。其分析中，49 個失敗列有 6 個由不規則列布局、6 個由列篩選本身造成。 — [Bommes et al., 2021](https://onlinelibrary.wiley.com/doi/full/10.1002/pip.3448)

### Inferences
- 現有流程最值得先測的是三個每一候選皆可計算的連續分數：`quad_iou = IoU(mask, minAreaQuad(mask))`、以 train split 校準的 `log(area)`／`log(aspect)` 距離、以及中心點對附近主要方向／間距的殘差。先把它們保存為診斷欄位，不先刪候選。
- 尺寸與 aspect 不應以全資料的一組絕對像素範圍判斷。較穩健的版本是：先用每張圖的候選中位數做尺度正規化，再用 train-only 正確配對面板的分位數校準允許範圍；這仍須在留出的 validation 驗證。
- 鄰居一致性適合處理「落在列外的孤立假框」或「重複框」，不適合用來補造漏掉的面板。因為有缺片、遮擋、斜拍或非規則陣列時，它會把真實例外當成錯誤。

### Gaps
- 沒有找到以本課程資料、同一標註格式與同一 TIoU 評分證明 size、aspect 或 neighbor rule 能帶來正增益的原始研究；文獻不能替代本地消融。
- Bommes et al. 的 0.9 四邊形 IoU 門檻來自其 UAV 影片與完整模組設定，不能直接宣稱適用於本專案的靜態 EO／IR 圖、切片邊界或標註四邊形。

## 驗證層會怎麼影響 precision、recall 與重複框合併？

### Takeaway
硬式幾何篩選會提高一部分假框的 precision，但必然有刪掉真框的 recall 風險；因此先把幾何當成排序／保留分數，再和硬篩選比較。切片重疊造成的重複框不能只看「框很接近」就一律刪掉，因為相鄰面板確實也可能重疊或非常靠近。

### Cited Findings
- Soft-NMS 的原始論文指出，傳統 greedy NMS 會把與最高分框 IoU 超過門檻的候選直接移除；若那個候選其實是另一個物件，就會漏檢。Soft-NMS 改為依重疊程度連續降低分數而非直接歸零，在 PASCAL VOC 與 MS-COCO 的實驗都提高 mAP。 — [Bodla et al., 2017](https://arxiv.org/abs/1704.04503)
- SAHI 的原始論文將大型影像切成小片以改善遠距／小物件；在 VisDrone 與 xView 上，僅 slicing inference 對 FCOS、VFNet、TOOD 分別提高 6.8%、5.1%、5.3% AP，加入 slicing-aided fine-tuning 時累積增益更大。這支持保留 128px 重疊切片作為候選產生的 baseline，但不保證其數字可轉移至太陽能板。 — [Akyon et al., 2022](https://arxiv.org/abs/2202.06934)
- Bommes et al. 在其 PV 任務的 Mask R-CNN 已達 90.01% AP、90.51% F1 後，選擇跳過額外 segmentation filtering／post-processing；這說明幾何後處理不是必然加分，而取決於前段輸出的錯誤型態。 — [Bommes et al., 2021](https://onlinelibrary.wiley.com/doi/full/10.1002/pip.3448)
- 同一 PV 流程對背景列使用 layout filter，但分析仍發現其可能把錯誤擴大：當模組分割較差時，front-row filter 也會失敗，且有些不規則布局無法處理。 — [Bommes et al., 2021](https://onlinelibrary.wiley.com/doi/full/10.1002/pip.3448)

### Inferences
- 對目前每個 tile 都可產生同一面板多個 polygon 的流程，先執行「同一實例重複」的合併，再評估幾何品質。合併候選可比較 polygon IoU 與中心距離／尺度，而不能只靠軸對齊 bbox IoU；斜拍時 bbox overlap 會誇大。
- 建議用三種策略相同候選、相同匹配規則、逐圖配對比較：`NMS only`、`Soft score`（以 geometry score 乘／加到模型置信度但不刪除）、`hard gate`（只刪掉低於 train-only 門檻者）。若 hard gate 精度上升但 recall 或 TIoU 降，就不採用它。
- 必須輸出候選數量、合併數、幾何拒絕數，以及 rejection 前後 TP／FP／FN。只報最終平均 TIoU 無法判斷是消掉重複框、誤刪真框，還是四邊形本身貼邊變好。

### Gaps
- 沒有找到專門針對本資料「密集相鄰太陽能板 + tile 重疊 + polygon 四邊形化」的原始研究，能給出安全的 NMS／polygon-IoU 門檻；門檻需由 train-only calibration 及 validation 消融決定。
- SAHI 證明切片對其小物件偵測基準有利，未檢驗本專案的 128px 大小、步長、面板密度與切片 merge 規則；不能把 SAHI 的 AP 增益當成本地預期分數。

## 應如何把驗證層做成可歸因的 ablation experiment？

### Takeaway
實驗應以固定 128px 重疊切片與既有 merge 為控制組，逐項加入幾何訊號，並把「是否同一場景／同一組來源」當成 split 單位。成功標準不是某一次最高分，而是在留出場景上同時不傷 recall、且能解釋哪種錯誤被修掉。

### Cited Findings
- Bommes et al. 用 IoU 配對預測與真值後計算 TP、FP、FN、precision、recall、F1，並在多個 IoU 門檻上計算 AP；這提供了檢查後處理是否以 recall 換 precision 的直接評估框架。 — [Bommes et al., 2021](https://onlinelibrary.wiley.com/doi/full/10.1002/pip.3448)
- 該研究也顯示把同一 PV 模組的連續影片 patch 分到不同 split 會造成資料洩漏風險，因此在 anomaly 分類時以模組為單位切成 70% train、20% test、10% validation。 — [Bommes et al., 2021](https://onlinelibrary.wiley.com/doi/full/10.1002/pip.3448)
- SAHI 作者將 slicing inference 與 slicing-aided fine-tuning 分開量測，因而能區分「推論切片」和「訓練資料／尺度匹配」各自帶來的貢獻。 — [Akyon et al., 2022](https://arxiv.org/abs/2202.06934)

### Inferences
- 建議的最小消融矩陣如下；每格使用**同一**固定 73/27 scene-level split、同一 prediction cache、同一 TIoU matcher，避免把模型改動和後處理混在一起：

  | ID | 候選與合併 | 驗證層 | 主要要回答的問題 |
  | --- | --- | --- | --- |
  | B0 | 現有 fixed-128px + 現有 merge | 無 | 控制組：目前 0.732 proxy 的構成 |
  | B1 | B0 | 只記錄 `quad_iou`、相對 area／aspect、neighbor residual | 各訊號能否把 TP 和 FP 分開？ |
  | B2 | B0 | soft geometry rerank | 不刪候選能否改善匹配／重複框排序？ |
  | B3 | B0 | `quad_iou` hard gate | rectangularity 會不會換掉真實 recall？ |
  | B4 | B0 | size + aspect hard gate | 尺度／形狀是否在留出場景仍穩定？ |
  | B5 | B0 | neighbor consistency hard gate | 列狀先驗是否排掉孤立假框，或誤傷不規則布局？ |
  | B6 | B0 | B3+B4+B5，只保留通過 B3–B5 的項目 | 組合是否有額外增益，還是規則互相放大 recall 損失？ |

- 每個 variant 輸出四組結果：官方格式可計算時的本地同構指標、per-image macro TIoU proxy、TP/FP/FN 與 precision/recall、按低／中／高密度與來源 scene 分層的分數。以 bootstrap 對「每張圖的 Bx−B0 差值」給 95% CI；若 CI 跨 0，記為未證實提升，不採用。
- 門檻選擇須只用 train split：在 train 中把候選依真值匹配標為 TP／FP，掃描 `quad_iou`、相對 area／aspect、neighbor residual 的分位數門檻；鎖定門檻後只在 validation 報一次。不要看完 validation 再回頭改同一門檻。
- B1 先做診斷會決定成本：若 geometry feature 對 TP／FP 的分布高度重疊，就跳過 B3–B6，轉去改善候選產生／四邊形擬合；若 B3 或 B4 只提升 sparse，需分密度報告，不能宣稱整體方法有效。

### Gaps
- 本地資料目前的 0.732 是幾何代理分數；未有官方 evaluator 的可重現逐圖分解時，無法保證 proxy 上升等於排行榜 F1_TIoU 上升。
- 文獻沒有為本專案提供 effect size、所需樣本量或「何種密度必然受益」的可信先驗；應先跑 B1/B2 的低成本快篩，再決定是否投入 B3–B6。
