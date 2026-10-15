# 密集小面板定位：少量標註下的訓練策略（2026-10-15）

## 哪一類訓練策略最可能提高密集小面板的召回？

### Takeaway
最優先應測的是「固定原圖訓練 + 128px-overlap 切片訓練」的 slicing-aided fine-tuning；它直接消除目前訓練／推論尺度不一致的問題，而且已有小目標與空拍資料的原始實驗支持。先把既有 1,046 組標註用對、做 scene-safe split；比起先改網路或上半監督，這條路徑的風險最低、最能回答漏框是否真的改善。

### Cited Findings
- SAHI 將切片推論與「切片輔助微調」分開評估；在 VisDrone、xView 的 FCOS、VFNet、TOOD，切片推論增加 5.1–6.8 AP，而加入切片輔助微調後的累積提升是 12.7–14.5 AP。這是不同資料與 detector 的結果，不能直接換算成本專案分數，但支持把訓練切片作為獨立因子測試。[Akyon et al., 2022](https://arxiv.org/abs/2202.06934)
- SNIPER 的核心是只在合適尺度處理含目標的 context chips，使每張影像的 chip 數隨場景複雜度改變；其論點是多尺度訓練不必處理完整影像金字塔，適合把密集區多給訓練機會、又控制 GPU 像素預算。[Singh et al., 2018](https://arxiv.org/abs/1805.09300)
- Scale-aware AutoAug 建立同時作用於影像與 box 的尺度感知 augmentation search space，並在 RetinaNet、Faster R-CNN、Mask R-CNN、FCOS 上相對強 multi-scale baseline 仍有一致改善；作者也測到其策略可遷移到 instance segmentation。它支持「尺度是獨立因子」而非任意堆疊 augmentation 的實驗觀點。[Chen et al., 2021](https://arxiv.org/abs/2103.17220)
- YOLOv4 把 Mosaic 納入訓練配方；但該論文報的是 COCO 整套配方的結果，沒有證明 Mosaic 對本資料的超密集面板必然有利。[Bochkovskiy et al., 2020](https://arxiv.org/abs/2004.10934)
- Ultralytics 的現行文件說明 Mosaic 將四張圖合成一張，且可在最後若干 epoch 關閉；文件也明確提醒 Mosaic 會使訓練更困難。這代表本專案既有 `mosaic=1.0` 不是不可動的預設，而是應與 tile fine-tuning 交叉比較的因子。[Ultralytics augmentation docs](https://docs.ultralytics.com/guides/yolo-data-augmentation)

### Inferences
- IR 原圖是 640×512，而目前最有效的推論含 128px、25% overlap 的全覆蓋切片；若模型只看完整 IR 圖，推論時才第一次看到被放大的局部面板。應建立「原圖 + train-only tiles」資料集，讓模型在訓練也看過同一相對尺度。這是由 SAHI／SNIPER 對尺度與 chips 的設計推得的專案假設，必須在新 scene holdout 驗證，不能引用論文分數當結果。[SAHI](https://arxiv.org/abs/2202.06934)；[SNIPER](https://arxiv.org/abs/1805.09300)
- 128px tile 應沿用推論 overlap，所有交疊 tile 都保留；多邊形在 tile 邊界裁切後照常寫入 YOLO-seg 任意頂點格式，避免把「看得到但未標註」的截斷面板當背景。每張原圖限制抽樣 tile 數，並對高密度 tile 過取樣，才能測的是尺度／密度效應，不是單純讓某些場景被重複看幾十次。
- 建議以三段式逐項決策，而非一次同時開所有 augmentation：

  | 段落 | 完全固定的條件 | 只改的因子 | 通過條件 |
  | --- | --- | --- | --- |
  | A：資料正確性基線 | 同一 YOLO11-seg 權重、IR、解析度、訓練 epoch、seed | `solar_panel` 標註過濾是否正確 | 先人工檢查 20 張 label overlay；錯類不得進下一段 |
  | B：尺度 | A 的正確資料、相同總 epoch／原圖 sampling 權重 | original-only vs original+128px tiles（tile 比例先 1:1） | 新 dev scenes 的 object recall 和逐圖 TIoU proxy 均不退步，且密集分層 recall 上升 |
  | C：augmentation | B 勝者、同一 tile 產生器 | Mosaic 1.0 vs 0.5；最後 20% epoch 均關閉 Mosaic | 只採用 scene bootstrap CI 支持且不靠低密度組掩蓋高密度退步者 |

- 現有 `prepare_yolo.py` 會把所有 `shapes` 寫成唯一 panel 類別；實際標註統計為 IR 26,257 個 `solar_panel` 加 444 個 `hotspot`，EO 29,553 個 `solar_panel` 加 352 個 `crack`。因此若其產物用於面板模型，瑕疵會被錯教成面板；這是資料生成缺陷，應先在 A 段修正或至少用該處理關／開做診斷，不可把它和新的 augmentation 混在同一組。 [目前資料準備程式](../../src/prepare_yolo.py)

### Gaps
- SAHI、SNIPER 與 Scale-aware AutoAug 都不是本資料的太陽能熱像／四點 polygon benchmark；文獻不能告訴我們 128px 是否就是最佳尺寸、tile 比例或 overlap，這些必須用 training scenes 決定。
- 原始論文沒有涵蓋 RTX 5080 與目前 YOLO11-seg 版本的精確耗時；先跑一個 epoch、記錄 batch、VRAM 與 wall time，再鎖定後續各組等 epoch 或等 GPU-minute 的比較。

## 怎樣做沒有 scene leakage、又能在 RTX 5080 上快速篩選？

### Takeaway
先切 scene，後產生資料：同一基礎編號的 EO、IR、所有 overlap tiles、Mosaic／Copy-Paste 的來源，必須只落在一個 split。現有 5-fold split 已把 EO+IR embedding 聚成 scene；但它已反覆參與開發，新的訓練策略應新增一份完全不看結果的 scene-confirm set，否則「最高分」只會是對既有 validation 的過度調參。

### Cited Findings
- SAHI 的研究把 slicing-aided inference 和 slicing-aided fine-tuning 視為不同程序並分別量測，因此切片訓練不應和 NMS 或幾何驗證層一起改，否則增益無法歸因。[Akyon et al., 2022](https://arxiv.org/abs/2202.06934)
- SNIPER 的訓練 chips 會含 object context，並另外處理背景 chips；這支持在 tile corpus 保留有面板 tile、固定比例的純背景 tile，而不是只餵密集面板 crop。[Singh et al., 2018](https://arxiv.org/abs/1805.09300)
- Active Learning for Deep Object Detection 提出以 detector uncertainty 選取最有資訊的未標註樣本，目標是使新增標註更有效率；它是「少量人工複核」的證據，而不是「不用人看就可相信 pseudo-label」的證據。[Brust et al., 2018](https://arxiv.org/abs/1809.09875)

### Inferences
- 可重切成 `fit / dev / confirm = 70 / 15 / 15% scenes`：先以基礎 file id 綁定 EO／IR，再以現有 scene cluster 作 group，並以原圖面板數的低／中／高密度與缺陷有無做 group-level 分層。切割後才生成切片；tile filename 應攜帶原圖 id，腳本 assert 每個 id 只屬於一個 split。這比 image-level 7:3 更嚴格，因同場景相鄰畫面或 EO/IR 配對不會跨界。
- 目前已使用過的 265 張 validation 只能當 dev，不能再叫「最後測試」。確認集在所有 tile 尺寸、aug 值、confidence/NMS 和 geometry gate 凍結後才開一次；只報 per-scene paired bootstrap 差值、object precision/recall、逐圖 TIoU proxy、密度分層、每圖推論時間與候選數。官方 TIoU/F1 若尚未完全反推，仍需與這些本地指標分開寫。
- RTX 5080 的快速篩選不要再用只有 30 張 IR、5 epoch 的結果做技術結論。該規模可當 smoke test（能否收斂、labels 是否正確），但策略比較應至少使用完整 `fit` scenes 的固定小 epoch budget，例如 10 epoch；僅把進步最高的 1–2 組延長到 40 epoch。每一組固定 seed，最佳組才重跑第二 seed；先比較同 epoch，再以實測 GPU-minute 補充比較。
- B 段建議的切片資料量控制：每個 fit 原圖保留一個 original sample；加最多四個含面板的 128px overlap tiles，並保留一個無面板或低密度 tile。高密度原圖可額外抽取到上限，但每一原圖的總權重須有 cap。這保留 SNIPER 的「依 scene complexity 調整 chips」精神，又不會讓少數密集場景主宰每個 batch。[SNIPER](https://arxiv.org/abs/1805.09300)
- EO 不應直接和 IR 混成一個訓練集後宣稱 IR 有提升。可做一個獨立診斷：IR-only、EO+IR 同權重、EO 預訓練後 IR 微調；每組都用相同 IR dev／confirm 評估。若 EO 帶來的是跨模態錯配而非泛化，這個三組試驗會顯示出來；沒有任何一組可接觸 IR confirm labels。

### Gaps
- 現有 scene cluster 的每個 cluster 大小、密度分布和 confirm set 是否含足夠高密度組，需要先由資料腳本實際列出；不能只根據 1,046 組總數保證三分法平衡。
- 目前尚未有官方 scorer 的完整公式與一份未碰過的 competition-like test labels；本地 selection 必須以預先寫下的複合端點進行，避免只針對單一 0.732 proxy 追分。

## Copy-Paste、pseudo-labeling 與主動標註何時才值得做？

### Takeaway
Copy-Paste 可以當 C 段最後的低成本測試，因已有 polygon labels 而且 YOLO-seg 原生支援；但它不能取代真實密集場景的尺度訊號。Pseudo-labeling 與主動標註應放在切片微調、正確標籤和正式 baseline 都完成後：pseudo-label 對只訓練 30 張、5 epoch 的弱 teacher 很容易把漏框固定成錯誤；若可人工複核少量圖，優先用不確定性與密度／新場景多樣性挑圖補標。

### Cited Findings
- Simple Copy-Paste 對 instance segmentation 做系統性研究，發現隨機貼上也能帶來收益；COCO 上較先前 SOTA 增加 0.6 mask AP 與 1.5 box AP，且可與 self-training 相加。這證明方法值得做消融，但其隨機物件／背景統計與太陽能陣列不同。[Ghiasi et al., 2021](https://arxiv.org/abs/2012.07177)
- Ultralytics 的 segmentation Copy-Paste 需要 polygon labels，`copy_paste` 的範圍是 0–1；`flip` 從同張圖取物件、`mixup` 可跨圖取物件，且內部以 IoA < 0.3 才貼入。這套限制表示它不會刻意合成重疊很高的面板，未必模擬本資料最密集的排列。[Ultralytics augmentation docs](https://docs.ultralytics.com/guides/yolo-data-augmentation)
- Soft Teacher 使用 teacher-student 與 EMA 讓 pseudo labels 逐步改善，並以 soft classification loss 與 box jittering 選取較可靠的 regression pseudo boxes；它在 COCO 的低標註率設定有效，但作者使用的是 Faster R-CNN/FPN，並非現成 YOLO11-seg recipe。[Xu et al., 2021](https://arxiv.org/abs/2106.09018)
- Pseudo-label Alignment 的問題設定是 semi-supervised instance segmentation，並依 teacher 對 mask IoU／分類品質調整 pseudo-label loss 權重；這支持「要有可靠度控制」而非把所有 pseudo masks 當硬標註。[Hu et al., 2023](https://openaccess.thecvf.com/content/ICCV2023/papers/Hu_Pseudo-label_Alignment_for_Semi-supervised_Instance_Segmentation_ICCV_2023_paper.pdf)
- 物件偵測 active learning 的原始研究將 uncertainty metrics 用於挑選最值得標註的影像，並處理類別不平衡；適合把有限的人力集中在密集、跨場景與高不確定的 IR 圖，而非隨機再標幾張。[Brust et al., 2018](https://arxiv.org/abs/1809.09875)

### Inferences
- C 段的 Copy-Paste 消融只測一個保守設定：在 B 段勝者上比較 `copy_paste=0` 與 `copy_paste=0.3`，其他參數完全相同；若 tiles 已經讓面板很大，Mosaic 必須各自關閉於相同最後 epoch，因現行 Ultralytics 文件指出 close_mosaic 同時關閉 mosaic、copy-paste、mixup、cutmix。[Ultralytics augmentation docs](https://docs.ultralytics.com/guides/yolo-data-augmentation)
- 先不要把 Copy-Paste 設成主要召回方案。面板有規則的行列間距與拍攝透視，任意貼合可能增加不自然的鄰域；若它只提高低密度組、降低高密度組的 recall，直接淘汰。這是由資料結構提出的可檢驗風險，不是論文結論。
- pseudo-label 最小可行試驗應在一個已證實的 IR teacher 上進行：teacher 只用 fit scenes 訓練；對未標註 fit-only 圖的每張 image 做原圖／tile TTA 一致性檢查，只收「兩次預測重疊、分數高、polygon 幾何 gate 通過」的候選；student 對這些候選使用較低 loss weight。dev 與 confirm 圖絕不可產 pseudo-label 或參與 unsupervised loss。這是 Soft Teacher 的可靠度選取概念在 YOLO pipeline 的工程化近似，不能宣稱重現該論文。[Soft Teacher](https://arxiv.org/abs/2106.09018)；[Pseudo-label Alignment](https://openaccess.thecvf.com/content/ICCV2023/papers/Hu_Pseudo-label_Alignment_for_Semi-supervised_Instance_Segmentation_ICCV_2023_paper.pdf)
- 若可花極少標註成本，優先選 20–40 個 fit 以外、模型低信心且高密度／新拍攝距離的 scene 由人修正 polygon，再以它們作下一輪 fit；這比讓弱模型自行產生面板邊界更可控。選取規則須先固定為「低 objectness + tile/full disagreement + embedding diversity」，然後才看標籤；active learning 論文支持不確定性選樣的方向，但 20–40 的數量是本專案可調的工程 budget，非文獻保證。[Brust et al., 2018](https://arxiv.org/abs/1809.09875)

### Gaps
- 目前資料是否真的存在「未標註但可合法加入訓練」的 IR 圖尚未確認；若沒有，pseudo-labeling 沒有新資料來源，應停止投入時間。
- Soft Teacher 官方實作基於較舊的 MMDetection/Faster R-CNN 生態，並沒有官方 YOLO11-seg 等價設定；直接移植的工程成本與 CUDA 相容性都未被本次研究驗證。[官方 SoftTeacher 實作](https://github.com/microsoft/SoftTeacher)
- 目前已有完整四點 polygon 的情況下，class-agnostic mask 的弱監督方法不是優先路徑：它主要是由 box 加外部 salient masks 學習精細 instance masks，沒有理由先放棄現成面板 polygon。[Wang et al., 2021](https://arxiv.org/abs/2104.01526)
