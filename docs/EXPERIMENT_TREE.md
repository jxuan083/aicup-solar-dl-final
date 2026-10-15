# 實驗方法樹

更新：2026-10-15。這是專案路線圖與狀態索引。每一層先列選擇，再記錄成效與走哪條；原始數據見節點連結。**平台成績、逐圖平均 val、pooled 指標與 GT 條件分析不可互相代換。**

狀態：`已跑`＝有實際結果；`驗證中`＝正在執行檢查或對照；`待測`＝尚未跑；`歷史`＝保留紀錄；`目前路線`＝開發方向，未必已部署或提交。

```text
太陽能板缺陷＋原因文字｜目標約 0.85，平台最佳目前 0.0649634
│
├─ 第 0 層：固定資料／評分
│  ├─ 781 train／265 val 配對，場景隔離，66／15 場景【固定】
│  ├─ 競賽 test 696 配對【無答案；本輪不使用】
│  └─ 本地幾何代理 ≠ 平台三類 TIoU ≠ 文字 BERTScore
│
├─ 第 1 層：逐片框出面板——三個模型分支
│  │
│  ├─ ① 公開太陽能板模型 YOLOv8-seg【目前走這條；已跑】
│  │  │
│  │  ├─ 1.1 權重選擇
│  │  │  ├─ 作者熱像權重直接用：完整 IR val 四邊形 0.142899
│  │  │  └─ 30 張 IR／30 train 場景、5 epochs 微調【目前路線】
│  │  │     └─ 固定 last epoch；訓練 27.34 秒，不選 val 最佳 epoch
│  │  │
│  │  ├─ 1.2 輪廓處理【已跑；完整 265 IR 圖】
│  │  │  ├─ 原生 mask 輪廓：0.289205
│  │  │  ├─ 四邊形擬合：0.301224
│  │  │  └─ 前景裁切＋四邊形：0.313386【目前最佳幾何候選】
│  │  │     └─ 3,104 預測對 11,795 GT；仍需修漏框，未跑 test／提交
│  │  │
│  │  ├─ 1.3 看圖尺度【完整265張已跑；權重固定，無重訓】
│  │  │  ├─ A：整張，imgsz640、confidence0.25【對照起點】
│  │  │  ├─ B：重疊切圖 → 放大辨識 → 還原座標 → 去重【固定倍率對照】
│  │  │  │  ├─ 384px：pooled TIoU0.509；small GT recall0.736
│  │  │  │  ├─ 320px：pooled TIoU0.537；small GT recall0.626
│  │  │  │  ├─ 256px：pooled TIoU0.559；逐圖平均0.627
│  │  │  │  ├─ 192px：pooled0.705；逐圖平均0.725；高密度逐圖平均0.690
│  │  │  │  ├─ 128px：pooled0.700；逐圖平均0.732【固定倍率目前最佳】；中密度0.487
│  │  │  │  └─ 96px：pooled0.580；逐圖平均0.652【停止加大倍率】；中密度降到0.204
│  │  │  │     └─ 全圖候選保留；tile拒切邊；polygon NMS 去重
│  │  │  ├─ 逐框 crop 重檢【已驗證；不採用】
│  │  │  │  ├─ 每圖最多 4／8 個低信心框，框範圍向外擴 2 倍，從原圖裁切重檢
│  │  │  │  ├─ 對照同數量、同尺寸的均勻位置 crop；完整 265 張 val，場景群組配對 bootstrap
│  │  │  │  ├─ crop-only 逐圖平均0.466／0.465；均勻 crop0.476／0.471；固定128px為0.732
│  │  │  │  └─ 加在固定128px後降為0.725／0.722；逐框候選不優於均勻 crop，停止此簡單策略
│  │  │  ├─ 粗掃導引 ROI【完整265張已跑；同 crop 預算對照；未重訓】
│  │  │  │  ├─ ROI 分數：框中心密度、sum(1-confidence)、兩者相加
│  │  │  │  ├─ K=8：候選密度0.544 vs 均勻0.524；25%覆蓋混合0.539
│  │  │  │  ├─ K=16：候選密度0.599 vs 均勻0.576；25%覆蓋混合0.596
│  │  │  │  ├─ 舊 validation 的場景 bootstrap 95% CI 跨0；中／高密度提升集中於1／2個場景
│  │  │  │  ├─ 固定總預算跨圖重分配：validation K8 +0.015、K16 +0.019，兩者區間跨0
│  │  │  │  ├─ 12個模型未見場景：K8 -0.008（區間低於0）；K16 +0.004（區間跨0）
│  │  │  │  └─ 新場景未重現穩定增益；不採用動態跨圖派送，固定128px仍最佳0.732
│  │  │  └─ 高密度新場景確認待補；本輪未見場景樣本沒有≥50片圖
│  │  ├─ 1.3a 全圖候選 × tile-only來源消融【已跑；同權重、完整265張】
│  │  │  ├─ tile-only：逐圖平均0.367／pooled TIoU0.650；稀疏圖幾乎無候選
│  │  │  ├─ full＋tile：逐圖平均0.732／pooled TIoU0.700；場景配對差+0.694（95% CI +0.532至+0.831）
│  │  │  ├─ 稀疏圖逐圖平均0.001→0.813；高密度0.676→0.684，幾乎持平
│  │  │  └─ 保留全圖＋tile；tile是補充，不可取代全圖
│  │  │  ├─ 1.3b 切片訓練【三種控制均未提升；開發驗證】
│  │  │  │  ├─ 全量tiles：逐圖平均0.698→0.633；mixed多17倍optimizer steps，計算量混淆
│  │  │  │  ├─ 約等步數：0.698→0.362；mixed僅2 epochs，短於3 epochs warmup，視為欠訓練、不可作結論
│  │  │  │  ├─ 等84張／5 epochs／105 steps：原圖重複控制組0.750，原圖＋27正／27負tile為0.649
│  │  │  │  ├─ 等步數分支pooled TIoU0.741→0.581；稀疏圖略升，中／高密度下降
│  │  │  │  └─ 目前不採用此切片訓練配方；單seed、30訓練場景，需更大且多seed驗證
│  │  │  ├─ 尺度對照：整張 imgsz1024
│  │  │  └─ 門檻對照：整張 confidence0.10
│  │  │
│  │  ├─ 1.4 幾何驗證層【已跑；這版不採用】
│  │  │  ├─ 尺寸、長寬比、矩形程度：只用 train 估計寬鬆範圍
│  │  │  ├─ 同圖鄰近面板大小／長邊方向一致性
│  │  │  ├─ filter-only：A0.301→0.299；B3200.537→0.487
│  │  │  └─ gap recovery：A→0.353；B320→0.505，仍低於B320
│  │  │     └─ 不憑空按格子生成面板；目前未實作完整行列格點模型
│  │  │
│  │  └─ 1.5 組合消融【本輪主要四組；同一份完整 val】
│  │     ├─ A：整張＋四邊形
│  │     ├─ B：320px 切圖＋四邊形
│  │     ├─ C：A＋幾何驗證／前景補漏
│  │     └─ D：B＋幾何驗證／前景補漏
│  │        └─ 報 TIoU、真正 TP/FP/FN、大小／密度／場景分層、耗時
│  │
│  ├─ ② SAM 類分割【待測；尚無我們的實測結果】
│  │  └─ 候選框／提示 → 描邊；先驗證能否將密集小面板分開
│  │
│  └─ ③ 直接預測角點／Poly-DETR 類【待測；尚未導入／訓練】
│     └─ 省掉 mask→角點誤差；面板適用性與成本仍未確認
│
├─ 第 2 層：有框以後，判斷是否異常
│  ├─ EO：solar_panel／crack【GT crop 紋理分類初測已跑；端到端待做；平台 crack 仍 0】
│  │  ├─ HOG＋灰階直方圖＋梯度統計、linear SVM；只用 train 場景 fit
│  │  └─ held-out 只有9個 crack／2場景：TP4 FP3 FN5，F1 0.500；GT panel oracle crop，不是定位分數
│  └─ IR：solar_panel／hotspot
│     ├─ q99－median 等規則【場景留一驗證已跑；跨場景不穩；平台 hotspot 仍 0】
│     │  ├─ train場景 LOO：M0 F1 0.481，M1 F1 0.483
│     │  └─ 固定scene-val M0：GT panel crop F1 0.099；自動面板候選端到端 F1 0.022
│     ├─ GT-crop 條件測試【定位已知；不可當端到端結果】
│     └─ 自動框完整 val【已跑；144 GT hotspot，只有2個匹配】
│        └─ 現階段先補跨場景與偽色域穩健性；不可用 train-LOO 或 GT-crop 代替端到端分數
│
├─ 第 3 層：有效異常配對以後，生成原因文字
│  ├─ 高頻句／每筆代表句／場景等權句【場景 OOF 已跑】
│  │  └─ hotspot 代表句 raw 0.77868／rescaled 0.51084；非平台文字分
│  ├─ Claude：文字語料探索＋成因分群【已跑探索】
│  ├─ Claude：GT 面板特徵、跨場景近鄰判成因 → 選句【已跑探索】
│  │  └─ 成因 65.3%；raw 0.812 vs 固定句0.798；需端到端獨立驗證
│  └─ 平台 v2 只換文字【已提交失敗；文字 0、總分0.0643389】
│     └─ 不再把條件文字相似度直接當平台 F1_TEXT 預測
│
└─ 旁枝 P：IR 影像前處理／偽色 domain shift
   ├─ 黑白 IR 原圖【目前對照；train 沒有同類偽色影像】
   ├─ 偽色偵測 → 反推 palette【200 test IR；處理研究】
   │  ├─ 一般灰階：模擬 hotspot AUC 約0.770
   │  ├─ 線性灰階拉伸：約0.773
   │  ├─ palette inversion：約0.702
   │  ├─ 直方圖對齊：約0.968【舊探索值：160張含hotspot圖、GT框、跨scene、ties未處理】
   │  └─ 新固定scene模擬偽色診斷【265 val圖／121純正常圖；GT面板】
   │     ├─ raw灰階 AUC 0.995／AP 0.534／固定門檻 F1 0.099
   │     ├─ palette inversion＋train-only CDF：AUC 0.988／AP 0.691／F1 0.279
   │     └─ 代價：FP/千正常板 2.40 → 60.17；OpenCV Inferno近似色表，不可當真實test成績
   ├─ 文獻查證【Claude Sonnet web search＋原始頁抽查】
   │  ├─ PV偽色反轉／CDF matching：未找到直接驗證研究
   │  ├─ 圖表色表反推有先例，但需圖例或圖表域資料
   │  └─ PV跨場景domain shift：研究支持scene holdout；未解決未知palette
   ├─ 黑白影像增強探索：global equalization／CLAHE
   │  └─ 條件特徵 AUC 原圖約0.998／global EQ0.785／CLAHE0.970
   └─ 接入點：可能影響第1層定位與第2層熱點特徵
      └─ 本輪不混進四組定位對照，避免同時改影像與推論造成歸因混亂
```

## 第一層三分支的實際比較

| 模型分支 | 實際執行 | 完整場景 val 成效 | 目前決策 |
| --- | --- | --- | --- |
| ① 公開 YOLO 太陽能板模型＋微調 | 已完成 | 固定切圖192／128px逐圖平均0.725／0.732；ROI 舊 validation 約高0.02，但12個未見場景未重現穩定增益 | 不採用跨圖動態預算；固定128px仍最佳，密集未見場景需另測 |
| ② SAM | 未跑 | 無 | 保留分支，不宣稱優於① |
| ③ 直接角點模型 | 未跑 | 無 | 保留分支，尚未確認投入必要性 |

參考基線不算上述三個模型分支：原影像前景連通區 → 四邊形為 0.276557。GT 種子 oracle 最佳約0.954，只是診斷上限，test 沒有種子可用。

## 每次實驗節點必須留下

- 父節點、只改哪個步驟、固定的權重／資料／門檻。
- train 校準與 val 評估的界線；是否碰過競賽 test。
- 主要成效、分層漏框／誤框、耗時；是否有真實平台回報。
- 決策：保留、走這條、停止，或需要下一輪驗證。尚未執行的節點沒有數字。

## 原始證據與方法來源

- [定位 pilot 與完整 val](LOCALIZATION_PILOT.md)、[現有完整驗證原件](../artifacts/experiments/desktop-pilot-fullval-1012/)
- 本輪：[結果報告](LOCALIZATION_ABLATION.md)、[程式](../src/localization_ablation.py)、[Windows runner](../scripts/windows_localization_ablation.ps1)。完整 JSON 與逐圖診斷封存在 GitHub Release。
- 自適應放大：[逐框裁切實驗報告](逐框自適應裁切實驗_2026-10-13.md)、[runner](../src/localization_adaptive_crop.py)、[完整逐圖比較](../artifacts/experiments/localization-adaptive-crop-1013/)。
- 粗掃 ROI：[完整報告](粗掃導引ROI與固定覆蓋實驗_2026-10-14.md)、[runner](../src/localization_coarse_roi.py)、[逐圖結果與選區紀錄](../artifacts/experiments/localization-coarse-roi-1014/)。
- 固定總 crop 預算跨圖重分配：[實驗報告](../reports/固定總crop預算跨圖重分配實驗_2026-10-14.md)、[validation／未見場景原始結果](../artifacts/experiments/localization-global-budget-1014/)、[未見場景 runner](../src/localization_global_budget_unseen.py)。目前不採用，K=8 未見場景分數低於均勻分配，K=16 差異不確定。
- [IR baseline](IR_BASELINE.md)、[文字 OOF](TEXT_BASELINE.md)、[平台失敗分析](PUBLIC_V2_REVIEW.md)
- [Claude 探索紀錄](LOG.md)、[偽色實驗](../artifacts/eda/pseudo_sim.json)、[增強實驗](../artifacts/eda/gray_enhance_sim.json)
- [SAHI 原論文](https://arxiv.org/abs/2202.06934)、[作者切圖說明](https://github.com/obss/sahi/blob/main/docs/guides/sliced-inference.md)、[Ultralytics 推論參數](https://docs.ultralytics.com/modes/predict)

本輪採 SAHI 的切圖概念，自行接既有 Ultralytics mask 與多邊形去重，**不是直接使用 SAHI 套件**。保留多邊形是為了避免斜放面板的軸對齊框互相重疊而被當重複框。

偽色 AUC 的資料範圍與指標不同於完整 val；模擬條件、GT 框、含 hotspot 圖片選取與歷史資料曝光會限制推論。記錄研究候選不代表已可拿去提高平台分數。
