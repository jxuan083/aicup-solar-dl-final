# 太陽能熱像：局部鄰域比較與全場上下文

查證：2026-10-08。只研究方法與公開實作，未執行本機資料實驗。本篇新增 Bommes 2022 的地理鄰域溫差、Kaya 2026 的局部背景濾除，並用 EL 多尺度模型說明「學習上下文」與「計算鄰居溫差」的差異。

## 1. 「先 zoom 到兩個相鄰 cell／panel，再跟周圍比」是否正確？

### Takeaway

**抓到「相對周圍是否異常」的精神，但文獻沒有固定兩個 cell 或兩片 panel 的通用流程。信心高。** 三種不同單位容易混在一起：panel 內局部網格、附近多片 panel 的統計、包含多片 panel 的影像 tile。放大影像方便觀看，不等於演算法新增熱測量。

### Cited Findings

- Corley et al.（2025-03 arXiv；CVPRW 2025）的 §3 **Safety Hazard Detection**：每片 panel 細分 smaller grids，以區域最大與中位溫度差判熱點，文中描述相對 neighboring cells 超過 **5°C**；邊緣 buffer zone 用於排除背景／分割誤差。**未公布 grid 尺寸、cell segmentation 或 buffer 寬度。** — [原文 §3](https://arxiv.org/html/2503.02128v1)
  原文短摘錄： “we employ a max-median thresholding approach, subdividing each panel into smaller grids.” 原文接著定義比較區域的 maximum 與 median temperature；沒有「兩個 cell」或「兩片 panel」設定。— [Safety Hazard Detection](https://arxiv.org/html/2503.02128v1)
- 同篇 **Pre-Processing** 是另一件事：ortho-level 線性拉伸與異常值濾除 → **1024×1024 tile、25% overlap** → tile-level 線性拉伸並 clip `[0,1]`。Table segmentation 限制 panel 區域並排除熱背景；YOLOv5 偵測異常，之後配對到 panel。原文未說固定取兩片 panel、或把 panel crop 擴大固定倍率。— [原文 §3](https://arxiv.org/html/2503.02128v1)
- Bommes et al.（2022-04-06 preprint；Progress in Photovoltaics 2022）用**半徑 7m 內多片 modules** 的最高溫度中位數作參考，不是固定兩片。— [原文 §III-F](https://arxiv.org/html/2204.02733)

### Inferences

- 精確白話說法：**先知道要評估的是哪片面板，保留它內部與外部的熱分布，再比較它的局部熱點、附近面板，以及較大場景的基準。** 每一層對應不同異常；這是上述方法的綜合，不是宣稱所有論文都採同一 pipeline。— [Corley](https://arxiv.org/html/2503.02128v1)、[Bommes](https://arxiv.org/html/2204.02733)
- `cell` 是 panel 裡的電池單元；`module/panel` 是整片面板。幾個像素或 grid 不必然等於一個實體 cell。Corley 的公開文字只足以重現 max–median 的概念，不足以重現精確 cell-level implementation。— [Corley §3](https://arxiv.org/html/2503.02128v1)
- 若上一輪把「context-aware boundary padding」解釋成「擴大 crop 看周邊」，應修正：該段的實際敘述是**排除邊界 buffer 的假警報**；未知是否另外提供擴大 crop 給模型。— [Corley Safety Hazard Detection](https://arxiv.org/html/2503.02128v1)

### Gaps

- Corley 未公布安全規則的 grid／buffer 具體大小、max–median 計算的全部細節、完整系統 code。不可憑空填成「兩個 cell」或「裁兩片 panel」。
- 若原資料僅 RGB 熱像，沒有 radiometric temperature 與顯示尺度，就不能直接移植 `5°C` 門檻。偽色亮度還可能不單調，先確認 scalar 的可信度；詳見先前 thermal.md。

## 2. 兩個新增原始方法究竟如何比較鄰域？

### Takeaway

**Bommes 的方法是真正的鄰近面板溫差；Kaya 的方法是候選熱點周圍的像素亮度背景。兩者都屬手工統計，不是模型自行學會「先 zoom 再比較」。** 前者有完整公開工具与實體溫度，後者很新但驗證很小。

### Cited Findings

#### A. Bommes et al.：地理位置鄰域溫差（2022）

- 分割並追蹤 modules、透視校正，保留 **16-bit radiometric** crops；溫度統計前去除 crop 邊緣 **影像寬度的 5%**，避免框架／支架。每片 module 的統計值跨多張影像取平均，然後算 `delta[i] = Tmax[i] − median(Tmax[modules within 7m])`，用 delta 門檻做 anomaly prediction。— [原文 §II-C、§III-F/G](https://arxiv.org/html/2204.02733)
- 此研究 Plant A 的整體溫差分類 AUROC **74.31%**，CNN **78.04%**；不是溫差規則在所有瑕疵都更好。局部低梯度異常較難，均勻過熱群組也可能被局部差分抵消。— [原文 Table 4、§III-G](https://arxiv.org/html/2204.02733)
- 官方工具是 [PV-Hawk](https://github.com/LukasBommes/PV-Hawk)，MIT 授權，scope 為 module extraction／mapping；溫度視覺化在 **PV Hawk Viewer**，不要誤以為主 repo 自帶全部研究分類器。— [作者 README](https://github.com/LukasBommes/PV-Hawk)

```text
# 依論文明確公開的運算重述；不是已在本競賽實作
for each physical module i:
    collect all radiometric crops of i from tracked video frames
    remove border: 5% of image width
    Tmax[i] = mean(max_temperature(each retained crop))
for each module i:
    neighbor_baseline = median(Tmax of neighboring modules within 7 metres)
    relative_max[i] = Tmax[i] - neighbor_baseline
    predict anomaly by threshold(relative_max[i])
```

#### B. Hakan Kaya：Panel-aware local background filtering（2026-09-29）

- **training-free**：CLAHE → white top-hat → panel 區內 percentile threshold → components → inner-panel／coverage／local-background 濾除。Table 2 公布 CLAHE clip **2.0**、tile **8×8**、top-hat **17×17**、panel percentile **98.5**、local window **41×41**、inner erosion **31×31**、最小 panel coverage **0.40**。— [Sensors 原文 §2.3、Table 2](https://www.mdpi.com/1424-8220/26/19/6163)
- 周邊背景 B 排除候選 H，自身不污染參考；描述子 `ΔI_mean = mean(I[H]) − mean(I[B])` 是 **8-bit intensity contrast，並非 °C**，也不是獨立 accuracy 指標。— [原文式6–8](https://www.mdpi.com/1424-8220/26/19/6163)
- 驗證只有 **5 張公開圖＋4 張 UAV field 圖**，使用 image-derived pseudo-reference；作者明確稱 proof of concept，未做參數敏感度分析，不宣稱廣泛泛化。— [原文 Abstract、Limitations](https://www.mdpi.com/1424-8220/26/19/6163)

### Inferences

- **Bommes 適用性中**：方法可解釋，但本競賽若無 GPS／比例尺／raw temperatures，無法原封不動使用 7m 與攝氏門檻。可將「同一拍攝畫面中多個相近面板的 robust reference」作消融；改成 pixel／panel-distance 鄰域時應明確標成我們的 adaptation。— [Bommes §III-F](https://arxiv.org/html/2204.02733)
  實作候選可用同一 panel row 的幾何 adjacency，或以面板尺度正規化的中心距離找 nearest-k；`k` 與距離門檻只能由場景外驗證選擇。這是工程推論，不能稱為 Bommes 公布的 7m 演算法。
- **Kaya 適用性低至中**：41×41 是固定像素視窗，對近拍與遠拍含義不同；31×31 erosion 可能抹掉本競賽的小面板。只適合作候選／統計特徵參考，不能未驗證就直接上規則。它的 panel-aware 背景約束與既有非黑遮罩可互補，但黑背景不能納入平均。— [Kaya Table 2 與 limitations](https://www.mdpi.com/1424-8220/26/19/6163)
- 鄰域不一定正常；如果整排因同一 string 故障一起變熱，減去鄰域中位數可能看不出異常。保留 scene／row 基準與原始 scalar 特徵，別讓差分成為唯一 classifier 訊號。— [Bommes §III-G 的均勻過熱限制](https://arxiv.org/html/2204.02733)

### Gaps

- Kaya 出版社頁全文由搜尋索引取得；直接 open／PDF 回應限流，沒有取得可核验的程式碼或參數細節之外的完整執行環境。此篇方法存在且日期與 DOI 可查，但效果證據弱。
- Bommes 沒有公布適用於本競賽的通用 anomaly threshold。不能把某論文 AUROC 解讀成「固定門檻已達相同 F1」。

## 3. 多尺度模型是否等於顯式鄰居比較？對本計畫如何落地？

### Takeaway

**多尺度 receptive field／attention 讓模型看到更大範圍；不等於直接計算兩片面板的溫差。** 工程上可以分開比較「單片影像模型」、「多片 context 影像模型」、「顯式鄰域統計」，再判斷是否融合。

### Cited Findings

- 新增對照：Wang et al. **MFRAD**（Sustainable Energy Technologies and Assessments，2026-07，DOI 10.1016/j.seta.2026.105104）從預訓練 CNN 多層取 features，再用雙 GCT 融合並 adversarial reconstruction；異常分數由 feature／latent reconstruction error 組成。**資料是 EL 電致發光 cells，非 UAV thermal modules**，不能當成 IR 鄰近溫度比較的效果證據。— [出版社摘要與方法預覽](https://www.sciencedirect.com/science/article/pii/S2213138826002900)
- SolarIR-DETR（Scientific Reports 2026）原始頁摘要描述 multi-scale dynamic convolution、cross-level channel attention 與低／高頻 attention；這是 learned contextual feature processing，不是 `T(panel A)−T(panel B)`。本次出版社全文被登入／fetch 擋住，未核驗完整實作與 code，不列可重現推薦。— [原始論文 DOI](https://doi.org/10.1038/s41598-026-50451-z)
- Ramirez et al.（2024-06/07 preprint）是另一個傳統工程例子：Hough grid detection → panel quadrilateral → perspective rectification → contrast stretching；研究自行稱 position paper，主要報 grid detection 的初步結果，不是鄰近 panel 模型完成驗證。— [原始 PDF §IV/V](https://arxiv.org/pdf/2407.00544)

### Inferences

**建議遠端 pilot，尚未執行，也不是任何一篇論文的原樣配置：**

| variant | 输入 | 要隔離的問題 |
|---|---|---|
| C0 | 透視校正後單片 panel | 片內形狀與局部熱分布基線 |
| C1 | C0＋保留同圖 scalar 的內部 max／median／upper percentile | 片內對比是否有用 |
| C2 | C1＋同排列近鄰多片的 robust reference／分布 | 顯式 panel-to-neighbor 對比是否提升 |
| C3 | C0＋較大 context crop，並輸入 target mask | learned surrounding context 是否比統計有用 |
| C4 | C3＋C2 features | 兩種 context 是否互補 |

- crop padding／鄰居數沒有文獻給本賽事的最適值；在場景分組 val 小範圍比較，用可變 panel 尺度定义範圍，不能宣稱「兩片就是正確答案」。crop 要有 target mask，否則模型可能看到旁邊的 hotspot 卻錯把中心判異常。
- C2 的 reference 只取可比較的 panel 區域；不把純黑背景、框架、不同 tilt／強反射面板隨意混入。若 scalar 只是 display intensity，名稱用 `relative_intensity`，不要寫 `temperature_delta_C`。
- 保留局部與較大場景的特徵，並分層檢查整片熱、局部 hot cell、成排熱、邊界、近拍／遠拍。C2／C3 提升須在場景外 PR-AUC／固定 FP 的 recall 成立，不能以 train 或隨機 panel split 定案。
- 這些建議來自不同方法的限制綜合；**亮、比鄰居熱只是候選訊號，並非充分的故障診斷。** 需結合形態、拍攝／顯示條件與標註目標，才能判定競賽類別。— [Bommes 異常類型比較](https://arxiv.org/html/2204.02733)、[Kaya preliminary evidence](https://www.mdpi.com/1424-8220/26/19/6163)

### Gaps

- 本輪沒有比較任何 C0–C4 模型，不能給出最佳 context 尺寸、分數增幅或 GPU 時數。
- 以上基於公开论文公開到的資訊；MFRAD 是用來釐清概念的 EL 方法，SolarIR-DETR 全文未取到，不應與具有完整 methods／官方 repo 的 Bommes 混成同一證據等級。
