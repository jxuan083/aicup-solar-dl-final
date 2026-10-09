# 太陽能熱像：面板內、近鄰與較大鄰域的相對異常分析

研究日期：2026-10-08～2026-10-09。僅研究與方法設計，未執行本機實驗。`k=2/6/12`、Q95、MAD 門檻、方向篩選值均為本專案建議，不是文獻固定參數。

## 1. 原始研究是否支持「先比旁邊兩片，再比更大範圍」？

### Takeaway

支持多層次相對比較的原理；文獻已有 panel 與 array 兩層 robust statistics。找不到證據證明「恰好兩片」最佳，兩片只能提供近鄰對照，不能作穩定母體估計。

### Cited Findings

- **SunMap，2023-02-10 公開**：§2.5 使用 median、biweight midvariance（BWMV）和 MAD，分 array-level 與 panel-level。§2.6 的有效 hotspot 條件包含至少 3 張熱像重現，以及對鄰域的溫差超過門檻；文中舉例 10°C。這依賴校正熱像與多視角對應，不是單張 JPEG 的直接規則。[原論文與出版日期](https://www.mdpi.com/2504-446X/7/2/129/xml)、[作者所屬大學保存的原文 PDF](https://gredos.usal.es/bitstream/handle/10366/153331/Art%C3%ADculo%203.pdf?isAllowed=y&sequence=4)
- SunMap Eq.5 定義 `MAD = median(|Dif_i − median(Dif)|)`；BWMV 用 `U` 與 `9 MAD` 做尺度，`|U|>1` 的權重設為 0。PDF 的 `μ_i`／`x_i` 記號混用，不建議未釐清就逐字移植 Eq.3–4；本專案可先直接用標準 MAD。[SunMap 原文 §2.5](https://www.mdpi.com/2504-446X/7/2/129/xml)
- **Corley 等人，2025-03 arXiv v1（精確日未在本次查證）**：原論文指出判別熱點需要附近面板溫度脈絡；§3 的 safety hazard detection 將面板切小格，使用 `max(T) − median(T)`，並以鄰近 cells 的 5°C 相對升溫作其系統定義。另有 panel median／mean／max 對 site baseline 的比較。[原論文 §3](https://arxiv.org/html/2503.02128v1)、[版本日期](https://arxiv.org/abs/2503.02128)
- **Montañez 等人，2020-10-14 公開**：每片 panel 獨立作溫度統計，閾值為 `th=μ_T+σ_T`，標記 `T>th`。其溫度矩陣 T 與顯示影像 I 明確分開；驗證主要展示案例，不能拿其結論當本競賽高精度保證。HTML Eq.6 缺少平方，實作標準差時應採標準定義。[原論文 §III-B／III-C](https://arxiv.org/html/2010.07356v1)、[公開日期](https://arxiv.org/abs/2010.07356)
- **Kaya 等人，2026-09-29 公開**：`ΔI_mean = mean(I_H) − mean(I_B)`，B 排除候選 H；資料為 8-bit intensity，作者明說不是 °C。內縮 panel mask、coverage ≥0.4 與 local-background filtering 的方法適合無訓練候選抽取；只驗證 5 張公開＋4 張實拍，使用 image-derived pseudo-reference。這與其他研究筆記的「Kaya local-background 九圖」是**同一篇、同一份證據**。[原論文 §2.3、limitations 與出版日期](https://www.mdpi.com/1424-8220/26/19/6163)

### Inferences

- 小格／cell 對照檢出面板內局部 hot spot；整片 panel 對近鄰檢出整片偏熱；擴到 row／array 可發現成串異常。三者要分開輸出，否則整串都熱時兩個近鄰同樣偏熱，會互相掩蓋。
- 若只是所有像素 `>μ+σ`，即使健康均勻區有雜訊也可能產生高尾像素，不能因此直接把整片判成 hotspot。需要連通熱區面積、局部對照、形狀與場景分組 val 檢驗。
- 來源支持「相對脈絡」，未支持固定順序「近2沒差才看更大」。建議同時計算多尺度，再比較近鄰與大鄰域的落差，避免近鄰一起壞就提前判正常。

### Gaps

- 未找到可直接下載、重現 SunMap anomaly robust statistics 的官方開源程式；現階段主要依原文公式，而非經驗證的作者程式。
- SunMap 使用三張重現的條件無法在目前單圖流程完整復現；本專案不應偷偷把近重複 train 同場景資料當 test 多視角驗證。
- 沒有找到公開標準要求採 `k=2`；任何固定 k 需視面板數與可見鄰域調整。

## 2. 官方量測條件與 JPEG 表示限制是什麼？

### Takeaway

目前應稱「相對亮度／色表位置異常」，不能直接稱為 5°C 或 10°C 溫升。鄰域比較可抑制共同背景偏差，但不能排除反射、陰影與不同方位造成的局部差異。

### Cited Findings

- IEC 官方頁確認 **IEC TS 62446-3:2017** 定義運轉中 PV 的戶外紅外巡檢，規範量測設備、環境、程序與熱異常矩陣；公開頁並未提供完整條款。這次未取得 IEC 官網可公開讀取的完整 ΔT 矩陣，未採用轉售商／轉載全文當規範證據。[IEC 官方規格頁](https://webstore.iec.ch/en/publication/28628)
- IEA PVPS 的官方實務報告在 drone IR 段落建議穩定、面板平面上最低 600 W/m² 光照與 max. 3cm/pixel，並建議設備符合 IEC TS 62446-3。這是 IEA 的公開 guidance，不等於我們已逐項審核 IEC 全條文。[IEA-PVPS Task 13 原報告](https://iea-pvps.org/wp-content/uploads/2021/04/IEA-PVPS-T13-24_2021_Qualification-of-PV-Power-Plants_report.pdf)
- FLIR 原廠量測手冊指出溫度校正需 emissivity、反射表觀溫度、距離、相對濕度與大氣溫度；相機收到的不僅是目標自身放射。Level／Span 是顯示調節，不能據此當成不同影像共用攝氏尺度。[FLIR 原廠量測手冊 §18](https://support.flir.com/docdownload/assets/web/27eh/en-us/T505000.xml.html)
- FLIR 原廠太陽能檢測說明列出淺角度、日照隨時間變動、太陽／雲／建物反射、局部遮蔭是量測誤差來源；風吹造成對流冷卻，減少熱梯度。其熱像案例也說明大範圍溫升未必能單憑一張圖區別故障與反射／陰影。[FLIR 原廠應用說明 PDF](https://support.flir.com/appstories/AppStories/Electrical%26Mechanical/Testing_solar_panels_EN.pdf)
- SciPy 官方 `median_abs_deviation(..., scale='normal')` 以約 0.67449 為除數，相當於 `1.4826×MAD` 的常態尺度校正；這不是任意分布下的真實溫度標準差。[SciPy 官方 MAD 文件](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.median_abs_deviation.html)

### Inferences

- 灰階映射若在同一張圖是同一個正斜率 affine 函數 `I=aT+b`，median-centered／MAD-normalized 比較可抵消 a、b；若套 non-linear colormap、CLAHE、飽和剪裁或未知 camera AGC，則沒有這個保證。
- 不宜對每片 crop 各自 min-max normalize：會把整片偏熱訊號消掉。保留同影像共同 intensity 尺度；幾何裁切可矯正透視，但統計要排除邊框／黑填補像素。
- 對 test 偽色 IR，RGB→一般 luminance 不能保證與溫度單調。若已知色表，可在色表曲線上反查相對位置並記錄重建誤差；未知色表時保留「mapping uncertain」旗標，不把反查結果當攝氏。
- 同方向、同列、相近大小／視角的 panel 優先作 peers，可減少條件差異；這是我們依量測影響提出的匹配策略。圖上「同列」不等於電氣「同 string」，沒有接線 metadata 不得宣稱 string-level 診斷。

### Gaps

- 目前不知道競賽 JPEG 是否保存原始 radiometric metadata／溫度矩陣、每圖是否相同 AGC 與色表；先查檔案與官方資料說明，不能把像素值自行標成°C。
- 沒有日照、風、發射率與視角量測，無法完成物理巡檢認證。這不妨礙做競賽異常分類，但應將輸出視為 image anomaly score。

## 3. 可直接執行的無訓練多尺度 pilot

### Takeaway

首輪用已標注 train 的 GT polygons 隔離定位誤差，只評估 IR hotspot 分類；再改用預測 polygons 衡量端到端衰退。建立可解釋多尺度分數，先與只看面板內的 baseline 比較，通過 grouped val 才納入正式 pipeline。

### Cited Findings

- 原始 SunMap 的 panel／array 雙層梯度統計、Corley 的 max-median 與 Kaya 的 panel內 local contrast 支持這個 pilot 的方法基礎，三者依據互不相同。[SunMap](https://www.mdpi.com/2504-446X/7/2/129/xml)、[Corley](https://arxiv.org/html/2503.02128v1)、[Kaya](https://www.mdpi.com/1424-8220/26/19/6163)

### Inferences

以下公式、k 與掃描範圍全部為**本專案提議**。設 `P_i` 為排除邊框後的有效 panel 內部，`I` 為同影像共同表示，`m_i=median(I[P_i])`。

1. **面板內局部分數**：`C_i=Q95(I[P_i])−m_i`。另算 cell-size 相對窗口的 `R(p)=I(p)−median(I[B_p])`；`B_p` 只取同面板內、排除候選熱點的局部環。用熱區連通面積、峰值、Q95 與 `C_i` 描述局部 hotspot。Q95 比 max 避免單像素尖峰，但 tiny hotspot 可能被 Q95 掩蓋，因此 max／Q99 是必要消融。
2. **左右近兩片**：`D_i,2=m_i−median(m_j:j∈N_i,2)`。優先同列左右各一片；只有一片就記 n=1，不虛構另一片。兩片差異大時，輸出 `peer_disagreement=|m_left−m_right|`，而不是用不可靠 n=2 MAD 作置信度。
3. **擴到 6／12 個相似 peers**：`D_i,k=m_i−b_i,k`；`b_i,k=median(m_j:j∈N_i,k)`；`s_i,k=max(1.4826 median(|m_j−b_i,k|), ε)`；`Z_i,k=D_i,k/s_i,k`。建議 k=6/12、至少有效 n≥4 才報 Z，低 n 留 D／缺失旗標。`ε` 取同影像有效 panel內 robust variation 的小比例或顯示量化下限，避免 MAD=0 爆分；比例以 train folds 固定。
4. **條件化鄰居**：centroid 距離用 panel 短／長邊尺度正規化；可試 orientation difference ≤15°、面積比 0.5–2，並排除低品質、邊框不足與明顯遮蔭候選。這些數字是 pilot 範圍，須和不篩選 KNN 對照；不能用 train 的 `solar_panel` label 事先選健康 peers，test 沒有這種資訊。
5. **讀取尺度組合**：`C高、D低` 對應局部亮斑；`C低、D2/D6高` 對應整片偏亮；`D2低、D12高` 對應周圍一起偏亮。只當可觀察特徵，不直接推斷短路、裂縫或 string 故障成因。

| 對照 | 要測的假設 |
|---|---|
| M0：僅 panel內 C 與面積 | crop 內熱點 baseline |
| M1：M0＋近2 D／disagreement | 使用者的近鄰想法是否有增益 |
| M2：M1＋6／12 peers D／Z | 近鄰同時異常時，大鄰域能否找回漏判 |
| M3：M2＋同方向／同列篩選 | 較公平的 peers 是否減少正常視角梯度誤報 |
| M4：raw shared scale vs CLAHE；灰階 vs 色表反查 | 表示處理是否破壞跨panel相對比較 |

- 無訓練指不訓練 CNN；閾值仍需 train-fold 校正。先保存原始分數／features，不在整個 val 上挑最佳門檻後宣稱是泛化結果。建議 train folds 掃 Z=2/3/4、相對窗口半徑與內縮 2%/5%；每次只變一組，fold外評分。
- 回報 hotspot AUPRC、固定 recall 下 precision、逐場景 FP、small／border 分層；bootstrap 以場景為抽樣單位。至少 M2/M3 相對 M0 的 grouped-fold 增益方向穩定，再接 predicted polygons 測 end-to-end TIoU/class score。
- 看最嚴重 FP/FN 圖時，只查看 train/val；黑外背景永遠排除，避免 kNN 混進非panel暖背景。全串異常、健康同列漸變、反射亮斑、tiny hotspot、左右只剩一鄰居各列一類失敗案例。

### Gaps

- 這份 pilot 尚無實測分數；無法先給合理 precision 或保證超過分類 CNN。
- 缺 cell grid 標注，窗口尺寸只能依相對 panel 短邊掃描；tiny panel 的 cell-level統計可能不足解析度，需以 panel-level 分數為主。
- 原始研究的無訓練流程不是本競賽最佳閾值來源；最終判別與文字成因仍須驗證官方 class 定義與原因標注。
