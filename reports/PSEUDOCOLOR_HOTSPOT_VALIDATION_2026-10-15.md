# 偽色 IR 熱點前處理：文獻與場景保留驗證

日期：2026-10-15。程式在 Windows RTX 5080 桌機執行；本輪是 CPU 影像處理，沒有訓練神經網路、讀取 test 標註或上傳提交。

## 先前的 0.968 到底是什麼

它是模擬 inferno/JPEG 後的熱點面板排序 AUC，不是平台分數、F1 或可部署門檻。舊腳本只抽 160 張「含 hotspot」的 train IR 圖，依 GT 完整多邊形取 `p99 - median`，再用已知 inferno LUT 反查並對齊 CDF。樣本跨越 scene split、沒有純正常影像，且舊 AUC 以雙重 argsort 計算，沒有正確平均 ties。它只能說明已知模擬色表下有排序訊號，不能證明真實 200 張偽色 test 可用。

Sonnet 的唯讀審查也指出，舊模擬和正式熱點 extractor 不同：舊流程用完整 GT 多邊形、至少 20 像素、全圖面板中位數相對量；正式流程把多邊形內縮 3%、排除背景、至少 8 像素，另有鄰板特徵和偽色拒絕條件。新驗證統一使用正式 `hotspot_baseline.extract` 的 M0 特徵，降低這個口徑差異。

## 新對照的設計

- 固定 `data/split.json`：781 train 圖、265 val 圖，scene group 不交叉；SHA-256：`464b1b4f19689d6f8c2aee3316cba8d2775d11e3461bbcef700e9d8f4ee0eaaa`。
- 參考 CDF 只由 train partition 的非背景 IR 像素建立；M0 門檻只由 train 原始灰階校準，為 60.25。
- val 的 265 張 IR 全部納入，其中 121 張完全沒有 hotspot。每張 val 灰階圖模擬 per-image q05/q90 → Inferno → JPEG Q90，再比較原灰階、一般亮度灰階、palette inversion、palette inversion + train-only CDF 對齊。
- 四種方法均在相同的 11,794 片有效 GT 面板上計算；144 片 hotspot。另有 1 個面板因任一轉換後內部像素不足而從四組共同排除。
- 門檻不在 val 重調。報告同列 tie-aware ROC-AUC、AP 和固定門檻下的 F1、召回、每千正常板誤報及逐 scene 指標。

## 結果

| val 方法 | tie-aware AUC | AP | 固定 train 門檻 F1 | 召回 | TP / FP | 每千正常板 FP |
|---|---:|---:|---:|---:|---:|---:|
| 原始灰階 | 0.9951 | 0.5343 | 0.0994 | 6.25% | 9 / 28 | 2.40 |
| 偽色直接轉亮度灰階 | 0.9919 | 0.6548 | 0.2141 | 99.31% | 143 / 1,049 | 90.04 |
| 偽色 palette inversion | 0.9819 | 0.5357 | 0.2554 | 94.44% | 136 / 785 | 67.38 |
| inversion + train-only CDF | 0.9880 | 0.6914 | 0.2790 | 95.14% | 137 / 701 | 60.17 |

CDF 對齊在這個合成情境下提高了固定門檻的召回與 F1，卻把正常面板誤報放大約 25 倍。AUC 看起來都很高，不能代替操作點：排序和固定門檻的落差非常大。各方法逐 scene 的數字保存在原始 JSON。

## 解讀與限制

1. 這是「已知 Inferno LUT、單一模擬器」的 scene-held-out 壓力測試，不是真實偽色 test 的驗證。模擬只從 val 圖像像素分位數產生轉換，不讀標籤；但仍不涵蓋未知 colormap、相機 AGC、色帶疊字、JPEG 來源差異或跨場景熱分布。
2. 為了沿用桌機已有 OpenCV 環境，這次以 OpenCV Inferno LUT 近似先前 matplotlib LUT，兩者非逐值相同。這個細節也記在 JSON。
3. 使用 GT polygons 隔離分類／前處理誤差，沒有測自動定位與最終 TIoU；不等於端到端或排行榜分數。
4. 新結果不支持直接把 CDF 對齊當成部署方案。下一步先檢查 200 張無標註偽色圖的色帶／像素色彩曲線、palette 是否單一，以及不同反轉方法的預測一致性；再以多種 LUT 合成、同一 scene split 比較 false positives。沒有真實 test 標註前，不宣稱精度。

## 文獻搜尋結論（Claude Sonnet 搜尋，另以原始論文頁抽查）

- 沒找到直接驗證「PV 偽色 IR → LUT 反轉 → train CDF matching」的研究。CDF matching 在本專案仍是待驗證假設。
- Poco et al. 的 bitmap colormap 還原以已知圖例位置與 OCR 為前提，證明圖例可協助反推出色彩映射，但不是無圖例熱像的直接解法。
- Yuan et al. 以 64K 合成／真實可視化圖表訓練 colormap 預測器；主題是圖表而非熱像，可作未知 palette 推估的靈感，不能直接搬來用。
- Corley et al. 的大規模 PV 航空熱紅外流程採灰階熱圖、局部直方圖等化／自適應閾值和 max-median 局部熱點判斷，並強調跨地理場域多樣性；它支持「局部相對熱度＋場景泛化」值得做，沒有測偽色反轉或 CDF matching。
- Bommes et al. 將 PV IR 缺陷明確當成跨電廠 domain shift，使用 supervised contrastive representation + kNN，在四個資料集的跨域組合報告 AUROC 0.733–0.966。對我們的啟示是驗證要按場景分組，單一圖像隨機切分容易高估；它沒有解決偽色 palette。
- 因此現在最好的低成本順序是：先盤點真實偽色圖的 palette／色帶；若 mapping 可識別，再測相應逆轉與 train-only 校準；若 palette 不同或不可識別，測多 LUT 增強／色彩不變特徵，不預設一種 Inferno inversion 能通吃。

## 檔案

- 可重跑程式：[src/pseudocolor_hotspot_validation.py](../src/pseudocolor_hotspot_validation.py)
- 完整逐 scene 數據：[report.json](../artifacts/experiments/pseudocolor-hotspot-1015/report.json)
- 原始 0.968 舊實驗：[pseudo_sim.json](../artifacts/eda/pseudo_sim.json)

## 來源

- Poco, Mayhua, Heer, [Extracting and Retargeting Color Mappings from Bitmap Images of Visualizations](https://idl.uw.edu/papers/extracting-color-mappings), IEEE TVCG / InfoVis 2018, DOI: 10.1109/TVCG.2017.2744320.
- Yuan et al., [Deep Colormap Extraction from Visualizations](https://arxiv.org/abs/2103.00741), arXiv:2103.00741, 2021.
- Corley et al., [Aerial Infrared Health Monitoring of Solar Photovoltaic Farms at Scale](https://arxiv.org/html/2503.02128v1), arXiv:2503.02128, 2025 preprint.
- Bommes et al., [Anomaly Detection in IR Images of PV Modules using Supervised Contrastive Learning](https://onlinelibrary.wiley.com/doi/10.1002/pip.3518), Progress in Photovoltaics 30(6), 2022, DOI: 10.1002/pip.3518.
