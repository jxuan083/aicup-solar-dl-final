# 文獻（2026-10-08 查）

技術報告須註明使用到的方法、模型與資料來源（競賽規則 4、9）。

2026-10-08 研究審查：以下區分已查原始來源、方法靈感與待核驗數字；文獻不等於本專案實測。詳見 [研究報告](../reports/太陽能%20面板%20核心分割%20計畫審查.md)。

## 評分
| 論文 | 重點 | 用途 |
|---|---|---|
| Liu et al., *Tightness-aware Evaluation Protocol for Scene Text Detection*, CVPR 2019 ([arXiv 1904.00813](https://arxiv.org/abs/1904.00813), [code](https://github.com/Yuliang-Liu/TIoU-metric)) | TIoU 另考慮未覆蓋／溢出；作者程式含 ≤1% 免罰、其他 GT 聯集、first-fit 與 IoU>0.5 配對；勿以簡化公式替代程式 | `src/evaluate.py` 是近似代理；需標記版本，作者參考模式也不是競賽 official kit |

## 太陽能板瑕疵
| 論文 | 重點 | 用途 |
|---|---|---|
| Corley et al., *Aerial Infrared Health Monitoring of Solar PV Farms at Scale*, CVPRW 2025 PBVS ([arXiv 2503.02128](https://arxiv.org/html/2503.02128v1)) | 6,155 座電廠；陣列分割 → 旋轉框面板偵測 → 瑕疵偵測的 cascade 大幅降誤報；資料多樣性比架構重要；熱像 tile min-max＋直方圖等化 | 支持「先面板、後分類」 |
| *Method of UAV Inspection of PV Modules Using Thermal and RGB Data Fusion* ([arXiv 2512.06504](https://arxiv.org/pdf/2512.06504), 2025-12) | 跨 colormap 一致性損失＋gated fusion 可作靈感；性能證據信心低：其 detection／RGB 配對／re-acquisition 與 [PVF-10 原作者分類資料](https://github.com/wangbobby1026/PVF-Dataset) 缺少可追溯銜接 | 只作待驗增強靈感；不使用 0.903／12–15% 作收益承諾 |
| Pinho et al., *Anomaly Detection for PV Modules Using Multi-Modal Data Fusion in Aerial Inspections*, IEEE Access 2025 | early fusion；[作者機構頁](https://www.inesctec.pt/index.php/en/publications?id=9901&reference=people) 可確認論文與約 95% 宣稱；[DOI](https://doi.org/10.1109/ACCESS.2025.3570815) 正文／對齊細節尚待取得 | 對齊後融合參考；不能直接轉移到本資料不同 FoV |
| REVL-PV, *From Prediction to Diagnosis* ([arXiv 2603.26776](https://arxiv.org/html/2603.26776), 2026-03) | 既有筆記稱 VLM 診斷框架與 93%；本輪未核驗指標、協定與可重現性 | 報告論述 |

## 偵測／分割方法
| 論文 | 重點 | 用途 |
|---|---|---|
| *SAM3 vs fine-tuned YOLO11* ([arXiv 2512.11884](https://arxiv.org/abs/2512.11884), 2025-12) | 既有筆記數字未於本輪重查；任務／資料與競賽 TIoU 不同，不能證明本專案 YOLO 路線較差 | 待核驗候選，不作改換架構的量化依據 |
| SAM 3 ([arXiv 2511.16719](https://arxiv.org/pdf/2511.16719), Meta 2025-11) | 既有候選；本輪未驗證模型／授權、提示能力或微調成本 | 邊界精修候選 |
| SAMRefiner, ICLR 2025 ([arXiv 2502.06756](https://arxiv.org/html/2502.06756v1)) | 粗 mask prompt 精修候選；本輪未核驗本任務可重現收益 | 邊界精修候選 |
| DBNet／PSENet（[DB 官方標籤](https://github.com/MhLiao/DB/blob/master/data/processes/make_seg_detection_data.py)、[DB 官方解碼](https://github.com/MhLiao/DB/blob/master/structure/representers/seg_detector_representer.py)、[PSENet 論文](https://arxiv.org/html/1903.12473v2#S3.SS3)） | DB 使用 A(1−r²)/L 內縮＋unclip；PSENet 多尺度核心逐步 BFS | 核心標籤來源；本專案 watershed 是自訂解碼，不是完整 DBNet |
| DBNet++ ([arXiv 2202.10304](https://arxiv.org/pdf/2202.10304)) / DPText-DETR ([arXiv 2207.04491](https://arxiv.org/pdf/2207.04491)) | 自適應特徵尺度／多邊形點偵測候選，本輪未深入審查 | 不能與單尺度 watershed 視為同一方法 |
| *Generalized deep learning model for PV module segmentation*, Solar Energy 2024 | [出版商摘要](https://www.sciencedirect.com/science/article/abs/pii/S0038092X24002330) 可確認 Mask2Former 語意分割；尚未取得全文確認「PV 專用 polygonization」 | 語意分割參考；polygonization 暫不作已證實方法 |
| SAHI 相關研究 | 切塊推論提升小而密物件召回 | 遠拍小面板 |

## IEEE VIS 2025（視覺分析，亦可用於資訊視覺化課）
| 論文 | 重點 | 用途 |
|---|---|---|
| Embedding Atlas (Apple, [arXiv 2505.06386](https://arxiv.org/pdf/2505.06386)) | 開源、大規模 embedding 互動散點＋密度分群 | 已用於 train/test 分布檢查 |
| AttributionScanner (TVCG) | 無 metadata 的模型失敗切片探索 | 分類器錯誤分析 |
| VISTA (TVCG 31(10)) | 驗證 foundation model 產生標註的品質 | pseudo-label 把關 |
| VisMoDAl | VLM 對影像劣化的穩健性分析，導出資料增強策略 | 增強策略（反光、色表） |
| Towards Difficulty-Aware Analysis of DNNs（短文） | DifficultyEyes 難例分析 | crack 難例 |
| OW-CLIP | 少量資料開放世界偵測，Crop-Smoothing | 少樣本參考 |

## 新增的直接方法依據（2026-10-08）

| 來源 | 可支持的結論 | 使用限制 |
|---|---|---|
| [scikit-image watershed](https://scikit-image.org/docs/stable/api/skimage.segmentation.html#skimage.segmentation.watershed)、[OpenCV 形狀函式](https://docs.opencv.org/4.x/d3/dc0/group__imgproc__shape.html) | watershed mask 限定域；平手依入列時間；watershed_line 留零線；minAreaRect 強制矩形，fitLine 可用 Huber | 核心不是精確內部分界；先測 GT raster 擬合與 binary CC oracle |
| [FLIR 熱像色表](https://www.flir.com/contentassets/b6112afa642447c0b424d933ce112f62/secret-to-good-thermal-image.pdf/)、[顯示映射](https://support.flir.com/docdownload/assets/web/27eh/en-us/T505473.xml-ch10.html)、[OpenCV 灰階公式](https://docs.opencv.org/4.x/de/d25/imgproc_color_conversions.html) | RGB gray 只算亮度，rainbow 亮暗非單調；熱像有不同顯示映射 | 灰階 rank 不還原熱順序；已知 LUT inverse 只估 index，保留 residual／confidence |
| [Bommes 跨場域 PV 研究](https://onlinelibrary.wiley.com/doi/full/10.1002/pip.3518)、[ModDrop](https://arxiv.org/abs/1501.00102) | 跨電廠驗證、模態缺失與噪聲穩健性有必要 | 支持場景 split、IR dropout／置換實驗；不能保證本資料融合提升 |
| [BERTScore 原論文](https://arxiv.org/abs/1904.09675)、[作者實作](https://github.com/Tiiiger/bert_score#usage) | contextual token 相似度；模型／層數／IDF／rescale 與版本會影響分數 | medoid 折內選、折外驗證；不是因果診斷正確性或官方上限 |
| [StratifiedGroupKFold](https://scikit-learn.org/stable/modules/generated/sklearn.model_selection.StratifiedGroupKFold.html)、[leakage](https://scikit-learn.org/stable/common_pitfalls.html#data-leakage) | 指定 group 不跨 fold、盡可能平衡；preprocessing 與參數選擇需隔離 val | embedding 群不保證真場域；每折列異常 scene 數，不足五折改 group holdout |

## 熱像鄰域與無訓練取色（2026-10-08～2026-10-09 查）

完整決策與待跑對照見[鄰域比較報告](../reports/太陽能%20熱像%20鄰域比較%20方法.md)。以下新增方法依據；不是本資料集實測。`k=2/6/12`、Q95與MAD門檻是本專案待驗證選項，沒有論文證明固定兩片最佳。

| 來源 | 原文具體依據 | 適用限制 |
|---|---|---|
| [Bommes et al. 2022 原文 §III-F/G](https://arxiv.org/html/2204.02733)、[PV-Hawk 作者工具](https://github.com/LukasBommes/PV-Hawk) | 16-bit radiometric module crops去除5%邊框，跨影像平均Tmax，再減7m鄰近modules的Tmax中位數 | 真正的鄰板比較；7m／攝氏不能直接套未知尺度JPEG。工具主要做extraction/mapping；局部差分會掩蓋共同過熱 |
| [SunMap 2023 §2.5–2.6](https://www.mdpi.com/2504-446X/7/2/129/xml) | panel／array雙層median、MAD、BWMV；hotspot要求至少3張熱像重現及相對鄰域溫差 | 校正資料、多視角前提；先借標準MAD，不直接照抄原文記號混用公式 |
| [Corley 2025 §3](https://arxiv.org/html/2503.02128v1) | 小grid max–median、鄰近cells的5°C相對升溫；邊緣buffer排除假警報 | 修正先前理解：buffer不等於擴大crop看鄰板；grid／cell實作與buffer大小未公布，無固定兩格設定 |
| [Kaya 2026-09-29，Sensors §2.3／Table2](https://www.mdpi.com/1424-8220/26/19/6163) | training-free top-hat＋panel percentile候選，local-background排除候選H；`ΔI=mean(I_H)−mean(I_B)` | 8-bit亮度非°C；5張公開＋4張實拍與image-derived pseudo-reference。固定41×41背景窗／31×31內縮需按面板尺度改造；效果證據弱 |
| [FLIR 色表／量測手冊](https://support.flir.com/docdownload/assets/web/4jau/en-us/T506155.xml.html)、[顯示均衡說明](https://www.flir.com/en-asia/support-center/instruments2/what-happens-when-i-select-histogram-equalization-as-the-image-presentation-in-flir-tools/) | palette、level/span、histogram equalization改顯示；影像含放射與反射 | 取色量區域分布；已知LUT只估相對序位，無radiometric plane不稱°C；未知色表不以普通灰階宣稱熱順序 |

## 文字視覺化（2026-10-12 查；用於原因文字分析，亦可用於資訊視覺化課）
| 論文 | 出處 | 重點 | 用在原因文字 |
|---|---|---|---|
| M. Wattenberg, F. B. Viégas, "The Word Tree, an Interactive Visual Concordance" | IEEE TVCG 14(6):1221–1228, 2008 | 以樹狀分支呈現同一詞之後的所有接續寫法（互動式 KWIC） | 原因句多為同一骨架換句話說（「該模組板…」「推測…」），可直接看出範本結構與共同片語 |
| M. Kahng et al., "LLM Comparator: Visual Analytics for Side-by-Side Evaluation of Large Language Models" ([arXiv 2402.10524](https://arxiv.org/abs/2402.10524)) | IEEE TVCG, 2024（VIS 2024） | 自動評分結果的總覽＋逐筆表格＋篩選，回答「何時、為何比較好」 | 比較候選原因句對所有標準答案的 BERTScore 分布，選最佳句 |
| D. Ren et al., "Embedding Atlas" ([arXiv 2505.06386](https://arxiv.org/abs/2505.06386)) | IEEE VIS 2025 | 原生支援文字：自動算 embedding、密度分群、自動標籤 | 796 句原因的語意地圖，看出成因子群 |
| K. Kucher, A. Kerren, "Text Visualization Techniques: Taxonomy, Visual Survey, and Community Insights" ([PDF](https://ivis.itn.liu.se/pubs/docs/kucher-pacificvis15-postprint.pdf)) | IEEE PacificVis 2015 | 文字視覺化技術分類與線上瀏覽器（2019 年已 430 種） | 找技術的索引 |
| M. Gleicher, K. Leppenan, Y. Bai, "Enhancing Text Corpus Exploration with Post Hoc Explanations and Comparative Design" ([arXiv 2406.09686](https://arxiv.org/abs/2406.09686)) | 2024（發表場合待確認） | 以 salience function 解釋「兩份文件為何相似」 | 對應 BERTScore 的 token 對齊解釋 |
| M. K. Singh, K. Mueller, "Semantic Pathway: An Interactive Visualization of Hidden States and Token Influence in LLMs" | IEEE VIS 2025（短文） | 逐層追蹤 token 表徵與影響 | 關聯較弱（生成模型內部） |
| ConceptViz ([arXiv 2509.20376](https://arxiv.org/abs/2509.20376)) | IEEE VIS 2025（Honorable Mention） | 以 SAE 特徵探索 LLM 中的概念 | 關聯較弱 |
| T. Zhang et al., "BERTScore: Evaluating Text Generation with BERT" ([arXiv 1904.09675](https://arxiv.org/abs/1904.09675)) | ICLR 2020（非 VIS） | token 間 cosine 相似度矩陣＋貪婪配對 | 評分本身；其相似度矩陣即天然的視覺化 |
