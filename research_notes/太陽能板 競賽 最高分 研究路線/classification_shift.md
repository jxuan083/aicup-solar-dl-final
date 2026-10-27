# 太陽能板分類、跨模態與偽色 domain shift：追求最高官方分數的研究路線

研究日期：2026-10-27。性質：文獻／程式／既有產物唯讀研究與預註冊方案；沒有訓練、沒有執行影像模型、沒有新增提交或手動 test 標籤。所有新實驗狀態均為 PROPOSED，28 組既有實驗均 QUEUED。不能保證榜首。

查證方法：依 researcher.md；web_run 雖列於工具 metadata，實際回傳 MCP tool unavailable。改用公開 HTTP 直接讀原始 arXiv HTML／abstract、官方 GitHub raw README／LICENSE／程式；另外真正執行 arXiv 搜尋 photovoltaic supervised contrastive，找到 Bommes 2112.02922 與 Joshi/Pal 2507.20680。不是假造通用網路搜尋。最新資訊以這些原始來源為準，無法宣稱覆蓋截至今日所有論文。檔案路徑實際為 Final，沒有尾端空白。

## EO 稀有裂痕：泛化瓶頸、強模型與面板 MIL 應如何排序？

### Takeaway

最重要的新發現是正例域集中，而非「增加50/50抽樣即可解決」：原 EO CNN 的 train OOF 在 scene41/42 的308個裂痕全部漏判，整體 AUROC 甚至低於0.5。先用固定場景折拆解是否為標籤語義、解析度、場景捷徑或正例外觀缺口，再進入 ConvNeXt／EfficientNetV2、DINOv3 dense-feature MIL／輕量適應／SupCon 的高容量比較。既有 DINOv2-small frozen CLS+mean 失敗，不構成所有 foundation model 的否定。

### Cited Findings

- 固定外層資料為781 train／265 val、66／15 scenes；EO全量 normal29553／crack352，val只有9 cracks。因此train有343 cracks、15082 normals。EO CNN原始OOF TP32／FP0／FN311，F1=0.1706666667、recall=0.09329446、AP=0.11003417、AUROC=0.42638184。val GT-crop F1=0.7826087、crack TIoU=0.7212424；這些是不同分布與不同指標，不是兩個可直接相減的官方分數。[本地原始報告](../../artifacts/experiments/eo-cnn-1022/report.json)、[進度](../../progress.md)。
- 可重現欄位：report.json 的 selection.train_oof、selection.train_oof.per_scene、selection.folds[*].held_out_positive／held_out_scenes。三fold heldout正例27／5／311，heldout場景4／31／31；第三fold含scene41與42，fit不含這兩scene。scene41 TP0／FN267／TN1243；scene42 TP0／FN41／TN246；scene50 TP27／FN0／TN719。308/343=89.80% train正例集中41/42，且由同一外折共同留出。val的8/9來自scene40，另1來自scene31。這是精確JSON事實，尚不能推斷41/42標錯或40相似洩漏。[原始JSON](../../artifacts/experiments/eo-cnn-1022/report.json)。
- 原 CNN 為MobileNetV3-small，canonical128×224、6epochs×150steps、batch128、lr3e-4、25% weighted positive sampling、BN running stats frozen。更高正例抽樣不增加獨立正例域。[程式](../../src/eo_cnn_probe.py)、[固定配方](../../artifacts/experiments/eo-cnn-1022/report.json)。
- 28 QUEUED arms涵蓋10/25/50/75%抽樣、256×448、global+4patch、center-overlap、max/logmeanexp、gamma2 focal、batch內hardest50% normals、raw/inferno/jet。仍全使用MobileNetV3-small；沒有ConvNeXt/EfficientNet/大ViT、dense token MIL/attention、SupCon、scene平衡、native像素稽核、正常異常detector、學習式跨模態、SWA、OOF auto-crop校準。[設定](../../configs/panel_batch_1027.json)、[隊列](../../reports/批次實驗佇列_2026-10-27.md)。
- DINOv2-small原為CLS+mean patch frozen feature、balanced logistic；EO自動框TP9、FP89；加入HOG/統計融合後crack TIoU0.154297，未勝0.155742而未採用。這排除的是既有特定特徵/線性融合配方。[追分報告](../../reports/追分實驗_2026-10-19.md)、[進度](../../progress.md)。
- Zhuang Liu、Hanzi Mao、Chao-Yuan Wu、Christoph Feichtenhofer、Trevor Darrell、Saining Xie，A ConvNet for the 2020s，CVPR2022。ConvNeXt為現代化純ConvNet，官方提供多容量預訓練／fine-tune程式；repo MIT。不同資料集成績不能當本賽預估。[原論文](https://arxiv.org/abs/2201.03545)、[官方程式](https://github.com/facebookresearch/ConvNeXt)、[license](https://github.com/facebookresearch/ConvNeXt/blob/main/LICENSE)。
- Mingxing Tan、Quoc V. Le，EfficientNetV2: Smaller Models and Faster Training，ICML2021，提供progressive learning／Fused-MBConv設計。torchvision官方efficientnet.py含V2-S/M/L與預訓練權重定義，應使用精確checkpoint對應normalization，不把舊MobileNet權重檔塞入新模型。[原論文](https://arxiv.org/abs/2104.00298)、[官方torchvision實作](https://github.com/pytorch/vision/blob/main/torchvision/models/efficientnet.py)、[作者程式](https://github.com/google/automl/tree/master/efficientnetv2)。作者repo／所選checkpoint授權須部署時另核對；本輪未下載權重。
- Maxime Oquab等，DINOv2: Learning Robust Visual Features without Supervision，2023技術報告/TMLR2024；official S/B/L/g與register版本、patch14。一般DINOv2 code/model為Apache2.0；新XRay-DINO有獨立非商用研究license，不能混稱全部Apache。[論文](https://arxiv.org/abs/2304.07193)、[官方repo](https://github.com/facebookresearch/dinov2)、[license](https://github.com/facebookresearch/dinov2/blob/main/LICENSE)。
- Oriane Siméoni等，DINOv3，2025 arXiv2508.10104：Gram anchoring改善long-training dense feature退化；官方提供ViT-S21M/B86M/L300M/H+840M/7B6716M、ConvNeXt-T29M/S50M/B89M/L198M、SAT-493M衛星ViT-L/7B。2026-06官方FINO分支提供metadata-guided adaptation與FMoW參考，並非尚不存在的模型。[論文](https://arxiv.org/abs/2508.10104)、[官方README](https://github.com/facebookresearch/dinov3)、[模型表](https://github.com/facebookresearch/dinov3#pretrained-models)。
- DINOv3 code/weights為自訂DINOv3 License，更新2025-08-19，包含使用／修改／分發及研究致謝條款；不是Apache2.0，也不能僅因有gate就說非商用。權重依官方accept-access流程；本輪只查文件，沒有申請權限、改key或下載權重。官方Hub backbone loading只要求PyTorch；完整train額外requirements獨立核對，timm≥1.0.20/transformers≥4.56.0支援由官方README確認。[license](https://github.com/facebookresearch/dinov3/blob/main/LICENSE.md)、[官方README](https://github.com/facebookresearch/dinov3)。
- Maximilian Ilse、Jakub M. Tomczak、Max Welling，Attention-based Deep Multiple Instance Learning，ICML2018：bag-only labels、permutation-invariant attention pooling符合整板標籤；官方小範例是LeNet/MNIST、PyTorch0.3.1／Python2.7，須移植聚合公式到現行模型，不整包老環境硬裝。Attention顯示instance貢獻，不等於像素GT。[論文](https://arxiv.org/abs/1802.04712)、[作者程式](https://github.com/AMLab-Amsterdam/AttentionDeepMIL)。license本輪未驗證，先照論文獨立實作公式，不直接複製未核准程式。
- Prannay Khosla、Piotr Teterwak、Chen Wang、Aaron Sarna、Yonglong Tian、Phillip Isola、Aaron Maschinot、Ce Liu、Dilip Krishnan，Supervised Contrastive Learning，NeurIPS2020：以有監督正負對學representation，可對比BCE；此文沒有證明稀有PV裂痕必然提升。[論文](https://arxiv.org/abs/2004.11362)。
- Pavel Izmailov、Dmitrii Podoprikhin、Timur Garipov、Dmitry Vetrov、Andrew Gordon Wilson，Averaging Weights Leads to Wider Optima and Better Generalization，UAI2018：SWA對同一訓練軌跡取權重平均；Julius Adebayo、Justin Gilmer、Michael Muelly、Ian Goodfellow、Moritz Hardt、Been Kim，Sanity Checks for Saliency Maps，NeurIPS2018：視覺漂亮不是解釋正確的證據。[SWA](https://arxiv.org/abs/1803.05407)、[saliency sanity](https://arxiv.org/abs/1810.03292)。

### Inferences

#### 預註冊診斷先於擴模型

以下都是本研究方案，不是已完成結果。沿用原外層split與原三fold，不重切fold來讓數字好看。新增leave-positive-domain只是train內附加診斷，不取代原OOF選模：scene41與42各自留出/共同留出、其餘訓練，報結果但不使用外層val改門檻；額外模型/資料成本可接受。

| ID／優先 | 輸入與反事實 | 如何fit／評估／候選幾何 | 採用或停止門檻 |
|---|---|---|---|
| CL-D01 P0 | 原EO scores/labels/native crop metadata；41/42/50及其餘正scene | 唯讀原OOF；report scene各AP、AUC、TP/FN、logit分布、native short-side分位數、標註文字／polygon大小；補OOF fold與scene類別計數。固定候選hash | 先回答41/42是否rank inversion而非threshold shift。僅降門檻仍無AP改善則停止threshold-only路線；不改GT |
| CL-D02 P0 | native crop→128×224／256×448，crop margins 0/3/10%；板內／僅背景環／去邊框／desaturate／blur | 各變換在同一原OOF模型或新fold-fit對照評估，所有門檻inner-train決定；不把原生低解辨識不足以模型造假補回 | 背景-only接近板內AP、對輕微margin激烈變動→捷徑風險；需改善41/42正域與FP場景，才擴模型 |
| CL-D03 P0 | scene、image與近似重複hash、跨scene feature近鄰；train既有矛盾標註 | 不讀test標籤，不人工創建像素標籤；稽核同一物理板/連續視角若跨scene；標記疑似矛盾不擅改GT；train內leave41/42診斷 | 若scene名稱不對應獨立物理plant，report leakage風險；固定外層split仍保留，另報診斷，不宣稱新獨立test |
| CL-D04 P1 | patch遮罩／patch shuffle／random model或label、attention entropy | bag label only；masked patch對logit的因果敏感度 + saliency sanity。沒有像素GT時不計虛假的裂痕IoU | attention只聚焦邊框/水印/黑背景且遮掉不影響→停止用heatmap定位／挑patch |

CL-D02需區分「從原圖直接裁局部再resize」與「先把整板縮128×224再切塊」；後者局部放大只有插值，無法取回已丟掉的像素。每panel寫native寬高、有效內部pixel數、原圖→canonical比例；256×448若板本來只有12×20，不能說資訊增加。小patch的裂痕不保證可目視；從全板GT推論各patch都positive會造成label noise。

#### 強模型下一波：所有normal完整評估，抽樣只是訓練技巧

共同協定：不變781/265和候選geometry，train原三fold；每候選fold-fit的augmentation、normal pool、SupCon bank、adapter、feature scaler、calibrator都只能用fit場景；heldout只產生OOF。每項先事前寫固定recipe，對比原25%MobileNet與相同輸入容量控制。AP、OOF F1、FP/1000 normals、positive-scene macro recall、scene41/42 recall與AP、逐native-size、margin-gap必報；原始正常比例不subsample評估。外val只在方案凍結後報一次完整530圖端到端三類TIoU。官方geometry聚合與TEXT完整kit尚未取得，不能把GT-crop F1當官方score。

| ID／狀態 | 輸入／模型／配方 | fold-fit／採用門檻／停止 | 資源規劃估計（非實測） |
|---|---|---|---|
| CL-01 PROPOSED P1 | EO256×448，ConvNeXt-B IN22K→1K checkpoint；首2epochs凍結backbone、後10epochsAdamW backbone1e-5/head1e-4、weightdecay.05、25%positive；固定輕flip/rotation、無重CutMix/大randomcrop | 原3fold+full；與同輸入MobileNet比較；OOF F1/AP需同時提升，41/42不再全漏、normal FP不被擴大量犧牲；若只提升val9例而OOF不升則停止 | H100單卡24–60GB，effective batch64–128/accumulation；完整4fit約1–5 GPUh，依IO/native裁切測pilot再修正 |
| CL-02 PROPOSED P1 | EO同輸入，EfficientNetV2-S→M capacity ladder；同樣25%sampling、固定12epochs、凍結BN stats對照；與CL01不同inductive bias | 不把architecture+input+sampler一起改；在CL01互補error且OOF有升時才ensemble | 單卡12–40GB；4fit約0.5–4 GPUh；M更慢／batch較小 |
| CL-03 PROPOSED P1 | DINOv3 ViT-L/16 web vs SAT、DINOv2-L/register控制；256×448或保比例padding到patch整數；CLS+mean+topk tokens與gated attention bag head | frozen feature每foldhead train-only；不把test圖特徵放kNN train bank。凍結head12epochs、dropout.2、attention128dims、bag BCE；首選raw native patch tokens，不先縮小再放大 | backbone300M frozen extraction16–40GB、global summary約數百MB；全dense tokens可能數十GB，逐檔shard；各模態0.5–3h提特徵，head CPU或GPU較短，須實測 |
| CL-04 PROPOSED P2 | CL03最佳合法checkpoint，末2blocks或LoRA rank8/16/adapter；原3fold固定12epochs、backbone lr1e-5 | 相對frozen增益且worst-positive-scene不降；資料少時full fine-tune可崩表示，先partial；7B frozen可作後續scale驗證，但不假設7B必勝300M | 24–60GB，LoRA不省activation；4fit1–8h。7B bf16權重約13.4GB但activation/optimizer額外，不用單權重估全訓練VRAM |
| CL-05 PROPOSED P2 | EO/IR各自SupCon+線性/kNN+少量BCE：same panel two views為instance positive，跨scene同class positive；scene→class→panel sampling，25%與50%對照 | 所有正pair按整板label，正常跨states不強迫單簇；單batch同scene大量normal或只有同scenecrack會學捷徑。先warm frozen、再末blocks；bank只fit；k/class prior inner選 | 24–60GB；4fit1–8h；大batch或queue皆須避免heldout污染 |
| CL-06 PROPOSED P2 | 8–16個native重疊patch、global context、gated-attention/topk+mean/GeM bag；同CL01/03encoder | 無patch defectGT，bag loss only；多instance max會放大normal極值。patch topk由fold-fit模型選，不用heldout/GT像素oracle；同panel多patch聚合後算一個例子 | 多視圖約8–16倍encoder FLOPs，feature caching可降head成本，16–60GB；1–10h/4fit |
| CL-07 PROPOSED P2 | 最佳兩個錯誤互補backbone，3seeds或SWA末期固定週期均值 | 每seed/平均模型自己產生OOF，OOF calibration再ensemble；不混fold-trained與full-train logits未校正。F1/AP改善且41/42不是仍全漏才採用；SWA需BN重新估計時只fit資料/或保持frozenBN | 2–6倍fit與推論成本；SWA本體很小，但不是零評估成本 |

預先保留28組原pooled F1選模流程，不在看到結果後換選模規則。但最高pooled F1可能只在41/42兩域達標而無外域提升，也可能因已有fold正例27/5/311使fold均值失真。追加凍結品質門檻：AP不退、逐positive-scene recall/AP、leave41與leave42、共同leave41+42的敏感度、不含正例scene正常FP；只標「具資格下一階段」，不能僅因開發val更高標ADOPTED。worst-positive-scene=min recall少例scene容易被1/1支配，因此同列support及各scene結果，不單用min挑模型。若現有threshold只在同一OOF上最大化F1，報這是cross-fitted score上的開發選擇，不是假裝完全無選擇偏差；第二層cross-fit校準/凍結場景診斷用於更強比較。

### Gaps

- scene41/42是真裂痕、破損、遮擋、反光或低解近似label？本輪只有JSON與歷史報告，沒有新圖像模型或人工標註，不能下答案。少數positive場景無法靠增大batch造出新的真實域。
- test新EO域是否對應上述主positive外觀？200偽色IR與EO新域coincide是EDA訊息，不能由其判test缺陷比例。test domain可以唯讀分析，若要學習適應要先查official規則。
- benchmark表現沒有本賽可靠預估。時長/VRAM皆規劃range；原207秒MobileNet只是reference，不按參數倍數線性推算。未驗證checkpoint容量、可下載權限與全train依賴之前不能排具承諾的deadline。

## IR 偽色、熱像相對特徵與正常異常模型如何避開已知失敗？

### Takeaway

已有IR CNN OOF0.886與新定位hotspot TIoU0.810，下一個風險是train零偽色對test200張新域。已知inferno inversion＋CDF在舊合成驗證增加25倍normal FP，不能再當預設正解；先識別palette/level-span、用熱序位與同圖共同尺度的局部/鄰板特徵、進行held-out LUT壓力測試，再比較multi-palette CNN/SupCon與normal-only anomaly detector。所有display-value只可叫亮度／序位，不當°C。

### Cited Findings

- IR全資料normal26257/hotspot444；固定val144hotspots；原IR CNN OOF F1=.8860294、threshold=.9984987974（train-only），GTcrop valF1=.7848101，舊auto框TIoU=.3937152；新IR定位候選配合凍結CNN使hotspotTIoU=.8104833。classification vsgeometry缺口已部分修復，不能重複宣稱舊漏61個仍是現況。[進度](../../progress.md)、[IR模型報告](../../artifacts/experiments/ir-cnn-1022/report.json)。
- 2026-10-15相同11794有效GT panels/144hotspots：原gray AUC .9951/AP.5343、固定threshold F1 .0994、FP28；pseudo brightness F1 .2141/FP1049；inversion .2554/FP785；inversion+trainCDF .2790/FP701。CDF reference只train，仍約25倍FP；syntheticInferno/JPEGQ90的高AUC不是部署證據。[既有驗證](../../reports/PSEUDOCOLOR_HOTSPOT_VALIDATION_2026-10-15.md)、[原始資料](../../artifacts/experiments/pseudocolor-hotspot-1015/report.json)。
- 現有鄰域研究已規劃M0板內、M1兩鄰、M2 6/12鄰、M3可比鄰板：不能用GT normal挑健康peers、不能每板minmax抹掉整板相對亮度；至少4peers才report MAD-z。這些是現有研究方案，不是已驗證增益。[原報告](../../reports/太陽能 熱像 鄰域比較 方法.md)。
- FLIR原廠文件確認palette、level/span與histogram equalization改變顯示；溫度量測須radiometric資料。僅8-bit/RGB、即使JPEG，不足判無／有radiometric metadata。[FLIR官方手冊](https://support.flir.com/docdownload/assets/web/4jau/en-us/T506155.xml.html)、[FLIRhistogram display](https://www.flir.com/en-asia/support-center/instruments2/what-happens-when-i-select-histogram-equalization-as-the-image-presentation-in-flir-tools/)。這兩URL本輪沿用已查證本地研究，未重新全頁HTTP抽查，明示來源層級。
- Lukas Bommes、Mathis Hoffmann、Claudia Buerhop-Lutz、Tobias Pickel、Jens Hauch、Christoph Brabec、Andreas Maier、Ian Marius Peters，Anomaly Detection in IR Images of PV Modules using Supervised Contrastive Learning，Progress in Photovoltaics30(6),2022, DOI10.1002/pip.3518。原文直接HTTP全文核對：ResNet34+SupCon+kNN，四資料集九source-target配對AUROC73.3–96.6%，2.92million IR images；低severity小hotspot/hotdiode較易錯。該方法實際不做active target adaptation，依source學較不domain-specific表示；不能因文中說UDA便當作「用test更新參數」範例。[全文](https://arxiv.org/html/2112.02922)、[期刊](https://onlinelibrary.wiley.com/doi/10.1002/pip.3518)。作者PV-Anomaly-Detection猜測URL404，沒有可核實officialclassifier repo，不列它為可用code；可用SupCon一般實作自行重現。
- Lukas Bommes、Claudia Buerhop-Lutz、Tobias Pickel、Jens Hauch、Christoph Brabec、Ian Marius Peters，Georeferencing of Photovoltaic Modules from Aerial Infrared Videos using Structure-from-Motion，2022 arXiv2204.02733：multi-view extraction/plant-context，原工作已由PV-Hawk開源。Tmax-鄰板median需要真溫度，單張competitiondisplay不能複現其16bit/多影像條件。[論文](https://arxiv.org/abs/2204.02733)、[officialtool](https://github.com/LukasBommes/PV-Hawk)。工具README主branch/license路徑本輪未完整驗證，不對其授權做結論。
- Isaac Corley、Conor Wallace、Sourav Agrawal、Burton Putrah、Jonathan Lwowski，Aerial Infrared Health Monitoring of Solar Photovoltaic Farms at Scale，2025 arXiv2503.02128：大規模IR地理異質性、灰階thermal、preprocessing與local max-median框架。這是工業preprint，不是已證明palette inversion的來源，亦無保證其訓練資料可用本賽。[原文](https://arxiv.org/html/2503.02128v1)。
- Karsten Roth、Latha Pemula、Joaquin Zepeda、Bernhard Schölkopf、Thomas Brox、Peter Gehler，Towards Total Recall in Industrial Anomaly Detection，CVPR2022：PatchCore用nominal pretrainedpatch memory bank，官方codeApache2.0。Thomas Defard、Aleksandr Setkov、Angélique Loesch、Romaric Audigier，PaDiM: a Patch Distribution Modeling Framework for Anomaly Detection and Localization，ICPR2020/2021：patch embedding multivariateGaussian one-class 正常模型，原論文有non-aligned評估。[PatchCore論文](https://arxiv.org/abs/2106.08265)、[officialcode](https://github.com/amazon-science/patchcore-inspection)、[license](https://github.com/amazon-science/patchcore-inspection/blob/main/LICENSE)、[PaDiM](https://arxiv.org/abs/2011.08785)。PaDiM官方repo本輪未核實，不能以第三方說成official。
- Kilian Batzner、Lars Heckler、Rebecca König，EfficientAD: Accurate Visual Anomaly Detection at Millisecond-Level Latencies，WACV2024：lightweight teacher-student+globalautoencoder、normaltrain；officialcodeApache2.0，預訓練teacher與ImageNetnormal-loss等資源需核對。paper 2ms/600fps是其硬體與industrial設定，與本賽crop pipeline無關。[論文](https://arxiv.org/abs/2303.14535)、[officialcode](https://github.com/nelson1425/EfficientAD)、[license](https://github.com/nelson1425/EfficientAD/blob/main/LICENSE)。

### Inferences

必須分開palette-identifiable（LUT最近色+colorbar有溫標/方向且residual小）與unknown（LUT曲線無法單射、JPEG造成多值、isotherm/水印/多palette）。RGB luminance在jet中不單調，不可當熱序。若colorbar存在可讀色→序位，但無溫標不能還原°C；溫標有也需確認圖像span/AGC，黑mask與飽和像素要排除。CDF matching只能試fold-fit reference，scene/whole-image的灰分布也承載整場升溫訊號，全圖強對齊可能抹掉訊號。首選保留raw＋rank＋contrast三通道/雙branch，而不是每板均一化。

| ID／狀態 | 輸入／配方／candidate固定 | fit／OOF與採用／停止 | 資源規劃估計 |
|---|---|---|---|
| IR-D01 PROPOSED P0 | test只讀metadata/pixelcolorcurve/colorbar，不標缺陷；train gray完整正常+hotspot；列palette方向/LUTdistance、JPEG/saturation/mask、image/scene分布 | 原trainfold估reference與所有判定cutoff；無label test只report分布/可識別性，不能claim accuracy；不可逆像素標missing | CPU圖像統計數小時內規劃，實測IO再定；本輪未執行 |
| IR-01 PROPOSED P1 | canonical單圖共同normalized intensity、CDF-rank、local Q99/median/Q95-Q50/connectedhighrankarea；raw與rank雙branch CNN | 原三fold，25% sampling；synthetic多LUT先fit數種，故意heldoutviridis/magma/plasma/turbo/polarity reversal/level-span/JPEG作診斷；部署方向不得猜；normal FP/1000及hotspotAP需穩定 | 相近MobileNet至ConvNeXt-S成本，4fit0.5–5h/12–40GB |
| IR-02 PROPOSED P1 | raw/inferno/jet以外的multi-LUT + randomized image-level monotonicgamma/AGC span/JPEG；samepanel跨palette representation consistency（不是強行相同RGB） | augmentation onlyfit；未知colormap heldoutstress與rawOOF；現28選模仍rawOOF，追加更強候選用預註冊raw不退且worst-LUT安全gate。跨LUT比原隊列有新增價值 | 4fit1–8h/24–60GB取決encoder；extra LUT synthesis快但多view慢 |
| IR-03 PROPOSED P1 | M0+M1+M2+M3多尺度peercontext，距離用候選板長寬正規化，同列/角度/面積peer；GNN或MLP global+relative | geometry only選peers，禁GT normalpeer；fit場景graph彼此隔離，先tree/MLP再GNN；對整排hot共同增亮、同圖遮蔭、反光、鄰域mask缺失做反事實；OOF/AP/FP勝CNN再fusion | 統計CPU數小時規劃，head <1GPUh；GNN0.5–3h/8–24GB |
| IR-04 PROPOSED P2 | normal-only PatchCore：foldfit normals、canonicalwarp/mask、scene/style分層nominalbank+coreset；PaDiM對照 | bank嚴禁heldout/test；threshold由fit內合法normal+defect校準，但representation normal-only。若normal新state比hotspot更anomalous→不獨立作決策，只作OOFstacker一feature；fakeblack邊/視角錯位必查 | memory=C×patchcount，coreset0.1–1%需pilot；8–40GBRAM/VRAM，抽特徵0.5–4h；densefullbank可能數十GB |
| IR-05 PROPOSED P2 | EfficientAD normalteacher/student+globalAE；nativecrop與canonical兩控制，phenotype-specificnormalpool | 只fit normals、normaltrainquantile calibration不得讀heldout；加入positive校準head需標明semi-supervised決策。paper anomalies不是電氣label，熱反光/clean-state亦可報異常 | 16–40GB；4fit2–12h估計，teacher依賴/ImageNet資源預先準備，不本機跑 |
| IR-06 PROPOSED P2 | Bommes style SupCon ResNet34／ConvNeXt vsBCE，同板跨palette positives、跨scene類positives+kNN | 與CL05共同bank隔離；正常多state勿強單簇；lowseverityhotspots與partialocclusion分層report | 4fit1–8h/16–60GB；不借AUROC73–97%預測本賽F1 |

normal-only anomaly detection適用於「真正常覆蓋廣、瑕疵種類稀少且表觀novelty與競賽label一致」；本資料normal26257不等於26257獨立外觀，場景/相機/反射/AGC可以更novel。PaDiM按位置Gaussian對canonical對齊、角度、邊框誤差敏感；PatchCore較可容局部位移但memory會把反射、水漬等真正常現象當異常；EfficientAD可以捕globallogical差，但也可能全新palette上整板高異常。均只保留wholepaneloutput，沒有pixelGT不能宣稱anomalyheatmapIoU或以其取代panelpolygon。

### Gaps

- 真實test200張palette、方向、colorbar、AGC、radiometricmetadata仍待IR-D01唯讀核對；本輪沒有跑真實test影像處理，不宣稱mapping已知道。
- train零偽色使「真實偽色domain accuracy」無法用現固定val直接驗證；synthetic holdout只能stress，不是外部真標test。若有合法externalPV偽色資料，先核datasetlicense/模態label/重複scene，不能因增加資料必然升分。
- 無溫度／環境／電氣量時，正常化不能建立可靠攝氏delta-T或故障成因；熱點classification不能推出裂縫、短路、stringdisconnect文字。新scene整體亮不必皆hotspot。

## EO/IR融合、校準與無標註適應的最大安全增益在哪？

### Takeaway

先在各模態獨立做可靠分類與固定幾何，再用可信匹配＋OOF late fusion；禁止「IRhotspot必等EOcrack」。auto-crop與GT-crop的gap、場景與palette不確定性應進入訓練場景校準和fusion gate。unlabelledtest適應／pseudo-label屬規則依賴，不預設准許；場景新域又極度不平衡時entropy-minimization有全normal塌陷風險。

### Cited Findings

- 既有GT-oracle粗EO/IR轉移：1016可評對（排除30非凸）、304對panelcount相同；rawcoords完全未命中；image-size／unionbbox粗對齊val最多1/9crack與80–143FP，即使GTIRhotspot與GT EO完美candidate仍不可靠。排除粗座標轉移，未排除精確配準後的contextfusion。[原始IRtransfer](../../docs/IR_TRANSFER.md)。
- 既有train OOF CNN threshold基於GTcrop，warning明列auto-crop分布shift；新IR定位接回凍結CNN主分支macroTIoU=.7915947，foreground診斷=.8112681，不選val最高當獨立test。[EOreport](../../artifacts/experiments/eo-cnn-1022/report.json)、[進度](../../progress.md)。
- Chuan Guo、Geoff Pleiss、Yu Sun、Kilian Q. Weinberger，On Calibration of Modern Neural Networks，ICML2017：深網概率可失准、temperature scaling可簡單改善校準；不保證未知newdomain或newprior。Dequan Wang、Evan Shelhamer、Shaoteng Liu、Bruno Olshausen、Trevor Darrell，Tent: Fully Test-time Adaptation by Entropy Minimization，ICLR2021：testbatch估normalizationstats和channel-affine、降低entropy，原設定corruption/domainadaptation。[calibration](https://arxiv.org/abs/1706.04599)、[Tent](https://arxiv.org/abs/2006.10726)、[officialTentcode](https://github.com/DequanWang/tent)。本輪原論文abstract核對；code/license未完整拉取不推定。
- Elouan Gardès、Seung Eun Yi、Kartik Ahuja、Théo Moutakanni、Huy V. Vo、Piotr Bojanowski、Wolfgang M. Pernice、Loïc Landrieu、Camille Couprie，Who Needs Labels? Adapting Vision Foundation Models With the Metadata You Already Have，2026 arXiv2606.05107：FINO self-supervised+metadata guides，FMoW subregion auxiliary/year adversarialGRL、SIGReg與gradientnormequalization；official所有描述metadata實驗起始LVD ViT-L/16、two-stagefrozen/ramp。其成功是科學域probe，不是本PV識別證明。sceneID和defect集中，直接adversarial去scene可能移除真正defect信號。[論文](https://arxiv.org/abs/2606.05107)、[officialFINObranch](https://github.com/facebookresearch/dinov3/tree/FINO)、[metadata合同](https://github.com/facebookresearch/dinov3/blob/FINO/dinov3/train/metadata_utils/README.md)。
- 官方總權重0.7geometry+0.3TEXT已由協作主研究查證；完整geometry class aggregation/matching與TEXT/BERT仍待官方kit。此權重由其他研究者證據整合，不是本分身重驗；不要以傳聞matched/TEXT0作結論。

### Inferences

| ID／狀態 | input／recipe／candidate固定 | fold-fit與採用／停止gate | 資源估計 |
|---|---|---|---|
| FU-D01 PROPOSED P0 | 同一fold模型GTwarp、trainfoldauto predictedpanels、jittermargin／人工黑mask差、分size/scene/palette | fold detector若在heldoutscene訓練過，不能稱true端到端OOF；凍結外部geometry可做conditionalclassificationOOF，另標matchedauto/GT。outervalgeometry固定hash；匹配只trainlabels產生學習target不入infer | 不需新encodertraining時CPU幾何+已有score；無新影像模型在本機跑；0.5–3hGPU規劃 |
| FU-01 PROPOSED P1 | 單模態CNN/DINO/anomalyscore/relativefeatures、cropquality/nativepixelcount、paletteID/OODscore；OOFlogitlateMLP/logistic/tree | Stacker的fit資料也必須cross-fit：不能拿trainedonfold2+3base對fold1後又讓含fold1label的meta當fold1OOF。nestedinner產meta-train，outerheldout全隔離。門檻只train；AP/F1、FP、worst-positive-scenes與auto-gap勝基準才凍結，保留best單模態fallback | head少於1GPUh，但nestedbase可能倍增2–3倍；儲存OOF與hash |
| FU-02 PROPOSED P2 | 每對frame候選panelrow/col拓撲、跨模態structuralalignment（corners/line/grid+RANSAC）、匹配ambiguity／reprojectionresidual | 幾何匹配不用EOcrack/IRhotspot label選transform；訓練label只用事後評matchingoracle診斷。相同frameID未必相同panel，多解即missing，不強制Hungarian全配 | CPUgeometry數小時，featurematchingGPU16–40GB/0.5–3h；benchmarkmatchingprecision未有數值，事前高precisiongate=≥.98可作提議而非實測 |
| FU-03 PROPOSED P2 | FU02可信pair：EO和IR各encoder、separatecrack/hotspotheads、latecrossattention/globalcontext/IRscore | 不共享defecttarget、不用hotspot覆寫crack；modalitydropout/unmatchedmask；IRshuffle同scene及跨scene反事實（打亂後仍有收益說明sceneconfounding）。必須eachmodalityOOF/end-to-end有收益且match錯誤不導致誤報才採用 | 2encoder32–60GB、4fit2–12h，算力可行但dataalignment才瓶頸 |
| FU-04 PROPOSED P1 | per-model logits校準temperature/Platt+intercept，ensemble uncertainty與margin/native-size/palettequalitygate | calibration同樣foldinner，valprior不變；25/50%抽樣改probabilityprior，需OOFactualprior校正。ranking AP與thresholdcalibration分開，calibration無能力把AUC.426翻成可靠class分離 | CPU<1h校準規劃，uncertainty要extra forward/ensemble，2–6倍infer |
| FU-05 PROPOSED RULE-DEPENDENT P3 | unlabelledtestdomain adaptation：只確定palette可識別preprocess先；其後BNadaptation/TENT/teacherpseudo-labels/featurealignment | 官方必先確認test可以用於fit/transduction／externalweights且無manualtestlabels。先在trainheldscene與syntheticunseenpalette模擬：frozenbaseline vsadapt、resetperimage/scene/batchorder、predpositivefraction/collapse、normalFP。不能按未知testpositivefraction設定或一見entropy降就採用；用2teacher agreement/highconfidence+OOD拒絕並保留normal多state，僅pseudo-label無GT | 單卡16–60GB，0.5–4h適應規劃；方法依architectureBN/LayerNorm不同，原凍結BNMobileNet與TENT契約不等價 |
| FU-06 PROPOSED P3 | DINOv3 FINO train-onlynormal/defect無監督metadataadaptation，guides use sensor/scale/angle/palette而非盲sceneID；trainonlySSL+probe | 按原fold只fitallowedimages；with/withoutmetadata、sceneadversarialvsnon、frozenbaseline；若41/42defect訊號被去掉就停止；test加入需規則確認，不能「無標籤」便默許 | 官方recipeViT-L，單H100試微batch/accumulation24–80GB；4fit數GPUh至數十GPUh不確定，完整官方large-scale成本非本數據小規模成本 |

校准不等於按每scene憑猜測動態threshold：全normal場景可導致threshold較高，但unknowntestprior不是已知比例。訓練抽樣比例q使sigmoid不再天然代表deploymentpriorπ；只在「類條件分布近似不變」可作logitprioroffset=logitπ−logitq，newdomain未知π不應套trainprior作保證，OOF Platt含intercept更誠實。temperature只能保持排序，不能修CL-D01已見rank inversion。ECE/brier可能被大量normal主導，同列classconditional與reliability。

Semanticfusion只能把IR熱、EO結構作為獨立信號與缺失mask，不假定thermalhotspot有可見裂縫；遮蔭、污染、反射、電氣問題等可能只在IR顯著。圖像未能辨真實cause時，TEXT模板應保留可觀測表徵，交由文字研究主線驗證，不用crossattention幻想物理成因。

最高分路線排序：CL-D01/02與IR-D01+FU-D01先確立errorbudget→執行28控制對照→CL01/03與IR01/02/03強model／invariantfeatures→CL05/06與IR04 anomaly互補→FU01crossfitlateensemble→有精確matching再FU03→合法才FU05/06transduction。資源不是scope上限；單H100可以循序完成大backbone/folds，cloudnetwork/S3mount是當前運維故障，不據此把研究收縮為MobileNet。每段checkpoint/report/hash/archive後本地取回，租約與volume可靠性由運維主線處理。

### Gaps

- Officialkit中的polygonmatching、classmacro/emptyclass、geometry/TEXTconditionalmatching、BERTencoder身份與前處理未公開核對；本研究的panelF1/AP/TTIoU是diagnostic，不能轉換承諾0.90+或第一名。
- Testtransduction/pseudo-label/externaldataset/weights許可須主研究明確引用比賽規則；當前只標RULE-DEPENDENT，不執行。不買GPU／不開key權限／不發外部消息。
- 精確EO/IRsamephysicalpanel groundtruth缺乏，FU02matchingaccuracy是trainoracle或diagnostic，不能用label一致性來循環證明matching好。
- 新方法全部未訓，資源估計與gates是建議。報告應把VERIFIED本地事實、官方方法事實、PROPOSED本賽推論、RULE-DEPENDENT步驟分開，不能將QUEUED/PROPOSED稱ADOPTED。
