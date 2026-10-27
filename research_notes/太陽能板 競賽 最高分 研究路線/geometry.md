# 面板定位、分割與 TIoU 最高官方分研究路線

研究截止：2026-10-27。範圍只含幾何定位及其對分類裁切的影響。未訓練模型、未讀 test labels、未人工標 test、未提交；Mac 僅讀原始碼、JSON、既有報告與權重檔名／SHA256。以下 GE 實驗均為預先規劃，沒有新分數。

## 1. 本地真正失分在哪裡，TIoU 為何不能由 AP 或官方總分替代？

### Takeaway
第一優先是取回／重跑已完成 EO 20 epoch 的最後評估，再做 native／quad／foreground_quad 的同權重、凍結 CNN 對照。IR 幾何召回已大幅修復，接下來應量化 tight-boundary、漏框、錯誤合併及分類裁切分布，而非仍把舊 83/144 熱點漏框當現況。

### Cited Findings
- 最新已確認完整固定 530 val 主分支為新 IR quad＋舊 EO 幾何＋凍結雙 CNN：三類 macro TIoU **0.7915947**，hotspot 0.8104833；foreground_quad 敏感度分支 0.8112681、hotspot 0.8597644。143/144 hotspot 可幾何配對是 **GT 輔助離線診斷**，不能進部署。新 EO 最後評估／雙新幾何整合未取回，不能宣稱它已提升。— [本地進度](../../progress.md)
- 純 IR 定位、265 同鍵、所有正常／瑕疵 panel 類別合併的 **pooled micro TIoU F1**：舊公開 pretrained native 0.7253444、quad 0.7424494、foreground_quad 0.7571560；同源 781 train／66 scenes、20 固定 epochs、960px、batch8 的 finetuned_last native **0.8884132**、quad **0.8698248**、foreground_quad **0.8903501**。native−quad=+0.0185885 是同開發 val 的對照，尚非採用結果。純聯集 mask_baseline 只有 **0.2765572**，證明這支聯集解碼不是精確逐片定位的現成答案。這些值都不能與三類 macro0.7915947 或官分0.9052369直接相減。— [IR完整原始報告](../../artifacts/experiments/full-loc-ir-1022/report.json)
- 定位模型是既有 CVUT 公開 **YOLOv8n_pv_module_thermo.pt instance-seg** 來源；訓練 split SHA256 `464b1b4f19689d6f8c2aee3316cba8d2775d11e3461bbcef700e9d8f4ee0eaaa`、conf0.25、NMS IoU0.7、retina_masks=True、max_det500、固定最後 epoch，mosaic0／ampFalse／valFalse。native 直接取 masks.xy，quad 用 fitter，foreground_quad 先將 instance mask 與 image.max(2)>FG_THR 相交再逐 component 擬合。— [runner](../../src/pilot_localization.py)、[原來源 URL](https://imr.ciirc.cvut.cz/uploads/Datasets/PV_YOLOv8_models.zip)、[本地manifest](../../artifacts/experiments/full-loc-ir-1022/report.json)
- 本地最後權重存在且本轮重新 SHA256：EO `outputs/full-loc-eo-1022/last.pt` 6,791,028 bytes，`a640fd3a53b1d073b6b9dfae63512ccb3663109274a0c5172509b8e1cc552326`；IR `outputs/full-loc-ir-1022/last.pt` 6,818,356 bytes，`6419dfd2fd58a9efcd7ed1d338d7bbcfb5cd0de8c2844f2ccdb2869d2ef40d80`。僅檔案雜湊，不在 Mac load／run 模型。— [現有取回紀錄](../../progress.md)、[IR訓練hash](../../artifacts/experiments/full-loc-ir-1022/report.json)
- 本輪靜態逐檔讀取1046×2 LabelMe JSON：EO normal29553、crack352，IR normal26257、hotspot444；EO polygon頂點分布4:29647、5:224、6:15、3:18、7:1，IR4:26492、5:187、6:13、3:6、7:1、8:2。四點不是全部 GT；零非二維點、在1e-9容差下零真正越界。標註來源位置：`9_16_train_set/train/{EO,IR}/label/*.json`。因此 all-panel 定位訓練可合併三類 **whole-panel** 目標；舊報告「crack/hotspot當panel污染，應normal-only」不適用此label語意。— [匯出政策及容差](../../src/pilot_localization.py)、[已修正歷史結論](../../progress.md)
- TIoU 原論文以完整性、compactness與tightness評估；作者程式是 **IoU>0.5** first-fit、整數點，Ct/Ot≤1%免罰；Ot取其他GT聯集並減去目標GT內已交疊的區域。— [Liu等CVPR2019原論文](https://openaccess.thecvf.com/content_CVPR_2019/html/Liu_Tightness-Aware_Evaluation_Protocol_for_Scene_Text_Detection_CVPR_2019_paper.html)、[作者實作](https://github.com/Yuliang-Liu/TIoU-metric/blob/master/script.py)
- 本地 `evaluate.py` 採同類別、IoU≥0.5、IoU排序greedy、float點、Ct全量懲罰，Ot直接sum其他GT交疊再cap1；若GT互相重疊，可能重複計罰且未減target內重疊。CLI仍用GT/DT交集keys，因此缺圖可被排出分母，必須從固定split傳入全部keys並對missing predictions記空。— [本地評分器全文](../../src/evaluate.py)
- 自動CNN套用程式保留所有候選geometry／次序，丟棄輸入候選class，以模型train-scene OOF門檻重判；不讀GT，但沒有修正automatic-crop分布偏移。— [apply_panel_cnn.py](../../src/apply_panel_cnn.py)

### Inferences
- **TIoU tightness解析示例，非本地實測：** 對單一GT、DT完全內縮且保留GT面積比例a>0.5、無其他GT時，IoU=a、R=a²、P=a，所以F1=2a²/(1+a)。a=0.9時F1約0.85263；一片10×20px面板內縮每邊1px，a=0.72、IoU0.72但F1約0.60279；內縮2px，a=0.48就失去配對歸0。只提升AP50、只做侵蝕避鄰板或以COCO AP挑checkpoint，可能犧牲真正tightness。解析式依作者與本地共同的>1%懲罰區；0.5配對邊界另報差異。— [原式來源](https://github.com/Yuliang-Liu/TIoU-metric/blob/master/script.py)
- native高於quad表示至少在這個val，fitter約束／輪廓量化有可測headroom；不能推論「所有面板都應多邊形」。非四點GT、部分片／透視形變、mask輪廓品質各自分層，檢查四點限制是否把合理GT變成錯誤理想矩形。
- 新IR與舊EO的剩餘錯誤必須按scene、short-side尺度與類別切開。EO既有分類OOF正域scene41／42與val scene40不同，幾何正常不表示分類會泛化；對scene41／42量化GT覆蓋、最優IoU、tightness、跨片crop污染，避免將EO OOF全漏判全歸幾何。相關正域集中數字由分類研究另核驗，這裡不自行改split。
- 黑mask是**影像可觀測外緣先驗**，不是instance-ID。相接panels的聯集無內部界線資訊；天然暗panel、JPEG邊緣、背景mask變動會破壞單閾值假設。推論union只能從當前影像取得，不能從train labels／GT補邊。

### Gaps
- 官方目前只有總分0.7/0.3公開，matching／聚合／TIoU及TEXT細節未公開kit；本地與作者reference都不能冒稱official。native任意N點是否被官方schema接受尚未確認；先以完整官方範例／schema驗證，若只能4點，native僅做內部幾何上限診斷，部署須轉為已驗證polygon形式。
- CVUT模型的原訓練資料與競賽資料可能重疊，manifest已標未查證；取得其dataset identifiers／影像hash及模型license前，不能把跨val成績當純場景泛化，也不能將權重直接附最終競賽包。
- EO最後20epoch評估沒有本地報告；權重存在不代表結果存在。官方總分差距無法換算為「需提升幾何多少」。

## 2. 哪些定位架構最有根據，哪些舊路線不可重複當新突破？

### Takeaway
優先順序是同權重解码修復→高解析instance segmentation→直接polygon／角點與rotated detector＋局部邊界refiner→learned core/boundary/offset；大型SAM作自動prompt的候選與refinement分支。資源不設成本上限，但模型規模不能替代對相鄰分界、角點與query容量的具體診斷。

### Cited Findings
- **直接PV新近證據：** Corley、Wallace、Agrawal、Putrah、Lwowski（2025）大規模航空IR流程分table binary U-Net、oriented Faster R-CNN panel detector、YOLOv5 anomaly detector；表1 panel mAP@75為R50DC5 78.3、R50FPN79.8、R101FPN83.3。作者將panels角度吸附到同table方向，顯示table→panel階層及方向後處理有同域先例。但它是IR orthomosaic／oriented box AP75，非本競賽透視polygon TIoU，不能推估收益。— [原文§3與表1](https://arxiv.org/html/2503.02128v1)
- **PV跨電廠證據：** Bommes、Pickel、Buerhop-Lutz、Hauch、Brabec、Peters（2021）從七座廠IR videos萃取4.3M crop／107842 modules，512/561列成功；abstract指出失敗多與UAV軌跡及segmentation有關。它是semi-automatic萃取、mapping及10類分類，不是本競賽靜態pair test的end-to-end benchmark。— [出版社DOI／原摘要](https://doi.org/10.1002/pip.3448)、[Crossref原出版社metadata](https://api.crossref.org/works/10.1002/pip.3448)
- **Mask2Former**（Cheng等，CVPR2022）同架構支援instance／semantic／panoptic；官方instance模型有COCO R50、Swin-B／Swin-L、ImageNet21k前訓練等公開權重。Swin-L instance配置明列200 queries。MIT主體、部分依賴另有license；**semantic PV union輸出不等於逐panel instances**。— [官方README](https://github.com/facebookresearch/Mask2Former)、[model zoo](https://github.com/facebookresearch/Mask2Former/blob/main/MODEL_ZOO.md)
- **DPText-DETR** 實際為 **AAAI2023**，非CVPR2023。动态polygon點query逐層更新、位置標籤不依閱讀方向，在scene-text benchmark證實orientation robustness；可借用作PV polygon head但沒有PV TIoU結果。官方有code／預訓練及fine-tuned模型，資料包含SynthText／MLT／LSVT等；Inverse-Text明標research-only。舊PyTorch1.9／CUDA11.1／Detectron2環境需要移植或隔離。— [原論文及正確作者／venue](https://arxiv.org/abs/2207.04491)、[官方code與models](https://github.com/ymy-k/DPText-DETR)
- **Rotated detection**：MMRotate支援Oriented R-CNN、RoI Transformer、Gliding Vertex、Rotated RepPoints等且有Apache2 code／model zoo，提供可靠實作底座。OBB通常有矩形結構約束，不能把它的DOTA AP當一般透視quad的tightness證據。— [官方工具與支持算法](https://github.com/open-mmlab/mmrotate)
- **RT-DETR** 官方有RT-DETR／v2公開訓練code、COCO與Objects365預訓練，原RT-DETR為CVPR2024；最新版同源README連結 **RT-DETRv4**，其官方2026-06-18記載ECCV2026接受，2025-11-17 code/config/checkpoints釋出。v4用DINOv3 ViT-B/16 LVD1689M作teacher；它是box detector，PV應另接mask／polygon refiner，DINOv3 teacher access/license需另驗證。— [原repo](https://github.com/lyuwenyu/RT-DETR)、[v4官方訓練／teacher配置](https://github.com/RT-DETRs/RT-DETRv4)
- **YOLO**：現有YOLOv8-seg是可重現底座；截至查證日Ultralytics官方README已提供YOLO26 detect／segment／OBB，AGPL3或Enterprise授權。可列YOLO11-seg／YOLO26-seg公開模型為架構對照，但不能以YOLO26 DOTA OBB榜分推論panel polygon勝出，也不能無記錄升版改動現有pipeline。— [官方現行模型／license](https://github.com/ultralytics/ultralytics)
- **DBNet／PSENet**：DBNet用A(1−r²)/L內縮、學習binarization；其官方unclip不是watershed。PSENet（CVPR2019）以多尺度kernel逐步擴張分離nearby instances；原repo仍是舊Py2環境，官方README已把Py3實作指向pan_pp.pytorch；舊筆記的`PSENet/python3` branch README目前404，不能照抄失效依賴。— [DBNet原論文](https://arxiv.org/abs/1911.08947)、[DB標籤官方程式](https://github.com/MhLiao/DB/blob/master/data/processes/make_seg_detection_data.py)、[PSENet原論文](https://arxiv.org/abs/1903.12473)、[PSENet官方README](https://github.com/whai362/PSENet)
- **SAM2/2.1** 官方有點／box prompt image predictor、automatic mask generation、fine-tuning code及公開checkpoint，code／weights主要Apache2。它需要prompt或auto-mask sweep，無太陽能板class語意保證；不能讓GT boxes進部署prompt。— [官方SAM2 README](https://github.com/facebookresearch/sam2)
- **SAM3** 原repo2025模型848M，支持text／visual prompt及全concept instances。checkpoint需要HF批准及authenticated access；主要是 **SAM License**，不是Apache2，發布研究需acknowledge、redistribution隨附agreement。**SAM3.1於2026-03-27釋出**，Object Multiplex是在video tracking中128 objects單H100約7倍速度例，不是靜態panel精度增益，也不是「必須8H100」證據。原README prerequisites Python≥3.12、PyTorch≥2.7、CUDA≥12.6；單H100能否跑本專案高密度全解析image batching須量測。— [官方SAM3 repo](https://github.com/facebookresearch/sam3)、[SAM License](https://github.com/facebookresearch/sam3/blob/main/LICENSE)、[3.1 release notes](https://github.com/facebookresearch/sam3/blob/main/RELEASE_SAM3p1.md)
- **本地已否定的配方**：10/15 tile-only image-macro0.367 < full+tile0.732；等epoch／等optimizer-steps的小樣本切片訓練 pooled0.581 < original控制0.741。這只否定30 scenes／84 examples／5epoch／27positive+27negative tiles的配方，不否定全量train-scene多解析mixed training。— [切片消融完整報告](../../reports/太陽能板定位切片消融_2026-10-15.md)
- **自適應少crop不是最高分保底**：舊full+128全覆蓋image-macro0.7321／pooled0.7001；global budget k16只有0.5950／0.5101。model-unseen確認集global_k8 pooled0.80923 < uniform_k8 0.82392，global_k16 0.79766 < uniform_k16 0.80732，且該集合沒有dense50+，不能宣稱密集泛化改善。資源不限時應把完整多尺度覆蓋列精度控制，content selector只能補強。— [全budget原報告](../../artifacts/experiments/localization-global-budget-1014/report.json)、[unseen報告](../../artifacts/experiments/localization-global-budget-unseen-1014/report.json)
- 10/15 train shape gate未提升image-macro0.73113；低conf鄰域gate到0.74834，但TP8082→8026、FP446→195、FN3713→3769，收益主要刪FP且有召回成本。不能直接搬到已fine-tune高召回模型而稱加分。— [原幾何消融](../../artifacts/experiments/localization-geometry-ablation-1015/report.json)
- 舊core審查只提出GT raster→core CC→watershed三層oracle與0.97門檻，明寫未實測；目前沒有來源支持「單尺度核心＋union已達0.97」。— [本地core研究全文](../太陽能%20面板%20核心分割%20計畫審查/core.md)、[既有總審查](../../reports/太陽能%20面板%20核心分割%20計畫審查.md)

### Inferences
- 最強可辯護上限pipeline：**full-resolution／multi-scale全圖＋原圖overlap tiles → 至少兩個獨立instance／polygon候選來源 → polygon-aware duplicate association → local high-resolution boundary/corner refinement → train-OOF quality calibration及有限layout正則 → 凍結CNN重分類 → 文字模組**。精確geometry可分EO／IR架構，無須為共享單模型而犧牲分數。
- 高解析instance分割比semantic union更直接處理touching panels；stride4低解析mask仍會偏邊。可比較大backbone Mask2Former與YOLO大seg＋native-resolution ROI refiner；固定query數必須至少涵蓋train最大instance數及tile空間，200 queries不能無檢查套密集圖。max_det500亦要診斷是否截斷。
- OBB/rotated detector先解召回、orientation、touching；再由可學的四角／邊界head解perspective quad。GT3／5+點或碰真影像邊時，允許mask／polygon fallback，不能以全局「理想平行四邊形」把標註噪聲當正例修掉。
- Grid／row graph可用predictedcenters、角度、normalizedspacing、learnedboundary，做soft能量／排序／duplicate檢查；禁止只因缺一格便補造panel。只有同區image或model evidence支援時生成新proposal，borderpartial及不規則布局不吸附硬網格。圖分割／centerline／watershed缺的是instance seeds與真正內部邊界，可在train oracle證實能解碼後才投訓練。
- SAM2／SAM3自動prompt首選detectorbox＋自身中心positive point＋近鄰中心negative points，在擴大ROI原解析分割；多prompt可做不確定度估計。Prompt／textphrase／maskquality門檻只用train OOF選，不做人工testclick。SAM3 concept detect可補獨立FN，但over-seg整個table是必要診斷，不以文字「solar panel」預設一片。
- 本地 Final 最新 progress 已記載 ASPIRE 在2026-10-22取得 SAM3 作者核准、下載3.45GB權重並SHA核對、真實分割服務成功；早期awaiting review狀態已過時。因此不能說目前仍未授權。這是先前可用證據，太陽能pipeline／新SAM3.1 checkpoint及競賽redistribution仍未驗證；本輪不存取credentials、下載gatedweights或啟GPU。既有授權可覆蓋時直接沿用，不重問權限；確有缺口才保留SAM2與公開seg分支，SAM3列依賴gate。— [最新既有授權紀錄](../../progress.md)
- 黑union有效時，softclipping或boundaryfeature可能加分；保留完全image-only無union分支，並在train OOF做maskedge jitter／darkpanel／壓縮敏感度。無原始unmasked背景時無法模擬真正取消organizer mask的domain，應如實註記。

### Gaps
- 沒找到「同本競賽GT＋同officialTIoU」證明Mask2Former、DPText-DETR、SAM3或最新YOLO26優於目前的primarysource。所有架構推薦是機制與其他benchmark遷移假說。
- 新近PV metadata檢索找到Nicholas Bailey（URTC2025）Context-Adaptive Instance Segmentation for Photovoltaic Panel Inspections、He等（IEEEAccess2025）Multimodal Segmentation for Photovoltaic Module Defect Detection；僅metadata，沒有完整方法／可查code／license，故**不使用其性能或方法作選模依據**。— [Bailey DOI](https://doi.org/10.1109/URTC68753.2025.11533109)、[He等DOI](https://doi.org/10.1109/ACCESS.2025.3640579)
- 既有SolarEnergy2024 Mask2Former PV paper的出版商頁本輪timeout；只保留先前摘要層證據，不聲稱其專用polygonization／publicdataset已核實。Bommes2021的0.9quad-IoU及90.01AP等舊筆記數字本輪未取得全文重驗，不用它們設hardgate。

## 3. 如何把最高分方向轉成不挑val最佳的GE預註冊實驗及採用門檻？

### Takeaway
用原固定781／265、66／15scene split；在66個train scenes內建立固定scene OOF及nested calibration，所有參數／epoch／候選分支在看265 val前鎖定。首波不是盲訓28CNN以外另一大矩陣，而是補EO結果與mask→quad資訊損失，接著由oracle／錯誤分層決定高解析、直接polygon、core/boundary及foundation分支投入。

### Cited Findings
- 場景隔離、OOF門檻、whole-panel類別合併、最後epoch、目前權重與候選的具體實作已在runner／CNNscript；原fixedval反覆開發，因此不能稱未碰過獨立測試。— [固定split](../../data/split.json)、[runner](../../src/pilot_localization.py)、[進度](../../progress.md)、[凍結分類](../../src/apply_panel_cnn.py)
- 既有research提出A純raster/fitter、B binarycores重新CC、C同一binaryseed擴張，且要求不要把GTinstanceID當seed直接帶入部署上限；採用此診斷結構可辨識量化／拓撲／分界錯誤。— [既有core審查](../../reports/太陽能%20面板%20核心分割%20計畫審查.md)

### Inferences
下列均為**工程预註冊提案**；門檻不是文獻保證。共用固定seeds `20261027,20261028,20261029`；train內預先用66scenes建立3折，每折22scenes、EO/IR同scene一起留出，不動原781／265。若scene sizes不均，固定greedy balance image count及panels count且保存foldhash；沒有第三次看val後改折。所有舊公開PV source overlap未驗證，另有generic-pretrained控制。

| GE | 固定候選／訓練與控制 | 要回答的問題及採用／停止條件 |
|---|---|---|
| **GE00** | 不重訓。補EO `last.pt` eval-only；還原hash/split/labelpolicy/inferenceconf；native、quad、foregroundquad全部保留。EO/IR共6geometry分支接同凍結CNN，同原模板／threshold。 | 先補目前最大missing結果；native schema未驗證就只做診斷。已訓練權重沒有OOF時只列開發比較，不憑val最高採用；從GE02建立可選geometry OOF。結果／候選／log每模態立即本地備份，不再等雙模態全部完成。 |
| **GE01** | train-only oracle：每個GT polygon依原coords→raster→contour→native／四角TLS／Huber／minAreaRect；原解析與stride2/4。GT class-agnostic與label-aware oracle分開；union→components單獨control。 | 單純fitter若macro／pooled geometry oracle<0.97或small/border<0.95，先修座標與partialfallback，不訓練core。±0.5/1/2px shift/offset是固定sensitivity，不掃val。0.97/0.95為設計門檻。 |
| **GE02** | 現YOLOv8-seg identical20epochs×3OOFfolds，固定960；擬合／native／foreground3decode。candidatequality用折外預測且內層scene calibration；generic COCO-pretrained同架構、同20epochs為provenancecontrol。 | 分離權重收益、幾何解碼收益、PV外部來源overlap。OOF主geometryF1提升≥0.005且scene-bootstrap95%lower>0才進promotion；frozenCNN三類不得整體掉≥0.005，EO41/42不能增FN。無差則保留原decode。 |
| **GE03** | 同YOLO8初始來源、固定60epochs最後weights，960/1536/1920 fullframe三候選；原圖fullresolution overlap tiles固定shortside128/192（IR）、384/576（EO），overlap0.25/0.50，保留fullframe。每組3seeds，不能中途因val表現追加epochs。 | 查scale／maskstride／retina。fullcovermulti-scale是精度control；adaptive只能加ROI或以同pixelbudget比較，不用少crop替代最高分控制。小GT召回／TIoU至少不退，dense FN顯著減；若增duplicatesFP而tightness無升，停止該mergevariant。 |
| **GE04** | independenthighresinstances：YOLO11／YOLO26 large-seg及Mask2FormerSwin-L公開COCO-pretrained，固定100epochs、最後weight、img1536/1920；queries固定500並另200control（若trainmax>500先調至固定ceilmax+20%）。同fullframe+tiles、同commongeometryrefiner。 | 架構對照不拿AP當selection；記masknative→finalpolygon失真及query/maxdet truncation。GO由trainOOF classagnosticTIoU、每scene／small/border決定，三類frozenCNN作guardrail。資料與masktarget相同，不混入新增外部PVlabels。 |
| **GE05** | oriented→quad：OrientedR-CNN／GlidingVertex／DPText-DETR polygonhead，固定100epochs，R50pretrained與其公開text/DOTApretrained分開；4cornerhead+一般polygonfallback。same1536full/tile。對稱角點loss匹配cyclicrotation及reversal，不人造readingorder。 | OBBIoU改善但TIoU／cornererror未升，不採用OBBfinal；僅retainproposalforGE06。非4point／真邊界GT必報，不把trainpolygon全改成minAreaRect。textpretrained權限／datasetlicense不足就改genericbackbone。 |
| **GE06** | frozenGE02OOF proposals→原解析ROI（context0.10/0.25兩固定值）mask/boundary/cornerrefiner，learnedrefiner固定60epochs；inputproposal必須foldout自動框，GT只作train supervision，並有GTROIoracle診斷。 | 邊界精度、cutCt、spillOt、跨片crop率是否降低；classifierthreshold維持凍結同框control，另外trainOOF才允許重calibrate以顯示cropdomain收益。不得使用testGT或OOFfold自己的GTboxes生成其deploymentinput。 |
| **GE07** | core/boundary/offset3heads：固定100epochs；先GE01oracle，binarycores r0.4/0.6/0.8、stride1/4，flat／gradientwatershed vs3scalepse r0.4/0.7/1.0 vscenter-offset/graphsplit。推論unionfromimage、無unioncontrol。 | 先seedCCrecall≥99.5%、merge/split各<0.5%、decodergeometry≥0.97再訓練。core微擾±1px令TIoU掉>0.02或partialpanel不穩，就停止單尺度flatwatershed，改learnedboundary／polygonhead。這些先驗門檻需報未達，不宣稱已完成。 |
| **GE08** | frozenGE02OOF自動promptSAM2.1large、SAM3image（gated權限通過才排）、SAM3.1另版本；textphrases固定3個`solar panel`,`photovoltaic panel`,`solar module`只train選。detbox/positivecenter/neighbornegative及expandROI固定兩策略。zero-shot0epochs；若必要fine-tune固定40epochs，各有identitynopromptrefinementcontrol。 | 只用trainGT算prompt/maskoracle與qualitycalibration；test全自動。若整table合併率升／dense小panelFN未改善，停止conceptfullimagebranch，保留localrefiner。SAM3不下載／啟動直到access/license/recordgate，H100memory與latency實測，無最低8GPU假說。 |
| **GE09** | trainOOF polygonqualitycalibrator與ensemblematcher：同instance以polygonIoU、center、boundaryagreement配對；native／quad／maskquality投票，noensemble與簡單polygonNMS控制；grid softdirection／sharedline／neighborenergy作單因素、禁止缺格硬補。 | softlayout不退border/partial、回收proposal必有image/modelevidence；FP/FN/TIoU皆報，不只render好看。ensemble需證明錯誤互補，若僅重複候選增加FP則停止。 |
| **GE10** | 最終train選定single與ensemble，固定兩個registry候選；全1046可選重訓時先永久鎖hyperparams／epochs，再696×2test自動推論；原781模型候選保留可rollback。 | officialschema／CSVcoverage1392、label/reasonvalid、finitebounds／selfintersection／order、noduplicatekey、model/data/code/licensehash通過才產出finalcandidate。officialkit未公開仍保留proxy/reference雙報；正式比較須官方submission，不宣稱內部0.9已勝榜首。 |

**OOF選擇與val使用規則。** 每個模型選用最後epoch；GE03/04/05固定較長配方各自報收斂loss，若未收斂，寫為固定預算失敗而非偷偷跑到val好為止。OOF選geometry主criterion預先固定classagnosticpooledTIoU；sceneequal平均、EO/IR及異常class-awareF1為guardrail，場景bootstrap10000次用scene為unit。同時report3seeds平均／最差，不以maxseed選模型；閾值／merge／prompts以nestedtraincalibration，classifier與text不以geometryval重調。通過OOF的前2候選才各做一次固定265valpromotion，若顯著崩潰，記domainfailure並保留baseline；後續設計回到trainOOF而非val挑補丁。舊val已污染，promotion只是surprise-riskgate，不能恢復成獨立test。

**每次GE固定輸出。** 265val全鍵／trainOOF全781對，permodality、perclass、perscene（含EO41/42訓練正域、EO40val正域）、每sceneinstances分母。IoU50/75/90、polygonarea、shortside_trainquantile桶；border距離0–2px／2–8px／>8px；真imagepartial與人工tilecut分開；GTnon4point、isolated/touching/overlap、orientation/perspective、densityunder20/20–49/50+。GTstrata僅離線評估，不供routing。

**錯誤分解。** preNMSproposalcoverage→postmergecoverage→最佳IoU但未配對→finalCt／Ot／TIoU；每class TP/FP/FN、normalmisclassification、defectmissclassification、duplicateFP、merge2GT、split1GT、query/maxdet截斷、native→quadarea/corner/symmetricboundarydistance。既有CNN凍結threshold的endtoend三類宏指標＋matcheddefectcoverage同報；文字conditionalF1不能代替漏框損失。每圖保留自動overlay供train/valreview，不人工修改testoutput。取finalsubsetGTlabels只用eval不流入candidate。

**官方差距gate。** G1來源與參數可復現（source/data/model/split/evaluatorhash）；G2全樣本格式、geometry與licensepass；G3 trainOOF選模及固定val無崩潰；G4 kit若釋出先跑官方local同構，不以作者reference冒充；G5預先registry候選官方提交得到真正0.7/0.3composite後才下結論。若kit始終未公開，只在已授權提交階段作固定single/ensemble官方comparison，不透過大量public試錯反推testlabels，且注意最後有效提交的Private規則由規則研究另外驗證。

**資源與依賴。** 不限理論compute：完整3fold×3seed、大backbone100epochs、全多尺度及modelensemble皆保留；可以多H100做獨立GE並行，但平台故障與volatilevolumes要求每fold／epoch段立即archive/report/hash並本地取回。H100／5080具體峰值、batch與ROI吞吐須實測，不能按SAM3videoH100demo推image成本；DPText/Mask2Former/MMRotate舊環境compile應隔離並鎖commit，YOLO新版本不覆蓋8.3.230baseline。Gatedweights／DINOv3teacher／externalPVprovenance及競賽Colabreproduce是實際依賴，不以資源不限視作已具備。此研究沒有觸發GPUjob／登入或購買。

### Gaps
- GE目前均未執行；mask拓撲／邊界oracle、native接CNN、EOfinaleval、externalcheckpointoverlap及nativeofficialschema仍是實際缺口，不能把它們寫成完成成果。
- 任意固定threshold／epoch／seed數都是可審查工程起點，沒有文獻為本資料保證effectsize或samplepower。val僅15scenes且crack9個，置信區間與正域泛化尤重要。

### 完整參考文獻及來源覆蓋
1. Yuliang Liu, Lianwen Jin, Zecheng Xie, Canjie Luo, Shuaitao Zhang, Lele Xie. **Tightness-Aware Evaluation Protocol for Scene Text Detection.** CVPR,2019,pp. 9612–9620. [CVF原論文](https://openaccess.thecvf.com/content_CVPR_2019/html/Liu_Tightness-Aware_Evaluation_Protocol_for_Scene_Text_Detection_CVPR_2019_paper.html)；[作者程式](https://github.com/Yuliang-Liu/TIoU-metric)。本輪直接全文讀script驗Ct/Ot/matching。
2. Isaac Corley, Conor Wallace, Sourav Agrawal, Burton Putrah, Jonathan Lwowski. **Aerial Infrared Health Monitoring of Solar Photovoltaic Farms at Scale.** arXiv:2503.02128,2025（preprint；不冒稱已接受venue）. [全文](https://arxiv.org/html/2503.02128v1)。本輪全文直接抓§3/table1；未核實publiccode／dataset可下載，故不用其資料當已可用pretraining。
3. Lukas Bommes, Tobias Pickel, Claudia Buerhop-Lutz, Jens Hauch, Christoph Brabec, Ian Marius Peters. **Computer vision tool for detection, mapping, and fault classification of photovoltaics modules in aerial IR videos.** Progress in Photovoltaics: Research and Applications,2021. [DOI](https://doi.org/10.1002/pip.3448)。本輪Crossref出版社metadata／abstract核實；全文細節未重驗，不用旧quadthreshold性能數字。
4. Bowen Cheng, Ishan Misra, Alexander G. Schwing, Alexander Kirillov, Rohit Girdhar. **Masked-attention Mask Transformer for Universal Image Segmentation.** CVPR,2022. [論文](https://arxiv.org/abs/2112.01527)；[官方code](https://github.com/facebookresearch/Mask2Former)；[公開models](https://github.com/facebookresearch/Mask2Former/blob/main/MODEL_ZOO.md)。本輪直接讀README及modelzoo。
5. Maoyuan Ye, Jing Zhang, Shanshan Zhao, Juhua Liu, Bo Du, Dacheng Tao. **DPText-DETR: Towards Better Scene Text Detection with Dynamic Points in Transformer.** AAAI37(3),2023,pp. 3241–3249. [原論文](https://arxiv.org/abs/2207.04491)；[officialcode/model/datarestrictions](https://github.com/ymy-k/DPText-DETR)。本輪核實AAAI、abstract、models及舊環境；PV轉用純假說。
6. Minghui Liao, Zhaoyi Wan, Cong Yao, Kai Chen, Xiang Bai. **Real-time Scene Text Detection with Differentiable Binarization.** AAAI,2020. [原文](https://arxiv.org/abs/1911.08947)；[DBofficialcode](https://github.com/MhLiao/DB)。本輪abstract與labelcode直接核實。
7. Wenhai Wang, Enze Xie, Xiang Li, Wenbo Hou, Tong Lu, Gang Yu, Shuai Shao. **Shape Robust Text Detection with Progressive Scale Expansion Network.** CVPR,2019,pp. 9336–9345. [原文](https://arxiv.org/abs/1903.12473)；[官方code及Py3移植指向](https://github.com/whai362/PSENet)。本輪abstract與README；未執行BFScode。
8. Yue Zhou, Xue Yang, Gefan Zhang, Jiabao Wang, Yanyi Liu, Liping Hou, Xue Jiang, Xingzhao Liu, Junchi Yan, Chengqi Lyu, Wenwei Zhang, Kai Chen. **MMRotate: A Rotated Object Detection Benchmark using PyTorch.** ACM Multimedia,2022. [官方code／citation/license](https://github.com/open-mmlab/mmrotate)。本輪README直接核實。
9. Wenyu Lv et al. **DETRs Beat YOLOs on Real-time Object Detection.** CVPR,2024. [論文](https://arxiv.org/abs/2304.08069)；[官方RT-DETR/v2code](https://github.com/lyuwenyu/RT-DETR)。本輪README核實venue及公開models。
10. Zijun Liao, Yian Zhao, Xin Shan, Yu Yan, Chang Liu, Lei Lu, Xiangyang Ji, Jie Chen. **RT-DETRv4: Painlessly Furthering Real-Time Object Detection with Vision Foundation Models.** ECCV,2026（officialrepoacceptanceannouncement）；[官方code/config/models/teacher](https://github.com/RT-DETRs/RT-DETRv4)。[原論文 arXiv:2510.25257](https://arxiv.org/abs/2510.25257)，2025 preprint；本輪直接核官方 BibTeX 作者及repo ECCV 2026接受紀錄。
11. Nikhila Ravi, Valentin Gabeur, Yuan-Ting Hu et al. **SAM2: Segment Anything in Images and Videos.** arXiv:2408.00714,2024. [論文](https://arxiv.org/abs/2408.00714)；[官方SAM2/2.1code/models](https://github.com/facebookresearch/sam2)。本輪README直接核prompt/training/license；不報未查venue。
12. Nicolas Carion, Laura Gustafson, Yuan-Ting Hu, Shoubhik Debnath, Ronghang Hu, Didac Suris et al. **SAM3: Segment Anything with Concepts.** arXiv:2511.16719,2025. [論文](https://arxiv.org/abs/2511.16719)；[officialrepo](https://github.com/facebookresearch/sam3)；[license](https://github.com/facebookresearch/sam3/blob/main/LICENSE)；[SAM3.1March2026release](https://github.com/facebookresearch/sam3/blob/main/RELEASE_SAM3p1.md)。本輪README/license/release直接核實；未取得gatedweights。
13. Ultralytics作者團隊. **Ultralytics YOLO官方模型及授權文件.** 動態文件，查2026-10-27. [官方repo](https://github.com/ultralytics/ultralytics)。官方README存在YOLO26-seg/OBB；屬code/model來源，不冒稱PV實證論文。
14. CVUTIMR作者單位. **PV_YOLOv8_models公開模型包.** 年份與原訓練dataset待核. [原URL](https://imr.ciirc.cvut.cz/uploads/Datasets/PV_YOLOv8_models.zip)。本輪只核本地manifest之source/hash；網站SSL證書驗證失败，不繞過驗證、不重下載模型。
15. 本專案2026-10-08至10-27progress、切片／geometry／budget／core報告與原始碼：已於本輪讀全文或解析reportJSON，具體檔案inline引用。數字沿用既有實驗，只新核hash及labelJSONcounts。早期「normal-only更正」「單尺度watershed已成功」「PV專用polygonization」均未列已證實新結論。

查證方法：ALL_TOOLS搜尋服務雖列出web_run，實際回覆notavailable；本輪改用Pythonurllib直接抓原論文arXiv／CVF、官方GitHubrawREADME/modelzoo/license、Crossref出版社metadata。沒有把web搜尋snippet當全文；PMC頁只回recaptcha、ScienceDirecttimeout、CVUTSSL失敗均列缺口，未繞過。來源涵蓋metric原論文/implementation、2025PV原文、2021跨廠PV摘要、textpolygon/kernel方法、instance/rotated/detection工具、SAM2/3及最新release/license、本地全部关键消融。新近PVperformance缺完整benchmark/code時明示缺口，不把低可信新preprint排名當最高分承諾。
