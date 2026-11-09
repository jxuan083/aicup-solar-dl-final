# 太陽能板架構與驗證稽核

查核日期：2026-11-09。這份筆記只處理本賽架構、驗證可信度與可執行重構順序；本研究者沒有訓練、安裝或推論新模型。原先承諾的重構程式尚未實作；父任務的H100 v2容器只做環境檢查後已釋放，Qwen模型登錄匯入另由CPU helper執行，均不能當新模型測試成果。來源分三級：主辦方公開競賽頁；參賽者repo所收錄的kit／group鏡像；本機程式及已保存的實驗證據。後兩者不冒稱主辦方原始評測程式或獨立官方下載件。

## 一 現有架構與失敗證據能證明什麼

### Takeaway

兩階段「面板定位→逐板分類」可以保留；本輪最大的可信度問題是未對齊的評分語意、與鏡像連拍群組不相容的歷史切分，以及GT裁切校正後直接套到自動框。換大backbone是合理實驗，但目前沒有證據能將整個0.8100→0.18399落差歸因於模型容量，或用某個比例把本地分數校準成官網分數。

### Cited Findings

- 使用者貼回15:23:28官網結果：總分0.1287978、194/204；F1_TIoU0.18399、F1_TEXT0、crack0.02898、hotspot0.00843、normal0.51457。上傳檔案bytes未獨立取得，依顯示檔名對應本輪候選；本地開發macro TIoU為0.8099894191。[本機原始回報][result]
- 提交使用的架構是EO前景連通區→四邊形→原10/22 MobileNetV3-small；IR為20epoch YOLOv8n-seg→foreground_quad→原MobileNet。兩個分類器的原OOF門檻是EO0.9899863601、IR0.9984987974。每類異常填固定句，沒有可驗證的成因分類器。[本機manifest][manifest]；[EO推論紀錄][eo-infer]；[IR推論紀錄][ir-infer]
- test輸出137個crack與15個hotspot，後者只分布於14張IR圖；152個異常的reason都非空。這排除「本機提交檔的reason全部漏寫」這個簡單解釋，並不證明官網成功配對數或隱藏成因覆蓋。[本機原始回報][result]
- 舊EO test定位只產生5,537個候選，而較新EO定位在同一批696張圖產生37,054個候選；這是重大模型／後處理差異，沒有test GT時，數量本身不能判定誰正確。[本機進度紀錄][progress]；[較新EO test推論紀錄][latest-eo]
- 分類訓練由GT polygon建立crop；`build_crops`拉正到128×224，OOF按原embedding scene進行，`apply_panel_cnn`則對自動框裁切。原程式自己明示automatic-crop distribution shift沒有校正。[訓練程式][train-code]；[凍結推論程式][apply-code]
- 目前全部hotspot固定句為「推測旁路二極體發生異常，導致該區電池串被迫旁通而發熱。」本機444個hotspot GT中該原句只出現2次（train2、val0），含「二極體」的描述共31筆；含「內部／隱裂／電性」任一詞共207筆。這是本研究對原始train JSON及提交JSON的靜態統計，不是官方隱藏成因分類。[本機標註根目錄][train-labels]；[本機提交檔][submit]；[本研究audit metadata][audit]
- 官網只承認其計算結果，公開頁仍把具體配對／BERTScore／彙整指向evaluation kit；同一個Public score用的是最近一次有效提交，非歷史最高。[主辦方競賽頁](https://www.aidea-web.tw/topic/3c8ec48b-0dff-4b14-9b5e-d91bbb98c699)

### Inferences

- **已證實的工程問題**：EO與IR定位的實作不一致；class threshold來自不同裁切分布；把所有熱點直接說成二極體故障沒有模型判斷支撐；本地幾何實作不符合新找到的kit鏡像敘述。這些都不靠「更重的訓練」自動解決。
- **強烈但仍有來源條件的泛化風險**：若鏡像group表確為官方補充檔，歷史切分將連拍群拆開，開發成績可能嚴重樂觀。模型可能記場景／面板外觀，而不是學跨場域瑕疵。
- **不成立的捷徑**：不能把所有差距都算在metric。新的敘述允許IoU<.5拿部分定位分，舊proxy反而將它們記0；這個差異不保證修正後本地會下降，更不能解釋全部Public落差。必須在同一份凍結預測上平行重算，才知道metric本身造成多少差異。
- 15個hotspot相對val128個是低輸出訊號；test真實比例未知，不能據此直接降低threshold或人工把更多test框改成hotspot。應在乾淨的group OOF自動裁切分布重新校正。
- 文字0分與「沒有足夠的同類IoU≥.5配對」、「缺少某種成因」、「描述語意錯誤／群組平均過低」均相容；沒有平台matched-instance診斷時不能唯一判因。

### Gaps

- 沒有test GT、平台配對清單、隱藏成因組與其參考句；不能量化召回／誤報來源，也不能斷言漏的是哪一種成因。
- 尚未使用與新kit語意一致的本地程式重算已保存預測，因此「metric差距」與「domain shift差距」尚未分離。
- 目前沒有新模型、adapter或新資料切分的實測分數；不得把下述架構圖當成已實作成果。

## 二 評分與連拍群組的來源及獨立測試

### Takeaway

找到的確是同場資料與kit鏡像，但尚未拿到可認證的主辦方原件。應保留歷史781／265切分與舊proxy，把新群組表與新評分實作另建版本、先用手算案例驗證，再決定新的實驗選擇依據。

### Cited Findings

- 主辦方公開頁明確說定位、文字配對與BERTScore設定以官方kit為準，且可調整資料／規則並公告。公開HTML沒有可直接取得的kit或`train_groups.csv`連結；本次精確搜尋也未找到主辦方域名下可公開下載的補充件。[官方頁](https://www.aidea-web.tw/topic/3c8ec48b-0dff-4b14-9b5e-d91bbb98c699)
- Gavin repo補充README說明同名EO／IR是同時刻配對，但視角／解析度不同、沒有像素對齊保證；group代表同次連續拍攝；異常以整片模組標註。它自述這是補發的資料集說明，並將評分依據指向author-kit_1012。[補充README鏡像](https://github.com/GavinLou/aicup2026-solar-vlm-fewshot/blob/500a9bba449c388b680e223ee81711b33c638561/README_%E8%B3%87%E6%96%99%E9%9B%86%E8%AA%AA%E6%98%8E.md)
- 兩個獨立public repo均收錄自稱2026/10/12 kit的詳細README；kit沒有官方評分原碼。Gavin的`code/aicup_eval.py`是參賽者重實作，原因分群也明說是關鍵字推估。[Gavin README](https://github.com/GavinLou/aicup2026-solar-vlm-fewshot/blob/500a9bba449c388b680e223ee81711b33c638561/README.md)；[另一鏡像](https://github.com/111b15175/AI_CUP/blob/128bb5c2f71f75812fb9717c89f2633bf0d82393/README.md)；[社群實作](https://github.com/GavinLou/aicup2026-solar-vlm-fewshot/blob/500a9bba449c388b680e223ee81711b33c638561/code/aicup_eval.py)
- 本次窄範圍檔名搜尋已遍歷`/Users/pl/Downloads`及iCloud `課業/`，沒有找到`train_groups.csv`或author-kit_1012類競賽檔案；以solar/aicup/9_16/9_30/author/1012/train/補充篩選ZIP檔名也無候選。這個結論不涵蓋其他目錄、任意命名壓縮檔內容或使用者帳號內可下載附件。[本研究audit metadata][audit]
- Gavin的`splits/folds.csv`含1,046個唯一frame_id，與本機資料ID完全相同，有12個group。其本機副本SHA256為`b04aaf152dbfc3763f36162950fd59dc0ee77d6a0630383e0442cd734256baee`。它是衍生fold表，不是已驗證的官方原始CSV。[公開fold表](https://github.com/GavinLou/aicup2026-solar-vlm-fewshot/blob/500a9bba449c388b680e223ee81711b33c638561/splits/folds.csv)；[本研究audit metadata][audit]
- 以該表對照本機歷史切分，有5個group同時出現train與val：G04=301／4、G01=227／61、G02=54／143、G07=21／37、G10=56／16。數字是frame pairs，不是EO+IR圖數。[本研究audit metadata][audit]；[歷史split][old-split]
- 在本機GT按鏡像group統計，全部352個crack只落在G04=310、G01=34、G07=8；444個hotspot落在G04=216、G02=190、G03=31、G01=7。[本研究audit metadata][audit]
- 群組交叉驗證須讓同一group不重疊；超參數／門檻選擇和最終評估若混用同一份資料會產生樂觀偏差。[GroupKFold官方文件](https://scikit-learn.org/stable/modules/generated/sklearn.model_selection.GroupKFold.html)；[Nested CV官方範例](https://scikit-learn.org/stable/auto_examples/model_selection/plot_nested_cross_validation_iris.html)

### Inferences

**不直接套Gavin的fold配置**：它第1輪一次留G01+G07+G03，會把EO僅有的3個positive groups拿走2個，train只剩G04。此時若inner OOF再留G04，classifier fit集合沒有正例，不能假裝有可靠的群組OOF門檻。先做positive-support audit，再定fold。

建議另存group profile：三個outer folds各留一個crack group，其他9組按IR positive與正常數平衡分配。先以G04作hard-holdout smoke：val305 pairs／310 crack，train741 pairs／42 crack且仍有G01、G07兩個positive groups；inner可做2-fold，讓G01和G07分別留出。這不是要獲得漂亮分數，而是直接檢查跨主要裂痕場景的遷移。

**獨立可手算評分fixtures（以下數值由幾何代數推導，非抄程式輸出）**：

| fixture | 輸入 | 正確期望與要防止的錯誤 |
|---|---|---|
| 完美單框 | 同類GT與prediction都是[0,0]–[10,10] | R=P=F1=1；reason配對1個 |
| IoU低於.5仍有定位分 | GT同上，prediction[0,0]–[4,10] | IoU=.4，R=.16、P=.4、F1=8/35≈.228571；文字配對數0。分開測定位與文字match |
| 最大交集不等於最大IoU | GT100面積；P1=[0,0]–[8,10]，P2=[0,0]–[20,10] | Recall選P2：R=.5；precision對同GT只留P1=.8，因此P=.4；F1=4/9。若用最大IoU選recall會算錯 |
| 精確重複 | 一個GT、兩個一模一樣perfect predictions | R=1，P=.5，F1=2/3；文字只配一個且同分取前者 |
| 同類spill | 兩個solar GT：[0,0]–[10,10]與[10,0]–[20,10]；一個solar pred涵蓋兩片 | 每個GT recall=.5；R=.5；P=.25（另一片spill一半），F1=1/3 |
| 異類不應加入spill | 上例第二個GT改crack | solar per-class R=P=.5，F1=.5；crack類0分，整體macro=.25。舊proxy會將異類面積算進solar spill |
| 無效框也進分母 | 一個perfect prediction，再加一個同類零面積框 | R=1，P=.5，F1=2/3；無效框不得配文字 |
| 字義修復與clip | bow-tie polygon [[0,0],[10,10],[10,0],[0,10]]；另測超出影像框 | 按鏡像規格`buffer(0)`面積25；不可自行改成`make_valid`後所有parts總面積50；評分本身不得先clip座標到影像範圍 |
| 錯類／缺圖 | GT crack而pred hotspot；manifest另有一張GT但pred缺key | 錯類不得match；缺圖視為空，保留其GT分母。key集合來自固定manifest，不能取交集 |
| Text成因缺覆蓋 | cause A有matched score=.8，cause B有GT但無matched | raw=0、F1_TEXT=0；不是只平均有match的cause |
| Text調和與rescale | A matched scores [.8,.6,0]，B=[.7,.5] | mA=7/15、mB=.6、raw=.525，TEXT=.5625 |
| Text負值不可先截斷 | A=[-.2,.8]、B=[.6] | mA=.3，raw=.4，TEXT=.25；若先將-.2裁成0會錯算TEXT=.45 |
| Text邊界 | raw=.30／.70；有一cause均值≤0 | 分別0／1；cause均值≤0整體0；unmatched predictions文字不影響m_k |

這些fixtures的規格前提仍需原官方kit核驗；測試應由獨立解析值寫成，不用同一段生產函式生成expected。可暫命名`kit_mirror_20261012`，避免把未核驗重實作稱為官方程式。

### Gaps

- 尚無官方原始group CSV的hash或作者簽章；兩個鏡像內容一致只能提高可信度，不能完成來源認證。
- 尚無本輪預測的全部hidden-cause matched coverage；不能把keyword cause當真實官方cause。
- 社群`aicup_eval.py`主程式用全部GT建立文字refs，而`find_best_reasons.py`也掃全部train；若直接用來做fold驗證，包含val原因句的references會使文字近似評估樂觀。應自己實作fold內候選／refs邊界，不照搬其CLI。

## 三 最小重構架構與實驗順序

### Takeaway

推薦保留清楚的定位、瑕疵分類、成因三個責任，以強預訓練視覺encoder＋adapter替換分類／成因表徵；外層group隔離、真實自動框校正與逐成因coverage是接受新模型的必要條件。先做能區分問題來源的少量對照，不能將新定位、大backbone、新門檻與新文字全部同時換掉再宣稱某模型提升。

### Cited Findings

- 主辦方任務同時要求位置與根因文字，允許額外公開模型／資料，但須記錄來源及實際用法；不得人工標註、修改測試資料或預測。[主辦方規則](https://www.aidea-web.tw/topic/3c8ec48b-0dff-4b14-9b5e-d91bbb98c699)
- 原始模組標註是whole-panel polygon，EO與IR沒有保證像素對齊；因此從這些labels無法得到裂縫像素mask或直接做pixel-aligned跨模態融合的監督。[資料說明鏡像](https://github.com/GavinLou/aicup2026-solar-vlm-fewshot/blob/500a9bba449c388b680e223ee81711b33c638561/README_%E8%B3%87%E6%96%99%E9%9B%86%E8%AA%AA%E6%98%8E.md)
- 機率校正應用與訓練分離的資料；相同群組也要在估計／校正邊界隔開。[scikit-learn校正文件](https://scikit-learn.org/stable/modules/calibration.html)；[GroupKFold](https://scikit-learn.org/stable/modules/generated/sklearn.model_selection.GroupKFold.html)

### Inferences

建議新架構（方案，尚未實作）：

```mermaid
flowchart LR
  E[EO原圖] --> ES[EO面板instance segmentation]
  I[IR原圖] --> IS[IR面板instance segmentation]
  ES --> C[逐片拉正裁切與可選局部視圖]
  IS --> C
  C --> B[強預訓練視覺encoder]
  B --> A[EO與IR分開的LoRA或adapter]
  A --> D[normal或defect分類頭]
  A --> R[train原因弱標籤成因頭或檢索]
  D --> O[整片polygon與類別]
  R --> T[該成因train-only代表句]
  O --> J[固定格式JSON]
  T --> J
```

- EO必須將學得的instance分割當主要候選；黑背景聯集作外緣約束／漏框診斷，不能把整個連通塊直接當單片。IR同理。保留輸出native mask、quad、foreground-refined三種診斷，精簡成預先指定primary，避免validation選到的分支被叫獨立測試。
- stronger encoder和adapter配置交給另外兩份研究結果，但分類頭至少須比較CLS與spatial／patch pooling，因局部裂痕容易被整片縮圖與全域CLS平均掉；local view只能用面板級MIL loss，不能造出像素級瑕疵GT。
- 原地切換MobileNet到大模型仍不足：正常樣本要有真實自動框偏差、邊界跨板及反光等hard negatives；訓練/校正crop生成方式與部署一致。
- 成因頭可用train reason弱標籤群組，但應保存不確定／多種分群方案，不能假設keyword group就是官方答案。EO、IR尚未配準前，只做pair-level metadata或經核驗的late fusion，不直接拼像素或複製座標。

**最小階段與接受／停止條件**：

1. **C0 評分合約**：保留舊proxy與歷史分數；獨立寫新評分器並通過上述手算fixtures。官方原件核驗完成前，名稱保留mirror限定。對同一批已凍結val predictions平行重算，只報metric改變，不能稱模型變好。
2. **C1 分組合約**：新建`group12_v1` manifest，保留原781／265不變；驗證1046 IDs無漏／重、EO/IR同名對不拆、outer與inner群組無交集、每個fit集合有正例，列出逐group正例與causes。若某fold只有一個positive group，不宣稱能作該類群組OOF校正。
3. **C2 重新建立可比較baseline**：舊MobileNet、舊localizer若先前看過新outer-val的label，就不能當乾淨的初始模型；從與本賽無關的通用預訓練權重重訓。先以G04 hard holdout作end-to-end baseline；inner固定group選門檻，outer只評估。沒有乾淨baseline，先停止ranking新backbone。
4. **C3 強encoder＋adapter最小對照**：相同乾淨外層split、相同candidate polygons、相同訓練instances與增強，跑舊分類器／新encoder線性probe／同encoder adapter三組。先固定全圖與crop解析度，再把局部視圖或解析度變更列成另外消融。若只在GT裁切好、自動框不改善，不接受為完整管線提升。
5. **C4 檢查成因與召回**：門檻在inner automatic-crop OOF以完整定位／coverage目標選；列per-class PR、每個proxy-cause的matched count、reason均值與harmonic bottleneck。若nested localizer沒排除inner holdout，必須標為有幾何洩漏風險，不能把classifier-only OOF稱完整管線OOF。理想做法為每inner fold重訓localizer；便宜比較則使用未在本賽fit的凍結generic geometry，另報其局限。
6. **C5 三個outer folds壓力測試與部署**：候選需在G01／G04／G07等正例域逐一報告；outer fold不是無限輪調參集。所有設定定案後，才以全部1046 train重訓，透過train OOF保存門檻、train-only原因模板與模型hash；test一次自動推論、官方checker、分模態／偽色輸出分布審計，再決定平台提交。不能按test預測數把threshold硬拉到預期比例。

使用者另外匯入的大型Qwen VLM適合作為可選的train／val成因分類或盲審對照分支；是否能部署及其精確型號由匯入任務核驗。此研究階段只使用train／val，排除test補標與逐筆修正；若之後成為自動推論管線的一部分，須事前固定流程並重新核對官方規則。沒有成因與定位驗證，不能宣稱它解決TIoU。這是本研究的工程用途建議，不是該模型已實測有效的結論。

最先應產出的不是新的提交JSON，而是：來源manifest、group overlap與positive-support audit、評分fixture結果、clean baseline／adapter對照表。這些合約修好後，較強視覺能力的增益才可被可信地量到。

### Gaps

- 原官方group與kit原件、test真實成因分布、完整scorer與outer profiles仍未取得／實作；研究不能把它們寫成完成。
- 單卡H100的實際吞吐及adapter收益須由另外研究的模型規格與實測決定，本筆記不捏造訓練時間／最低GPU時數或分數承諾。
- 這份最小實驗方案對何種backbone最快／最準不作結論，避免和backbone、adapter研究重複。

[result]: </Users/pl/Library/Mobile Documents/com~apple~CloudDocs/課業/四上/Deep Learning/Final/docs/results/2026-11-09_best_development.json>
[manifest]: </Users/pl/Library/Mobile Documents/com~apple~CloudDocs/課業/四上/Deep Learning/Final/artifacts/experiments/best-submission-1109/manifest.json>
[eo-infer]: </Users/pl/Library/Mobile Documents/com~apple~CloudDocs/課業/四上/Deep Learning/Final/artifacts/experiments/best-submission-1109/EO_val/inference.json>
[ir-infer]: </Users/pl/Library/Mobile Documents/com~apple~CloudDocs/課業/四上/Deep Learning/Final/artifacts/experiments/best-submission-1109/IR_val_foreground_quad/inference.json>
[latest-eo]: </Users/pl/Library/Mobile Documents/com~apple~CloudDocs/課業/四上/Deep Learning/Final/outputs/submission-1109/EO_test/inference.json>
[progress]: </Users/pl/Library/Mobile Documents/com~apple~CloudDocs/課業/四上/Deep Learning/Final/progress.md>
[train-code]: </Users/pl/Library/Mobile Documents/com~apple~CloudDocs/課業/四上/Deep Learning/Final/src/eo_cnn_probe.py>
[apply-code]: </Users/pl/Library/Mobile Documents/com~apple~CloudDocs/課業/四上/Deep Learning/Final/src/apply_panel_cnn.py>
[old-split]: </Users/pl/Library/Mobile Documents/com~apple~CloudDocs/課業/四上/Deep Learning/Final/data/split.json>
[train-labels]: </Users/pl/Library/Mobile Documents/com~apple~CloudDocs/課業/四上/Deep Learning/Final/9_16_train_set/train/IR/label/>
[submit]: </Users/pl/Library/Mobile Documents/com~apple~CloudDocs/課業/四上/Deep Learning/Final/submissions/submit_best_2026-11-09.json>
[audit]: <architecture_validation_audit.json>
