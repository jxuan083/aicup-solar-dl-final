# 評分、Oracle 與驗證設計審查（2026-10-08）

## 1. 本地 TIoU 是否足以作為計畫驗收依據？

### Takeaway
`src/evaluate.py` 是暫定代理指標，與 TIoU 作者公開程式有實際差異；目前不能把 0.97 門檻或角點偏移實驗稱為官方分數。最先應處理的是評估圖片集合不完整會漏算的風險。

### Cited Findings
- 官方公開頁已明示：定位涵蓋 Normal 與異常；類別整合、實例配對、未配對與空文字處理、BERTScore 模型及正規化均以官方 evaluation kit 為準。公開頁沒有給出足以重建完整評分器的設定。— [官方競賽頁，Evaluation Criteria Guidelines](https://www.aidea-web.tw/topic/3c8ec48b-0dff-4b14-9b5e-d91bbb98c699)
- 作者公開 `script.py` 中 `funcCt`／`funcOt` 在未覆蓋／溢出比例 ≤0.01 時回傳 1；本地一律乘 `1-ratio`。— [作者程式 L104–159](https://github.com/Yuliang-Liu/TIoU-metric/blob/master/script.py#L104)；[本地評分器](../../src/evaluate.py)
- 作者的 Ot 以其他 GT **聯集**與 D 的交集面積計算，再扣除落在目標 G 內的部分；本地把 D 與每個其他 GT 的交集相加，未去除重疊。GT 相互重疊時尤其不同。— [作者程式 L128–159](https://github.com/Yuliang-Liu/TIoU-metric/blob/master/script.py#L128)；[本地評分器](../../src/evaluate.py)
- 作者依 GT、DT 輸入順序 first-fit，要求 `IoU > 0.5`；本地先按 IoU 由大到小配對，接受 `IoU >= 0.5`。作者還把座標轉整數，本地保留浮點。— [作者程式 L60–74、L311–325](https://github.com/Yuliang-Liu/TIoU-metric/blob/master/script.py#L311)；[本地評分器](../../src/evaluate.py)
- 本地 CLI 使用 `keys = [k for k in gt if k in dt] or list(gt)`：只要部分預測 key 命中，遺漏圖片就不納入分母；`evaluate()` 本體接受完整 keys 時沒有此問題。— [本地評分器 CLI](../../src/evaluate.py)

### Inferences
- **P0 修正建議**：評估一定由固定 split manifest 決定圖片集合；缺少預測視為空列表、額外 key 拒絕或明確列警告。這比微小公式誤差更可能造成驗收失真。
- 建立兩個清楚命名的模式：`local_proxy_v1` 與 `author_reference_2019`，保存版本與評分設定；官方 kit 出現後再加 `official`。不要無聲改掉既有分數定義，也不宣稱作者 code 就是競賽 code。
- 配對 regression cases 應涵蓋：IoU 恰為 0.5、漏圖片、重複框、相鄰 GT、有重疊 GT、跨類別誤分類、無 GT、空預測、浮點角點。先以幾何小案例核對，再在遠端對同一批預測比較模式。
- P2 ≥0.97 仍可當工程門檻，但須註明是哪個模式；既有 0.533／2px→0.858 分數在修正後需重新計算，不能跨版本直接比較。
- probe1／probe2 只有 Public test 分數，沒有 test GT；train 上推估不能「明確確認」micro／macro。資料難度與配對誤差同樣會改變分數。將結果當弱證據，P1 的完成條件改為「官方 kit 或官方明確回覆」。

### Gaps
- 未取得登入後下載區的 evaluation kit；因此同標籤配對是否必要、Ot 是否跨類別、模態如何彙總都尚未確認。
- 尚未遠端實測評分器差異影響大小；本筆記只有來源與程式閱讀，沒有執行本地運算。

## 2. GT 核心 Oracle 與場景 OOF 能否驗證整條路線？

### Takeaway
GT 核心只能驗證後處理幾何能力，不能證明模型可辨認核心，也不能代表分類與文字的端到端上限。場景分組正確，但 embedding 分群不保證完全隔離同一實體場域。

### Cited Findings
- 計畫 P2 使用 GT 內縮核心＋watershed＋四邊形；P3 再訓練核心模型，分類是獨立 P5。— [本地計畫](../../docs/PLAN.md)
- 現有分群把同檔名 EO＋IR embedding 串接後 average-linkage，cut=0.12；分層標籤是遠近拍×是否 crack×是否 hotspot；固定 fold 0 當 val。— [切分程式](../../src/prepare_yolo.py)
- StratifiedGroupKFold 只保證給定 group 不跨 fold，盡可能保留 **樣本**類別比例；大群組或群組數少時分層可能不可行，且分層本身不是統計上的泛化保證。— [scikit-learn 官方文件](https://scikit-learn.org/stable/modules/generated/sklearn.model_selection.StratifiedGroupKFold.html)
- 驗證資料不能參與學習或參數挑選的 fit；用它挑選處理步驟也可能造成分數偏高。— [scikit-learn 官方 data leakage 說明](https://scikit-learn.org/stable/common_pitfalls.html#data-leakage)

### Inferences
- **Oracle 拆兩種分數**：A「幾何 Oracle」把 GT／預測全部標為 panel；B「label-aware Oracle」若保留或借用 GT 類別，明示分類是完美假設。不要利用 GT 在推論後 assign labels 再報稱端到端成果。
- GT 核心提供實例數與位置，對 watershed 是極強訊號；P2 高分是必要性檢查，不是 P3 高分證據。附加核心擾動實驗：位移、縮放、刪除、小面板核心消失、相鄰核心合併與多一個核心；用同一後處理看退化幅度。
- 將 P2 報表拆 EO／IR、遠近拍、碰邊、面板尺度與黑色連通塊包含實例數，另外列合併／分裂／漏檢率。全體 micro 可能掩蓋異常少數類與邊緣失敗。
- 每 fold 應列實例數、positive 圖片數及 positive **scene** 數，不只 has-defect 的圖片比例；若 crack 只在不足 5 個獨立場景，5-fold 無法讓每 fold 都有代表性異常資料。
- 同一場域可能因視角改變被 embedding 分群拆開；抽查 train→val 最相似鄰居、保留 EO/IR 成對隔離，若有可靠場域／航次 metadata 應優先使用。這是分組品質稽核，不需人工修改 test。
- pseudo-label、hard-negative mining、分類門檻、文字候選挑選都必須在每折 train 部分完成；不可先用全 train reason 挑句、再用同一批理由報 OOF。

### Gaps
- 沒有讀取未公開場域／航次 metadata，不能確認群組是否等同真實獨立場景。
- 本次沒有執行 split 統計，不能判斷每 fold 是否有足夠 crack/hotspot 場景。

## 3. BERTScore medoid 與異常分類的投入優先順序是否合理？

### Takeaway
medoid 是合理且便宜的基準，但應以折內候選、折外 reason 評估；不能視為「接近 BERTScore 上限」。即使定位採 micro，異常分類仍控制文字是否能進入實例配對，不能因異常數少而直接降低投入。

### Cited Findings
- 官方文字分只評估完成實例配對的異常區域，未配對如何處理尚待 kit。— [官方競賽頁](https://www.aidea-web.tw/topic/3c8ec48b-0dff-4b14-9b5e-d91bbb98c699)
- BERTScore 以 contextual token embedding 相似度計算 P/R/F1，不是對因果診斷正確性的直接查核。— [BERTScore 原論文](https://arxiv.org/abs/1904.09675)
- 原作者套件中文預設是 `bert-base-chinese`，但支援自訂模型、層數、IDF、baseline rescale；建議記錄 hash 與版本，Transformers 版本也可能改分。多參考句模式採最近參考句。— [作者 README](https://github.com/Tiiiger/bert_score#usage)

### Inferences
- P4 的候選頻率應依訓練樣本分布加權；另做 reason去重平均與按 scene 平均，避免重複句／大場景支配選擇。比較：固定代表句、類別 medoid、視覺子群 medoid、影像條件生成；只用 OOF judge。
- 除平均 BERTScore，也列每類／每場景、matched-defect coverage、matched-text conditional score；官方 kit 出現後再合成官方 end-to-end score。這可避免「少報難例，剩下文字平均變高」被誤判為進步。
- P5 優先順序應改成「先建立便宜但可信的異常分類 baseline，再依据規則和端到端增益決定投入」；任何提高定位卻降低異常 recall 的變更要一起量文字影響。
- 固定 `model_type`、`num_layers`、`idf`、`rescale_with_baseline`、baseline file、套件版本與 hash，預先比較中文／多語設定的排名穩定度；無官方模型時僅能做 sensitivity analysis，不宣稱官方最佳句。
- `PLAN.md` 將 P4 註為「不需 GPU」容易誤導：BERTScore 要做 transformer inference，可以不用 GPU但仍有計算成本。依目前授權，应放 zCLOUD，批次與快取相同句子的 embedding。

### Gaps
- 未確認官方有幾個 reference、文本正規化／空白／繁簡處理、F1_TEXT 分母及未配對懲罰；因此目前無法量化異常 recall 對總分的確切權重。
- 本次只完成研究與靜態審查；沒有計算 medoid 或提供虛構的改進分數。
