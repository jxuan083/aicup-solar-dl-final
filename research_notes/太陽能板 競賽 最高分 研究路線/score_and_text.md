# 官方評分、原因文字與可信模型選擇研究

查證日期：2026-10-27，臺灣時間。範圍：規則與評測語義、文字最高效益策略、固定驗證集下的選擇與重現。這是研究規格，不代表已訓練、已提交或已提高平臺分數。`search_service_web_run` metadata 存在，但實際回覆「not available to the model」；本研究改以 Python 標準庫 HTTP 直接讀取官方頁、官方討論區、作者論文及程式來源。未使用人工測試標籤，未啟動 GPU。

## 一、官方評分究竟評什麼，現在有哪些確定與不確定？

### Takeaway

已重新確認 70% 定位、30% 文字與「最後有效提交」規則；但不能把現有本地三類 macro TIoU 或已知類別條件文字平均當作官方分數。官方公開頁把類別整合、配對、未配對及文字正規化細節留給 evaluation kit，取得並重現 kit 是追分的第一個依賴。

### Cited Findings

- 【官方已驗證】`Score=0.7·F1_TIoU+0.3·F1_TEXT`，兩部分規範為 0–1；定位含 normal 與異常類別；文字評分針對已配對異常，但配對方式、多參考、漏檢／重複／未配對／空白處理、語言、encoder 與正規化全交由 kit 決定。[主辦單位，〈結合少樣本學習、資料生成與多模態視覺語言模型（VLM）之太陽能板瑕疵檢測與根因分析比賽〉，AIdea 官方競賽規則，2026](https://www.aidea-web.tw/topic/3c8ec48b-0dff-4b14-9b5e-d91bbb98c699)。
- 【官方已驗證】每日 3 次；Public 與 Private 共用提交紀錄，兩者都取最後有效提交。報名至 11/16；提交至 12/04 23:59:59；12/09 公佈 Private、12/09–12/16 交成果；最終名次預定 2027/01/13，均臺灣時間。外部資源允許並須揭露來源及授權；禁止人工修正測試／預測，要求系統自動輸出。[同一官方規則](https://www.aidea-web.tw/topic/3c8ec48b-0dff-4b14-9b5e-d91bbb98c699)。
- 【官方已驗證】重現要求為主辦指定環境「或」Google Colaboratory，並包含訓練、推論、權重與環境資訊；不是已明定只能免費 Colab 或必須從零在單張 T4 完整訓練。未明定審查 GPU／RAM／時限與外部 API 的可用性。[官方規則](https://www.aidea-web.tw/topic/3c8ec48b-0dff-4b14-9b5e-d91bbb98c699)。Google 自己說 Colab 資源及限制會浮動，不能保證免費裝置：[Google，〈Colaboratory Frequently Asked Questions〉，官方檔案，持續更新，2026-10-27 存取](https://research.google.com/colaboratory/faq.html)。
- 【參賽者回報、不是官方答案】公開討論區 10/07 詢問未配對文字，10/08 與 10/10 詢問 kit 發布；10/10 一位參賽者回報 hotspot 有配對但文字顯示 0.0，並詢問門檻、rescale、reason 格式。在本次收到的討論區 HTML 中未見主辦答覆。不能由此推出「官方 BERTScore 會截斷到零」，也不能當作我們有相同問題。[AIdea，〈競賽官方討論區〉，2026](https://www.aidea-web.tw/topic/discuss/3c8ec48b-0dff-4b14-9b5e-d91bbb98c699)。
- 【原始方法，不等於競賽實作】TIoU 原論文評估完整性、compactness 與 tightness；原場景文字偵測方法不能直接證明競賽採同一個 matching 或 normal/class 聚合。[Yuliang Liu、Lianwen Jin、Zecheng Xie、Canjie Luo、Shuaitao Zhang、Lele Xie，〈Tightness-aware Evaluation Protocol for Scene Text Detection〉，CVPR 2019](https://arxiv.org/abs/1904.00813)，[作者程式](https://github.com/Yuliang-Liu/TIoU-metric)。
- 【本地證據】最新已取回完整 530 張固定 val 主分支 macro TIoU 0.7915947，foreground 分支 0.8112681 是同一開發 val 診斷；train 781／val265、66／15 scenes。EO val 9 cracks 分佈兩場景；IR144 hotspots。新 IR 框純幾何配對143/144，沒有證據支援尚未完成的新 EO 整合。證據：[progress.md](../../progress.md)，[text-full-1022/report.json](../../artifacts/experiments/text-full-1022/report.json)。這些是本地檔案事實，沒有外部可獨立驗證 URL。

### Inferences

#### 不能由榜首反推單一定位目標

以下只用已確認的線性公式做代數情境，不是預測。假定未驗證領先 `S=0.9052369`：

| 假定官方文字 T | 必要官方定位 G=(S−0.3T)/0.7 |
|---|---:|
| 1.00 | 0.8646241 |
| 0.95 | 0.8860527 |
| 0.90 | 0.9074813 |
| 0.85 | 0.9289099 |
| 0.80 | 0.9503384 |
| 0.75 | 0.9717670 |

因此「文字大概0.8，所以定位得0.95」只在官方文字與本地 raw BERTScore 真同尺度時成立。若文字官方0.70，所需定位0.9931956；若文字低於0.684123，定位即使1也不足此分。**不是現有系統分數上限**，而是任意一個給定目標的必要條件。確定的邊際：其他部分不變時，官方 G +0.01 給 S +0.007、官方 T +0.01 給 S +0.003；但定位／分類變動會改變文字匹配集合，兩者不一定可獨立。

#### 規則與資料使用邊界

公開規則明禁人工測試標註、補正與調整；未見對自動 test-time adaptation、unlabelled-test 自監督、跨影像自動場景分群、偽標籤訓練的逐項書面許可。研究上可列候選，正式執行前應取得官方公開釐清，而不能把「允許額外資料」解讀成全部 transductive 手法均已核准。這項未知不阻止所有 train-only 研究。固定驗證集的標籤與理由也不能被拉進調參或候選語料；對 test 的人眼檢查只用于格式、系統失敗與一般現象查核，不能逐張手工改結果。規則依據同上官方頁。

### Gaps

- 官方 evaluation kit 的公開下載 URL、版本、發布日期、hash、sample fixtures、官方 baseline notebook：本次公開頁沒有可見下載連結，資料／排行 tab 未登入顯示 disabled；這不足以宣稱 kit 確定不存在。下一步可用已授權登入的資料頁檢查，或讀取隊伍已下載 kit；不要靠榜分猜模型。
- 官方 match 是否先以類別過濾？IoU門檻／TIoU權重／一對一 Hungarian 或貪心／one-to-many；normal 與 EO/IR 權重；TEXT 的分母與零匹配處理：皆未確認。
- 官方 BERTScore raw／rescaled／clip／門檻、繁簡轉換、tokenizer、IDF、各 instance 多 reference 的整合：皆未確認。
- 本次頁面中的榜單 AJAX URL `/topic_overall_leaderboard/...` HTTP500，未獨立驗證 TEAM_11222 或 0.9052369。歷史0.9053419與最新回報差異不能自行解釋。
- 重現的硬體、時間、允許外部服務／API、量化權重格式與訓練的範圍仍待官方規格。

## 二、文字有哪些真實可用的提升路線，如何避免因果幻覺與語料洩漏？

### Takeaway

目前資料只有49種 crack 與80種 hotspot理由，最合理首線是按官方 encoder 的 train-only 原因分佈做 medoid／minimum Bayes risk 選句，再加入可跨場景驗證的影像條件。大 VLM 可以做候選與證據整理，但高 BERTScore 不能證明導電路徑、二極體或隱裂的實際原因。

### Cited Findings

- BERTScore 用 contextual token embeddings 比對，較精確字串對照能容忍改寫；它是文字生成評估，原論文沒有驗證太陽能因果診斷。[Tianyi Zhang、Varsha Kishore、Felix Wu、Kilian Q. Weinberger、Yoav Artzi，〈BERTScore: Evaluating Text Generation with BERT〉，ICLR 2020](https://arxiv.org/abs/1904.09675)。
- 作者程式目前預設中文 `bert-base-chinese` 第8層；mBERT cased第9層。fast與slow tokenizer可能產生不同分數，作者要求回報 configuration hash 與套件版本。[Tianyi Zhang 等，〈BERTScore〉，作者官方 README／utils，持續更新，2026-10-27查證](https://github.com/Tiiiger/bert_score)，[model/layer對應程式](https://github.com/Tiiiger/bert_score/blob/master/bert_score/utils.py)。**這些是庫的預設，不是競賽官方設定。**
- 作者 scorer 對多參考採分項 maxima；baseline rescale為 `(score−baseline)/(1−baseline)`，程式該步未自動clip到0–1。若baseline固定且不clip，raw與rescaled候選排序一致；clip、不同scene/class或多reference聚合會改變結論。此排序性質是代數推論。[作者 `scorer.py`](https://github.com/Tiiiger/bert_score/blob/master/bert_score/scorer.py)。
- MBR可用樣本集合與神經評估指標作候選的期望品質排序，而不只取模型機率最高句；原研究在機器翻譯，不承諾中文太陽能有效。[Markus Freitag、David Grangier、Qijun Tan、Bowen Liang，〈High Quality Rather than High Model Probability: Minimum Bayes Risk Decoding with Neural Metrics〉，TACL10:811–825，2022](https://aclanthology.org/2022.tacl-1.47/)。
- REVL-PV把視覺證據連到可能機制，研究1927模組／8缺陷類，報告93%分類正確率；該值是作者自己的資料與設計，不是本競賽TEXT／整體分，也未證明簡單RGB＋IR能唯一識別原因。[Dev Mistry、Feng Qiu、Bo Chen、Feng Liu、Can Chen、Mohammad Shahidehpour、Ren Wang，〈From Prediction to Diagnosis: Reasoning-Aware AI for Photovoltaic Defect Inspection〉，arXiv預印本2603.26776，2026](https://arxiv.org/abs/2603.26776)。
- Qwen2.5-VL支援動態解析度、結構化輸出；官方7B模型卡標示Apache2.0。用作自架候選生成／有限原因分類具可重現路徑，太陽能效能仍須本地驗證。[Shuai Bai、Keqin Chen、Xuejing Liu、Jialin Wang、Wenbin Ge、Sibo Song、Kai Dang、Peng Wang、Shijie Wang、Jun Tang、Humen Zhong、Yuanzhi Zhu、Mingkun Yang、Zhaohai Li、Jianqiang Wan、Pengfei Wang、Wei Ding、Zheren Fu、Yiheng Xu、Jiabo Ye、Xi Zhang、Tianbao Xie、Zesen Cheng、Hang Zhang、Zhibo Yang、Haiyang Xu、Junyang Lin，〈Qwen2.5-VL Technical Report〉，arXiv預印本2502.13923，2025](https://arxiv.org/abs/2502.13923)，[Qwen團隊，〈Qwen2.5-VL-7B-Instruct〉，官方模型卡，2025](https://huggingface.co/Qwen/Qwen2.5-VL-7B-Instruct)。各尺寸的授權需各自確認，不能把7B許可推到72B。
- 校準研究指出現代神經網路可能過度自信，temperature scaling是簡單校準方法；不能把門檻0.998解讀為可靠機率。[Chuan Guo、Geoff Pleiss、Yu Sun、Kilian Q. Weinberger，〈On Calibration of Modern Neural Networks〉，ICML/PMLR70:1321–1330，2017](https://proceedings.mlr.press/v70/guo17a.html)。

#### 本地文字稽核與證據對照

來源：[report.json](../../artifacts/experiments/text-full-1022/report.json)、[text_baseline.py](../../src/text_baseline.py)、[progress.md](../../progress.md)。均是已知正確異常類別下的條件文字分；沒有匹配、漏檢與FP處理。

| encoder與固定holdout | frequency raw | instance medoid raw | scene medoid raw | instance medoid rescaled |
|---|---:|---:|---:|---:|
| 中文L8、crack9/2scenes | 0.6908799 | 0.7118169 | 0.7281981 | 0.3630500 |
| 中文L8、hotspot144/3scenes | 0.7603346 | 0.7709955 | 0.7096753 | 0.4938480 |
| mBERT L9、crack | 0.7642204 | 0.7764989 | 0.7855901 | 0.3991348 |
| mBERT L9、hotspot | 0.7973515 | 0.8079875 | 0.7636134 | 0.4837895 |

1. 中文L8 baseline F1 0.5475578308；rescale從0.77變約0.49並不是模型變差，是尺度不同。mBERT raw較高不能用來選競賽策略，encoder是官方尺而不是參賽者可換的評分函式。
2. 固定holdout選句只使用 `partition=train`，沒有直接拿val理由選candidate；全796理由的凍結無IDF成對相似度cache本身不等於洩漏，因為`select_templates`的候選與權重都來自train。若後續增強、生成或cluster把all-corpus匯出作為訓練候選，則是洩漏。
3. **另一個five-fold OOF不是隻在781訓練圖內進行**：`items`來自全部1046訓練圖；fold迴圈 `tr=[r for r in items if fold != k]` 未過濾 `partition=train`。因此這個報告的full-dataset OOF可當探索，不得拿來宣稱固定val隔離的train-only方法選擇。若部署指令碼依據此OOF選法再到原val驗證，會汙染獨立性。
4. `deployment_templates.json` 當前固定以第一encoder的scene_medoid匯出，與各方法結果是不同問題；hotspot scene medoid為「旁路二極體…」而本地固定val raw低於instance medoid約0.0613。不能直接用此val差距決定替換，應重建train-only場景OOF與預定選擇規則。
5. 套件versions寫bert-score0.3.13，hash內卻含version0.3.12；需讀實際wheel、module`__version__`與檔案hash，區分套件metadata與encoder hash生成。這不是已證明數值錯誤，但降低重現可信度。

### Inferences

#### 路線比較與採用條件

| 方法 | 為何可能提升 | 適用與失敗模式 | 需要的證據 |
|---|---|---|---|
| 每類全域frequency／instance-medoid／scene-medoid | 小語料低變異；metric一致期望品質 | instance型被連拍頻率支配；scene型易偏向少數場景原因，當前hotspot就是警訊 | train-only nested scene OOF；instance與scene兩種彙總 |
| defect／scale／evidence conditioned retrieval | 混合多種原因時用影像改變原因分佈 | 不能用真實test scene ID查training原因；nearest-scene可能只識別背景／採集裝置 | 獨立scene、背景遮擋、相似度低slice與打亂影像對照 |
| 有限cause-taxonomy classifier＋MBR | 輸出校準原因機率，再選官方指標期望最佳文字；比自由生成可控 | 標籤為文字模板歸納，不是實際物理GT；rare cause可能學不動 | 理由標籤一致性、每cause跨scene支援、校準誤差與MBR gain |
| 官方encoder候選reranking | 最佳化真正評分尺，允許訓練語料改寫與少量證據句 | inference沒有test reference，不能直接算候選與未知答案的BERTScore；必須用預測分佈或retrieval近鄰 | posterior模型有跨scene訊號；metric train-only selection |
| evidence-conditioned VLM | 原生crop＋區域性放大＋EO/IR配對，提煉觀測證據，再選有限原因 | 熱點外觀無法唯一推出隱裂、反射、遮蔽或二極體；自由因果句導致幻覺 | 影像打亂／only-label／文字prior baseline；證據一致性 |
| 多模型ensemble／self-consistency | 原因posterior更穩，多個候選做MBR | 相同模板prior會讓全體錯誤一致；增加文字長度易降precision | 互補OOF錯誤、凍結融合與可重現成本 |
| 大型domain VLM微調／外部PV資料 | 更多真實機制監督與跨模態知識 | 外部標籤粒度、EL與EO/IR不同，影象原因配對不足；訓練重但最終可能仍輸模板 | 資料許可、mechanism標籤、跨domain驗證與runtime稽核 |

以上為研究推論與實驗假設，機制來源為BERTScore／MBR／REVL-PV／Qwen引用，不是實測承諾。資源不設限時仍保留大VLM、domain-adaptive預訓練、多seed與ensemble；是否部署只依官方score增益與重現，不因引數量自動優先。

#### 正確的預期分數選句

讓凍結官方相似度矩陣 `M[c,r]` 表示候選c與原因r；從train估 `p(r|影象證據、defect、scale)`，選 `argmax_c Σ_r p(r|x)M[c,r]`。無影象訊號時退化為medoid。設scene-balanced的混合 `pλ=(1−λ)p_instance+λp_scene`，λ只能inner OOF選；不能用val挑λ。分類器不必正確預測某一模板，只要posterior使MBR選句更合官方指標。ensemble應平均經過校準的posterior再做MBR，不把三句全接起來。

#### 不把competition reason當物理因果GT

最少分開兩層：觀測（裂縫線條、區域性亮區、跨cell pattern、影像質量）與可能原因（訓練理由taxonomy）。沒有EL、電性量測、輻射溫度／拍攝工況、現場檢查時，對隱裂／旁路二極體／電阻變化只能表述為可能。原因prior有metric收益可以誠實稱「最符合訓練說明分佈的原因文字」，不能稱「已視覺查明真正原因」。VLM若只憑缺陷標籤便生成相同原因，就是文字先驗；做配對亂序／背景crop控制確認影像有貢獻。reason應集中一個可支援假說；將所有原因用「或」串列會損害準確性，也不保證BERTScore更高。

#### 中文評分與語料隔離

- 官方encoder、num_layers、HF revision、tokenizer slow/fast、Unicode normalization、繁簡、標點、trim、最大長度、空串、IDF、multiple-reference方式、batch-size、dtype、TF32與deterministic設定全記錄。不可改官方encoder來報告更高分。
- 先照官方完全復現，再做限定候選文字的繁簡／同義／句長／字首／因果鏈順序搜尋；所有擬合與候選建立只來自train inner部分。val only理由不得進入LLM提示、RAG索引、template mining、phrase scoring或IDF。
- IDF若官方開啟，也只能複製官方構建方式；本地自行以全部val／test文字重算會改變尺。多參考官方可能採用max也可能均值，必須kit確認。
- 不要為了BERTScore把不相干句拼長；單候選reference一致性、rare-cause、否定與原因矛盾需要分開報告。將「二極體異常」換成「二極體無異常」仍可能嵌入相似，因此加入人工train-domain文字核查和反事實句測試作為語義護欄，不能以指標取代它。

#### 具體文字實驗規格（全部尚未執行）

共同規則：固定原781／265 split；只在781內按scene做outer OOF，inner選擇。每項提前存config／hypothesis／primary metric／停止標準；固定val只在方案凍結後診斷。GPU估時均為規劃區間，需小pilot實測，不是已測值。

| ID／優先度 | 輸入、fit／OOF | 預期機制與固定val診斷 | adoption／stop gate | 依賴、許可、資源規劃 |
|---|---|---|---|---|
| TX-01／P0 文字基線重建 | 原train理由與原scene；官方encoder矩陣；frequency／instance／scene／λ混合；inner挑λ，outer評估 | 去除現有full1046 OOF混用；分別報告rare cause、instance／scene與九個EO case | nested train-scene OOF官方TEXT／綜合提升且不由單scene主導才晉級；無kit只報代理不部署 | bert-score MIT、encoder模型卡與revision獨立核對；129文字規模可CPU／單GPU，約分鐘級至一小時視pair數 |
| TX-02／P1 train-onlytaxonomy＋MBR | train理由歸納有限cause簇；保留unsupported標籤；DINO／CNN特徵＋模態＋尺度＋區域性證據預測posterior；inner校準 | 影象條件區別隱裂／遮擋／diode等模板先驗；val報cause confusion與對crack／hotspot端到端TEXT | 勝TX-01且在影象亂序時優勢消失、leave-scene-out仍保持；rare類僅一scene則併為不確定fallback | sklearn BSD；現有backbone許可各核對；小head分鐘至數小時，多fold完整特徵成本另計 |
| TX-03／P1 條件retrieval | 只索引outer訓練scene的crop／feature／reason；top-k權重與溫度inner選；候選MBR | 相似面板／區域性熱型檢索；不能查驗證標籤或靠filename | 跨scene近鄰有效，背景crop不能複製收益；sim低或posterior不確定回TX-01；僅同scene有效停止 | FAISS MIT或sklearn；feature cache CPU即可，重提視覺feature單GPU分鐘至小時 |
| TX-04／P2 有限候選改寫與rerank | 僅inner訓練理由生成可追溯改寫、長度／字首／繁簡候選；用預測p(r|x)選 | 上限比現有129句稍高、控制precision損失；val rare／negation切片 | nested gains經過候選多重選擇偏差修正；不支援新因果句剔除；只提高自選encoder停止 | 官方encoder＋自架生成模型；Qwen7B Apache2.0已核對；一次生成數十至數百候選估GPU小時級 |
| TX-05／P2 evidence-VLM | GT train crop與自動OOF crop、EO/IR可配準部分、整片＋區域性；VLM先JSON證據再有限原因／posterior，不自由編物理鏈 | 比只有label prior更能利用視覺；val錯模態／亂序／only-label／遮背景對照 | 必須TX-01/TX-02都勝，影象貢獻與證據一致性成立；無視覺訊號或幻覺頻繁停自由生成 | Qwen2.5VL7B起步，72B與新VLM另審許可；7B BF16引數約14GB但activation/KV額外，24–80GB GPU；72B約144GB引數可多GPU，數小時至數日視資料tokens |
| TX-06／P3 domain-VLM／multi-teacher蒸餾 | 許可允許的PV影象＋機制資料；train-only人類文字taxonomy與teacher候選；輕量student posterior | 資源不設限下補領域知識與實際機制監督，縮小最終推論成本 | 外部資料增益透過獨立scene；teacher來源完整；無法Colab或指定runtime復現則保研究結果不作最終提交 | REVL-PV論文不是已確認可下載模型或license；外部資料逐項核對；多GPU days至weeks為規劃，不是基於此資料實測 |
| TX-07／P2 穩健ensemble | outer OOF凍結CNN/retrieval/VLM posterior，inner融合＋校準，MBR選一句 | 降rare-scene方差；對未知scene回退 | scene-paired Δ官方score正且不靠單scene；runtime實測透過；高度相關模型無收益停止 | 所有成員可重現版本；GPU成本為成員總和，壓縮／蒸餾另走獨立驗證 |

### Gaps

- 各具體reason的物理真實性及成因可辨識性：當前GT僅提供句子，沒有電性／現場證據；不能把模板歸納成真的因果標籤。
- 當前模型官方TEXT0的原因與真實TEXT實現未知；訓練文字提升多少會轉化綜合分未知。
- 其他模型或更大VL版本截至2026-10-27可能更新；本篇Qwen2.5VL只是已核對可重現候選，不宣稱當時最好VLM。
- 精確GPU/時間/記憶體要依crop解析度、模型revision、併發、量化與tokens實測；任何預估不應成為刪去潛在高效方法的理由。

## 三、如何誠實比較方案、給出場景不確定性並重現最終提交？

### Takeaway

固定val不重新切分；擴增研究量應該增加train內nested場景OOF、獨立失敗切片與預登記，而不是反覆挑val最高。完整指標必須包含定位、分類、匹配集合與文字，場景bootstrap只反映抽樣波動，不能洗掉已經發生的選擇偏差。

### Cited Findings

- model-selection criterion本身也能被過擬合，其誤差規模可達到不同演算法差距；無偏CV也可能因為方差與重複選擇產生偏差。[Gavin C. Cawley、Nicola L. C. Talbot，〈On Over-fitting in Model Selection and Subsequent Selection Bias in Performance Evaluation〉，JMLR11(70):2079–2107，2010](https://jmlr.org/papers/v11/cawley10a.html)。
- SciPy bootstrap提供paired與percentile／basic／BCa；選擇paired可以共享抽樣indices，但cluster unit需由研究者定義，不能把panel獨立抽樣稱scene CI。[SciPy開發團隊，〈scipy.stats.bootstrap〉，官方API文件，持續更新，2026-10-27查證](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.bootstrap.html)。
- 官方明確要求程式、權重、環境與結果可驗證，並可能調整資料集。故應freeze資料/kit版本、在乾淨runtime重放，不能依賴自己機器隱含cache。[AIdea官方規則，2026](https://www.aidea-web.tw/topic/3c8ec48b-0dff-4b14-9b5e-d91bbb98c699)。

### Inferences

#### 最終驗證架構

1. 原781 train scenes內部outer GroupKFold只用於方案比較；所有模板、因果taxonomy、retrieval索引、標定、閾值、checkpoint、融合權重、候選生成都在outer-train內inner選擇。原265 val永不進入fit。fold內OOF預測要帶模型train-scene名單hash，禁止eval scene出現在model訓練、negative mining與template corpus。
2. 當前同一val已被看過多次，誠實稱開發集；不能憑新增bootstrap說回到未用測試集。預登記下一批所有方案並儲存完整表，outer OOF先選，val只一次診斷。曾看val後提出的策略標為adaptive，不包裝成完全獨立假說。
3. 資源不設限可做重複seed與更多訓練內分組fold、leave-one-scene-out，但scene稀疏cause下無法創造真實新獨立樣本。EO fixed val只有2個positive scene，不足用CI宣稱穩定跨場景冠軍能力。
4. 按scene有放回抽樣，兩個方案共用scene抽樣序列，且每次重新聚合官方的TP／FP／FN／TIoU sums／TEXT stats來計算score，而不是平均15個scene F1。保留模態配對和同scene全部panel；報告95%paired Δ區間、中位數、leave-one-scene-out影響、每scene原始計數。2000或更多bootstrap只能降低MonteCarlo誤差，不能補樣本量。
5. rare-class樣本為零的bootstrap draw按官方零分母規則處理並報告比例；若官方不定義，應分別給strict與condition-on-positive診斷，不能悄悄丟掉壞draw。BCa可能在極少scene或退化樣本失效，先給透明percentile並指出寬不確定性。
6. primary adoption為nested train-scene OOF官方綜合分的paired提升；預設最小有意義Δ可暫定0.002（純研究決策閾值，不是官方政策），同時要求主要模態／rare-scene無災難退化。若小樣本導致CI跨0，記待確認；能否最終採用由穩健性、互補和資料證據決定，不只機械p值。新的scheme不能依據fixedval調門檻。

#### 端到端文字核算與誤差預算

凍結完整pipeline在同一候選幾何上輸出panel類別與reason，用官方kit的instance pair ID串接。至少輸出：GT異常數、geometry可配對數、正確類匹配數、錯類配對數、未匹配異常pred、漏檢、重複pred、nonempty reason、每matched文字分及kit正式TEXT。保留三個名稱不同的診斷：`T_oracle_class_gtcrop`、`T_matched_conditional`、`T_official_end_to_end`。前兩個永不代替第三個。

按官方kit處理做oracle實驗：固定幾何換GT類、固定類別換GT幾何、匹配例項換GT reason、全normal保持框、空reason、錯類完美框。oracle是**val診斷**，不得把GT geometry／reason注入test推論。geometry和class影響匹配、text改變candidate集合，headroom不可把三個oracle gains直接加總。可用凍結baseline的順序ablation與六種排列估計互動；每個oracle的上限註明依賴。

若官方TEXT真是隻對matched平均，模型低recall可能只留容易案例而使conditional文字虛高；若漏檢/FP進分母，低coverage會直接傷TEXT。兩種情景都要算代理，但只有kit一種可稱official。恢復143/144 IR geometry match給更大量hotspot文字機會，當前原因最佳化應並行準備，但沒有kit時無法判定其綜合收益排序。

#### 驗證與重現實驗規格（全部尚未執行）

| ID／優先度 | 輸入與方法 | 成功／停止門檻 | 產物與依賴 |
|---|---|---|---|
| EV-01／P0 官方kit審計 | kit原檔、版本、hash、官方sample；檢查matching、class/EOIR聚合、TEXT模型、多參考、零例處理 | 全部關鍵語義有原始碼／官方說明證據；未拿到停止「官方score」命名，代理研究照做 | `official_eval_manifest.json`、官方與本地結果差異；只CPU／BERT GPU，不改模型 |
| EV-02／P0 合成fixtures | 完美polygon/類/文字、微移、漏一框、多一框、重複框、錯類、空圖、空字串、多reference、同GT兩預測、不同pred順序 | exact或容差內復現官方；測試 pred順序不改結果或明確官方行為；normal/rare零例有規則 | 只低量合成fixture；不寫映象實現測試，測試真正邊界語義 |
| EV-03／P0 完整baseline重評分 | 530固定val、凍結EO/IR/CNN/threshold／reason，官方kit | 候選、matching與text統計能解釋最終score；發現TEXT0或schema失敗先修而不追分 | score card、per-instance pairing ledger、各階段count；現有prediction只讀 |
| EV-04／P1 nested scene OOF選擇 | 固定781內部scene folds、所有TX及分類/幾何候選OOF | train-scene隔離自動審計透過；選擇規則提前凍結；未滿足隔離的既有OOF不得複用 | split/train IDs、source/data/config/model/reason corpus hashes；依現有train的多foldGPU工作量，未實測 |
| EV-05／P1 paired場景不確定性 | EV-03/04 per-scene充分統計，2000+paired resamples、leave-one-out | 無panel獨立假設；重新算official聚合；零positive draws如實記 | ΔCI、influence、rare-scene table；CPU分鐘級為估計 |
| EV-06／P1 oracle headroom | same predictions；僅固定val分別GTgeometry、GTclass、GTreason替換 | 明標oracle診斷、全部互動儲存；不產生test-label依賴程式碼 | class/geometry/text marginal budget與複合互動；CPU/official BERT評估 |
| EV-07／P0→最終 可重現提交 | 乾淨Colab/指定runtime、凍結weight與automatic程式、1392 test image IDs；最少2次重放 | 所有image完整、polygon有效、schema／reason正確；重放匹配容差；無手工修pred；依賴可取得 | notebook、lock、license manifest、SHA256、seed、runtime/peak memory、JSON hash與submission ledger |
| EV-08／P1 漂移與dataset版本 | 官方下載原檔hash、模態／解析度／color／black-mask統計，train-only模擬corruption | 新資料版觸發重新驗證，不偷偷混版本；unlabelledtest適配需官方明確許可 | drift report與version alarm；只自動統計，不人工test labeling |

#### 執行優先順序與最終提交策略

- 第一批：EV-01/02/03與TX-01，回答現有分數到底量什麼。若kit不可得，把所有實驗保持proxy狀態，繼續train-only資料/模型準備。
- 第二批：EV-04/05/06，TX-02/03；先看視覺原因posterior有無跨scene訊號，再決定VLM複雜度。訓練內scene以相同few-positive結構選fold，不能為了讓分數好看重新切固定val。
- 第三批：TX-04/05/07；資源不限時平行研究domain-VLM/TX-06但最終可重現gate不放寬。大模型teacher離線蒸餾後最終推論可輕量化；教師生成的train資料也必須提交來源與過程。
- 最終：EV-07，報告所有方案而非最高val；Public LB只用預先凍結方案確認官方格式與generalization方向，不逐次榜分反推test cause/閾值。每日額度不是實驗設計；最末次有效提交要確定是凍結最終候選，記錄timestamp、hash、有效狀態與private使用物件。必要的恢復提交同樣全自動且經過校驗。

### Gaps

- 因官方kit不可見，不能給本地0.7915947轉換official composite的數值，也不能給保證最高分的路線。
- 當前自動框與GT框訓練分佈差異、val重複使用次數／所有曾跑候選清單，需要完善selection ledger；統計CI不修補隱性選擇。
- 對真實未知場景，現有15個val scenes與極少EO positives不能證明泛化上限；額外有許可的場景資料有價值，但不得直接混入原fixedval訓練。
- 任何external API/VLM閉源服務是否可重現、是否允許資料離開指定環境，官方尚無明確細則；先保留可自架路線，不啟動外部送圖。
