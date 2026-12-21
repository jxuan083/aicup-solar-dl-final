# 最高官方分數持續研究計畫

更新：2026-10-27，Asia/Taipei。研究建檔完成，實驗執行待續。此檔是任何Claude／Codex／Gemini接手時的第一入口；完整證據、所有固定配方與門檻見 [完整研究報告](reports/太陽能板%20競賽%20最高分%20研究路線.md)。

## 任務與當前完成範圍

使命是爭取AI CUP2026太陽能板逐片polygon、normal／crack／hotspot分類及原因文字的最高**官方綜合分數**，以可重現證據逐輪晉級。資源不作刪去高價值方法的選擇限制；研究不承諾第一名，不將本地代理代入官方公式。本輪授權範圍為完整研究與持久記錄；沒有訓練、GPU launch、購買、外部訊息、憑證變更或公開提交。既有H100使用授權保留，但本研究不代替執行階段的狀態核對。

已登記79項實驗：51項新提案、28項已有code/config/test/offline package且未訓練的queue。新提案含EV8、TX7、GE11、CL11、IR7、FU7；status為proposed46、blocked_kit4、blocked_rule1、implemented_queued28。110項去重來源包含原始paper／官方code／license／local artifacts。**結果均null，沒有新分數。** 原研究保留全量多尺度、大backbone、DINO dense MIL、正常異常偵測、SupCon、VLM／domain蒸餾與ensemble，不把研究縮成28小CNN。

## 持久索引

| 內容 | 入口 | 讀取用途 |
|---|---|---|
| 完整論證與所有配方附錄 | [reports/太陽能板 競賽 最高分 研究路線.md](reports/太陽能板%20競賽%20最高分%20研究路線.md) | evidence→mechanism→experiment→gate |
| 當前scope／未確認項／執行事實 | [research_manifest.json](research_notes/太陽能板%20競賽%20最高分%20研究路線/research_manifest.json) | 判斷哪些已完成與哪些只是提案 |
| 79項逐實驗tracker | [experiment_registry.json](research_notes/太陽能板%20競賽%20最高分%20研究路線/experiment_registry.json) | id/status、完整spec、邊界、dependencies、code、next_action |
| 110項來源和claim查證 | [sources.json](research_notes/太陽能板%20競賽%20最高分%20研究路線/sources.json) | full references、日期、URL、verified/partial、local anchors |
| 原始研究 | [score_and_text](research_notes/太陽能板%20競賽%20最高分%20研究路線/score_and_text.md)、[geometry](research_notes/太陽能板%20競賽%20最高分%20研究路線/geometry.md)、[classification_shift](research_notes/太陽能板%20競賽%20最高分%20研究路線/classification_shift.md) | 完整作者查證紀錄與研究缺口 |
| 既有28queue與恢復指令 | [批次實驗佇列](reports/批次實驗佇列_2026-10-27.md)、[config](configs/panel_batch_1027.json)、[queue-plan](artifacts/experiments/panel-batch-1027/queue-plan.json) | EO12/IR16；保持既定選模，不先換成新suite |
| code執行入口 | [h100_panel_batch_runner.py](scripts/h100_panel_batch_runner.py)、[pilot_localization.py](src/pilot_localization.py)、[apply_panel_cnn.py](src/apply_panel_cnn.py) | 分別為28queue、GE00既有eval-only、凍結分類 |
| 歷史與平台故障 | [progress](progress.md)、[10/27重試](reports/抽樣與局部放大實驗_2026-10-27.md) | 保留舊事實，最新段優先 |

## 不可忘記的已查證基線與限制

官方`S=.7G+.3T`已驗證，matching／aggregation／TEXT encoder、rescale／clip／IDF、多reference／空例仍需kit。kit本輪不可得，不宣稱它不存在。TEAM_11222／.9052369是使用者回報，官方榜單HTTP500未驗證。最後有效提交同時用於Public／Private，每日3次，截止2026-12-04 23:59:59 Taipei；最終可重現環境為指定環境**或**Colab，硬體／時間／API細節未確認。

原外層781／265、66／15 scene固定，split SHA256 `464b1b4f19689d6f8c2aee3316cba8d2775d11e3461bbcef700e9d8f4ee0eaaa`。完整val530 images；原val反覆開發，不叫獨立test。最新已取回macro TIoU proxy .7915947（新IR quad＋舊EO＋雙CNN），精確來源為 [S110原始評估](artifacts/experiments/integrated-1022/new_IR_old_EO.json) 的 `arms.EO_and_IR_classifiers.all.macro_F1=.7915947381565437`，foreground .8112681為診斷。IR native .8884132／quad .8698248是class-agnostic pooled定位，非macro官分；native任意polygon schema未知。

EO已20epochs，`outputs/full-loc-eo-1022/last.pt`存在，SHA `a640fd3a53b1d073b6b9dfae63512ccb3663109274a0c5172509b8e1cc552326`，最後eval與新EO整合尚未取回。IR last SHA `6419dfd2fd58a9efcd7ed1d338d7bbcfb5cd0de8c2844f2ccdb2869d2ef40d80`。GE00先eval，不重訓。143／144 IR GT輔助幾何匹配不可作部署routing。

EO train343cracks中308來自scene群41／42且OOF TP0；三fold heldout positives27／5／311，val8／9來自scene群40。sceneID不是已確認地理plant；跨positive域泛化是假說，不以9例val證明。nested scene OOF必須先核每inner／outer positive-scene-count與cause支援；不自動承諾三折nested可行，不能重切外val讓數字更好。

文字固定holdout候選／權重只train；796無IDF pair-cache不是直接洩漏。另一fivefold是full1046探索，不是781 train-only；不得用其選法聲稱外val獨立。現有reason score都是條件分，不能當官方端到端TEXT。normal／crack／hotspot皆whole-panel，定位all-panel標註正確，不恢復舊normal-only推論。

SAM3既有ASPIRE批准與真服務成功可沿用，不說仍未授權；PV管線、SAM3.1具體新版本、competition redistribution另verify。DINOv3/SAM3 custom licenses不得當Apache。EL cell defect資料、aerial EO/IR panel、radiometric video與本賽single display各不等價；外部資料先核型態、標籤／原因粒度、重複來源與授權。

當前H100 quota1，node19連外／S3掛載故障，solar無可驗證作業在跑，非本任務pl-aspire-prep不操作。本地長期離線包`outputs/panel-batch-1027-offline/`；28arm全未訓練，16單元測試通過只是合成／編排驗證。

## 下一輪固定順序與晉級規則

第一優先並行準備EV-01／02／03官方kit合約與GE00已訓練EO eval；kit未取得可繼續proxy/靜態研究但不叫official score。CL-D01／02／03、IR-D01、FU-D01與TX-01建立場景、native pixels、palette、crop與文字誤差預算。執行前freeze全部split／source／weights／config／geometry／encoder hash，先列positive域nested可行性。

平台恢復後按原28suite做控制；每模態全部12／16組完成才取消provisional，只原色train三折OOF F1選，synthetic LUT與val不選模。追加高價值方案另id／suite，先根據diagnostic啓GE02／03／06、CL01／03／06、IR01／02／03；正常異常／SupCon、cross-fit late ensemble、官方encoder MBR與VLM按依賴逐輪加入。精準EO／IRmatching未過門檻不deep fusion；test transduction／pseudo-label標blocked_rule，先取得官方可引用釐清。

採用只依預註冊、隔離可行、跨scene證據、官方端到端paired提升與無rare-scene／normal FP災難退化；kit缺時只給proxy研究資格。候選前2名各一次原val promotion，崩潰記domain failure，不用val修threshold。工程Δofficial .002／GE .005／oracle .97等是提案門檻，不是已達成或官方標準。CI與bootstrap不補少positive域，保留所有失敗、worst seed、support、zero-positive draw與leave-scene influence。

每段先offline hash/CUDA smoke，8arms／80分鐘是現runner分段上限；每成功arm立即archive＋SHA並本地取回。TTL不等於租約，不保證volume保留。現runner中斷arm從頭重跑；新大模型只有實作且驗證optimizer/scheduler/RNG/sampler恢復等價後才可稱epoch resume。最終EV-07兩次乾淨runtime重放、1392 keys／polygon／reason/schema／license通過，再產固定最終候選與submission ledger；最後有效提交必須確認hash與valid。

## 決策紀錄與研究更新制度

| 日期 | 決策 | 證據／影響 |
|---|---|---|
| 2026-10-27 | 從短期追分擴充成完整最高官方分持續研究 | 使用者明確要求完整記錄、不擔心資源；51新proposal＋28existing queue |
| 2026-10-27 | 先kit合約與已有EO最後eval，不盲目大網格 | kit未知、eval缺失、native/quad差、EO正域全漏 |
| 2026-10-27 | 場景與reason邊界是研究合格條件 | 原fold不均、full1046 TX OOF、原val已重復開發 |
| 2026-10-27 | 強模型／anomaly／VLM保留，成本不剪研究 | 架構效益須跨scene／官方score驗證，runtime是最終deploy gate |
| 2026-10-27 | 每段結果本地歸檔；不承諾TTL／跨租約安全 | 10/22提前清空、10/27network與mount故障 |

每次開始工作先讀此檔、manifest與要處理的registry ids，覈實時run狀態再動作，不把舊PID或磁盤RUNNING當活進程。每個新實驗**運行前**追加唯一id、parent_id、hypothesis／one-factor／controls、source refs、fit/selection/eval、metrics、adopt/stop、dependencies/license/rule、artifact根與固定config hash；禁止覆寫舊id配方。未實作proposed、code/test/offline完成implemented_queued、run真實啓動running、結果/hash/archives驗證後completed_review_pending，採用須另寫adopted理由和證據；失敗failed保留原因，KIT/RULE/positive域缺口單獨blocked。新分數未回收驗證保持null。

每個arm結果取回後立刻在執行版本tracker追加run、results、artifact/hash、失敗/採用證據，再更新此檔下一步與決策表，最後append progress。官方kit／rules／dataset版本變更當日新增source與manifest alarm並重驗，不悄悄混版本。每週做一次方向review，檢查新原始paper/code/model release是否真正填已知gap；只有新增關鍵機制、當前方案失敗或來源許可變化才擴展研究，不為論文數量重復已知手法。每次新來源在sources去重登記full reference、日期、URL、查證級別、哪些claim／適用限制；舊結論若被否定保留歷史並新增supersedes與原因。無新結果／新證據則不把計劃更新包裝成進展。


### 本次研究快照保存規則

本次2026-10-27完整報告、三份原始notes、manifest、sources與experiment_registry是可稽核快照，驗證／commit後保留原版。HIGH_SCORE_PLAN是live入口，後續執行tracker另存有日期／run id的新artifact（例如 `artifacts/experiments/high-score-<run-id>/experiment_registry.json`），以本次registry為parent並索引回原79個id；未執行結果不回填成此研究當日已完成。新文獻／新假說建立新的研究版本目錄與report，新增source／experiment及supersedes索引，不覆寫舊研究快照；此檔和progress負責指向最新版本及決策。上文的「更新registry／sources／manifest」均指當次新版執行／研究artifact，不是抹掉2026-10-27證據。
