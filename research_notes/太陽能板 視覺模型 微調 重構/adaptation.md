# 強預訓練視覺模型的任務微調與工業異常適配

查核日期：2026-11-09。範圍：實際可取得的適配程式、權重、授權與太陽能板任務的可執行實驗；不負責 backbone 總排名、評分器或幾何偵測重構。以下「本專案條件」來自主代理的資料與程式稽核；「推論／建議」不是已測結果。未安裝依賴、未動 GPU、未訓練或修改產品程式。

## 核心判斷：應該讓強 backbone 學本任務嗎？

### Takeaway

值得做，而且已有 2026 年的工業異常研究證明「強視覺模型 + 可訓練注意力 adapter」可以優於同模型的基線。但沒有文獻證據能保證換模型後，本競賽 TIoU 或文字分數必然提高。最小可信實驗是同一個強 backbone 的 frozen spatial head 對照 LoRA/DoRA，使用相同真正獨立的場景分組驗證；先確認 adapter 有梯度，再談 GPU 使用率。

### Cited Findings

- AnomalyVFM（CVPR 2026）的核心是將 LoRA 放在各 transformer block 的 query、value、output projection，同時訓練 image anomaly head 與小型 segmentation decoder。原論文 rank 64；不是把 pretrained encoder 當純固定 feature extractor。[論文 §4](https://arxiv.org/html/2601.20524v2)
- 論文 Table 1 的 RADIO 在九個工業資料集平均 image AUROC：baseline 89.1、只加 synthetic dataset 92.1、只加 feature adapters 93.0、兩者同加 94.1。這支持「適配有用」，但不構成太陽能板分類、TIoU 或任何新版 RADIO 的直接成績。[論文 Table 1](https://arxiv.org/html/2601.20524v2)
- 現行程式確實先凍結 backbone，再插入 adapter，AdamW 訓練 adapter 與 heads。可選 LoRA 或 DoRA；CLI 現行預設為 **DoRA、rank 64**，和論文只寫 LoRA 的描述需要分清。[train.py](https://github.com/MaticFuc/AnomalyVFM/blob/4da96b493a0b12e4e380fa5bf6573c126342855c/train.py)、[adapter modules](https://github.com/MaticFuc/AnomalyVFM/tree/4da96b493a0b12e4e380fa5bf6573c126342855c/peft_local)
- FoundAD（ICLR 2026）提供另一種證據：**凍結 DINOv3 encoder，只訓練 normal feature manifold projector** 也能做強 few-shot anomaly detection。所以「凍結一定差」及「LoRA 一定贏 full fine-tuning」均沒有根據。[官方專案](https://github.com/ymxlzgy/FoundAD)、[論文](https://arxiv.org/html/2510.01934v1)

### Inferences

- 本任務有真正的 normal/crack/hotspot 板級監督，應先利用標籤做 supervised adaptation；不用為了套 zero-shot 論文而丟棄 defect 標籤。
- 「強 backbone frozen + 很小 head」是必要診斷對照，不是最後必須採用的架構。若它在場景外已很好，LoRA 的增益要用 OOF 實測；若 LoRA 訓練集暴增而場景外退步，問題是有效場景數與 domain shift，不是 H100 算力不足。
- 可在 LoRA 實驗後加最後 1–2 blocks partial fine-tuning；目前未找到對本資料、同 backbone、同預算，能證明 full fine-tuning 必勝或必敗的公開實驗。不要把 PEFT 的記憶體優勢說成普遍準確率優勢。

### Gaps

AnomalyVFM 與 FoundAD 都沒有官方 solar RGB+IR / 本競賽 TIoU 報告。各文獻的 zero-shot、normal-only few-shot 與本專案 supervised 設定不可混算。當前可確認的是可借用的訓練邏輯，不是預先保證的競賽提升。

## AnomalyVFM 是否真的有 code、權重和可重用適配邏輯？

### Takeaway

有完整公開訓練程式及可下載 checkpoint，適合參考 Q/V/output adapter 與雙 head；但公開 repo 未宣告根目錄 license，權重 model card 也沒有 license 欄位。更重要的是，它的 RADIO 成績實際對應 **radio_v2.5-l**，不是 C-RADIOv4。不要將其 HF 推論 wrapper 直接拿去 finetune。

### Cited Findings

- 官方 repo 查核 revision：`4da96b493a0b12e4e380fa5bf6573c126342855c`。README 記錄 2026-04-09 發布 training code、04-20 HF weights；full-shot extension 在查核版本仍為未勾選 TODO（目標約 2026-11），所以不能說 full-shot trainer 已發布。[README](https://github.com/MaticFuc/AnomalyVFM/blob/4da96b493a0b12e4e380fa5bf6573c126342855c/README.md)
- `models/radio.py` 明確 `torch.hub.load('NVlabs/RADIO', 'radio_model', version='radio_v2.5-l', ...)`；feature dim 1024、patch size 16。RADIO 內部做 normalization，作者外部 transform 只有 square resize 與 ToTensor；不能額外盲套 ImageNet normalize。[models/radio.py](https://github.com/MaticFuc/AnomalyVFM/blob/4da96b493a0b12e4e380fa5bf6573c126342855c/models/radio.py)
- adapter 注入器會遞迴找 attention 的 qkv 與 projection，QKV wrapper 適配 Q 和 V，另適配 output projection；不是每個 linear 都加。新 backbone 的 module names、fused QKV、register/summary tokens 需要重新核對。[peft_func.py](https://github.com/MaticFuc/AnomalyVFM/blob/4da96b493a0b12e4e380fa5bf6573c126342855c/peft_local/peft_func.py)、[PEFT modules](https://github.com/MaticFuc/AnomalyVFM/tree/4da96b493a0b12e4e380fa5bf6573c126342855c/peft_local)
- `hf_model.py` 的 forward 將 feature extraction、predictor 和 decoder 包在 `torch.no_grad()` 內，並使用 bf16 autocast。這是推論封裝；即使外層 `.train()` 也不會自動移除 no_grad。反之作者 `train.py` 走另一個可反傳的訓練路徑。[hf_model.py](https://github.com/MaticFuc/AnomalyVFM/blob/4da96b493a0b12e4e380fa5bf6573c126342855c/hf_model.py)、[train.py](https://github.com/MaticFuc/AnomalyVFM/blob/4da96b493a0b12e4e380fa5bf6573c126342855c/train.py)
- image head 用 sigmoid focal loss。pixel head 使用 focal 與 L1 搭配可學 confidence 加權；它需要 synthetic anomaly **pixel masks**，不是只有影像類別即可原樣訓練。[train.py](https://github.com/MaticFuc/AnomalyVFM/blob/4da96b493a0b12e4e380fa5bf6573c126342855c/train.py)、[aux_dataset.py](https://github.com/MaticFuc/AnomalyVFM/blob/4da96b493a0b12e4e380fa5bf6573c126342855c/aux_dataset.py)

### 權重與授權查核

| artifact | 可下載／revision | 授權狀態 |
|---|---|---|
| AnomalyVFM repo | `4da96b493a0b12e4e380fa5bf6573c126342855c` | 根目錄沒有 LICENSE；GitHub API license 為 null。子目錄 FLUX 的 license 不涵蓋整份 repo。 |
| RADIO checkpoint | [MaticFuc/anomalyvfm_radio](https://huggingface.co/MaticFuc/anomalyvfm_radio/tree/17654e763c8fae5ae1c44e2ec421a427783d6196)；`17654e763c8fae5ae1c44e2ec421a427783d6196` | gated=false；model card license 未宣告。 |
| DINOv2 checkpoint | [MaticFuc/anomalyvfm_dinov2](https://huggingface.co/MaticFuc/anomalyvfm_dinov2/tree/c7698cefc6415ca43c93c3e924e02f6863c57e73) | 同上。 |
| SigLIP2 checkpoint | [MaticFuc/anomalyvfm_siglip2](https://huggingface.co/MaticFuc/anomalyvfm_siglip2/tree/60e2eb33c5cc3b635a9c7f4778b068809a32451a) | 同上。 |

RADIO `model.safetensors` 大小 1,421,491,228 bytes，sha256 `50a219ba436ed656ad3c0405f9e81df8ad00b2e715c98be66d7e2edb62a83a37`；DINOv2 1,359,454,756 bytes，sha256 `8055083c1883a2753b858bf8656138ddc7016b5e3430ebfdb8b977a550fae53f`；SigLIP2 1,891,817,428 bytes，sha256 `c2bec4960057acde36ab40616c037c314654a052e0d4ee4ea1334a8a3317cce3`。這些是模型 API metadata，不代表本次已下載整包或跑過推論。[RADIO API](https://huggingface.co/api/models/MaticFuc/anomalyvfm_radio?blobs=true)、[DINOv2 API](https://huggingface.co/api/models/MaticFuc/anomalyvfm_dinov2?blobs=true)、[SigLIP2 API](https://huggingface.co/api/models/MaticFuc/anomalyvfm_siglip2?blobs=true)

### 訓練設定與 H100 可行性邊界

- 現行作者設定：768×768、DoRA rank 64、lr 1e-4、weight decay 1e-2、AdamW、train steps 200、total batch 32、gradient accumulation 4，所以 DataLoader microbatch 8。原碼 train loop 沒有直接照搬 HF wrapper 的 bf16 autocast；不能將「HF 推論用 bf16」寫成「官方訓練已驗證 bf16」。[train.py](https://github.com/MaticFuc/AnomalyVFM/blob/4da96b493a0b12e4e380fa5bf6573c126342855c/train.py)
- 論文報告單張 A100 約兩小時訓練，345.8M total / 35.4M trainable parameters；synthetic image generation 約一天 A100。這不是 H100 80GB 記憶體需求或本資料完整 CV 的時間保證。[論文 computational complexity](https://arxiv.org/html/2601.20524v2)
- README 明說現行設定不同論文，追求更穩更快；其 refreshed table 不適合與論文表格拼接。尤其 backbone 的訓練步數有差異（RADIO 200，DINOv3 500），不能將刷新後的數字當嚴格同預算的純 backbone 排名。[README](https://github.com/MaticFuc/AnomalyVFM/blob/4da96b493a0b12e4e380fa5bf6573c126342855c/README.md)
- requirements 包含 torch 2.10、torchvision 0.25、timm、transformers、diffusers 與 generation dependencies；不應整包覆蓋既有 H100 runtime。生成資料是 optional，監督式 panel adaptation 不需要先安裝 FLUX。[requirements.txt](https://github.com/MaticFuc/AnomalyVFM/blob/4da96b493a0b12e4e380fa5bf6573c126342855c/requirements.txt)、[README](https://github.com/MaticFuc/AnomalyVFM/blob/4da96b493a0b12e4e380fa5bf6573c126342855c/README.md)

### Inferences

建議借鑑訓練結構、獨立寫適合板級標籤的 head 和 loss；公開可讀不等於程式或 checkpoint 已獲明確再散布授權。若正式直接整合作者程式／權重，需先釐清其 license，且仍應核對底層 backbone 條款。這是實際查到的授權空白，不是推測存在某種禁用條款。

## FoundAD 是更適合本任務的 2026 方法嗎？

### Takeaway

它適合「正例很少、normal 多」的輔助分數與 frozen spatial baseline，且有 MIT code；但作者預設並沒有讓 DINOv3 backbone finetune。可用來判斷正常模式建模是否有效，不能冒充 LoRA 重訓成果。

### Cited Findings

- 官方 repo SHA `89ca4dc3709ae517b47eba880a615cb032bcd7aa`，MIT license。README 提供 MVTec / VisA 1、2、4-shot projector checkpoints；這些是 **manifold projector**，不是新的 DINOv3 foundation weights。DINOv3 本體須遵守其另行下載與授權要求。[repo](https://github.com/ymxlzgy/FoundAD/tree/89ca4dc3709ae517b47eba880a615cb032bcd7aa)、[LICENSE](https://github.com/ymxlzgy/FoundAD/blob/89ca4dc3709ae517b47eba880a615cb032bcd7aa/LICENSE)、[README](https://github.com/ymxlzgy/FoundAD/blob/89ca4dc3709ae517b47eba880a615cb032bcd7aa/README.md)
- 程式凍結 DINOv3 ViT-B/16，取第三個倒數 intermediate layer，encoder extraction 為 no_grad；訓練 projector / predictor，利用 normal samples 與 CutPaste 合成擾動，最小化 normal feature 的 L2 reconstruction discrepancy。[foundad.py](https://github.com/ymxlzgy/FoundAD/blob/89ca4dc3709ae517b47eba880a615cb032bcd7aa/foundad/src/foundad.py)、[train.py](https://github.com/ymxlzgy/FoundAD/blob/89ca4dc3709ae517b47eba880a615cb032bcd7aa/foundad/src/train.py)
- 作者設定 crop 512、projector depth 6、embedding 384、batch 8、lr .001、weight decay 1e-4，預設不使用 bf16。few-shot 設定中的 2000 epochs 不能機械套用到本專案數萬板塊；其資料暴露量完全不同。[train_dinov3.yaml](https://github.com/ymxlzgy/FoundAD/blob/89ca4dc3709ae517b47eba880a615cb032bcd7aa/foundad/configs/app/train_dinov3.yaml)、[config.yaml](https://github.com/ymxlzgy/FoundAD/blob/89ca4dc3709ae517b47eba880a615cb032bcd7aa/foundad/configs/config.yaml)
- 論文實驗為單張 RTX 3090、batch 8。作者在正常姿態不足、exposure 變化、未見背景污漬時出現錯誤；normal-only projector 缺乏 defect morphology prior，無法保證精確異常邊界。[論文 §3.1 / §3.4](https://arxiv.org/html/2510.01934v1)

### Inferences

- 可用 normal-only residual 作為 supervised classifier 的另一個 feature，或者 hard-negative inspection 工具；但本輪最小對照先不混 ensemble，以免無法判斷 LoRA 是否真的學到本任務。
- 正常 IR palette / exposure 變化可能被誤認成異常，這和作者已指出的 exposure / background failure 相容；還沒有公開實驗證實 FoundAD 能處理本專案的 200 張 pseudocolor domain。
- CutPaste 的視覺邊緣不等於真實熱點，也不提供熱點成因；合成正常／異常樣本應只作有監督驗證的 augmentation，不直接當競賽真實因果標籤。

### Gaps

本次未取得 FoundAD 對 thermal、tiny solar panel、整板 annotation 或本競賽的官方實驗。projector checkpoints 的下載連結可見不等於已驗證本機可無條件完成全部 download。基於 single 3090 的作者配置，可合理優先試驗，但不承諾 H100 全資料訓練時長。

## 如何改成只有整板標籤、少量缺陷場景的 RGB + IR 任務？

### Takeaway

保留 panel geometry 與視覺判斷的責任區隔；讓強 backbone 同時保留 spatial patch 特徵與全局摘要，使用板級 loss 微調。**整板 polygon 是板的範圍，不是 crack/hotspot 像素位置。** 不可把整塊板塗成 defect pixel mask 來重現 AnomalyVFM 的 segmentation loss。

### 本專案條件（主代理稽核提供，不是外部研究結論）

- train 約 1046 組 EO/IR，test 696 組；normal 板約 5.7 萬、defect 796。有效正例集中少數拍攝場景。
- 標註是 panel polygon 與板級類別，無 crack/hotspot pixel-level mask；test 有約 200 張 IR pseudocolor，train 主要 grayscale。
- 主代理已發現舊切分共享真正 acquisition groups；所有新實驗必須使用修正後 scene-group OOF。數字以資料稽核主報告為準。

### Inferences / 建議架構

1. **ROI**：按板 polygon/quad 抽 panel，保留原始 aspect ratio，四周帶少量 context；適量 warp/rotation augmentation。訓練除 GT crop 外納入 train fold 內產生的自動 crop，降低 GT→prediction shift。驗證同時看 oracle crop 與完整 auto-crop pipeline，分辨視覺分類和幾何瓶頸。
2. **backbone**：由 backbone 分項研究選一個已驗證可下載、授權適合、patch features 能反傳的強模型。若改 C-RADIOv4，不沿用 AnomalyVFM RADIO-v2.5 的特徵維度／summary token 數假設；head 尺寸與 module target 先用實際 tensor shapes 驗證。
3. **head**：全局 summary + patch mean + patch top-k/attention pooling，接板級 logits；可加簡單 2D conv head 保留局部訊號，再做 MIL pooling。板級 focal / weighted BCE 先於任何假 pixel loss。crack 與 hotspot 分別在 EO 與 IR 訓練，標籤對應和是否允許多標籤依官方 schema，不自行硬併成互斥三類。
4. **adapter**：優先 Q/V/output rank16或32；EO與IR使用各自 adapter/head，可共用 frozen pretrained weights。這讓調色／熱分布與 RGB 紋理的學習不互相污染，但其優勢必須 OOF 驗證。若樣本太少，跨模態共享 adapter 也應作控制而非信條。
5. **resolution**：先保留細裂紋原始像素資訊，再選 patch-grid；256×384 或 384×384 是起始試驗提案。不能只為增加 GPU load 將原本幾十像素的小板放大到768，插值不會創造裂紋。需要全景 context 時可抽 ROI 周邊，與純板 crop 對照。
6. **IR shift**：grayscale複製3通道是保守基準；pseudocolor 不應直接視為可換算的實際溫度。加入灰階／colormap augmentation 作 stress test，並保存原始 intensity 的局部對比。若色盤、量程與映射未知，單靠 RGB hue 不能還原可靠溫度。
7. **cause**：anomaly heatmap 與 normal/crack/hotspot 不能直接推出未知成因。需獨立整理文字類別與可觀測依據；無正例／無可辨視覺證據的 cause 不應靠固定模板裝成分類器。這一點由主報告的文字評分分項處理。

### Gaps

上述是針對資料條件設計的可測方案，並無公開論文已驗證最優 rank、image size、top-k 或 palette augmentation。必須在同場景 OOF 內選，不能用 public leaderboard 反覆挑。

## 最小實驗：一張 H100 80GB，如何得到可決策結果？

### Takeaway

先做一個真的會更新 backbone adapters、可重現且有強控制組的實驗；不要同時更換 backbone、crop、ensemble、threshold 和 loss，最後無法判斷原因。

### Inferences / 執行設計（尚未執行）

| arm | 允許訓練的部分 | 用途 |
|---|---|---|
| A | 強 backbone frozen + 同樣 spatial pooling/head | 分辨預訓練能力本身的提升 |
| B | 同 backbone + Q/V/output LoRA rank16或32 + 同 head | 主實驗：檢驗本任務適配 |
| C（B 有效再做） | 同 backbone 最後1–2 blocks + 同 head | 判斷更多參數是否值得；不是先全量 unfreeze |

- 統一 ROI、augmentation、class/scene sampling、資料暴露量與 optimizer budget；不同 arm 使用相同 folds / seeds，報告 normal/crack/hotspot per-group precision、recall、F1/PR，以及主評分器的完整分數。不能只看 AUROC 或訓練 loss。
- 建議起始 microbatch 8、bf16、accumulation 4、AdamW；LoRA lr 1e-4、head lr 可獨立；rank/resolution 先保持一組固定。這是資源起點，不是量測的80GB容量保證；若 OOM 先量測 activation，再調 microbatch 或 gradient checkpointing。LoRA 凍結參數仍需要保留反傳中間結果，不能以可訓練參數比例估全部 VRAM。
- 先用同一個有正例的訓練小 batch 做 gradient smoke：有非零 adapter grad；optimizer step 後 adapter 改變；frozen base checksum穩定；loss有限；save/reload logits一致。尤其避免 HF `no_grad` 包裝導致表面 `.train()` 卻零更新。
- 紀錄 peak allocated/reserved VRAM、step time、有效batch、已看板數、正負例/scene構成、trainable parameter names/count；不要用 nvidia-smi 佔用率判定學習品質。只訓練 head 也可能把GPU吃滿，adapter有學習也可能因IO而低load。
- 首輪所有 arm 先跑一個真正 held-out scene fold 排除明顯失敗，再把有效 arm 跑完整 group OOF。閾值、early stopping 和 model selection 必須使用 train/OOF策略，held-out group 不得進 sampler、crop訓練或 normal memory bank。
- 幾何來源也應 fold-safe：不能用看過驗證板 polygon 的 detector 產生該 fold ROI，再把結果稱完全獨立的 end-to-end OOF。oracle ROI只標示為診斷上限。

### Stop criteria / 判讀

- adapter 零梯度、head輸入shape錯、base未預期更新、NaN、checkpoint不能重載：立即停止長跑，先修smoke test。
- 若B只改善train或原本洩漏split，修正scene OOF沒有增益：不宣稱微調成功，也不直接疊MoE或ensemble掩蓋。
- 任一defect類別collapsed（全部normal或只在少數scene觸發），或precision靠大量false positives換recall：先查每scene PR、sampling與crop，不以總normal accuracy接受結果。
- palette stress嚴重退化：明確記為未解domain shift，不因grayscale OOF高分就當作可可靠上傳。
- 同模型B在真正group OOF的主分數與缺陷PR都穩定優於A，且完整自動crop pipeline仍成立，才進入更高解析、rank64或partial fine-tuning。提升很小且只單fold成立時，先增加fold/seed確認，不宣稱「明顯強很多」。

## 可直接交給實作者的注意事項

- 參考 AnomalyVFM 的 adapter 插入邏輯，但不要盲複製 frozen-base + HF no_grad inference wrapper。
- 每個 artifact 固定revision，保存 preprocessing與adapter config；C-RADIOv4 的證據與 AnomalyVFM radio_v2.5-l 的證據分別引用。
- 不需先生成萬張 FLUX 圖才能訓練；有真實板級標籤時先跑監督式適配。強行生成熱圖可能引入不物理的偽關聯。
- FoundAD作為normal-modeling控制比「再堆一個大LLM問圖片」更能定位問題；但不能靠其AUROC或官方projector直接預測我們的排行榜成績。
- 本次只提供研究與可執行設計；沒有已完成的H100 benchmark、下載測試或競賽新submission。
