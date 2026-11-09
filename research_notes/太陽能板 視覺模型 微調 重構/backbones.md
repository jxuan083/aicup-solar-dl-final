# 太陽能板缺陷任務：視覺 backbone 查證

研究截點：2026-11-09。範圍為公開可下載視覺表徵、單張 H100 80GB 微調可行性；未下載完整權重、未執行 GPU、未做本資料集 benchmark。所有「首選」都是下一輪實驗決策，不是已證明的比賽分數優勝者。

## 問題一：哪個模型值得實際換上？

### Takeaway

能力優先的實作首選為 **C-RADIOv4-H + supervised LoRA**，次選／科學對照為 **DINOv3-L/16**。C-RADIOv4-SO400M 可用同架構降低實驗成本；LingBot-Vision-L 只優先用於相鄰板片邊界的診斷，不應因發表較新就取代分類 backbone。以上是由公開 benchmark、取得門檻與工程成本作出的推論；沒有任何來源證明它們在本次太陽能 RGB／熱影像任務誰最高。[C-RADIOv4 report](https://arxiv.org/html/2601.17237v1)、[DINOv3 official](https://github.com/facebookresearch/dinov3)、[LingBot paper](https://arxiv.org/html/2607.05247v1)

### Cited Findings

C-RADIOv4 以 SigLIP2-g、DINOv3-7B、SAM3 教師融合訓練；2026-01 技術報告表一如下。這是該論文自己的共同評測，不能與其他論文不同 protocol 的數字直接排列。[表一與方法](https://arxiv.org/html/2601.17237v1)

| 模型 | 論文參數 M | ImageNet kNN ↑ | ADE20K mIoU ↑ | NAVI ↑ | SPair ↑ |
|---|---:|---:|---:|---:|---:|
| DINOv3-H+ | 841 | 85.77 | 54.8 | 63.3 | 56.3 |
| DINOv3-7B | 6716 | 85.42 | 55.9 | 64.4 | 58.7 |
| C-RADIOv3-H | 631 | 86.23 | 52.75 | 62.10 | 58.54 |
| C-RADIOv4-SO400M | 412 | 85.76 | 55.14 | 62.44 | 60.01 |
| C-RADIOv4-H | 631 | 86.59 | 55.20 | 63.44 | 60.57 |

C-RADIOv4-H 比自身 v3 改善密集特徵；在此表上接近更大的 DINOv3 教師並有特定任務勝出，但 ADE20K、NAVI 未全面勝過 DINOv3-7B，而且表內沒有與同量級 DINOv3-L 的直接比較。SAM3 蒸餾的主要用途包括替代其 encoder，作者明說未改善所選 benchmark；不能把「三個教師」解讀成三者能力全部超越。[原論文](https://arxiv.org/html/2601.17237v1)

DINOv3 於 2025-08 發表，提供 B86M、L300M、H+840M、7B6716M 等 ViT。L/16 另有 LVD1689M 網路影像與 SAT493M 衛星影像版本。2026-06 官方新增 FINO adaptation 分支，並非名為 DINOv4 的新通用預訓練 backbone。[官方模型清單](https://github.com/facebookresearch/dinov3)、[FINO 論文](https://arxiv.org/abs/2606.05107)

### Inferences

相對舊 MobileNetV3-small／DINOv2-small，300–650M 預訓練 ViT 與密集 patch 特徵是有意義的能力升級假設。H100 可讓我們在合理解析度微調這類模型，但 GPU 使用率高不是正確性的證據。第一輪應將 H 與 SO400M 只挑一個訓練，避免把成本花在沒有正確評分的更大模型上。建議 H 為正式能力候選，SO400M 作資源緊時替代。

### Gaps

沒有本任務 group-safe split、官方 TIoU、原因文字 F1 的直接資料；不能承諾比分數0.1287978提升多少。AnomalyVFM 曾使用的 RADIO 成績不能移植到 2026 C-RADIOv4，兩者 checkpoint／training recipe 不同。

## 問題二：參數量、權重與授權到底是什麼？

### Takeaway

C-RADIOv4 公開不需 gated 核准，DINOv3 需先通過官方／HF access。C-RADIO 論文與 HF 模型卡的參數差異主要可由大尺寸位置嵌入解釋，不能說多出的參數全是 adapter。

### Cited Findings

下表 revision、gating、檔案 bytes 由官方 HF API 在研究日無登入讀取；詳細大小與 SHA256 見同目錄 `backbones_checkpoint_metadata.json`。[HF model API](https://huggingface.co/docs/hub/api)

| checkpoint | pinned revision | 權重檔 bytes | 取得 |
|---|---|---:|---|
| [nvidia/C-RADIOv4-H](https://huggingface.co/nvidia/C-RADIOv4-H) | `0057b339059c0b9e1b4ba996f975410ebbfdfcc8` | 2,606,626,368 | 非 gated |
| [nvidia/C-RADIOv4-SO400M](https://huggingface.co/nvidia/C-RADIOv4-SO400M) | `c0457f5dc26ca145f954cd4fc5bb6114e5705ad8` | 1,724,986,512 | 非 gated |
| [facebook/dinov3-vitl16-pretrain-lvd1689m](https://huggingface.co/facebook/dinov3-vitl16-pretrain-lvd1689m) | `ea8dc2863c51be0a264bab82070e3e8836b02d51` | 1,212,559,808 | manual gated |
| [facebook/dinov3-vitl16-pretrain-sat493m](https://huggingface.co/facebook/dinov3-vitl16-pretrain-sat493m) | `f692fa42da72c6797b67cd73494a168d1120d3ee` | 1,212,559,808 | manual gated |
| [robbyant/lingbot-vision-vit-large](https://huggingface.co/robbyant/lingbot-vision-vit-large) | `5e0370623d4fa5db945d00bc47a8545eed407d6b` | 1,213,035,142 | 非 gated |
| [robbyant/lingbot-vision-vit-base](https://huggingface.co/robbyant/lingbot-vision-vit-base) | `f606f8c6c4002234ea68038f4d7c7cf57da96dfa` | 342,852,282 | 非 gated |
| [robbyant/lingbot-vision-vit-giant](https://huggingface.co/robbyant/lingbot-vision-vit-giant) | `f87d0865a0ae06e640a09be153cb0ba2bda5156d` | 4,538,103,510 | 非 gated |

本研究以 HTTP Range 只讀 pinned C-RADIO safetensors JSON header，再依 shape 計算「儲存 tensor 元素總量」（含 buffer，不能直接稱 trainable parameters）：H651,645,448、SO431,237,240。H 的位置嵌入 `[1,16384,1280]` 有20,971,520元素，扣除後630,673,928 ≈論文631M；SO 的 `[1,16384,1152]` 有18,874,368，扣除後412,362,872 ≈論文412M。兩份檔案內名稱含 adaptor 的 key 皆為0。HF 卡431M／653M與論文412M／631M的主要差異因此是 any-resolution positional embedding，而非另外藏了 task LoRA；H卡仍有約數差異。[H pinned tensor](https://huggingface.co/nvidia/C-RADIOv4-H/resolve/0057b339059c0b9e1b4ba996f975410ebbfdfcc8/model.safetensors)、[SO pinned tensor](https://huggingface.co/nvidia/C-RADIOv4-SO400M/resolve/c0457f5dc26ca145f954cd4fc5bb6114e5705ad8/model.safetensors)

NVIDIA repo code 使用 NVIDIA Source Code License-NC；C-RADIO 權重使用 NVIDIA Open Model License，與舊 RADIO/E-RADIO 非商用權重條款不同，不能統稱整個專案 Apache/MIT。DINOv3 code／weights 皆需看自訂 DINOv3 license。LingBot repo 與模型卡標示 Apache2。[RADIO license說明](https://github.com/NVlabs/RADIO)、[DINOv3 license](https://github.com/facebookresearch/dinov3/blob/main/LICENSE.md)、[LingBot repo](https://github.com/Robbyant/lingbot-vision)

### Inferences

下載前 pin revision；測試完整 loader 產出的 named_parameters/trainable count，將 frozen backbone、位置嵌入、teacher adaptor、task head、LoRA 分別記錄。不要把 NVIDIA 自帶用來投影到教師空間的 adaptors 當成我們訓練的 PEFT。

### Gaps

未用使用者憑證測試 DINOv3 核准；不可假設已可下載。授權描述只為選型資訊，部署與再散布仍應逐份遵守原文。

## 問題三：LingBot-Vision 是否更適合相鄰板片與細節？

### Takeaway

LingBot 的邊界預訓練值得作為相鄰板片分離的候選，但公開證據支持的是幾何／depth 優勢；沒有支持它全面勝過 DINOv3 的分類與語義分割。

### Cited Findings

2026-07 論文以 Masked Boundary Modeling 學習邊界，再蒸餾到 L300M、B86M、S21M；原始 Giant約1.1B。其同篇表五的 L 對照如下：[論文表五](https://arxiv.org/html/2607.05247v1)

| 模型 | ImageNet linear ↑ | kNN ↑ | NYU RMSE ↓ | KITTI RMSE ↓ | ADE20K ↑ | VOC ↑ | Cityscapes ↑ |
|---|---:|---:|---:|---:|---:|---:|---:|
| DINOv3-L | 87.31 | 85.27 | .351 | 2.643 | 55.00 | 88.11 | 79.28 |
| LingBot-L | 86.38 | 83.62 | .310 | 2.574 | 52.75 | 87.40 | 78.75 |

因此 L 的 depth 勝、分類與三組 segmentation 皆輸。Giant的 NYU .296優於 DINOv3-H+ .352／7B .309，但 ADE53.5低於H+54.8／7B55.9；參數量與 protocol 仍須同時看，不能抽取一個最好數字稱全面SOTA。[同篇表格](https://arxiv.org/html/2607.05247v1)

官方提供 backbone inference 程式，沒有完整 train-time boundary heads、target generators、optimizer recipe 可直接重跑。依 pyproject 為 Python>=3.10、torch>=2.0，加 torchvision/numpy/opencv/pillow/omegaconf/huggingface_hub；現行 repo import `lingbot_vision`，HF卡曾用舊 `lbot_vision_infer` 名稱，實作應以 pinned repo 為準。[程式與安裝](https://github.com/Robbyant/lingbot-vision)

### Inferences

可在已標記的相鄰板片案例量化 merge/split errors，再決定是否訓練 LingBot；它的邊界 prior 不保證能定位板內微小裂痕或辨識熱異常成因。先用 C-RADIO/DINO 做可靠基線，再為實際邊界失敗導入它。

### Gaps

未見本案 PV、熱影像、LoRA transfer 的直接 benchmark；開源 inference 不代表完整預訓練可重現。

## 問題四：單 H100 80GB 怎麼實作才有意義？

### Takeaway

300–650M backbone 的 BF16 LoRA 是合理單卡路徑；完整高解析度訓練耗用取決於 patch token 數、batch與 decoder，不能只看權重大小。先有 supervised head 對照，再加 LoRA，最後才測 DoRA／更大解析度。

### Cited Findings

C-RADIOv4 支援非正方輸入、patch16，preferred512×512、最高2048；內部正規化，輸入為 `[0,1]` RGB。HF preprocessor 不自動 resize／crop／normalize，因此呼叫端必須明確處理尺寸。Torchhub依賴 torch/timm/einops，HF路徑用 transformers 與 trust_remote_code；官方 forward 來源未見強制 no_grad decorator，但研究並未執行 gradient smoke test。[RADIO官方使用法](https://github.com/NVlabs/RADIO)、[hubconf](https://github.com/NVlabs/RADIO/blob/main/hubconf.py)

DINOv3 裸 PyTorch inference 路徑比完整訓練依賴輕；完整官方 train/eval 採 torch>=2.7.1 與 Linux環境，Transformers原生支援從4.56.0起。可取 patch／CLS feature，勿把分類 CLS 能力當成密集缺陷能力。[DINOv3 README](https://github.com/facebookresearch/dinov3)

### Inferences

建議訓練順序：同資料與評分下比較 frozen feature + head，接著相同 head 加 qkv LoRA rank16。由 pinned checkpoint shape 推導：H32層、hidden1280，fused qkv rank16增加2,621,440權重；SO27層、hidden1152增加1,990,656。公式每層 r×(in+out)，不含 task head／projection／bias。這是 shape算術，不是已跑 PEFT 的數字。可先保持 backbone position embedding frozen；head視任務取 dense patch feature而非只CLS。若效果確認，再試 attn.proj／rank／DoRA。

公平比較固定 split、輸入解析度／token數、crop策略、head、loss、訓練步數與 seed；同時報 per-class召回與官方TIoU，不只整體accuracy。記錄 peak allocated/reserved VRAM、step time、可訓練參數與實際樣本數；單卡初始 small microbatch＋gradient accumulation＋checkpointing，不能預報實測吞吐。

RGB與熱影像應分開評估／可用獨立adapter。上述模型都是三通道視覺預訓練，衛星RGB不等於 calibrated thermal；灰階重複三通道或偽彩圖只滿足介面，不能證明溫度資訊正確保留。熱像 palette、range與影像配準需由資料本身查證。

### Gaps

沒有本機VRAM與trainability量測；HF remote code及PEFT target module名需先做極小gradient test。DoRA不保證優於LoRA，不應在沒有基本對照前疊加。

## 問題五：Vision Arena 與可部署 Qwen VLM 能解什麼？

### Takeaway

Vision Arena 是看圖文字問答的真人偏好榜，不能拿排名替代缺陷 mask／TIoU。單H100可部署的高品質官方Qwen候選已查到 **Qwen3.8-27B**；它適合評估原因文字、裁切區域覆核或結構化描述，不能直接推論其可取代密集定位encoder。[Arena榜](https://arena.ai/leaderboard/vision)、[Arena方法](https://arena.ai/faq/)、[Qwen官方卡](https://huggingface.co/Qwen/Qwen3.8-27B)

### Cited Findings

Arena以真人匿名head-to-head偏好投票與Bradley–Terry相對評分排序，分數不是accuracy、IoU或TIoU。此研究不以使用者貼榜單中的模型名稱推測其公開權重或架構。[官方FAQ](https://arena.ai/faq/)、[官方說明](https://help.arena.ai/articles/7011479247-how-to-see-ai-rankings-in-arena-leaderboards)

官方 Qwen3.8-27B 為原生image/video VLM，dense LM27B，沿用Qwen3.5架構。HF API 研究日無登入讀取確認以下兩份皆gated=false、Apache2；BF16 repo建立於2026-08-05、FP8於08-13（建立時間不是已證明公開發布時間），3.8家族官方公告為2026-08。[官方27B卡](https://huggingface.co/Qwen/Qwen3.8-27B)、[官方8月公告](https://qwen.ai/blog?id=qwen3.8)

| 官方 repo | pinned revision | safetensors檔案合計 |
|---|---|---:|
| [Qwen/Qwen3.8-27B](https://huggingface.co/Qwen/Qwen3.8-27B) | `37561816e66b5b9153b1b64c10968c18c1e6f4a0` | 55,563,006,776 bytes |
| [Qwen/Qwen3.8-27B-FP8](https://huggingface.co/Qwen/Qwen3.8-27B-FP8) | `c3a462cc3d38cf351f3b26cbd763469eeb74ef81` | 30,866,866,928 bytes |

BF16 index metadata 的tensor total_size55,562,855,904 bytes，與檔案合計差在header等。config為 `Qwen3_5ForConditionalGeneration`／`qwen3_5`，vision_config depth27、hidden1152、in_channels3、patch16、spatial_merge_size2；3.8名稱不代表loader class一定叫3_8。官方FP8採e4m3動態activation、128×128 block scale，視覺部分模組保留較高精度。[BF16 pinned config](https://huggingface.co/Qwen/Qwen3.8-27B/blob/37561816e66b5b9153b1b64c10968c18c1e6f4a0/config.json)、[FP8 config](https://huggingface.co/Qwen/Qwen3.8-27B-FP8/blob/c3a462cc3d38cf351f3b26cbd763469eeb74ef81/config.json)

官方vLLM recipe要求transformers>=5.8.0，並原生解析Qwen3_5Config；recipe有vLLM0.26.1rc1的驗證示例，但其5090／Blackwell數字不可冒充H100數字。初輪不需DFlash/MTP；DFlash另需vLLM>=0.28。官方模型卡列出vLLM／SGLang可部署。[vLLM recipe](https://recipes.vllm.ai/Qwen/Qwen3.8-27B)

### Inferences

單H10080GB的BF16短context、單請求推論是合理容量估算：權重約55.56GB，尚需visual activations、KV／state cache、workspace／CUDA graph。先限制max_model_len8192或16384、max_num_seqs1並實測；不照抄262K預設。FP8有更多餘裕但要驗證細節辨識／原因文字品質；保精度的第一個匯入可用官方BF16，registry匯入與GPU部署驗證是不同完成條件。

Qwen3.8-27B是本次驗證到適合單H100的官方開源Qwen候選，並非客觀所有模型全球最強。更大開放MoE不會因每token活躍參數少就能裝入80GB；不可把Arena Qwen3.8-Max直接當27B或假設同分。研究日嘗試Qwen3.8-35B-A3B官方API回401，沒有可驗證存在的公開模型，不應自行拼名字匯入。

### Gaps

未在zCLOUD匯入或部署（由協調者負責）；未核對其runtime是否可選指定vLLM／Transformers版本。原因文字需以官方規則／原因集合驗證，通用問答benchmark不保證本賽道分數。

### 協調者執行狀態（2026-11-09）

協調者回報已開始 CPU helper 匯入：task `import-qwen3-8-27b-vision-bf16-b463`，自訂模型名稱 `qwen3-8-27b-vision-bf16`，官方BF16 pinned revision `37561816e66b5b9153b1b64c10968c18c1e6f4a0`。本研究者尚未觀察匯入完成，亦未觀察GPU部署／圖片smoke test；「已開始匯入」不可寫成「可用服務已部署」。此段是協調者作業回報，非網頁證據。
