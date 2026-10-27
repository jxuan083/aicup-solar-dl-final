## 批次待跑（2026-10-27 20:52）

20:41 重試 node19 的掛載與連外仍失敗；本次太陽能容器均已釋放，同期非本次的 pl-aspire-prep 未操作。使用者改為先準備批量實驗，28 組已 QUEUED，尚未訓練。完整離線包現存專案 outputs/panel-batch-1027-offline/，恢復後 bootstrap 核對資料、套件、CUDA／單元測試，再啟動獨立背景批次，預設每段8組／80分鐘。詳見 [批次實驗佇列](../reports/批次實驗佇列_2026-10-27.md)。

## 最新狀態（2026-10-27，優先於下方歷史）

H100 allocation 已恢復為 1；首個實驗容器通過真 CUDA，但 node19 連外至 PyPI 逾時。大型 shell-channel cp 部分寫入失敗，push 雲端下載未完成。離線 671.63 MiB bundle 上傳成功後，新容器 node19 反覆 FailedMount／Timeout waiting for mount，無法 RUNNING。兩個本次容器均已釋放，現在沒有背景 GPU 作業，八組抽樣／局部放大訓練均未執行。

目前 volume list 僅共享 zb-sharedata-pvc；未刪共享磁碟或購買額度。離線打包、恢復入口與事件快照見 [2026-10-27 實驗紀錄](../reports/抽樣與局部放大實驗_2026-10-27.md)。需要平台修復連線／bundle 掛載；既有使用者算力授權仍有效。

## 最新異常（2026-10-22 16:09 Taipei 後）

單卡恢復box已STOPPED；同一租戶API回報GPU allocation空、volume清單0，讀取helper報PVC not found。**目前沒有已驗證的H100作業持續執行**；最新結果無法從雲端取得。不可把下方歷史的Bound／RUNNING當現況。四份模型、原始資料與已完成報告仍有本機副本；原因與是否可恢復雲端磁碟待平台確認，未執行磁碟刪除。使用者已再租，CLI尚未見新配額。

## 目前運算狀態（2026-10-22 15:22 Taipei，優先於下方歷史紀錄）

原雙卡 `pl-aspire-h100` 在 TTL 前變成 MISSING，原因尚無平台事件證據；quota 實測剩一張。持久磁碟完整，已開單卡 `pl-solar-recover-h100` 掛回 `pl-aspire-work:/data`，**17:15 Taipei 到期**。EO／IR 20 epochs 權重均保留且已備份本機，現在補 EO 最終評估，再自動接 CNN 整合。ASPIRE provider 服務隨原容器消失，尚未在新容器重啟；先前成功影片與 trace 已取回本地。詳見根目錄 progress.md。

# zCLOUD 遠端執行

## 2026-10-22 最新：ASPIRE 雙卡環境已完成安裝與前置驗證

使用者授權使用兩卡安裝 ASPIRE。太陽能結果／權重保存後，已結束其單卡 box，保留 `pl-solar-work`。現在 `pl-aspire-h100` 使用 2 張 H100、20 CPU、400 GB RAM，掛載專用 `pl-aspire-work` 100 GB；TTL 延長為 8 小時，2026-10-22 21:39（台灣）到期。不是取消或重買 GPU 配額。

最新版固定 NVIDIA ASPIRE `fa00f0e`，套件與配置在 `/Users/pl/work/aspire`／雲端 `/data/aspire`。Hopper sm_90 雙卡配置、torch 2.9.1+cu128、LIBERO、SAM3 程式、PyRoki、Contact-GraspNet、cuRobo 已安裝。15 個配置測試、雙卡 CUDA、GPU 1 NVIDIA EGL 真實 RGB-D／動作、兩個規劃器 IK、10 個抓取候選與排除未核准 SAM3 的官方 doctor 均通過。H100 原 EGL 缺口已解決，不必改平台。

SAM3 `facebook/sam3` 權重需要作者核准；使用者已申請，帳號 `jxuan083` 實測仍為 awaiting review。尚未啟動 SAM3 模型或完整 ASPIRE 任務。未搬移任何本機 token／憑證，也未繞過 gated 權重。詳見 `/Users/pl/work/aspire/progress.md` 與 `validation-artifacts/h100-setup/acceptance.json`。下方太陽能單卡與初始 EGL 缺口是本日較早紀錄，不能當作目前狀態。

## 2026-10-22：H100 可用，EO CNN 首輪已完成

- 使用者明確授權「你看看能不能跑，跑吧」，並提醒 ASPIRE 同樣重要。
- `zb gpus` 恢復 quota 2、used 0、free 2；已建立 `pl-solar-h100`，1 張 H100、10 CPU、200 GB RAM、2 小時 TTL。期限為 2026-10-22 13:39:32（Asia/Taipei），到期會刪除容器；持久磁碟不隨之刪除。
- 實測 `nvidia-smi`：NVIDIA H100 80GB HBM3；PyTorch CUDA 矩陣運算通過。NGC 環境 torch `2.13.0a0+8145d630e8.nv26.06`、torchvision `0.27.0a0+499ca510.nv26.06`，屬開發版，非先前桌機版本。
- 本次 volume 清單最初僅見 `zb-sharedata-pvc`；未修改共用磁碟，也未執行任何 volume 刪除。重新建立 `pl-solar-work` 50 GB，已 Bound。舊 volume 為何未列出，尚無證據解釋。
- `zb volume put` 473.46 MiB 上傳後收到 HTTP 502；`zb push` 未正常結束。改將 EO 資料打包為 20 個約 24 MiB 的 tar，透過 `zb cp` 傳送，遠端逐塊核對 SHA256 後解壓；1,046 張影像、1,046 份標註完整。不得將失敗路徑說成成功。
- 程式在 `/data/project`，獨立環境 `/data/solar-venv` 沿用 NGC torch，額外安裝 OpenCV headless 4.12.0.88、scikit-learn 1.7.2、Shapely 2.1.2。3 個 CNN 場景隔離／裁切測試通過。
- 以 `src/eo_cnn_probe.py` 啟動 EO MobileNetV3-small：固定 3-fold train-scene OOF 校正、6 epochs × 150 steps、batch 128、25% 正樣本抽樣，最終全 train 重訓後評估原 265 張 val；不讀競賽 test，不用 val 選門檻或 epoch。狀態及結果路徑 `/data/project/outputs/eo-cnn-1022/`；作業已 SUCCEEDED，207 秒完成；同框 EO crack TIoU 0.155742 → 0.721242、預測 crack 98 → 13 個。完整結果已回收至 `artifacts/experiments/eo-cnn-1022/`，權重已另行取回並核對本機雜湊；val 僅 9 個 crack／兩個場景，非平台分數。

### ASPIRE 同步前置檢查

- H100 是 GPU；此次 box 是主機資源的容器分配，並非租用整台 8 GPU 伺服器。
- x86-64 容器，`NVIDIA_DRIVER_CAPABILITIES=compute,utility,video`；`libEGL.so.1` 缺少，尚未驗證 MuJoCo 渲染。不能將 CUDA 成功等同 ASPIRE 模擬成功。
- 未帶憑證測試：GitHub repo HTTP 200，Anthropic 根網址 HTTP 404（可收到 HTTP 回應，未驗證模型 API／授權），PyTorch 根網址 HTTP 403（單憑根頁回應不足判定 wheel 網域被封鎖）。舊白名單推斷需以實際下載與 API 測試重新查證。
- 最新官方 [ASPIRE host setup](https://github.com/NVlabs/ASPIRE/blob/main/docs/host-setup.md) 與 [LIBERO-Pro](https://github.com/NVlabs/ASPIRE/blob/main/docs/libero-pro.md) 仍要求 SAM3 授權權重與 EGL 環境。尚未安裝 ASPIRE 或啟動 benchmark；未搬移任何帳號憑證。
- NVIDIA [Isaac Sim 硬體需求](https://docs.isaacsim.omniverse.nvidia.com/latest/installation/requirements.html) 明列沒有 RT cores 的 H100 不受支援，因此 BEHAVIOR-1K／Isaac Sim 不走此卡；先評估 LIBERO-Pro／MuJoCo 路線。具體任務與服務配置需依最新版 runbook，不能沿用舊版 8 GPU 拓撲當成已驗證結論。


## 2026-10-20 重新啟用請求：目前受 GPU 配額阻擋

使用者已明確重新授權啟用 1 張 H100；10/09 停用決策不再阻止本次操作。目前尚未啟動 H100，也沒有將競賽資料上傳至雲端。

- `zb auth whoami`：登入有效，租戶 `leo83068`，API `https://api.zettabytecloud.com`。
- `zb gpus -o json`：`quota.allocation={}`、`quota.usage={}`；GPU 型號列出 H100，但這不是租戶配額。
- `pl-solar-work` 已建立並 Bound，50 GB，storage class `zb-sc`。只是專用命名與資料分開，不代表帳號 ACL 已隔離。
- 建立 `pl-solar-h100` 被平台拒絕：`insufficient GPU quota to fulfill this request`。
- `zb status` 確認沒有 workloads；沒有正在運算或等待配額的本次工作。
- 已向使用者確認購買頁面的租戶／專案是否也是 `leo83068`。若是同租戶，需要平台確認 GPU allocation；未自行更換登入、API key 或 region。

配額恢復後，已準備的啟動方式如下；2 小時 TTL 刪除容器時，volume 資料仍保留：

```bash
zb box pl-solar-h100 --image pytorch --gpu h100:1 \
  --volume pl-solar-work:/data \
  --env HF_HOME=/data/cache/huggingface \
  --env PIP_CACHE_DIR=/data/cache/pip \
  --ttl 2h --detach --timeout 60s
```

啟動成功後仍需實際執行 `nvidia-smi` 與 PyTorch CUDA smoke、準備 `/data` 下的程式和環境，才能算訓練環境可用。下方為歷史紀錄。

停止採用：2026-10-09，使用者明確要求不再使用zCLOUD。本文保留過往操作與失敗記錄，不再依其步驟重試。後續改用Windows RTX5080，見SCORE_PUSH.md。

原決策日期：2026-10-08。來源：使用者要求基本上不要本地跑。

EDA、評分、上限實驗、訓練與推論預設遠端執行。本機只編輯、送出任務、取回與查看結果。沒有 GPU 時保留 queued 狀態或回報，不自動改用本機。下列為操作流程；最新實際狀態見文末。資料傳輸與運算尚未成功完成。

## 已確認

- 官方文件：https://docs.zettabytecloud.com/docs/cli/overview
- Agent 完整文件：https://docs.zettabytecloud.com/docs/cli/llms-full.txt
- 已安裝 `zb v0.1`，登入與 API 連線正常。
- `zb gpus`：h100，PER NODE 8（每節點 GPU 數，不代表帳號剩餘配額）。
- `-w` 只等 RUNNING；完成使用 `zb wait NAME --for SUCCEEDED`。
- `workdir` 上限 1 GiB，掛載在唯讀 `/workspace`；預設使用 `.gitignore` 排除檔案。`.zbignore` 若存在會取代 `.gitignore`。
- 原始 train/test 與 embeddings 被專案 `.gitignore` 排除，須另外上傳資料。

## 一次性資料準備

從 Final 根目錄執行。先用 `zb volume ls` / `zb volume classes` 確認容量與 storage class，再建立資料 volume。下面的 5 GB 是起始資料容量，之後視資料集擴充。

```bash
zb volume create aicup-solar-data --size 5
zb volume put aicup-solar-data 9_16_train_set 9_16_train_set
zb volume put aicup-solar-data 9_30_test_set 9_30_test_set
zb volume put aicup-solar-data data data
zb volume put aicup-solar-data eda/embeddings eda/embeddings
```

資料掛載於 `/data`。每次改 split／embedding 後須重新上傳對應目錄。

## 互動 GPU 環境

```bash
zb box solar-dev --gpu h100:1 --workdir . --volume aicup-solar-data:/data --ttl 4h
```

遠端 shell 中執行：

```bash
mkdir -p /tmp/solar
cp -R /workspace/. /tmp/solar/
cd /tmp/solar
ln -s /data/9_16_train_set 9_16_train_set
ln -s /data/9_30_test_set 9_30_test_set
ln -s /data/data data
ln -s /data/eda/embeddings eda/embeddings
```

唯讀來源先複製成可寫工作目錄，讓以腳本位置推導 ROOT 的現有程式正常運作。上述 symlink 須在新的工作目錄建立；不要重複跑在已初始化的目錄。資料 volume 目前可寫，實驗不得覆寫原始資料；需要修改 split 時先複製到工作目錄。

訓練使用 CUDA 裝置 `0`，不使用 `mps`。目前 YOLO 方案已暫停，下一個任務先做核心＋watershed 的理想上限實驗。

## 批次結果生命週期

正式 job 必須設 `outputs: /outputs`，將報告、預測與權重寫入該目錄；`AICUP_WORK=/outputs/work` 可供既有接受此變數的腳本使用。需要原始 ROOT 相對輸出的腳本，在可寫工作目錄將 `outputs` 指向 `/outputs`，或明確傳入 `--out`。

```bash
zb logs -f solar-experiment
zb wait solar-experiment --for SUCCEEDED
zb pull solar-experiment ./outputs/solar-experiment
zb down solar-experiment
```

名稱使用實際 job 名稱。`zb pull` 單次上限 5 GB；大產物另用持久 volume／S3。互動 box 的 `/tmp` 不持久，離開前將產物複製回資料 volume；正式實驗優先用有 outputs mount 的 job。TTL 到期會清除工作負載，時間需涵蓋啟動、安裝與實驗。

## 實際狀態與恢復入口（2026-10-08）

- 已建立 `aicup-solar-data` 5 GB volume（Bound），不能再次照上方範例 create；上傳後續步驟失敗，先不要假設資料完整。
- CLI 兩条傳輸路徑（volume put / workdir）皆上傳 100% 後 upstream rejected。此問題需由平台回應或能成功的 transfer route 排除，不用重複無限重傳。
- CPU-only smoke job 在此叢集無符合 affinity 的節點，已刪除；目前只能嘗試有配額的 GPU workload。
- H100 direct launch 回覆 insufficient GPU quota；CLI 的 gpus model table 無法證明租戶有可用 allocation。
- oracle code 語法及 spec dry-run 通過，實驗與 synthetic checks 未運行；沒有本機 fallback。
- `.zbignore` 目前特別包含 train 和 split，排除 test/embeddings/產物／env，供第一輪 snapshot（約 538 MiB）；它取代 `.gitignore`，所以正式 inference 需要調整。

配額與上傳問題解決後，在 Final 根目錄：

```bash
zb launch cloud-oracle.yaml
zb logs -f solar-oracle-1008
zb wait solar-oracle-1008 --for SUCCEEDED
zb pull solar-oracle-1008 ./outputs/solar-oracle-1008
zb down solar-oracle-1008
```

這份 job 有 3 小時 TTL、queue=false、不啟動本機計算。程式只讀唯讀 `/workspace`；結果寫 `/outputs/oracle`，套件清單在 `/outputs/environment.txt`。

## 2026-10-09 復查
- `zb status -o json`仍空；quota allocation/usage仍為空物件。
- H100 no-queue、5分鐘TTL的無資料smoke launch再次直接回覆insufficient GPU quota，未建立workload。没有重傳已知會失敗的538MB資料。
- 新增cloud-hotspot.yaml，dry-run通過；只做train IR亮斑／鄰板場景驗證，與現有.zbignore相容。正式資料實驗未啟動。
