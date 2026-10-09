# zCLOUD 遠端執行（歷史記錄，已停止採用）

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
