# zCLOUD 遠端執行

決策日期：2026-10-08。來源：使用者要求基本上不要本地跑。

EDA、評分、上限實驗、訓練與推論預設遠端執行。本機只編輯、送出任務、取回與查看結果。沒有 GPU 時保留 queued 狀態或回報，不自動改用本機。下列是操作準備文件，尚未建立 volume 或執行 job。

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
