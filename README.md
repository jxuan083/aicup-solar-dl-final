# AI CUP 2026 太陽能板瑕疵與成因競賽｜深度學習期末專題

潘振軒 112306034

從成對的可見光（EO）與紅外線（IR）空拍影像中，框出每片太陽能板、判斷是否有裂痕或熱點，並為瑕疵板配一句成因。

| | 分數 |
|---|---:|
| 官方 Baseline | 0.6523 |
| 最終 Public | **0.8312** |
| 最終 Private | **0.8045**（368 隊第 101 名） |

## 方法

依官方標註「瑕疵框＝整片面板」的特性，採「先框面板、再逐片分類」的四模組流程：

| 模組 | 做法 | 程式 |
|---|---|---|
| 一、面板框 | YOLOv8-seg 微調；偽色紅外線先還原灰階；邊緣夾擠修正框位置 | `pipeline/panels.py` |
| 二、熱點（IR） | C-RADIOv4-H 全參數微調；逐圖拉伸對比；3 種子機率平均 ≥ 0.5 | `src/lora_finetune.py`、`pipeline/score.py` |
| 三、裂痕（EO） | 同骨幹全參數微調；3 種子機率平均 ≥ 0.5 | 同上 |
| 四、成因句 | 每類挑一句與同類答案平均語意最接近的代表句 | `pipeline/assemble.py` |

所有門檻與設定都在 `pipeline/config.py`，由訓練集依拍攝群組切分的 4 折驗證決定，未依測試集調整。

## 4 折結果（F1）

| 方法 | 熱點 | 裂痕 |
|---|---:|---:|
| **本方法（C-RADIO，3 種子）** | **0.814** | **0.902** |
| PatchCore（Roth 2022） | | 0.177 |
| Attention MIL（Ilse 2018） | 0.530 | |
| Qwen2.5-VL-7B 零樣本 | 0.167 | |
| EO＋IR 融合（Pinho 2025） | 0.771 | |

只學正常板的 Dinomaly（Guo 2025）：裂痕排序 AP 0.715（最近鄰樣板對照 0.210），但以正常板第 99 百分位為門檻時，352 片裂痕只抓到 18 片，因此未採用。程式在 `experiments/dinomaly/`。

## 重現

```bash
bash pipeline/run.sh TRAIN_DIR TEST_DIR WORK_DIR [train|infer]
# 例：bash pipeline/run.sh 9_16_train_set/train 9_30_test_set/test /tmp/work train
```

- `train`：重新訓練全部模型（H100 約 1 小時 45 分）；`infer`：讀既有權重只做推論。
- 競賽影像與標註依規定不放在 repo，請自行從 AI CUP 平台下載。

## 目錄

| 路徑 | 內容 |
|---|---|
| `pipeline/` | 最終提交流程（一條指令從影像到上傳檔） |
| `src/`、`experiments/` | 模型訓練與各項對照實驗 |
| `report_latex/IEEE_single.pdf` | 期末書面報告 |
| `presentation/final_deck/` | 期末簡報 |
| `docs/dev_log/` | 開發過程紀錄（逐日進度、舊版 README） |
