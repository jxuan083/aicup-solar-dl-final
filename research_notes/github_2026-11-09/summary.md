# 同場競賽與公開模型查核

日期：2026-11-09。只完成公開來源與檔案清單查核，未下載或執行外部模型，未啟動新GPU或提交。完整第三方文件暫存在ignored `outputs/github-research-1109/`，不把沒有明確授權的程式碼直接納入本專案。

## 同一場比賽

| repo | 同場證據 | 實際可取得內容 | 權重／成績 |
|---|---|---|---|
| [GavinLou/aicup2026-solar-vlm-fewshot](https://github.com/GavinLou/aicup2026-solar-vlm-fewshot) | 明確標題AI CUP 2026太陽能板瑕疵與根因；EO／IR各696 test、1046 train pairs；solar_panel／hotspot／crack；同格式JSON | kit說明鏡像、社群`code/aicup_eval.py`、reason選句、split及技術計畫 | recursive tree無checkpoint；releases空；未找到可核對的Public分數。不是已驗證高分解法 |
| [111b15175/AI_CUP](https://github.com/111b15175/AI_CUP) | README同一競賽、1392keys、同類別與評分 | kit說明鏡像、提交工具、setup notebook | tree無checkpoint；無已驗證Public分數 |

查核commit：Gavin `500a9bba449c388b680e223ee81711b33c638561`；111b15175 `128bb5c2f71f75812fb9717c89f2633bf0d82393`。兩者API均未辨識到license；公開可讀不代表明確授權可整份整合。檔案樹與HF metadata見同目錄JSON。

### 重要評分差異

來源：[Gavin收錄的kit README](https://github.com/GavinLou/aicup2026-solar-vlm-fewshot/blob/500a9bba449c388b680e223ee81711b33c638561/README.md)第5～7節。文件自稱官方10/12 kit；目前是第三方鏡像，尚未和主辦方下載原件做hash／內容核驗。

- 定位的recall、precision各自找最大交集的框／GT，再處理重複預測；不是舊proxy的IoU≥.5一對一配對。同類別多邊形交集可拿部分定位分，沒有用IoU .5全部歸零。
- 文字另用同類IoU≥.5的一對一配對。TIoU非零不代表已有文字配對。
- 文字每個隱藏成因群組先平均rescaled BERTScore，再對群組做調和平均；任何成因群組完全沒有配對或平均≤0，可令F1_TEXT整體為0；raw≤.30也為0，最後(raw−.30)/.40裁切到[0,1]。
- 所以本輪152個reason非空並不保證文字非零。這提供文字0分的相容機制，尚不能據此確定本輪究竟缺哪個隱藏成因群組。
- Gavin的aicup_eval.py是社群重實作；其中原因分群也是自己推估。它對「與官方完全相同」的聲稱尚未獨立驗證，不能直接改名官方評測器。

## 可下載的公開權重

已透過HF API核對：四個model repo均public、gated=false，實際列有下列權重；尚未執行。這些都不是已證實在本賽有效的checkpoint。

| 模型 | 權重 | 模態／用途 | license與限制 |
|---|---|---|---|
| [avinashreddy09/solar-defect-models](https://huggingface.co/avinashreddy09/solar-defect-models) | `thermal_yolov8n_best.pt`，model card約6.26MB | Thermal IR，八種熱異常；可作IR外部基線候選 | model card MIT；需核對資料／上游權利、整片面板標註與八類映射，不直接等同本賽hotspot |
| [wcahca/solar-panel-inspection](https://huggingface.co/wcahca/solar-panel-inspection) | `stage1_panel.pt`、`stage2_defect_v2.pt` | YOLO11s-seg：面板instance segmentation＋dust/bird_drop/physical_damage/leaf；stage1適合先測EO面板定位 | CC-BY-4.0；四種defect與本賽類別不同，不包含本賽完整IR與中文reason。model card範例用`stage2_defect.pt`但實際檔案是`stage2_defect_v2.pt`，要依檔案列表 |
| [4keles/solar-panel-od](https://huggingface.co/4keles/solar-panel-od) | `v1.2.1/best.pt`、`thermal-v1.0.4/best.pt`等 | RGB六種表面異常，另有thermal變體 | MIT；RGB六類不等於本賽三類；thermal細類與資料需再檢查，先列備選 |
| [ThermalVariations/tv-thermal-yolov8n](https://huggingface.co/ThermalVariations/tv-thermal-yolov8n) | `best.pt` | hotspot／diode／misc熱像 | AGPL-3.0；作者明示只有小場地、跨色表會漏報，因此不優先當本賽偽色解法 |

HF revision依序：`fcdfa627bb3aac51980c0461af17c6ebf5d68ace`、`4683db384dc0d5d4de0b8d63a1ff98526e7e58ca`、`52ab71a2c019f5efa38b56cfd7549f39b65bc1d1`、`6c9894351ec5db7c483e6d6f854d55d1d485142f`。

`solar-defect-models`另有EL micro-crack權重，但EL與本賽EO可見光影像不同，不列為直接EO替代。

## 執行順序

1. 先取得／核對官方kit原件，按文件的解析小算例獨立驗證評分語意，並保留舊proxy歷史，不覆寫歷史分數。
2. 在既有場景隔離的train／val上，對外部thermal detector及panel-stage1做固定設定的最小對照；不得把外部mAP或Accuracy當本賽TIoU，不先承諾能提升。
3. 確認框是整片面板、RGB／灰階／偽色切片的行為與成因覆蓋，再決定訓練、整合與下一次平台提交。現有test無GT，候選數差異只能作檢查線索。

搜尋涵蓋GitHub repo metadata／README、程式碼搜尋（F1_TIoU、TIoU_solar_panel、資料夾及官方信箱）與HF model API。HF搜尋`aicup2026`此次回傳空；只表示該query沒有命中，不表示所有命名下均無同賽模型。
