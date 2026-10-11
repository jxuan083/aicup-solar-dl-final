# 第一版正式加分工作

最新狀態（2026-10-11）：WindowsSSH与獨立環境已接通，第一輪IR實測與候選導出完成；530張完整scene val定位代理0.205544→0.212696。候選v1_IR_contrast_conservative.json尚未提交；詳見[IR_BASELINE.md](IR_BASELINE.md)。以下10/09條目保留準備過程，不能用來判斷最新運算狀態。

2026-10-09。探測檔與加分提交分開：probe4～6已完成，IR baseline程式已完成，但尚未用完整資料運行，因此沒有已驗證的加分JSON或分數。

## 當前能執行的版本

`src/hotspot_baseline.py`保留既有定位，優先增加IR hotspot分類：

- M0：板內Q99−median；另記Q95、最大值、亮斑比例。
- M1：加入近2片亮度中位差。
- M2：加入近6／12片；並行保留板內訊號，避免鄰板一起異常時被抹掉。
- M3：只比較方向差≤20度、面積比0.5～2的近鄰。這是粗略可比性過濾，尚未做到同列辨識。

MAD-Z至少4個有效peers才計算，僅作診斷；未與原始亮度差混為同一單位。這些特徵是本專案設計，不是已驗證最佳公式。未知偽色色表不由RGB灰階推斷熱度，先保持正常。white-hot／black-hot必須明示；目前remote spec的white-hot是工程假設，執行前應核對資料顯示方向。

選擇規則與門檻只使用split中的train場景，從四條固定規則選訓練hotspot F1最高者。這不是神經網路訓練。保留val場景只驗證：報GT-crop AP／F1／FP每千正常板、逐場景誤報，再以mask baseline自動框測端到端效果。內縮後無有效像素的GT crop不進分類診斷，但端到端定位評分仍包含全部val圖片，不藏漏檢。

只有固定三類代理平均比全猜正常高，才允許導出test候選。此門檻是一次val驗收，不能反覆看val選門檻；仍需跨場景確認可靠性。現有evaluate.py與官方TIoU有差異，代理提升不能保證Public提升。候選保留EO原預測，尚無crack辨識；文字先用train-only最常見hotspot reason，不宣稱是最佳BERTScore句。

## 在Windows RTX5080執行

2026-10-09使用者停止使用zCLOUD，不再查配額、重試資料上傳或使用cloud-hotspot.yaml。cloud spec僅作歷史記錄；本程式無平台相依性。WindowsSSH早於10/09接通，10/11複驗成功；已開始獨立配置專案環境。

若Windows5080以WSL／SSH提供遠端repo和資料，可在該遠端環境裝同版本依賴，先跑驗證：

```bash
python -m pip install numpy==2.2.6 opencv-python-headless==4.12.0.88 shapely==2.1.2
python -m unittest discover -s tests
python src/hotspot_baseline.py --train-dir 9_16_train_set/train --split-file data/split.json --direction white-hot --out outputs/hotspot
```

此階段是CPU影像統計，即使使用5080主機也不會啟動GPU訓練。確認顯示方向、閱讀val報告後，同一規則重跑並加test導出參數；不因val／Public改門檻：

```bash
python src/hotspot_baseline.py --train-dir 9_16_train_set/train --split-file data/split.json --direction white-hot --out outputs/hotspot --test-dir 9_30_test_set/test --test-pred submissions/probe1_mask_panels_all.json
python 9_16_train_set/make_submission.py --check outputs/hotspot/candidate_submission.json --test-images "$(pwd)/9_30_test_set/test_images.csv"
```

若驗收門檻未過，candidate_submission.json不會產生，不能直接拿val_candidate.json提交。CSV來源仍是test檔名自建；正式CSV原檔取得後再以原檔核驗。所有test polygon都由自動流程產生，禁止人工修改。

## 檢查與下一步

- 已完成三份class probe官方格式檢查，1392 keys完整、座標未變、合併等於兩份單模態的聯集。
- 已通過7個合成測試：tie-aware AP、門檻邊界、缺異常不可校正、同亮度近鄰、小亮斑、label-blind特徵、未知色表保守處理。只用人工合成陣列，沒有在Mac跑競賽資料／模型。
- AST與cloud spec dry-run通過。完整資料分類／TIoU驗證未執行；2026-10-09 H100 no-queue smoke仍回覆insufficient GPU quota、workload空。
- 準備工作已完成；WindowsRTX5080的SSH已複驗，專案環境與IR任務正準備。先拿實測gate結果，再決定改定位、處理色表或訓練分類器。EO與IR不直接複製座標；參考既有IR_TRANSFER.md診斷。

## Windows執行入口（2026-10-11）

SSH連線方式直接讀共用memory的reference_desktop_compute.md，不重問使用者。桌機專案目錄為`C:\Users\user\agent-workspace\projects\aicup-solar`。`scripts/windows_hotspot.ps1`使用專案獨立Python3.12、.venv及uv cache，避開現有Hermes python trampoline失效，不覆寫其他環境。

任務透過Windows排程器名稱`AICUP-Solar-Hotspot-20261011`啟動，SSH斷線後仍可持續。runner的`outputs/hotspot-1011/job-state.json`記狀態，每個階段另有stdout／stderr檔；資料上傳完成並核對hash後才建立bundle.ready標記。最終沒有通過val gate就不輸出candidate，成功時還會自動做官方格式檢查；不自動上傳競賽平台。
