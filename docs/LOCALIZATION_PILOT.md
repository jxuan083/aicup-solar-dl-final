# 小量定位试跑（2026-10-12）

使用者最新授權「先call桌機跑看看」；先完成方法①的小量可行性試驗，不立即全量訓練。其餘方法與驗證層的大比較尚未完成。

## 已啟動

Windows RTX5080，起始GPU 0%利用率、可用13125MiB、RAM可用约15.36GiB、C槽空間約95GiB。排程任務 `AICUP-Solar-PilotIR-20261012` 已建立並啟動，SSH斷線可持續，2小時執行上限。

獨立 `.vision-venv`，torch2.7.1／torchvision0.22.1 CUDA12.8、ultralytics8.3.230、numpy2.2.6、opencv-python4.12.0.88、shapely2.1.2；不更動Hermes、文字或既有影像環境。CUDA輪子約3GiB，啟動時install-cuda；最新狀態見文末，不把環境安裝當訓練完成。完成GPU實際matmul／架構檢查後才訓練，無可用CUDA不得靜默改CPU。

作者模型頁HTTPS由系統curl成功讀取（Python urllib的本機CA讀取失敗，沒有關閉TLS驗證）。權重archive來源：https://imr.ciirc.cvut.cz/uploads/Datasets/PV_YOLOv8_models.zip ，34,243,355bytes、SHA256 `0131c8b40009d1980bfd36d8dea0a567da6c97ffec5130f328804f09542684c6`，在桌機核對後解壓。三個權重為YOLOv8n RGB、YOLOv8n thermo、YOLOv8s RGB；本次只用thermo（6,782,627bytes）。

## 固定設計

- 沿用舊split（781 train／265 val，場景不跨側），不重切70/30或80/10/10。新增split尚未建立，使用者已表示現有切分即可。
- IR-only：train側seed20261012取30張／30場景、val側seed20261013取20張／15保留場景，場景round-robin後抽樣，並非IID完整val估計。原IR資料已在桌機，不再傳EO480MB。
- 所有GT類別collapse成一類panel，先只驗證定位；不測異常或文字，不讀競賽test圖片／標註，不產生提交檔。
- 作者預訓練模型先直接推論；再30張做5 epochs、640輸入、batch4、workers0、AMP關閉（避免框架額外下載模型做AMP檢查）、mosaic0。固定使用last epoch，不能看val挑best epoch。
- 相同20keys比較mask baseline，以及微調前／後的native mask polygon、四邊形擬合、非黑前景裁切再擬合，共7個arm。第三變體利用本資料黑背景特性，非完整幾何驗證層；沒有宣稱大小／方向驗證已實作。
- 指標為本地近似純幾何TIoU與GT／DT數，非官方分數；20圖試跑不能替代完整265圖場景驗證，也不能承諾Public增益。作者資料是否與主辦方來源重疊尚未查明。

## 結果與追蹤

程式 `src/pilot_localization.py`；runner `scripts/windows_pilot.ps1`。桌機 `outputs/pilot-1012/job-state.json` 與各步stdout／stderr；開始推論後會逐步寫 `manifest.json`、`report.json`、各arm prediction JSON，微調權重留 `runs/ir_30_5ep/weights/last.pt`。GPU-check亦會落盤，網路或相容性失敗顯示FAILED，不把啟動當完成。

兩個stdlib合成測試確認場景優先抽樣、分區隔離與數量不足拒絕；語法檢查通過。此時尚無模型新分數；訓練與完整評估時間要跑過第一輪才估。

## 原三種方法的可執行性修正

② SAM3官方權重受HF核准控制，未確認使用者有核准。可評估無需核准的SAM2系列作明示替代，不能冒稱SAM3結果；尚未下載／運行。

③ Poly-DETR作者repo当前僅README，無可用模型程式或權重：[作者repo](https://github.com/Sun15194/Poly-DETR)。先前根據論文「提供程式連結」說可以直接測太早，實際不能直接重現。除非取得正式實作或另外實作／訓練替代，三方法不能全被標為已驗證。

## 16:52檢查與重跑（2026-10-12）

環境已安裝成功：torch2.7.1+cu128、CUDA12.8，RTX5080 capability12.0實際matmul通過，測得可用14889MiB。首次pilot於15:40在baseline讀圖處FAILED：Ultralytics將cv2.imread包裝成需要字串，WindowsPath沒有endswith；尚未完成微調。

修正pilot传入str(image_path)，並在import Ultralytics前建立專案config目錄；語法與2個抽樣測試通過。新增runner -SkipInstall，保留first-attempt日誌後重啟同任務，16:53:53已進localization-pilot，不再下載CUDA。不能把重啟說成5epoch已完成。

## 小量pilot完成（2026-10-12 16:54:46）

重跑任務SUCCEEDED。30張／30 train場景、20張／15 val場景；實際5epoch訓練27.34秒，預訓練首次推論18.90秒（含warmup）、微調後推論1.79秒；峰值allocated1425MiB，非整機總VRAM用量。完整summary取回outputs/desktop-pilot-1012/report.json／manifest.json。

同20圖、357 GT面板、所有類別collapse正常的近似幾何TIoU：

| 方法 | F1 | 預測數 |
| --- | ---: | ---: |
| mask baseline | 0.27062 | 103 |
| 預訓練native | 0.26113 | 166 |
| 預訓練四邊形 | 0.34181 | 166 |
| 預訓練前景裁切＋四邊形 | 0.33144 | 255 |
| 5epoch後native | 0.37114 | 123 |
| 5epoch後四邊形 | 0.42367 | 123 |
| 5epoch後前景裁切＋四邊形 | 0.42967 | 175 |

四邊形改善明顯，前景裁切增加候選但Precision下降（微調後0.840→0.666），不能只看數量增多就稱更準。相對baseline有正向訊號，但20图少、可能偏特寫；仍漏框、沒有EO／異常／文字分，不能推為Public0.43或0.85路線已完成。Ultralytics訓練末尾另報mAP，不用它替代幾何TIoU。固定使用last.pt，其SHA留report；訓練日志有CuBLAS deterministic警告，不能宣稱bitwise可重現。

下一步已啟動獨立 `AICUP-Solar-PilotIR-FullVal-20261012`，frozen pretrained與同一last權重跑完整265張IR val／同樣三種邊界處理，無重訓、無門檻調整、無test／提交。程式新增eval-only，runner windows_pilot_fullval.ps1。此處全val尚在執行，待結果後再決定是否擴大訓練。
