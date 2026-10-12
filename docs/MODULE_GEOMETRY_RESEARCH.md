# 逐片面板定位與幾何驗證研究（2026-10-12）

使用者要求先查SOTA、以簡單文字報告，待其决定是否採用。本次只查原始論文／作者資源，不新增模型下載、訓練或推論。不同資料、任務與指標不能排成單一SOTA榜，尤其陣列語義分割不等於逐片實例定位；論文數字不能換算本賽TIoU。

## 最直接的近期方法

1. **先找板縫，逐片切開。** 2026-09 Solar Energy論文先由StarLAD-YOLO找陣列外輪廓，再用Clustering-LSD找單片內輪廓。對我們的合併框問題直接相關。僅取得出版社摘要／highlights，未取得全文、作者程式、重現資料；「IoU接近1」是作者自有評估，不能当本賽預期。外輪廓在本賽可否用既有非黑遮罩替代是我們的待驗設計，不是原論文已驗證。
   - Sui等，Investigation on hotspot detection of photovoltaic modules based on infrared image contour extraction，Solar Energy 316，114902，2026-09-15。[出版社](https://www.sciencedirect.com/science/article/pii/S0038092X26005918)，[DOI](https://doi.org/10.1016/j.solener.2026.114902)。

2. **先分割，再以排列與大小檢查。** Kozák等2025研究以YOLO／U-Net或線段交點圖找單片；用代表尺寸排除異常框，RANSAC擬合面板中心所在排，檢查方向與間距。線段分支以四角閉合與長寬比例驗證；透視用消失點處理，不強求影像90度。其導航流程會丟掉邊緣半片，這一條不能照搬我們的比賽標註；已知相機／電廠模型也非本賽已具備條件。
   - [原文3.3](https://arxiv.org/html/2501.14587v1)。不同場景反光與深色板皆有失效，不能把當地小範圍熱像成功率當泛化性能。
   - 作者已公開PV模組YOLOv8n-seg／U-Net權重及RGB／thermal資料：[作者資源](https://imr.ciirc.cvut.cz/Datasets/PVsegmentation)。可先做凍結權重場景外測試，無須立即重訓，跨本賽影像風格的效果尚未測。

3. **偵測後用同組共同方向修正。** Corley等CVPRW2025用旋轉偵測框定位單片，將同一table的角度平均後修正旋轉離群框。支持使用鄰居規律的方向，但正射拼圖上的旋轉矩形，不能直接代替本賽透視四邊形。
   - [原文Panel Detection](https://arxiv.org/html/2503.02128v1)，[CVPRW正式頁](https://openaccess.thecvf.com/content/CVPR2025W/PBVS/html/Corley_Aerial_Infrared_Health_Monitoring_of_Solar_Photovoltaic_Farms_at_Scale_CVPRW_2025_paper.html)。

## 採用建議（仍待使用者決策）

先試「板縫線段＋局部排列驗證」：從較可信的鄰近面板估方向／大小／間距，對過大框提出拆分候選，對空缺回看影像是否有真實邊界，不只套規則刪框或憑網格補板。邊緣半片與不同尺度區塊獨立處理。若線段不清楚，再比較作者已訓練PV實例模型；最終保留自由四角擬合，讓透視邊界貼圖。

採用判準：同一批保留場景全圖比較漏板、合併、誤框與幾何重疊；先全部label設正常，隔離定位收益。視覺更整齊不算改善，不依Public調參。這是工程建議，不是已跑出的效果或分數承諾。

本次排除：Solar-Mamba／SR-Mamba等陣列語義分割高分不能證明逐片分離；3D點雲／GPS聚合非目前條件。先前SAM3對YOLO比較2512.11884來自MinneApple蘋果資料，不能作PV邊界性能的直接證據。
