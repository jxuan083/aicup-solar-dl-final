# 文獻（2026-10-08 查）

技術報告須註明使用到的方法、模型與資料來源（競賽規則 4、9）。

## 評分
| 論文 | 重點 | 用途 |
|---|---|---|
| Liu et al., *Tightness-aware Evaluation Protocol for Scene Text Detection*, CVPR 2019 ([arXiv 1904.00813](https://arxiv.org/abs/1904.00813), [code](https://github.com/Yuliang-Liu/TIoU-metric)) | TIoU-R = \|G∩D\|·(1−Ct)/\|G∪D\|，Ct＝GT 未被覆蓋比例；TIoU-P 用 Ot＝偵測框蓋到其他 GT 的比例；IoU<0.5 記 0；Recall＝ΣTIoU-R/#GT | `src/evaluate.py` 依此實作 |

## 太陽能板瑕疵
| 論文 | 重點 | 用途 |
|---|---|---|
| Corley et al., *Aerial Infrared Health Monitoring of Solar PV Farms at Scale*, CVPRW 2025 PBVS ([arXiv 2503.02128](https://arxiv.org/html/2503.02128v1)) | 6,155 座電廠；陣列分割 → 旋轉框面板偵測 → 瑕疵偵測的 cascade 大幅降誤報；資料多樣性比架構重要；熱像 tile min-max＋直方圖等化 | 支持「先面板、後分類」 |
| *Method of UAV Inspection of PV Modules Using Thermal and RGB Data Fusion* ([arXiv 2512.06504](https://arxiv.org/pdf/2512.06504), 2025-12) | 對色表不敏感的熱像 embedding（跨 colormap 一致性損失）＋ gated RGB fusion；PVF-10 mAP50 0.903，比單模態高 12–15% | 對應 test 偽色 IR |
| Pinho et al., *Anomaly Detection for PV Modules Using Multi-Modal Data Fusion in Aerial Inspections*, IEEE Access 2025 | RGB＋熱像 early fusion；YOLOv11 mAP50 約 95%、RT-DETR 94%；IEC TS 62446-3 標註 | 模型選型參考 |
| REVL-PV, *From Prediction to Diagnosis* ([arXiv 2603.26776](https://arxiv.org/html/2603.26776), 2026-03) | VLM 依「證據→成因→處置」產生診斷報告，93% 準確率；無自動文字指標 | 報告論述 |

## 偵測／分割方法
| 論文 | 重點 | 用途 |
|---|---|---|
| *SAM3 vs fine-tuned YOLO11* ([arXiv 2512.11884](https://arxiv.org/abs/2512.11884), 2025-12) | 密集小物件：YOLO11 寬鬆 IoU 下 F1 較高，但 IoU 拉嚴掉 48–50 點，SAM3 只掉 4 點 | 說明 YOLO 邊界不夠貼 |
| SAM 3 ([arXiv 2511.16719](https://arxiv.org/pdf/2511.16719), Meta 2025-11) | 文字提示一次分割所有實例，可 fine-tune | 邊界精修候選 |
| SAMRefiner, ICLR 2025 ([arXiv 2502.06756](https://arxiv.org/html/2502.06756v1)) | 以粗 mask 產生多種 prompt 讓 SAM 修邊界 | 邊界精修候選 |
| DBNet++ ([arXiv 2202.10304](https://arxiv.org/pdf/2202.10304)) / DPText-DETR ([arXiv 2207.04491](https://arxiv.org/pdf/2207.04491)) | 場景文字偵測：預測內縮核心再擴張／直接回歸多邊形點，處理緊貼物件 | **目前採用的「核心＋擴張」方案來源** |
| *Generalized deep learning model for PV module segmentation*, Solar Energy 2024 | Mask2Former 做 PV 面板分割，附 PV 專用 polygonization | 後處理參考 |
| SAHI 相關研究 | 切塊推論提升小而密物件召回 | 遠拍小面板 |

## IEEE VIS 2025（視覺分析，亦可用於資訊視覺化課）
| 論文 | 重點 | 用途 |
|---|---|---|
| Embedding Atlas (Apple, [arXiv 2505.06386](https://arxiv.org/pdf/2505.06386)) | 開源、大規模 embedding 互動散點＋密度分群 | 已用於 train/test 分布檢查 |
| AttributionScanner (TVCG) | 無 metadata 的模型失敗切片探索 | 分類器錯誤分析 |
| VISTA (TVCG 31(10)) | 驗證 foundation model 產生標註的品質 | pseudo-label 把關 |
| VisMoDAl | VLM 對影像劣化的穩健性分析，導出資料增強策略 | 增強策略（反光、色表） |
| Towards Difficulty-Aware Analysis of DNNs（短文） | DifficultyEyes 難例分析 | crack 難例 |
| OW-CLIP | 少量資料開放世界偵測，Crop-Smoothing | 少樣本參考 |
