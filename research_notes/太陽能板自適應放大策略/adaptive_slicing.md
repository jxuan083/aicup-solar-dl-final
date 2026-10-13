# 太陽能板密集小物件偵測：自適應切片與多尺度推論

研究日期：2026-10-13

## 結論先行

對高解析航拍／巡檢影像中「縮到模型輸入後很小」的太陽能板或其缺陷，先採用 **全圖推論 + 512--640 px 重疊切片** 是最低風險的基線；它不需改 detector，卻讓小物件在每個模型輸入中佔較多像素。原始 SAHI 論文於 VisDrone/xView 報告，單用切片推論讓 FCOS、VFNet、TOOD 的 AP 分別提高 6.8、5.1、5.3 個百分點；切片微調後累積提升為 12.7、13.4、14.5 個百分點。[SAHI 原始論文](https://arxiv.org/abs/2202.06934)

若影像解析度、拍攝高度或面板尺度差異很大，固定切片會產生不必要的 tile；此時優先考慮「**解析度自適應**」ASAHI（固定 tile 數、改 tile 尺寸）或 SAHI 的 `auto_slice_resolution`。只有空景很多、延遲很敏感，才值得導入「**內容自適應**」Dynamic Tiling（先無重疊偵測，再只在邊界候選補切），因為它要多一個候選判定／第二輪推論流程。[ASAHI 原始論文](https://www.mdpi.com/2072-4292/15/5/1249)；[Dynamic Tiling 原始論文](https://arxiv.org/abs/2309.11069)

## 三種策略的差異與選擇

| 策略 | 如何切 | 成本與優點 | 適用於太陽能板資料 |
|---|---|---|---|
| 固定切片（SAHI） | 固定 `slice_width/height` 與 overlap，所有影像都掃相同大小視窗 | 實作成熟、行為可預期、可直接套 YOLO/Detectron/MMDet；但高解析圖 tile 數高，空白 tile 也會跑模型 | 第一個實驗基線；同一無人機高度、面板像素尺寸分布窄時最佳 |
| 解析度自適應（ASAHI／SAHI auto） | ASAHI 依影像長邊門檻切 **6 或 12 個重疊 patch**，以 tile 數控制成本；SAHI auto 依解析度／長寬比選預設網格 | 比固定像素窗更能穩定限制 tile 數；但它是 **resolution-aware**，不是看影像內容找 ROI，影像中沒有面板仍會切 | 影像有 2K、4K、不同長寬比，且希望 GPU latency 較穩定 |
| 內容自適應（Dynamic Tiling） | 先切 3×2 無重疊格並偵測；只針對貼近 tile 邊界、可能被截斷的候選生成重疊補丁 | 空景或少量孤立物件時少跑 forward pass；但密集面板若大量候選靠近邊界，補切接近甚至超過固定 overlap，流程與調參更複雜 | 影像多為空地／少數 PV 場，且端側延遲是硬限制；密集整片面板時先量測再決定 |

ASAHI 的論文同時保留 full-image inference (FI) 來抓大目標／全局脈絡，再把 FI 與 patch 的候選合併；這也是太陽能案建議保留全圖 pass 的理由。[ASAHI 方法段](https://www.mdpi.com/2072-4292/15/5/1249)

## SAHI 可直接落地的起點

原始 SAHI 的 VisDrone 實驗使用 640×640 patch、xView 使用 400×400，均為 25% overlap，並以 NMS IoU=0.5 合併；25% overlap 在 xView 最多再增加 1.7 AP，但 tile 推論時間隨數量線性增加、記憶體可維持固定。[原始論文：設定與成本](https://arxiv.org/abs/2202.06934)

針對訓練輸入為 640×640 的 YOLO，官方目前建議先以 **512--640 px tile、overlap 0.20** 開始；若驗證集顯示 tile 邊界漏檢，再測 0.30--0.40。overlap 越高 tile 越多、越慢；官方亦建議保留 `perform_standard_pred=True`，以找回被切碎的大物件。[SAHI 官方切片推論指南](https://github.com/obss/sahi/blob/main/docs/guides/sliced-inference.md)

```python
from sahi import AutoDetectionModel
from sahi.predict import get_sliced_prediction

model = AutoDetectionModel.from_pretrained(
    model_type="ultralytics", model_path="best.pt", confidence_threshold=0.25
)
result = get_sliced_prediction(
    "pv_aerial.png", model,
    slice_height=640, slice_width=640,
    overlap_height_ratio=0.20, overlap_width_ratio=0.20,
    perform_standard_pred=True,
    # 密集且相鄰的 panel，先用較保守的 IoU-NMS，依 validation 再改。
    postprocess_type="NMS", postprocess_match_metric="IOU",
    postprocess_match_threshold=0.5,
    postprocess_class_agnostic=False,
)
```

這是要在自身 validation set 上做的起點，不是通用最優值。切片寬高應接近 detector 的訓練輸入，並用物件像素尺寸分桶評估 AP/recall 和每張延遲：若目標在 tile 內仍小於模型能穩定辨識的尺度，應減小 tile；若大面板常被截斷或 context 不足，增大 tile 或保留 FI。SAHI 也支援未指定尺寸時用 `auto_slice_resolution=True` 依影像解析度與方向自動選參數；其原始碼顯示 high/ultra-high 解析度用 0.4 overlap 的預設啟發式，故不應直接當成密集面板的最佳設定。[SAHI API](https://obss.github.io/sahi/api/)；[自動選參數原始碼](https://github.com/obss/sahi/blob/main/sahi/slicing.py)

## overlap、成本與候選合併

令 tile 為 `w×h`、horizontal/vertical overlap 為 `o_w/o_h`，步距約為 `w(1-o_w)`、`h(1-o_h)`；大圖的 tile 數近似：

```
N ≈ ceil((W-w)/(w(1-o_w)))+1  ×  ceil((H-h)/(h(1-o_h)))+1
```

若每一 tile 都 resize 到同一 detector input，主要 forward 成本約隨 `N` 線性成長；忽略邊界時，重複覆蓋的像素工作量約為 `1/[(1-o_w)(1-o_h)]` 倍：20% overlap 約 1.56×、25% 約 1.78×、40% 約 2.78×。再加上一次 FI 與候選合併。這與 SAHI 論文的「時間線性增加、以 patch size 交換計算與記憶體」觀察一致。[SAHI 原始論文](https://arxiv.org/abs/2202.06934)

切片會讓同一面板在相鄰 tile 產生多個框，因此要先把框座標映回全圖，再做候選合併。SAHI 提供：

* **NMS**：保留最高分框、丟棄重疊框。原始 SAHI 用 IoU=0.5；對彼此貼近但確實是不同面板的實例，這是應先驗證的保守選擇。
* **NMM / GreedyNMM**：合併重疊框而非丟棄；目前 SAHI 預設為 `GREEDYNMM`、`IOS`、threshold 0.5。IoS 對一大一小框會較容易判為重複，因此在規則且密集的相鄰面板上可能過度合併，必須以 instance AP 與 count error 檢驗。
* **Cluster-DIoU-NMS**：ASAHI 使用 Cluster-NMS 的加速結構，並以中心距離納入 DIoU；論文主張其在重疊情況降低過度抑制。它需自行／另行實作，不是 SAHI 內建後端。

[SAHI 候選合併 API](https://obss.github.io/sahi/postprocess/combine/)；[SAHI backend 說明](https://obss.github.io/sahi/postprocess/backends/)；[ASAHI Cluster-DIoU-NMS](https://www.mdpi.com/2072-4292/15/5/1249)

## 多尺度推論：何時加、怎麼避免成本失控

「FI + 單一 tile 尺度」本身已是兩種感受野：FI 補大物件與場域 context，tile 讓小物件相對放大。只有在不同高度導致面板大小跨很大範圍、且單一 tile 的小／大物件分桶 AP 均不夠時，才比較兩組 tile 尺度（例如 512 與 768）；成本會近似兩組 `N` 相加，候選合併也更難。先做下列消融，而非一開始就多尺度全開：

1. FI only → FI + 640/0.20 → FI + 640/0.25（固定 SAHI）。
2. 固定 SAHI 與 `auto_slice_resolution`／ASAHI 6/12 patch，比較 AP-small、面板計數 MAE、edge-object recall、p50/p95 latency、GPU memory。
3. 只有在尺度分桶顯示互補漏檢時，再加入第二 tile 尺度；全圖統一用同一 NMS 閾值做評估，避免把重複預測誤當成 recall 提升。

Dynamic Tiling 的核心做法正是先以無重疊 tile 取得初步框，再依框靠近 tile 邊界與否生成補充 patch；它以減少 forward passes 為目標。密集 PV 陣列中，許多面板都可能接近格線，預期節省會變小，這是需用實測而非假設決定的分支。[Dynamic Tiling 方法段](https://arxiv.org/abs/2309.11069)

## 訓練一致性與實驗判準

SAHI 原始研究不只 inference slicing，亦將訓練圖切成重疊 patch 進行 fine-tuning；這能進一步改善小物件 AP。若測試時的 tile 尺寸、resize、overlap 與訓練分布差很多，僅靠推論切片可能不穩定。因此資料量允許時，將 selected tile policy 同步納入 fine-tuning，並保留原圖樣本以維持大面板／全域 context。[SAHI 原始方法](https://arxiv.org/abs/2202.06934)；[ASAHI 的 adaptive slicing fine-tuning](https://www.mdpi.com/2072-4292/15/5/1249)

對「密集太陽能板」不可只報 overall mAP：另報小／中／大面板 AP、每格／每場域的計數 MAE、tile 邊界物件 recall、相鄰面板誤合併率，以及每張圖 p50/p95 latency。這些量能分辨是切片真的提升召回，還是 NMS／NMM 把相鄰面板合成一個框。

## 來源與可信度

1. [Akyon et al., *Slicing Aided Hyper Inference and Fine-tuning for Small Object Detection*, ICIP 2022／arXiv](https://arxiv.org/abs/2202.06934) — SAHI 原始論文與實驗設定。
2. [SAHI 官方 GitHub](https://github.com/obss/sahi) 與 [官方 sliced inference 指南](https://github.com/obss/sahi/blob/main/docs/guides/sliced-inference.md) — 現行 API、調參與 backend 行為。
3. [SAHI 官方 API：`get_sliced_prediction`](https://obss.github.io/sahi/api/) 與 [combine API](https://obss.github.io/sahi/postprocess/combine/) — 預設值、IoU/IoS 與 NMS/NMM 定義。
4. [Zhang et al., *Adaptive Slicing-Aided Hyper Inference*, Remote Sensing 2023](https://www.mdpi.com/2072-4292/15/5/1249) — 6/12 patch、FI、Cluster-DIoU-NMS 的原始論文。
5. [Nguyen et al., *Dynamic Tiling*, arXiv 2023](https://arxiv.org/abs/2309.11069) — 內容導向補切的原始論文。
