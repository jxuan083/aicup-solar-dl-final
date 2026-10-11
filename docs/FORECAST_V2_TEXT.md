# 上傳前預估：v2文字代表句（2026-10-11）

目標檔案 `submissions/v2_text_instance_medoid.json`，SHA256 `69e5f43d0935c33bc656bce65661638517de48f4b9b32104f3b0a89791afa87d`。這是上傳前固定預測，尚無平台結果；不得事後改成命中。使用者要求給點估計，供上傳後對齊。

| 分項 | 預估 |
| --- | ---: |
| 總分 | 0.22022（對外四捨五入0.22） |
| F1_TIoU | 0.09603 |
| F1_TEXT | 0.51000 |
| TIoU_solar_panel | 0.27808 |
| TIoU_hotspot | 0.01001 |
| TIoU_crack | 0 |

計算：已提交probe1正常Public0.27841／scene-val代理正常0.6166321953，比例0.451501；暫將同一比例套用候選正常與hotspot，再三類平均得到L。hotspot沿用同倍率沒有獨立平台證據，僅是一個明示的預測假設。原始val三類0.212696不可直接當Public分數。

T暫用中文模型rescaled OOF hotspot instance代表句0.51084作先驗，取0.51；不是官方encoder已知，也不是配對成功率實測。有有效異常配對且只平均配對文字時，此假設才合理。val只有2/144 hotspot通過本地配對，不直接以2/144乘T，因官方未配對處理仍未知；也不能據此推測95個test預測一定有Public配對。

主預測0.22；主觀情境範圍0.065～0.31，非統計信賴區間。若無有效配對或漏檢被重罰，T可能近0、總分約0.06722；若用未rescale BERTScore且T約0.779，總分約0.30092。不確定性主要在文字計分分母／正規化與test分布，而非加權算式。

上傳後保存六項原始平台分數與時間，不覆寫本預測；先比較L及normal/hotspot的比例，再比T，區分幾何代理偏差、異常檢出偏差與文字正規化。只上一份不能唯一識別所有公式。若需隔離選句增益，同日另上v1（相同95 hotspot與框、高頻句）作對照；v2 frequency與v1相同，不再重複。

機器可讀紀錄 `submissions/forecast_v2_text_instance_medoid.json`；平台結果欄位目前null。完整離線依據TEXT_BASELINE.md／IR_BASELINE.md。
