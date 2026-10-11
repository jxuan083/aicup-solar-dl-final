# IR亮斑基線第一輪實測

日期：2026-10-11。Windows桌機SSH已接通，實際資料運算全部在該桌機完成。Mac只打包、傳輸、取回／查看結果、JSON格式與合成程式檢查。本輪未訓練神經網路、未提交排行榜。

## 提交候選

`submissions/v1_IR_contrast_conservative.json`，SHA256：`21eba0dd3f6285dbbdd130eabb8a81d4dd074a6eaa5cb8fb91f6746ade225775`。

1,392 image keys、10,127 objects完整保留，10,032 solar_panel＋95 hotspot。EO內容與probe1完全相同；全部EO／IR座標及物件順序保持相同，沒有人工修改test。未知偽色色表200張IR保持原本正常分類。reason使用train-only最多次的hotspot句，尚未實測文字指標。

遠端與取回後的官方make_submission.py格式檢查皆通過。CSV仍是依test檔名自建，非官方原CSV；格式通過不代表官方分數或提升已知。

## 固定場景驗證

沿用data/split.json：265對val，530張EO＋IR。全部val圖片納入分母；EO使用已存自動mask baseline，IR兩組使用相同自動框，只改類別。evaluate.py是近似代理，未假裝官方kit。下列完全不含文字分數。

| 指標 | 全猜正常 | IR候選 |
|---|---:|---:|
| 正常類別代理F1 | 0.616632 | 0.615910 |
| crack代理F1 | 0 | 0 |
| hotspot代理F1 | 0 | 0.022179 |
| 三類平均定位代理F1 | 0.205544 | 0.212696 |

定位代理增加0.007152，若套官方0.7定位權重，相當於離線總分代理增加0.005007；不是Public預測。正常分數略降0.000723，沒有「維持正常分數完全不變」的保證；95個test改判也不保證都正確。

GT-crop診斷：val可用144 hotspot／11,651正常，M0門檻60.25，TP9／FP28／FN135／TN11,623；recall6.25%、AP0.53249、FP每千正常板2.403。自動框端到端val只預測34 hotspot，定位與配對限制使hotspot分数更低。因此這是小幅正向、非常保守的基線，不能稱異常問題已解決。

## 規則與限制

從train場景選到M0：內縮後有效板內像素Q99−median≥60.25（8-bit顯示亮度差，white-hot假設，非攝氏）。M1加入近2片未改變這輪val分類結果；M2／M3較弱，尚無「鄰板必定更好」證據。規則與門檻只看train，沒有因val／Public調整。亮斑小於1%仍可能漏掉，整板共同偏亮也不是M0擅長的情況。

reason為「初步研判模組板破裂造成電流傳導異常，局部電阻升高而過熱。」這是train高頻句，不是由影像證實該因果，也不是已驗證的最佳BERTScore模板。EO crack目前仍為零，200張偽色IR尚未分類，定位黏板問題也未解決。

下一步先檢查場景外門檻穩定性與已知色表反查，再決定投入分類／定位模型；不能反覆用這個val挑門檻。完整診斷features留在桌機，避免大檔往返。

## 重現與產物

桌機目錄：`C:\Users\user\agent-workspace\projects\aicup-solar`。

任務`AICUP-Solar-Hotspot-20261011`以Windows排程器執行，無週期觸發、SSH斷線後仍可跑。project-isolated Python3.12.13、numpy2.2.6、opencv-python-headless4.12.0.88、shapely2.1.2。原python trampoline失效與cp950讀中文問題已修復／隔離；桌機7個合成測試通過。

遠端原始產物：`outputs/hotspot-1011/`；本機已取回摘要、模型、候選、色表skip清單與完整EO＋IR驗證：`outputs/desktop-hotspot-1011/`。IR資料包97,119,164 bytes，上傳後SHA256驗證相同：`30aeb2f65b2cca0fad0fcd72e22e7469fa4ce63a5033f56125e81a268b05a91b`。後續只需傳新程式，資料留在桌機。

完整EO＋IR驗證入口為src/validate_combined.py：它檢查每個val key、保留EO與IR定位，計算固定三類平均；不選規則、不調門檻、不計文字。原始輸入hash在combined_val_report.json。
