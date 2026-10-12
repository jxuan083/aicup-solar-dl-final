# Claude目前session對齊（2026-10-12）

使用者明確要求讀Claude目前session。`claude agents --json`辨識主相關session `71daec47-abf4-4004-8d0f-ac05a5daab79`（cwd=/Users/pl，讀取時idle，最後相關回覆2026-10-12 15:17台灣時間）；另一活躍session是算力／ASPIRE工作，非本次太陽能主線，不擴載。以原session文字、同repo commits及EDA結果交叉讀取，不接手或中斷Claude、不更改其原始session。

## 已讀到的新增工作

- 資料概覽、SolarLens、分數決策dashboard已完成。train EO遠拍crack標註為0，不能外推test一定沒有；正常定位仍需要做。
- test偽色IR200张對應圖像embedding中test-only群，與train不同群；這是資料分布證據，實體「新場地」來源仍是推論。
- 160張含hotspot的train影像，GT polygon取特徵，在模擬inferno／JPEG／高端飽和後比较灰階轉換：一般灰階AUC0.770、反查0.702、反查＋CDF對齊0.968、一般灰階＋線性拉伸0.773。數字與eda/embeddings/pseudo_sim.json一致。
- 同160張原始黑白IR比較：原圖AUC0.998、全域等化0.785、CLAHE0.970。數字與gray_enhance_sim.json一致。當前小量pilot只用原始黑白IR，與這個候選方向一致，未改動正在跑的固定設計。
- (c)候選縮減與誤抓／漏抓圖、放大轉換圖已完成，白斑不是答案；局部亮點與整片偏亮要分别處理。
- 新增文字視覺化文獻，包含Word Tree、LLM Comparator、Embedding Atlas及BERTScore逐字對齊。視覺化尚非新官方文字成績。

## 可接進來，但不能直接當平台性能

1. 模擬用GT框，已知每片位置，且僅抽含hotspot的影像；沒有包含所有純正常影像、全場景保留验证或自動框誤差。它支持下一輪前處理候選，不支持「實際test／平台AUC0.968」。
2. `.998`與我們先前M0／AP等結果不是同一口徑。Claude特徵直接取完整GT多邊形（沒有內縮／前景排除），我們內縮並排除背景，且評估範圍／場景與AP、ROC不同。要在相同train／val與相同自動框重測，不能直接認定哪組已勝出。
3. `pseudocolor_sim.auc()`用兩次argsort，沒有同分平均秩；下一輪對照應用tie-aware AUC。固定召回率門檻亦在同一批樣本上倒推出，仍是診斷而非可部署門檻。
4. `train_ir_cdf()`從organizer train全集抽樣，未按現有split排除val。新實驗的CDF必须fit在train侧，不能讓val參與建參考分布。模拟飽和无法還原原始丢失資訊，色表反查僅估相對index，非攝氏溫度。
5. 遠拍「可再拿+0.18/+0.14」與文字「+0.30」是可達性／目標預算推估，非已測Public增益，不能併成點預測。

## 避免重做／過期建議

- probe1～3已於10/09提交，不能再說等待probe1／probe2首次上傳。
- 中文與多語BERTScore、折外代表句與v2 JSON已完成；v2於10/11平台T=0、hotspot=0。不是「文字模型未下載、現在可以開始」；新文字可視化可利用現有矩陣，不需重算同一批基線。
- WindowsGPU小量pilot已啟動；先定位，後續再接Claude的前處理／候選特徵，不在這輪中途改參數混淆對照。

## 接續工作

當定位pilot有結果後，將同一組凍結自動框交給「現有內縮M0」與「Claude完整框局部亮點／整片亮度」雙特徵對照；train-only建CDF與門檻、保留場景看FP／FN、區分灰階／模擬偽色。不先定(c)必然適用所有實際偽色test。本文只做session對齊與靜態審查，無新增實驗、訓練或上傳。
