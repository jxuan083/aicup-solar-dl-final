# 期末報告圖文稿

2026-11-30，依使用者要求先提供可編輯 Word 圖文內容，再製作簡報。

- 12 頁、18 個編號圖組，包含背景案例、正常對照、實際異常圖、解析度與消融結果。
- 所有研究數字限於已完成 fold 0、seed 1、500 steps 的兩臂初測。
- 圖片來源與實驗限制保留在 Word 圖說及文末；模型熱圖沒有像素 GT。
- `build_preview.py` 使用 python-docx 重建內容，只對既有作者圖做排版裁切。
- 已以 bundled LibreOffice 渲染，逐頁檢查 12 頁 PNG；QA 圖與 PDF 不列為交付品。
- macOS headless QA 需明確設定 FONTCONFIG_FILE，包含系統中文字型目錄，避免繁體中文遺失。

雲端原續跑因缺少 colorama 失敗；已修正 job.sh，並重新提交
solar-dinomaly-1130-r2（一張 H100，TTL 6h），仍不計入本文已完成結果。

## 2026-12-01 完整實驗版

新增 `太陽能板裂痕研究_期末報告完整版.docx`：20頁、28個圖組，已逐頁檢查最新渲染，修正表格跨頁孤段。
包含四折、兩臂、兩種預算、三解析度的48組完整核算結果，以及作者架構圖與checkpoint重算的診斷案例。
初測保留作歷史紀錄，14頁起為完整四折結果。單一seed；沒有監督式baseline與像素GT，不宣稱競賽提升。
本輪來源數字 `artifacts/experiments/dinomaly-1201/study_report.json`，完整回收明細在 `outputs/dinomaly-1201/`。

## 2026-12-17 LaTeX 版（正式交件）
正式書面報告改為 `report_latex/main.pdf`（雙欄 4 頁，tectonic 編譯）。依 agent 審核補 Method 公式與超參數、AUROC、雜訊消融結論改為「未支持」、初測縮為一句。TA 回覆：單欄 10–20 頁或雙欄約 5 頁、上限 15 頁。docx 版保留不再維護。
