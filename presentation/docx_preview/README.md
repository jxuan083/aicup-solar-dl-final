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
