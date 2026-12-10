// Final report deck (academic-pptx-skill): node build_deck.js -> 太陽能板瑕疵偵測_期末報告.pptx
// Numbers come from progress.md; cells still being reproduced are marked 待補.
const pptxgen = require("pptxgenjs");
const path = require("path");

const IMG = (f) => path.join(__dirname, "img", f);
const C = { navy: "1F4E79", accent: "2E75B6", body: "2D2D2D", muted: "777777", rule: "CCCCCC",
            light: "F4F6F8", red: "C00000", dim: "C9CED3", dimText: "AEB4BA", dark: "14283C" };
const F = "Microsoft JhengHei";
const W = 13.333, M = 0.5;

const pres = new pptxgen();
pres.layout = "LAYOUT_WIDE";
pres.title = "從空拍影像找出故障太陽能板";
let page = 0;

function base(title) {
  const s = pres.addSlide();
  s.background = { color: "FFFFFF" };
  page += 1;
  if (title) s.addText(title, { x: M, y: 0.32, w: W - 2 * M, h: 0.7, fontFace: F, fontSize: 26, bold: true,
                                color: C.navy, margin: 0, valign: "middle" });
  s.addText(String(page), { x: W - M - 0.6, y: 7.02, w: 0.6, h: 0.3, fontFace: F, fontSize: 12,
                            color: C.muted, align: "right", margin: 0 });
  return s;
}
function cite(s, text) {
  s.addText(text, { x: M, y: 7.02, w: W - 2 * M - 0.8, h: 0.3, fontFace: F, fontSize: 12, color: C.muted, margin: 0 });
}
function bullets(s, items, o) {
  s.addText(items.map((t, i) => ({ text: t, options: { bullet: { indent: 16 }, breakLine: i < items.length - 1,
    paraSpaceAfter: (o && o.paraSpaceAfter) || 6 } })), Object.assign({ fontFace: F, fontSize: 17, color: C.body, valign: "top", margin: 0 }, o));
}
function label(s, text, x, y, w, color) {
  s.addText(text, { x, y, w, h: 0.4, fontFace: F, fontSize: 18, bold: true, color: color || C.accent, margin: 0 });
}
function box(s, x, y, w, h, lines, o = {}) {
  const dim = o.dim;
  s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x, y, w, h, rectRadius: 0.06,
    fill: { color: o.fill || (dim ? "FFFFFF" : "FFFFFF") }, line: { color: dim ? C.dim : (o.line || C.navy), width: 1.25 } });
  s.addText(lines.map((t, i) => ({ text: t, options: { breakLine: i < lines.length - 1,
      fontSize: i === 0 ? (o.size || 16) : (o.size2 || 13), bold: i === 0,
      color: dim ? C.dimText : (i === 0 ? C.body : C.muted) } })),
    { x, y, w, h, fontFace: F, align: "center", valign: "middle", margin: 2 });
}
function arrow(s, x1, y1, x2, y2, dim) {
  s.addShape(pres.shapes.LINE, { x: Math.min(x1, x2), y: Math.min(y1, y2), w: Math.abs(x2 - x1), h: Math.abs(y2 - y1) || 0.001,
    flipV: y2 < y1, line: { color: dim ? C.dim : C.muted, width: 1.5, endArrowType: "triangle" } });
}

// Architecture band: identical geometry on the overview slide and the four focus slides.
const MOD = [
  { x: 2.45, y: 1.7, w: 2.3, h: 0.8, t: ["模組一　面板框", "YOLOv8-seg"] },
  { x: 5.25, y: 1.22, w: 2.6, h: 0.72, t: ["模組二　熱點（IR）", "C-RADIO 全參數微調"] },
  { x: 5.25, y: 2.26, w: 2.6, h: 0.72, t: ["模組三　裂痕（EO）", "C-RADIO 全參數微調"] },
  { x: 8.35, y: 1.7, w: 2.3, h: 0.8, t: ["模組四　成因句", "每類一句"] },
];
function archBand(s, focus) {
  const d = (i) => focus !== undefined && focus !== i;
  const anyFocus = focus !== undefined;
  box(s, 0.5, 1.7, 1.55, 0.8, ["EO／IR 空拍", "成對影像"], { dim: anyFocus });
  MOD.forEach((m, i) => box(s, m.x, m.y, m.w, m.h, m.t, { dim: d(i) }));
  box(s, 11.05, 1.7, 1.78, 0.8, ["上傳檔", "框＋類別＋成因"], { dim: anyFocus });
  arrow(s, 2.05, 2.1, 2.45, 2.1, anyFocus);
  arrow(s, 4.75, 2.1, 5.25, 1.58, anyFocus && focus !== 1);
  arrow(s, 4.75, 2.1, 5.25, 2.62, anyFocus && focus !== 2);
  arrow(s, 7.85, 1.58, 8.35, 2.1, anyFocus && focus !== 1);
  arrow(s, 7.85, 2.62, 8.35, 2.1, anyFocus && focus !== 2);
  arrow(s, 10.65, 2.1, 11.05, 2.1, anyFocus);
  if (anyFocus) {
    const m = MOD[focus];
    s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x: m.x - 0.09, y: m.y - 0.09, w: m.w + 0.18, h: m.h + 0.18, rectRadius: 0.08,
      fill: { type: "none" }, line: { color: C.red, width: 3 } });
  }
}
function modSlide(title, focus, ok, no, img, cap, notes, src, fs) {
  const s = base(title);
  archBand(s, focus);
  label(s, "有效", M, 3.3, 4.2, C.accent);
  bullets(s, ok, { x: M, y: 3.75, w: img ? 4.2 : 6.0, h: 3.1, fontSize: fs || 17 });
  const nx = img ? 4.95 : 6.88;
  label(s, "無效", nx, 3.3, 4.0, C.muted);
  bullets(s, no, { x: nx, y: 3.75, w: img ? 4.0 : 5.95, h: 3.1, fontSize: fs || 17 });
  if (img) {
    s.addImage({ path: IMG(img.f), x: 9.25, y: 3.35, w: 3.58, h: 3.58 / img.r });
    s.addText(cap, { x: 9.25, y: 3.45 + 3.58 / img.r, w: 3.58, h: 1.2, fontFace: F, fontSize: 14, color: C.muted,
                     margin: 0, valign: "top" });
  }
  if (src) cite(s, src);
  s.addNotes(notes);
  return s;
}

// ===== 6-minute version (TA rubric: Intro / Related work / Method / Experiments), image-first =====
const EDA = (f) => path.join(__dirname, "..", "..", "eda", "figures", f);
function cap(s, text, x, y, w) {
  s.addText(text, { x, y, w, h: 0.35, fontFace: F, fontSize: 14, color: C.muted, margin: 0, valign: "top" });
}
function tag(s, text, x, y) {
  s.addText(text, { x, y, w: 2.2, h: 0.32, fontFace: F, fontSize: 12, bold: true, color: "FFFFFF",
    fill: { color: C.accent }, align: "center", valign: "middle", margin: 0 });
}
const CHART_TXT = { fontFace: F, catAxisLabelFontFace: F, valAxisLabelFontFace: F, dataLabelFontFace: F,
  catAxisLabelFontSize: 14, valAxisLabelFontSize: 12, dataLabelFontSize: 14, valAxisMinVal: 0, valAxisMaxVal: 1,
  showValue: true, dataLabelFormatCode: "0.000", valGridLine: { color: "E5E5E5", size: 0.5 }, showLegend: false };

// 1 Cover
{
  const s = pres.addSlide(); page += 1;
  s.background = { color: C.dark };
  s.addText("深度學習期末專題 · AI CUP 2026 太陽能板瑕疵與成因競賽", { x: 0.8, y: 1.6, w: 11.5, h: 0.45, fontFace: F,
    fontSize: 18, color: "9FB4C7", margin: 0 });
  s.addText("從空拍影像找出故障太陽能板", { x: 0.8, y: 2.2, w: 11.5, h: 1.0, fontFace: F, fontSize: 40, bold: true,
    color: "FFFFFF", margin: 0 });
  s.addText("潘振軒　112306034", { x: 0.8, y: 3.6, w: 6, h: 0.45, fontFace: F, fontSize: 20, color: "FFFFFF", margin: 0 });
  s.addText("Private 0.8045　第 101 / 368 名　·　Public 0.8312　·　Baseline 0.6523", { x: 0.8, y: 4.2, w: 11.5, h: 0.45,
    fontFace: F, fontSize: 18, color: "9FB4C7", margin: 0 });
  s.addNotes("（約 15 秒）我做的是 AI CUP 太陽能板瑕疵競賽，最後 Private 0.8045，368 隊第 101 名，高於 baseline 0.6523。");
}

// 2 Introduction
{
  const s = base("任務：同一片陣列的可見光與紅外線空拍，框出每塊板並標出故障板");
  tag(s, "Introduction", W - M - 2.2, 1.05);
  s.addImage({ path: EDA("12_train_0001_explained.png"), x: M, y: 1.5, w: 12.33, h: 12.33 * 720 / 2267 });
  s.addText([
    { text: "為什麼重要：", options: { bold: true, color: C.navy } },
    { text: "故障板會降低發電量、熱點還可能持續過熱；空拍影像量大，靠人工逐張檢查太慢。", options: { breakLine: true } },
    { text: "評分：", options: { bold: true, color: C.navy } },
    { text: "0.7 × 框的 F1（tightness-aware IoU）＋ 0.3 × 成因句 BERTScore" }],
    { x: M, y: 5.6, w: 12.33, h: 1.2, fontFace: F, fontSize: 18, color: C.body, margin: 0, valign: "top", paraSpaceAfter: 6 });
  s.addNotes("（約 40 秒）左邊可見光判裂痕，右邊紅外線判熱點。綠框是面板，紅框是故障板。瑕疵框就是整塊面板的框，所以任務本質是：先框出每塊板，再逐塊分類，最後配一句成因。");
}

// 3 Early findings (EDA)
{
  const s = base("一開始的發現：測試集有 200 張偽色熱像，訓練集一張都沒有");
  tag(s, "Introduction", W - M - 2.2, 1.05);
  s.addImage({ path: EDA("08_ir_pseudocolor_shift.png"), x: M, y: 1.5, w: 7.6, h: 7.6 * 1034 / 2083 });
  s.addImage({ path: EDA("10_nn_similarity_gap.png"), x: 8.35, y: 1.6, w: 4.48, h: 4.48 * 595 / 1938 });
  cap(s, "訓練集內部幾乎都是連拍近重複，測試集離訓練集遠 → 隨機切驗證會高估，改用官方拍攝組別切 4 折", 8.35, 3.15, 4.48);
  s.addText("最大的困難是分布轉移，不是模型大小", { x: 8.35, y: 4.6, w: 4.48, h: 1.2, fontFace: F, fontSize: 20, bold: true,
    color: C.red, margin: 0, valign: "top" });
  s.addNotes("（約 35 秒）開賽第一週先做資料分析。左圖：訓練集紅外線全是灰階，測試集有 200 張換了色表的偽色熱像。右圖：訓練集影像彼此幾乎一模一樣，測試集跟訓練集差很多，所以驗證一定要依拍攝組別切。這兩點決定了後面所有設計。");
}

// 4 Related work
{
  const s = base("前人做法：先框面板再分類；異常偵測與 VLM 是另外兩條路");
  tag(s, "Related work", W - M - 2.2, 1.05);
  const rows = [
    ["面板偵測＋逐片分類（cascade）", "Corley et al., CVPRW 2025", "採用：模組一框板、模組二三分類", C.accent],
    ["只學正常板子的異常偵測", "PatchCore 2022、Dinomaly CVPR 2025", "復現比較：抓到污漬反光，不採用", C.muted],
    ["弱標註多實例學習", "Attention MIL, ICML 2018", "復現比較：熱點常整塊發熱，切小反而稀釋", C.muted],
    ["視覺語言模型零樣本", "Qwen2.5-VL 2025", "復現比較：不用訓練但排序差", C.muted],
    ["可見光＋紅外線融合", "Pinho et al., IEEE Access 2025", "復現比較：最難一折較好，平均較低", C.muted],
  ];
  rows.forEach(([a, b, c, col], i) => {
    const y = 1.6 + i * 1.05;
    s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x: M, y, w: 12.33, h: 0.88, rectRadius: 0.06,
      fill: { color: i === 0 ? "EAF2FA" : C.light }, line: { color: i === 0 ? C.accent : C.rule, width: 1 } });
    s.addText(a, { x: M + 0.2, y, w: 4.6, h: 0.88, fontFace: F, fontSize: 18, bold: true, color: C.body, valign: "middle", margin: 0 });
    s.addText(b, { x: 5.2, y, w: 3.6, h: 0.88, fontFace: F, fontSize: 14, color: C.muted, valign: "middle", margin: 0 });
    s.addText(c, { x: 8.8, y, w: 3.9, h: 0.88, fontFace: F, fontSize: 16, bold: i === 0, color: col, valign: "middle", margin: 0 });
  });
  s.addNotes("（約 40 秒）前人主要三條路。cascade 先框面板再判斷，最符合這題「瑕疵框等於面板框」的特性，我採用它。其他四種方法我都在同一套 4 折上復現，結果在後面實驗頁比較。");
}

// 5 Method
{
  const s = base("方法：四個模組，每一步都針對一開始發現的問題");
  tag(s, "Method", W - M - 2.2, 1.05);
  archBand(s);
  const ph = 2.2;
  s.addImage({ path: IMG("pseudo.jpg"), x: M, y: 3.35, w: ph * 808 / 353, h: ph });
  cap(s, "① 偽色先還原成灰階再框板：面板分數 0.668 → 0.867", M, 3.4 + ph, ph * 808 / 353);
  const x2 = M + ph * 808 / 353 + 0.25;
  s.addImage({ path: IMG("contrast.jpg"), x: x2, y: 3.35, w: ph * 1280 / 746, h: ph });
  cap(s, "② 每塊板自己拉對比：熱點中景 0.09 → 0.74", x2, 3.4 + ph, ph * 1280 / 746);
  s.addText([
    { text: "③ C-RADIO 全參數微調", options: { bold: true, breakLine: true } },
    { text: "比只訓最後一層、LoRA 都好", options: { breakLine: true } },
    { text: " ", options: { breakLine: true } },
    { text: "④ 3 個種子機率 ≥ 0.5", options: { bold: true, breakLine: true } },
    { text: "取代固定比例，裂痕 4 折 0.902", options: { breakLine: true } },
    { text: " ", options: { breakLine: true } },
    { text: "⑤ 每類一句固定成因句", options: { bold: true, breakLine: true } },
    { text: "文字分數 1.0" }],
    { x: 9.85, y: 3.35, w: 3.0, h: 3.3, fontFace: F, fontSize: 15, color: C.body, margin: 0, valign: "top" });
  s.addNotes("（約 50 秒）針對偽色，先把偽色圖還原成灰階再框板；針對熱點不明顯，每塊板依自己的亮度拉對比，中景熱點從幾乎抓不到變成 0.74。分類器用 NVIDIA C-RADIO 全參數微調，3 個種子平均後以 0.5 為門檻。成因句每類一句固定句，文字分數拿滿。");
}

// 6 Experimental setup
{
  const s = base("實驗設定：依官方拍攝組別切 4 折，所有方法用同一套折比較");
  tag(s, "Experiments", W - M - 2.2, 1.05);
  const cols = [
    ["資料", "訓練 1,046 對 EO／IR\n測試 696 對（200 張偽色）\n外部：PVF-10、HF 熱像"],
    ["驗證", "官方拍攝組別 → 4 折\n同一組不跨訓練與驗證\n每類 F1 取平均"],
    ["指標", "0.7 × F1_TIoU\n＋ 0.3 × BERTScore F1\nBaseline 0.6523"],
  ];
  cols.forEach(([h, t], i) => {
    const x = M + i * 4.18;
    s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x, y: 1.6, w: 3.97, h: 2.6, rectRadius: 0.06, fill: { color: C.light },
      line: { color: C.rule, width: 1 } });
    s.addText(h, { x: x + 0.25, y: 1.75, w: 3.5, h: 0.5, fontFace: F, fontSize: 20, bold: true, color: C.navy, margin: 0 });
    s.addText(t, { x: x + 0.25, y: 2.3, w: 3.5, h: 1.8, fontFace: F, fontSize: 17, color: C.body, margin: 0, valign: "top" });
  });
  s.addImage({ path: EDA("09_embedding_umap.png"), x: M, y: 4.4, w: 2.5 * 2579 / 899, h: 2.5 });
  cap(s, "影像特徵地圖（DINOv2 embedding）：測試集有一整群訓練集沒有的場景（偽色場地），隨機切驗證看不到這種落差", M + 2.5 * 2579 / 899 + 0.3, 4.6, 12.83 - (M + 2.5 * 2579 / 899 + 0.3));
  s.addNotes("（約 30 秒）驗證用官方拍攝組別切 4 折，避免連拍近重複造成高估。復現的四種方法都用同一套折，而且分數取它們各自最佳門檻，對它們有利；我的方法用實際部署的 0.5。");
}

// 7 Results: comparison with reproduced methods
{
  const s = base("結果：同一套 4 折上，我的方法高於復現的四種前人方法");
  tag(s, "Experiments", W - M - 2.2, 1.05);
  s.addChart(pres.charts.BAR, [{ name: "裂痕 F1", labels: ["PatchCore", "我的方法"], values: [0.177, 0.902] }],
    Object.assign({ x: M, y: 1.5, w: 4.6, h: 5.2, barDir: "col", chartColors: [C.accent],
      title: "裂痕（4 折 F1）", showTitle: true, titleFontFace: F, titleFontSize: 18 }, CHART_TXT));
  s.addChart(pres.charts.BAR, [{ name: "熱點 F1", labels: ["VLM 零樣本", "Attention MIL", "EO＋IR 融合", "我的方法"],
    values: [0.167, 0.530, 0.771, 0.814] }],
    Object.assign({ x: 5.4, y: 1.5, w: 7.43, h: 5.2, barDir: "col", chartColors: [C.accent], title: "熱點（4 折 F1）", showTitle: true,
      titleFontFace: F, titleFontSize: 18 }, CHART_TXT));
  s.addNotes("（約 40 秒）裂痕：PatchCore 只學正常板子，抓到的多是污漬、反光，0.177；我的方法 0.902。熱點：VLM 不用訓練但排不出順序，0.167；MIL 0.530；可見光加紅外線融合 0.771，在最難的一折比我好，但平均較低；我的方法 0.814。");
}

// 8 Results: latest progress (leaderboard)
{
  const s = base("最新進度：Public 從 0.631 到 0.831，Private 0.8045（101 / 368）");
  tag(s, "Experiments", W - M - 2.2, 1.05);
  s.addChart(pres.charts.LINE, [
    { name: "Public", labels: ["11/10", "11/29", "12/04 最終"], values: [0.6312, 0.7645, 0.8312] },
    { name: "Baseline", labels: ["11/10", "11/29", "12/04 最終"], values: [0.6523, 0.6523, 0.6523] }],
    Object.assign({}, CHART_TXT, { x: M, y: 1.5, w: 6.6, h: 5.2, chartColors: [C.accent, "AEB4BA"], lineSize: 3,
      lineDataSymbolSize: 9, valAxisMinVal: 0.5, valAxisMaxVal: 0.9, showLegend: true, legendPos: "b", legendFontFace: F,
      legendFontSize: 14, title: "Public 分數歷程", showTitle: true, titleFontFace: F, titleFontSize: 18 }));
  s.addChart(pres.charts.BAR, [{ name: "最終版各類 F1", labels: ["面板", "裂痕", "熱點"], values: [0.903, 0.834, 0.539] }],
    Object.assign({}, CHART_TXT, { x: 7.4, y: 1.5, w: 5.43, h: 5.2, barDir: "col", chartColors: [C.accent], title: "最終版各類（Public）",
      showTitle: true, titleFontFace: F, titleFontSize: 18 }));
  s.addNotes("（約 35 秒）左邊是 Public 分數歷程：11/10 還低於 baseline，加入偽色還原、拉對比、全參數微調後到 0.7645，最後換成 3 種子 0.5 門檻到 0.8312。Private 0.8045，第 101 名。右邊拆成三類：面板 0.903、裂痕 0.834，熱點只有 0.539 是主要瓶頸。");
}

// 9 Interpretation
{
  const s = base("解讀：熱點驗證 0.814、測試只有 0.539，問題出在偽色分布");
  tag(s, "Experiments", W - M - 2.2, 1.05);
  s.addChart(pres.charts.BAR, [{ name: "熱點 F1", labels: ["4 折驗證", "Public 測試"], values: [0.814, 0.539] }],
    Object.assign({}, CHART_TXT, { x: M, y: 1.5, w: 4.2, h: 4.0, barDir: "col", chartColors: [C.accent] }));
  s.addImage({ path: EDA("19_pseudocolor_zoom.png"), x: 4.95, y: 1.7, w: 7.88, h: 7.88 * 573 / 3107 });
  s.addText([
    { text: "測試的 1,012 個熱點中 910 個在偽色圖，4 折量不到", options: { bullet: true, breakLine: true } },
    { text: "外部資料、換 DINOv3 骨幹：4 折沒有超過現行方法，不採用", options: { bullet: true, breakLine: true } },
    { text: "同配方重訓，測試裂痕可差 0.12 → 交件附 12/01 權重重現", options: { bullet: true, breakLine: true } },
    { text: "下一步：讓模型直接看偽色（跨色表一致性訓練）", options: { bullet: true, bold: true, color: C.navy } }],
    { x: 4.95, y: 3.45, w: 7.88, h: 3.3, fontFace: F, fontSize: 17, color: C.body, margin: 0, valign: "top", paraSpaceAfter: 8 });
  s.addNotes("（約 35 秒）熱點 4 折 0.814，測試只有 0.539。原因是測試熱點九成在偽色圖，訓練集沒有偽色，還原只是近似。外部資料和換更大骨幹在 4 折上都沒有贏。另外 GPU 訓練非決定性，同配方重訓裂痕可差 0.12，所以交件附原權重。下一步是直接讓模型學跨色表不變的特徵。謝謝。");
}

pres.writeFile({ fileName: path.join(__dirname, "太陽能板瑕疵偵測_期末報告_6分鐘.pptx") }).then((f) => console.log("wrote", f));
