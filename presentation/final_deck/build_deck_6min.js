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

// ===== 6-minute version (TA rubric: Introduction / Related work / Method / Experiments), image-first =====
const EDA = (f) => path.join(__dirname, "..", "..", "eda", "figures", f);
const B = 20; // body floor (academic-pptx: >= 20pt)
function txt(s, runs, o) {
  s.addText(runs, Object.assign({ fontFace: F, fontSize: B, color: C.body, margin: 0, valign: "top", paraSpaceAfter: 8 }, o));
}
function srcLine(s, t) { cite(s, t); }
// Section strip: grey out, never hide (pptx skill, Section navigation)
const SECT = ["Introduction", "Related work", "Method", "Experiments"];
function strip(s, cur) {
  SECT.forEach((n, i) => s.addText(n, { x: M + i * 1.75, y: 0.06, w: 1.7, h: 0.26, fontFace: F, fontSize: 12,
    bold: i === cur, color: i === cur ? C.navy : C.dim, margin: 0 }));
}
function img(s, f, x, y, w, ratio) { s.addImage({ path: f, x, y, w, h: w / ratio }); return y + w / ratio; }

// 1 Cover
{
  const s = pres.addSlide(); page += 1;
  s.background = { color: C.dark };
  s.addText("深度學習期末專題 · AI CUP 2026 太陽能板瑕疵與成因競賽", { x: 0.8, y: 1.6, w: 11.5, h: 0.45, fontFace: F,
    fontSize: 18, color: "9FB4C7", margin: 0 });
  s.addText("從空拍影像找出故障太陽能板", { x: 0.8, y: 2.2, w: 11.5, h: 1.0, fontFace: F, fontSize: 40, bold: true,
    color: "FFFFFF", margin: 0 });
  s.addText("潘振軒　112306034", { x: 0.8, y: 3.6, w: 6, h: 0.45, fontFace: F, fontSize: 20, color: "FFFFFF", margin: 0 });
  s.addText("Private 0.8045（第 101 / 368 名）　·　Public 0.8312　·　Baseline 0.6523", { x: 0.8, y: 4.2, w: 11.5, h: 0.45,
    fontFace: F, fontSize: 20, color: "9FB4C7", margin: 0 });
  s.addNotes("（10 秒）AI CUP 太陽能板瑕疵競賽，最後 Private 0.8045，368 隊第 101 名。");
}

// 2 Task
{
  const s = base("每張空拍要框出所有面板，再標出裂痕板與熱點板");
  strip(s, 0);
  img(s, EDA("12_train_0001_explained.png"), M, 1.45, 12.33, 2267 / 720);
  txt(s, [{ text: "故障板拖低發電，人工逐張看太慢，也沒辦法直接快速肉眼判斷。", options: { breakLine: true } },
          { text: "評分＝0.7 × 框的 F1（框越貼越高）＋ 0.3 × 成因句相似度（BERTScore）", options: { color: C.muted } }],
      { x: M, y: 5.6, w: 12.33, h: 1.2 });
  s.addNotes("（35 秒）左邊可見光判裂痕，右邊紅外線判熱點。綠框是面板，紅框是故障板。瑕疵框就是整塊面板的框，所以本質是：框出每塊板、逐塊分類、配一句成因。");
}

// 3 First version on limited data
{
  const s = base("只用比賽提供的 1,046 對影像，初版 Public 做到 0.7645");
  strip(s, 0);
  img(s, EDA("06_train_samples.png"), M, 1.3, 5.6 * 1543 / 2024, 1543 / 2024);
  const x = M + 5.6 * 1543 / 2024 + 0.6;
  s.addText("0.7645", { x, y: 1.9, w: 7, h: 1.3, fontFace: F, fontSize: 72, bold: true, color: C.red, margin: 0 });
  txt(s, [{ text: "初版 Public（11/29），高於 Baseline 0.6523", options: { breakLine: true } },
          { text: " ", options: { breakLine: true } },
          { text: "訓練資料只有 1,046 對 EO／IR，瑕疵極少：", options: { breakLine: true } },
          { text: "裂痕 352 片、熱點 444 片，對上近 3 萬片正常板", options: { color: C.muted } }],
      { x, y: 3.3, w: 12.83 - x, h: 3 });
  s.addNotes("（30 秒）左邊是訓練集樣本。資料量有限、瑕疵非常少，初版只用比賽資料就做到 0.7645。接下來看前人怎麼做，以及我怎麼往上推。");
}

// 4 Related work: paper figures with one-line contrast
{
  const s = base("");
  strip(s, 1);
  const cells = [
    { f: "paper_corley_top.png", r: 1719 / 395, t: "Corley 2025：先框面板再判瑕疵", c: "採用：同樣先框板，但我把瑕疵當逐片分類", hi: true },
    { f: "paper_patchcore.png", r: 1681 / 431, t: "PatchCore 2022：只記正常小塊特徵", c: "比較：不需瑕疵標註，但會抓到污漬反光" },
    { f: "paper_dinomaly_main.png", r: 2440 / 1219, t: "Dinomaly 2025：重建正常特徵找異常", c: "比較：只學正常板，自監督方向（結果見實驗頁）" },
    { f: "paper_qwen.png", r: 1563 / 1047, t: "Qwen2.5-VL 2025：直接問視覺語言模型", c: "比較：不用訓練，但排不出誰最像熱點" },
  ];
  cells.forEach((c, i) => {
    const x = M + (i % 2) * 6.27, y = 0.55 + Math.floor(i / 2) * 3.2, w = 5.95, ih = 2.4;
    const iw = Math.min(w, ih * c.r), ihh = iw / c.r;
    s.addImage({ path: IMG(c.f), x: x + (w - iw) / 2, y: y + (ih - ihh) / 2, w: iw, h: ihh });
    if (c.hi) s.addShape(pres.shapes.RECTANGLE, { x: x - 0.05, y: y - 0.05, w: w + 0.1, h: ih + 0.1, fill: { type: "none" }, line: { color: C.red, width: 2.5 } });
    s.addText([{ text: c.t, options: { bold: true, breakLine: true } }, { text: c.c, options: { color: c.hi ? C.red : C.muted } }],
      { x, y: y + ih + 0.06, w, h: 0.62, fontFace: F, fontSize: 15, color: C.body, margin: 0, valign: "top" });
  });
  srcLine(s, "圖：Corley et al. (2025) Fig. 5；Roth et al. (2022) Fig. 2；Guo et al. (2025) Fig. 2；Bai et al. (2025) Fig. 1");
  s.addNotes("（45 秒）Corley 的流程先偵測面板再找瑕疵，我採用這個架構。另外三種：PatchCore、Dinomaly 只學正常板，Qwen2.5-VL 直接問大模型；還有 Attention MIL 和可見光加紅外線融合。這五種我都在同一套驗證上復現，結果在實驗頁。");
}

// 5 Method overview: my architecture, red frame = part borrowed from Corley
{
  const s = base("架構沿用 Corley 的先框後判，模組化作調整");
  strip(s, 2);
  archBand(s);
  s.addShape(pres.shapes.RECTANGLE, { x: 2.3, y: 1.08, w: 5.7, h: 2.05, fill: { type: "none" }, line: { color: C.red, width: 3, dashType: "dash" } });
  s.addText("借用 Corley 2025：先框面板，再判斷", { x: 2.3, y: 3.2, w: 5.7, h: 0.35, fontFace: F, fontSize: 16, color: C.red, bold: true, margin: 0 });
  img(s, IMG("paper_corley_top.png"), M, 3.75, 9.3, 1719 / 395);
  txt(s, [{ text: "差別", options: { bold: true, color: C.navy, breakLine: true } },
          { text: "他們找瑕疵小框；比賽的瑕疵框就是整片面板，所以我改成逐片分類", options: { breakLine: true } }],
      { x: 10.1, y: 3.75, w: 2.73, h: 3 });
  srcLine(s, "下圖：Corley et al. (2025) Fig. 5");
  s.addNotes("（35 秒）紅色虛線是借用 Corley 的部分：先框出面板，再判斷每塊有沒有問題。差別在於他們偵測瑕疵小框，而比賽的瑕疵框就是整片面板，所以我把第二步改成逐片分類。接下來四頁依序看每個模組。");
}

// 6-9 Focus slides: identical band, red frame moves module by module
function focus(title, i, f, r, lines, note, srcT) {
  const s = base(title);
  strip(s, 2);
  archBand(s, i);
  if (f) {
    const h = 3.7, w = Math.min(8.8, h * r);
    s.addImage({ path: IMG(f), x: M, y: 3.25, w, h: w / r });
    txt(s, lines, { x: M + w + 0.4, y: 3.4, w: 12.83 - (M + w + 0.4), h: 3.4 });
  } else txt(s, lines, { x: M, y: 3.4, w: 12.33, h: 3.4, fontSize: 24 });
  if (srcT) srcLine(s, srcT);
  s.addNotes(note);
}
focus("模組一：偽色圖先還原成灰階再框，面板分數 0.668 → 0.867", 0, "rebox.jpg", 900 / 383,
  [{ text: "測試集有 200 張偽色熱像，訓練集沒有", options: { breakLine: true } },
   { text: " ", options: { breakLine: true } },
   { text: "左：直接框　右：還原後重框", options: { color: C.muted } }],
  "（25 秒）測試集有 200 張換了色表的偽色熱像，訓練集一張都沒有。直接框會漏，先還原成灰階再框，面板分數從 0.668 回到 0.867。", "YOLOv8-seg：Ultralytics (2023)");
focus("模組二：每塊板依自己亮度拉對比，熱點中景 0.09 → 0.74", 1, "contrast.jpg", 1280 / 746,
  [{ text: "C-RADIOv4-H（NVIDIA 視覺基礎模型，6.53 億參數）全參數微調", options: { breakLine: true } },
   { text: " ", options: { breakLine: true } },
   { text: "3 個種子平均，4 折 0.814", options: { bold: true, color: C.red } }],
  "（25 秒）紅框是熱點答案。熱點是板內局部亮點，拉對比後中景的亮條紋就看得到。分類器用 C-RADIO 全參數微調，3 個種子平均。", "C-RADIOv4-H：NVIDIA (2026)，653M 參數");
focus("模組三：全參數微調讓裂痕進步最多，3 種子 4 折 0.902", 2, "farsim.jpg", 608 / 380,
  [{ text: "只訓最後一層：裂痕 0", options: { breakLine: true } },
   { text: "全參數微調：Public 0.475 → 0.588", options: { breakLine: true } },
   { text: "3 種子機率 ≥ 0.5：Public 0.834", options: { bold: true, color: C.red, breakLine: true } },
   { text: " ", options: { breakLine: true } },
   { text: "圖：左近景原圖，右縮小模擬遠景（Public 掉分，未採用）", options: { color: C.muted } }],
  "（25 秒）裂痕只出現在近景。全參數微調是裂痕單步進步最多的改動；最後用 3 個種子機率 ≥ 0.5 取代固定比例，Public 裂痕到 0.834。右圖是模擬遠景的嘗試，Public 反而掉分，所以沒採用。");
focus("模組四：每類一句固定成因句，文字分數維持 1.0", 3, null, 1,
  [{ text: "熱點：研判為模組內部隱裂或電性異常，使局部電阻上升而產生異常發熱。", options: { breakLine: true } },
   { text: "裂痕：該模組板破損，裂縫波及內部導電結構。", options: { breakLine: true } },
   { text: " ", options: { breakLine: true } },
   { text: "依拍攝距離換句子反而掉到 0.396", options: { color: C.muted } }],
  "（15 秒）成因句是範本改寫，選與所有答案平均最像的一句，文字分數拿滿。", "BERTScore：Zhang et al. (2020)");

// 10 Results: one combined chart, accent only on my method
{
  const s = base("同一套 4 折上，我的方法高於四種復現的前人方法");
  strip(s, 3);
  const labels = ["裂痕｜PatchCore", "裂痕｜我的方法", "熱點｜Qwen2.5-VL", "熱點｜Attention MIL", "熱點｜EO＋IR 融合", "熱點｜我的方法"];
  s.addChart(pres.charts.BAR, [
    { name: "前人", labels, values: [0.177, 0, 0.167, 0.530, 0.771, 0] },
    { name: "我的方法", labels, values: [0, 0.902, 0, 0, 0, 0.814] }],
    { x: M, y: 1.45, w: 8.6, h: 5.4, barDir: "bar", barGrouping: "stacked", chartColors: ["C9CED3", C.red],
      showValue: true, dataLabelPosition: "inEnd", dataLabelFormatCode: "0.000;;;", dataLabelFontSize: 16, dataLabelFontFace: F,
      dataLabelColor: "FFFFFF", catAxisLabelFontFace: F, catAxisLabelFontSize: 16, valAxisMinVal: 0, valAxisMaxVal: 1,
      valAxisHidden: true, valGridLine: { style: "none" }, catAxisOrientation: "maxMin", showLegend: false });
  txt(s, [{ text: "設定", options: { bold: true, color: C.navy, breakLine: true } },
          { text: "官方拍攝組別切 4 折，同組不跨訓練與驗證", options: { breakLine: true } },
          { text: "指標：各類 F1", options: { breakLine: true } },
          { text: " ", options: { breakLine: true } },
          { text: "前人方法取各自最佳門檻（對它們有利），我的方法用部署的 0.5", options: { color: C.muted } }],
      { x: 9.4, y: 1.6, w: 3.43, h: 5 });
  srcLine(s, "Roth 2022；Bai 2025；Ilse 2018；融合參考 Pinho 2025");
  s.addNotes("（45 秒）驗證依官方拍攝組別切 4 折，因為訓練集多是連拍，隨機切會高估。所有方法在同一套折上比。裂痕：PatchCore 0.177，我 0.902。熱點：VLM 0.167、MIL 0.530、融合 0.771，我 0.814。前人方法取它們自己最好的門檻，對它們有利。");
}


// 11 Dinomaly (teacher's self-supervised suggestion)
{
  const s = base("Dinomaly 只學正常板：裂痕 AP 0.715，縮到遠景大小降到 0.17");
  strip(s, 3);
  img(s, IMG("dino.jpg"), M, 1.4, 8.0, 1000 / 483);
  txt(s, [{ text: "回應老師「自監督、學正常的東西」", options: { bold: true, color: C.navy, breakLine: true } },
          { text: "作者原版程式，官方 4 折", options: { breakLine: true } },
          { text: "裂痕 AP 0.715", options: { bold: true, color: C.red, breakLine: true } },
          { text: "對照：正常樣板最近鄰 0.210", options: { breakLine: true } },
          { text: "短邊 85 px：0.50；42 px：0.17", options: { breakLine: true } },
          { text: " ", options: { breakLine: true } },
          { text: "單一種子；用正常板定門檻漏抓多，未用於比賽", options: { color: C.muted } }],
      { x: 8.8, y: 1.5, w: 4.03, h: 5.3, fontSize: 18 });
  srcLine(s, "Guo et al. (2025) Dinomaly, CVPR；AP＝排序能力，與前頁 F1 不同指標");
  s.addNotes("（35 秒）彭老師建議試自監督、只學正常的東西。我用 Dinomaly 作者原版程式，只拿正常面板訓練，在官方 4 折上裂痕 AP 0.715，正常樣板最近鄰對照只有 0.210。左圖是把面板縮小到遠景大小後 AP 的變化：85 px 掉到 0.50，42 px 只剩 0.17，代表遠景裂痕本身就幾乎看不到。限制是單一種子，而且用正常板定門檻時漏抓很多，所以沒有用在比賽。");
}

// 11 Interpretation + short history
{
  const s = base("熱點驗證 0.814、測試只有 0.539，推測主要落在訓練集沒有的偽色圖");
  strip(s, 3);
  img(s, EDA("19_pseudocolor_zoom.png"), M, 1.45, 12.33, 3107 / 573);
  s.addText([{ text: "0.814", options: { color: C.navy } }, { text: "  →  ", options: { color: C.muted } }, { text: "0.539", options: { color: C.red } }],
    { x: M, y: 4.0, w: 6.2, h: 1.0, fontFace: F, fontSize: 54, bold: true, margin: 0 });
  txt(s, [{ text: "4 折驗證 → Public 測試（熱點）", options: { breakLine: true, color: C.muted } },
          { text: "測試 1,012 個熱點中 910 個在偽色圖" }],
      { x: M, y: 5.05, w: 6.2, h: 1.8 });
  s.addChart(pres.charts.LINE, [{ name: "Public", labels: ["11/10", "11/29", "12/04"], values: [0.6312, 0.7645, 0.8312] }],
    { x: 7.2, y: 4.0, w: 5.63, h: 2.85, chartColors: [C.navy], lineSize: 3, lineDataSymbolSize: 8, showValue: true,
      dataLabelFormatCode: "0.000", dataLabelFontSize: 14, dataLabelFontFace: F, dataLabelPosition: "t", catAxisLabelFontFace: F,
      catAxisLabelFontSize: 14, valAxisMinVal: 0.55, valAxisMaxVal: 0.9, valAxisHidden: true, valGridLine: { style: "none" },
      showLegend: false, showTitle: true, title: "Public 歷程（Private 0.8045）", titleFontFace: F, titleFontSize: 14 });
  srcLine(s, "跨色表一致性：arXiv 2512.06504 (2025)");
  s.addNotes("（40 秒）上圖是同一塊偽色區域的四種還原方式，還原只是近似。熱點 4 折 0.814，測試只有 0.539，測試熱點九成在偽色圖，4 折量不到，這是推測、沒有直接驗證。右下是分數歷程，最後 Public 0.8312、Private 0.8045。下一步是讓模型直接學跨色表不變的特徵。謝謝。");
}

// 12 References (not presented)
{
  const s = base("References");
  txt(s, [
    "Bai, S. et al. (2025). Qwen2.5-VL Technical Report. arXiv:2502.13923.",
    "Corley, I. et al. (2025). Aerial Infrared Health Monitoring of Solar Photovoltaic Farms at Scale. CVPR Workshops (PBVS). arXiv:2503.02128.",
    "Guo, J. et al. (2025). Dinomaly: The Less Is More Philosophy in Multi-Class Unsupervised Anomaly Detection. CVPR.",
    "Ilse, M., Tomczak, J., Welling, M. (2018). Attention-based Deep Multiple Instance Learning. ICML.",
    "Pinho et al. (2025). RGB and thermal early fusion for PV defect detection (YOLOv11 / RT-DETR). IEEE Access.",
    "Roth, K. et al. (2022). Towards Total Recall in Industrial Anomaly Detection. CVPR.",
    "Zhang, T. et al. (2020). BERTScore: Evaluating Text Generation with BERT. ICLR.",
    "arXiv:2512.06504 (2025). Palette-invariant thermal embedding with gated RGB fusion, PVF-10.",
    "NVIDIA (2026). C-RADIOv4. · Ultralytics (2023). YOLOv8."].map((t, i, a) => ({ text: t, options: { breakLine: i < a.length - 1 } })),
    { x: M, y: 1.3, w: 12.33, h: 5.6, fontSize: 15, paraSpaceAfter: 6 });
}

pres.writeFile({ fileName: path.join(__dirname, "太陽能板瑕疵偵測_期末報告_6分鐘.pptx") }).then((f) => console.log("wrote", f));
