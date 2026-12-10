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
function cap(s, t, x, y, w) { s.addText(t, { x, y, w, h: 0.35, fontFace: F, fontSize: 14, color: C.muted, margin: 0, valign: "top" }); }
// Section strip: grey out, never hide (pptx skill, Section navigation)
const SECT = ["Introduction", "Related work", "Method", "Experiments"];
function strip(s, cur) {
  SECT.forEach((n, i) => s.addText(n, { x: M + i * 1.75, y: 0.06, w: 1.7, h: 0.26, fontFace: F, fontSize: 12,
    bold: i === cur, color: i === cur ? C.navy : C.dim, margin: 0 }));
}
function img(s, f, x, y, w, ratio) { s.addImage({ path: f, x, y, w, h: w / ratio }); return y + w / ratio; }

// 1 Cover. COVER=A photo pair right / B full-bleed photo; THEME picks the colour scheme.
const THEMES = {
  black: { bg: "0B0B0C", title: "FFFFFF", sub: "A6A6A6", stat: "FFFFFF", accent: "E0453A" },
  white: { bg: "FFFFFF", title: "1A1A1A", sub: "6B6B6B", stat: "1A1A1A", accent: "C00000" },
  charcoal: { bg: "2B2F33", title: "FFFFFF", sub: "B9BEC3", stat: "FFFFFF", accent: "F2A541" },
  navy: { bg: C.dark, title: "FFFFFF", sub: "9FB4C7", stat: "FFFFFF", accent: "FFFFFF" },
};
{
  const s = pres.addSlide(); page += 1;
  const mode = process.env.COVER || "T", T = THEMES[process.env.THEME || "white"];
  s.background = { color: T.bg };
  if (mode === "A") {
    s.addImage({ path: IMG("eo_panels.jpg"), x: 6.9, y: 0, w: 6.43, h: 3.75, sizing: { type: "cover", w: 6.43, h: 3.75 } });
    s.addImage({ path: IMG("ir_panels.jpg"), x: 6.9, y: 3.75, w: 6.43, h: 3.75, sizing: { type: "cover", w: 6.43, h: 3.75 } });
    s.addText("可見光 EO", { x: 7.1, y: 3.3, w: 3, h: 0.35, fontFace: F, fontSize: 14, color: "FFFFFF", bold: true, margin: 0 });
    s.addText("紅外線 IR", { x: 7.1, y: 7.05, w: 3, h: 0.35, fontFace: F, fontSize: 14, color: "FFFFFF", bold: true, margin: 0 });
  } else if (mode === "B") {
    s.addImage({ path: IMG("eo_panels.jpg"), x: 0, y: 0, w: W, h: 7.5, sizing: { type: "cover", w: W, h: 7.5 } });
    s.addShape(pres.shapes.RECTANGLE, { x: 0, y: 0, w: W, h: 7.5, fill: { color: T.bg, transparency: 22 }, line: { type: "none" } });
  }
  if (mode === "T") {
    s.addText("深度學習期末專題 · AI CUP 2026 太陽能板瑕疵與成因競賽", { x: 0.9, y: 1.6, w: 11.5, h: 0.45, fontFace: F, fontSize: 20, color: T.sub, margin: 0 });
    s.addText("從空拍影像找出故障太陽能板", { x: 0.9, y: 2.2, w: 11.5, h: 1.1, fontFace: F, fontSize: 48, bold: true, color: T.title, margin: 0 });
    s.addText([{ text: "Private ", options: { color: T.sub } }, { text: "0.8045", options: { color: T.accent } }], { x: 0.9, y: 3.75, w: 11.5, h: 0.9, fontFace: F, fontSize: 44, bold: true, margin: 0 });
    s.addText("第 101 / 368 名　·　Public 0.8312　·　Baseline 0.6523", { x: 0.9, y: 4.7, w: 11.5, h: 0.45, fontFace: F, fontSize: 20, color: T.sub, margin: 0 });
    s.addText("潘振軒　112306034", { x: 0.9, y: 5.7, w: 11.5, h: 0.45, fontFace: F, fontSize: 20, color: T.title, margin: 0 });
    s.addNotes("（10 秒）AI CUP 太陽能板瑕疵競賽，最後 Private 0.8045，368 隊第 101 名。");
  } else {
  const tw = mode === "A" ? 5.9 : 11.5, ty = mode === "A" ? 1.7 : 3.4;
  s.addText("深度學習期末專題 · AI CUP 2026", { x: 0.7, y: ty, w: tw, h: 0.4, fontFace: F, fontSize: 18, color: T.sub, margin: 0 });
  s.addText(mode === "A" ? "從空拍影像\n找出故障太陽能板" : "從空拍影像找出故障太陽能板", { x: 0.7, y: ty + 0.5, w: tw, h: mode === "A" ? 1.7 : 0.9, fontFace: F, fontSize: 40, bold: true, color: T.title, margin: 0, valign: "top" });
  const y2 = ty + (mode === "A" ? 2.4 : 1.6);
  s.addText([{ text: "Private ", options: { color: T.sub } }, { text: "0.8045", options: { color: T.accent } }], { x: 0.7, y: y2, w: tw, h: 0.75, fontFace: F, fontSize: 36, bold: true, margin: 0 });
  s.addText(mode === "A" ? "第 101 / 368 名\nPublic 0.8312　·　Baseline 0.6523" : "第 101 / 368 名　·　Public 0.8312　·　Baseline 0.6523", { x: 0.7, y: y2 + 0.75, w: tw, h: mode === "A" ? 0.75 : 0.4, fontFace: F, fontSize: 18, color: T.sub, margin: 0 });
  s.addText("潘振軒　112306034", { x: 0.7, y: y2 + 1.75, w: tw, h: 0.4, fontFace: F, fontSize: 18, color: T.title, margin: 0 });
  s.addNotes("（10 秒）AI CUP 太陽能板瑕疵競賽，最後 Private 0.8045，368 隊第 101 名。");
  }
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
  txt(s, [{ text: "Public 最高紀錄，高於 Baseline 0.6523", options: { breakLine: true } },
          { text: " ", options: { breakLine: true } },
          { text: "訓練資料只有 1,046 對 EO／IR，瑕疵極少：", options: { breakLine: true } },
          { text: "裂痕 352 片、熱點 444 片，對上近 3 萬片正常板", options: { color: C.muted } }],
      { x, y: 3.3, w: 12.83 - x, h: 3 });
  s.addNotes("（30 秒）左邊是訓練集樣本。資料量有限、瑕疵非常少，初版只用比賽資料就做到 0.7645。接下來看前人怎麼做，以及我怎麼往上推。");
}

// 4a/4b Related work: paper figures large, two papers per slide
function paperRow(s, f, r, x, y, w, h, t, c, hi) {
  const iw = Math.min(w, h * r), ih = iw / r;
  s.addImage({ path: IMG(f), x: x + (w - iw) / 2, y: y + (h - ih) / 2, w: iw, h: ih });
  if (hi) s.addShape(pres.shapes.RECTANGLE, { x: x + (w - iw) / 2 - 0.06, y: y + (h - ih) / 2 - 0.06, w: iw + 0.12, h: ih + 0.12,
    fill: { type: "none" }, line: { color: C.red, width: 2.5 } });
  return y + (h + ih) / 2;
}
{
  const s = base("前人一：Corley 先框再判（採用），PatchCore 只學正常（比較）");
  strip(s, 1);
  let y = paperRow(s, "paper_corley_top.png", 1719 / 395, M, 1.2, 12.33, 2.35, "", "", true);
  txt(s, [{ text: "Corley 2025　", options: { bold: true } }, { text: "採用：同樣先框板；他們找瑕疵小框，我改成逐片分類", options: { color: C.red } }], { x: M, y: y + 0.08, w: 12.33, h: 0.4 });
  y = paperRow(s, "paper_patchcore.png", 1681 / 431, M, 4.2, 12.33, 2.2, "", "", false);
  txt(s, [{ text: "PatchCore 2022　", options: { bold: true } }, { text: "比較：不需瑕疵標註，但污漬、反光也算異常", options: { color: C.muted } }], { x: M, y: y + 0.08, w: 12.33, h: 0.4 });
  srcLine(s, "圖：Corley et al. (2025) Fig. 5；Roth et al. (2022) Fig. 2");
  s.addNotes("（25 秒）Corley 的太陽能電廠巡檢流程先偵測面板再找瑕疵，我採用這個先框後判的架構。PatchCore 只記住正常影像小塊的特徵，離正常越遠越可疑，不需要瑕疵標註。");
}
{
  const s = base("前人二：Dinomaly 重建正常特徵、Qwen2.5-VL 直接問模型（皆為比較）");
  strip(s, 1);
  let y = paperRow(s, "paper_dinomaly_main.png", 2440 / 1219, M, 1.3, 6.6, 4.4, "", "", false);
  txt(s, [{ text: "Dinomaly 2025　", options: { bold: true, breakLine: true } }, { text: "只學正常板的自監督做法，用 Transformer 重建正常特徵，重建不出來的地方算異常", options: { color: C.muted } }], { x: M, y: 5.85, w: 6.6, h: 1.05, fontSize: 16 });
  paperRow(s, "paper_qwen.png", 1563 / 1047, 7.35, 1.3, 5.48, 4.4, "", "", false);
  txt(s, [{ text: "Qwen2.5-VL 2025　", options: { bold: true, breakLine: true } }, { text: "不用訓練直接問，但排不出誰最像熱點", options: { color: C.muted } }], { x: 7.35, y: 5.85, w: 5.48, h: 1.05, fontSize: 16 });
  srcLine(s, "圖：Guo et al. (2025) Fig. 2；Bai et al. (2025) Fig. 1；另復現 Attention MIL (Ilse 2018)、EO＋IR 融合 (Pinho 2025)");
  s.addNotes("（25 秒）Dinomaly 只用正常影像訓練，重建正常特徵，重建不出來的地方就是異常。Qwen2.5-VL 是視覺語言模型，直接問它這塊板有沒有熱點。另外還復現了 Attention MIL 和可見光加紅外線融合，結果都在實驗頁。");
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
// Module 1: box accuracy (4-fold) + pseudo-colour restore, one slide
{
  const s = base("模組一：重訓、去重複、邊緣夾擠、偽色還原，面板框一步步變準");
  strip(s, 2);
  archBand(s, 0);
  const L = ["原模型", "每折重訓", "＋去重複", "＋邊緣夾擠"];
  s.addChart(pres.charts.BAR, [
    { name: "可見光 EO", labels: L, values: [0.894, 0.872, 0.874, 0.887] },
    { name: "紅外線 IR", labels: L, values: [0.876, 0.894, 0.895, 0.922] }],
    { x: M, y: 3.1, w: 6.2, h: 3.8, barDir: "col", barGapWidthPct: 55, chartColors: ["C9CED3", C.red], showValue: true,
      dataLabelPosition: "outEnd", dataLabelFormatCode: "0.000", dataLabelFontSize: 12, dataLabelFontFace: F,
      catAxisLabelFontFace: F, catAxisLabelFontSize: 14, valAxisMinVal: 0.8, valAxisMaxVal: 0.95, valAxisHidden: true,
      valGridLine: { style: "none" }, showLegend: true, legendPos: "t", legendFontFace: F, legendFontSize: 13,
      showTitle: true, title: "面板框 F1（4 折）", titleFontFace: F, titleFontSize: 14 });
  img(s, IMG("rebox.jpg"), 6.95, 3.2, 5.88, 900 / 383);
  txt(s, [{ text: "偽色圖先還原成灰階再框：0.668 → 0.867", options: { bold: true, breakLine: true } },
          { text: "遠景再用 1408＋1600 兩種解析度取平均", options: { color: C.muted, breakLine: true } },
          { text: "邊緣夾擠：框外黑底、框內亮度邊緣，兩側夾住", options: { color: C.muted } }],
      { x: 6.95, y: 3.3 + 5.88 * 383 / 900, w: 5.88, h: 1.3, fontSize: 16 });
  srcLine(s, "左：4 折平均；右圖左直接框、右還原後重框；YOLOv8-seg：Ultralytics (2023)");
  s.addNotes("（35 秒）瑕疵框就是面板框，所以框準是所有分數的基礎。YOLOv8 每折用比賽資料重訓，紅外線 0.876 到 0.894；刪掉重疊框；做邊緣夾擠：我發現影像在標註框外全是純黑，所以框邊沿面板亮度邊緣往外推、碰到黑底就停，兩邊夾住，紅外線到 0.922。可見光重訓略降，夾擠後拉回 0.887。右邊是測試集偽色熱像：直接框會漏，先還原成灰階再框，面板分數 0.668 回到 0.867。遠景再用兩種高解析度推論取平均。");
}

// Module 2a: three shooting distances (user's design)
{
  const s = base("模組二：熱點依拍攝距離分三層，每層的樣子與成因都不同");
  strip(s, 2);
  archBand(s, 1);
  const rows = [["", "熱點樣子", "訓練集主要成因"], ["近景", "亮塊", "模組板破裂 194/222"], ["中景", "亮條紋", "二極體或電池串 30/31"], ["遠景", "暗格子", "隱裂或電性異常 190/191"]];
  s.addTable(rows.map((r, i) => r.map((c, j) => ({ text: c, options: { bold: i === 0 || j === 0, color: i === 0 ? C.muted : C.body,
      fill: { color: i === 0 ? "FFFFFF" : (i % 2 ? C.light : "FFFFFF") } } }))),
    { x: M, y: 3.4, w: 12.33, colW: [2.0, 3.5, 6.83], fontFace: F, fontSize: 22, rowH: 0.72, border: { type: "none" }, margin: 0.08 });
  s.addNotes("（25 秒）熱點不是同一種東西。訓練集裡近景熱點是亮塊，多半是模組板破裂；中景是亮條紋，多半是二極體或電池串；遠景反而是暗格子，多是隱裂或電性異常。拍攝距離用模組一框到的面板數就能判斷。");
}
// Module 2b: per-image contrast stretch, evaluated per distance
{
  const s = base("模組二：每張圖依自己亮度拉對比，中景熱點 0.090 → 0.744");
  strip(s, 2);
  archBand(s, 1);
  s.addChart(pres.charts.BAR, [
    { name: "原圖", labels: ["近景", "中景", "遠景"], values: [0.920, 0.090, 0.514] },
    { name: "拉對比", labels: ["近景", "中景", "遠景"], values: [0.948, 0.744, 0.505] }],
    { x: M, y: 3.2, w: 5.6, h: 3.7, barDir: "col", barGapWidthPct: 60, chartColors: ["C9CED3", C.red], showValue: true,
      dataLabelPosition: "outEnd", dataLabelFormatCode: "0.000", dataLabelFontSize: 14, dataLabelFontFace: F,
      catAxisLabelFontFace: F, catAxisLabelFontSize: 16, valAxisMinVal: 0, valAxisMaxVal: 1.1, valAxisHidden: true,
      valGridLine: { style: "none" }, showLegend: true, legendPos: "t", legendFontFace: F, legendFontSize: 14 });
  img(s, IMG("contrast.jpg"), 6.6, 3.2, 5.9, 1280 / 746);
  cap(s, "紅框＝熱點答案；左原圖、右拉對比", 6.6, 6.68, 6.23);
  srcLine(s, "4 折各距離 F1；分類器 C-RADIOv4-H（6.53 億參數，NVIDIA 2026）全參數微調");
  s.addNotes("（30 秒）我的想法是每張圖依自己的亮度範圍拉對比，偽色圖先還原。分距離看：近景本來就好，0.920 到 0.948；中景從 0.090 跳到 0.744，因為中景亮條紋在原圖對比太低，模型抓得到位置但分數被壓得很低；遠景持平。分類器是 C-RADIOv4-H 全參數微調，3 個種子平均後 4 折 0.814。");
}
// 11 Interpretation + short history
{
  const s = base("熱點驗證 0.814、測試只有 0.539，推測主要落在訓練集沒有的偽色圖");
  strip(s, 2);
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

focus("模組三：全參數微調讓裂痕進步最多，3 種子 4 折 0.902", 2, "farsim.jpg", 608 / 380,
  [{ text: "只訓最後一層：裂痕 0", options: { breakLine: true } },
   { text: "全參數微調：Public 0.475 → 0.588", options: { breakLine: true } },
   { text: "3 種子機率 ≥ 0.5：Public 0.834", options: { bold: true, color: C.red, breakLine: true } },
   { text: " ", options: { breakLine: true } },
   { text: "圖：左近景原圖，右縮小模擬遠景（Public 掉分，未採用）", options: { color: C.muted, breakLine: true } },
   { text: " ", options: { breakLine: true } },
   { text: "遠景裂痕訓練集沒有標註 → 改試 Dinomaly 只學正常板（見下頁）", options: { bold: true, color: C.navy } }],
  "（25 秒）裂痕只出現在近景。全參數微調是裂痕單步進步最多的改動；最後用 3 個種子機率 ≥ 0.5 取代固定比例，Public 裂痕到 0.834。右圖是模擬遠景的嘗試，Public 反而掉分，所以沒採用。遠景裂痕在訓練集完全沒有標註，監督式學不到，這就是我後面試 Dinomaly、只用正常板訓練的原因。");
// Dinomaly, following the crack module (why: far-range cracks have no labels)
{
  const s = base("Dinomaly 實驗設計：只用正常板訓練，重建不回來的地方就是異常");
  strip(s, 2);
  const iw = 7.2, ih = iw * 1219 / 2440, x0 = M, y0 = 1.3;
  s.addImage({ path: IMG("paper_dinomaly_main.png"), x: x0, y: y0, w: iw, h: ih });
  const mk = [["1", 0.40, 0.06], ["2", 0.92, 0.47], ["3", 0.40, 0.80], ["4", 0.13, 0.62]];
  mk.forEach(([n, fx, fy]) => s.addText(n, { x: x0 + fx * iw - 0.18, y: y0 + fy * ih - 0.18, w: 0.36, h: 0.36, shape: pres.shapes.OVAL,
    fill: { color: C.red }, color: "FFFFFF", bold: true, fontFace: F, fontSize: 14, align: "center", valign: "middle", margin: 0 }));
  txt(s, [{ text: "① 凍結的 DINOv2 切小塊、抽特徵", options: { breakLine: true } },
          { text: "② 故意加雜訊，不讓模型直接複製", options: { breakLine: true } },
          { text: "③ Transformer 只用正常板訓練，重建特徵", options: { breakLine: true } },
          { text: "④ 原始 vs 重建的距離＝異常圖" }],
      { x: 8.0, y: 1.4, w: 4.83, h: 3.5, fontSize: 20, paraSpaceAfter: 14 });
  txt(s, [{ text: "實驗資料", options: { bold: true, color: C.navy, breakLine: true } },
          { text: "切分：官方 12 個連拍組 → 4 折（不看瑕疵標籤）", options: { breakLine: true } },
          { text: "訓練：訓練折 80% 場景的正常面板（裂痕不參與訓練）", options: { breakLine: true } },
          { text: "Threshold：另 20% 場景的正常面板，取異常分數第 99 百分位", options: { breakLine: true } },
          { text: "驗證：留出折的全部面板，共 352 片裂痕、29,553 片正常板", options: {} }],
      { x: M, y: y0 + ih + 0.2, w: 12.33, h: 1.9, fontSize: 17, paraSpaceAfter: 4 });
  srcLine(s, "圖：Guo et al. (2025) Dinomaly, CVPR, Fig. 2（紅色編號為本報告加註）");
  s.addNotes("（40 秒）Dinomaly 不生圖片，它重建的是特徵。第一步用凍結的 DINOv2 把面板切小塊抽特徵；第二步故意加雜訊，避免模型直接把輸入複製回去；第三步用 Transformer、只拿正常板訓練，學會把特徵還原成正常的樣子；第四步比較原始和重建特徵，重建不回來的地方就是異常。我做的事：用作者原版程式，只餵比賽的正常面板，官方 4 折訓練 16 個模型；threshold 用正常板分數的第 99 百分位；另外做一個對照組，只把重建換成直接拿最像的正常訓練板比。");
}
{
  const s = base("Dinomaly 結果：裂痕排名集中在前面，但實際設定 threshold 失敗");
  strip(s, 2);
  txt(s, [{ text: "原本想解決：遠景裂痕沒有標註，監督式學不到 → 改成只學正常板，看能否把裂痕當異常抓出來", options: { color: C.navy } }],
      { x: M, y: 1.08, w: 12.33, h: 0.35, fontSize: 16 });
  img(s, IMG("dino_case.png"), M, 1.55, 4.3, 816 / 888);
  txt(s, [{ text: "依可疑度把全部面板排名", options: { bold: true, breakLine: true } },
          { text: "裂痕排越前面越好（AP）", options: { color: C.muted } }],
      { x: 6.1, y: 1.55, w: 6.73, h: 0.8 });
  s.addText([{ text: "0.715", options: { color: C.red } }, { text: "  vs  對照 ", options: { color: C.muted, fontSize: 24 } }, { text: "0.210", options: { color: C.muted } }],
    { x: 6.1, y: 2.4, w: 6.73, h: 0.9, fontFace: F, fontSize: 44, bold: true, margin: 0 });
  const rows = [["驗證折", "裂痕", "面板", "AP", "抓到", "誤報"],
    ["0", "310", "2,368", "0.841", "10", "0"], ["1", "34", "2,371", "0.388", "0", "13"],
    ["2", "0", "20,201", "—", "0", "584"], ["3", "8", "4,965", "0.916", "8", "3"],
    ["合計", "352", "29,905", "0.715", "18", "600"]];
  s.addTable(rows.map((r, i) => r.map((c, j) => ({ text: c, options: { bold: i === 0 || i === 5,
      color: (i === 3 && j === 5) || (i === 5 && j === 4) ? C.red : (i === 0 ? C.muted : C.body), align: j === 0 ? "left" : "right",
      fill: { color: i === 5 ? C.light : "FFFFFF" } } }))),
    { x: 6.1, y: 3.5, w: 6.73, colW: [1.25, 0.95, 1.25, 1.1, 1.0, 1.18], fontFace: F, fontSize: 16, rowH: 0.4,
      border: { type: "solid", pt: 0.5, color: "E2E5E8" }, margin: 0.05 });
  txt(s, [{ text: "Threshold＝正常板分數第 99 百分位；600 片誤報有 584 片來自沒有裂痕的第 2 折", options: { bold: true, color: C.navy } }],
      { x: 6.1, y: 6.05, w: 6.73, h: 0.8, fontSize: 16 });
  cap(s, "左上輸入、右上 Dinomaly 異常圖、左下對照組異常圖、右下對照選中的正常板", M, 6.3, 5.4);
  srcLine(s, "4 折、單一種子；AP 只計有裂痕的 3 折；共 352 片裂痕、29,553 片正常板");
  s.addNotes("（35 秒）回顧一下目的：遠景裂痕沒有標註，監督式學不到，所以想試只學正常板、把裂痕當異常抓出來。左邊是一塊裂痕板：右上是 Dinomaly 的異常圖，紅色區域比較集中；左下對照組的紅色散得比較開。依可疑度把所有面板排名，Dinomaly 的裂痕大多集中在前面，AP 0.715，對照只有 0.210。但實際要設 threshold 時失敗了：沒有裂痕標註，只能用正常板定線、只讓 1% 正常板超過，結果 352 片裂痕只有 18 片超過，還有 600 片誤報；而且誤報幾乎都來自第 2 折，那一折沒有裂痕、卻有兩萬多片面板。抓到的 18 片裡，第 3 折 8 片全中，第 0 折 310 片只抓到 10 片。大多數裂痕沒有比最可疑的正常板更可疑，所以比賽沒有採用。");
}
{
  const s = base("縮到遠景大小，Dinomaly 裂痕 AP 從 0.715 掉到 0.17");
  strip(s, 2);
  img(s, IMG("dino.jpg"), M, 1.35, 8.2, 1000 / 483);
  txt(s, [{ text: "把近景裂痕板縮小模擬遠景", options: { breakLine: true } },
          { text: "原圖　0.715", options: { breakLine: true } },
          { text: "短邊 85 px　0.50", options: { breakLine: true } },
          { text: "短邊 42 px　0.17", options: { bold: true, color: C.red, breakLine: true } },
          { text: " ", options: { breakLine: true } },
          { text: "拿掉雜訊瓶頸（消融）：0.643", options: { color: C.muted } }],
      { x: 9.0, y: 1.5, w: 3.83, h: 5.3, fontSize: 20 });
  srcLine(s, "縮小為模擬退化，沒有像素級裂痕答案；單一種子");
  s.addNotes("（25 秒）最後回到遠景：我把近景裂痕板縮小到遠景的大小。短邊 85 像素時 AP 掉到 0.50，42 像素只剩 0.17。代表在遠景解析度下，裂痕這種細線本身就幾乎看不見，問題不只是沒有標註。拿掉 Dinomaly 的雜訊瓶頸 AP 降到 0.643，作者的設計在這裡也有效。");
}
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

pres.writeFile({ fileName: process.env.OUT || path.join(__dirname, "太陽能板瑕疵偵測_期末報告_6分鐘.pptx") }).then((f) => console.log("wrote", f));
