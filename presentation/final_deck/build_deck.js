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

// 1 Cover
{
  const s = pres.addSlide(); page += 1;
  s.background = { color: C.dark };
  s.addText("深度學習期末專題 · AI CUP 2026 太陽能板瑕疵與成因競賽", { x: 0.8, y: 1.6, w: 11.5, h: 0.45, fontFace: F,
    fontSize: 18, color: "9FB4C7", margin: 0 });
  s.addText("從空拍影像找出故障太陽能板", { x: 0.8, y: 2.2, w: 11.5, h: 1.0, fontFace: F, fontSize: 40, bold: true,
    color: "FFFFFF", margin: 0 });
  s.addText("面板框、熱點、裂痕與成因句的模組化流程", { x: 0.8, y: 3.25, w: 11.5, h: 0.6, fontFace: F, fontSize: 22,
    color: "D5DEE7", margin: 0 });
  s.addText("潘振軒　112306034", { x: 0.8, y: 4.6, w: 6, h: 0.45, fontFace: F, fontSize: 20, color: "FFFFFF", margin: 0 });
  s.addText("最終上傳 0.8312，截止時第 134 名　·　Private 正式名次：12/09 公布", { x: 0.8, y: 5.15, w: 11, h: 0.45, fontFace: F,
    fontSize: 18, color: "9FB4C7", margin: 0 });
  s.addNotes("這個專題是參加 AI CUP 2026 太陽能板瑕疵與成因競賽的完整過程。Private 排名 12/04 截止後補。");
}

// 2 Data
{
  const s = base("每筆資料是同一片陣列的可見光（EO）與紅外線（IR）空拍");
  s.addImage({ path: IMG("eo_panels.jpg"), x: M, y: 1.2, w: 5.69, h: 3.2 });
  s.addImage({ path: IMG("ir_panels.jpg"), x: 6.4, y: 1.2, w: 4.0, h: 3.2 });
  s.addText([{ text: "EO 可見光", options: { bold: true, color: C.body, breakLine: true } },
             { text: "框出每塊面板，判斷裂痕", options: { breakLine: true } },
             { text: " ", options: { breakLine: true } },
             { text: "IR 紅外線", options: { bold: true, color: C.body, breakLine: true } },
             { text: "框出每塊面板，判斷熱點", options: { breakLine: true } },
             { text: " ", options: { breakLine: true } },
             { text: "綠框＝官方面板答案（任意四邊形）" }],
    { x: 10.65, y: 1.2, w: 2.18, h: 3.2, fontFace: F, fontSize: 15, color: C.muted, valign: "top", margin: 0 });
  s.addImage({ path: IMG("eo_crop.jpg"), x: M, y: 4.65, w: 1.5, h: 1.5 * 900 / 623 });
  s.addImage({ path: IMG("ir_crop.jpg"), x: 2.2, y: 4.65, w: 1.5 * 635 / 900 * (900 / 635), h: 1.5 * 900 / 635 });
  s.addText("裂痕", { x: M, y: 6.85, w: 1.5, h: 0.25, fontFace: F, fontSize: 13, color: C.muted, align: "center", margin: 0 });
  s.addText("熱點", { x: 2.2, y: 6.85, w: 1.5, h: 0.25, fontFace: F, fontSize: 13, color: C.muted, align: "center", margin: 0 });
  s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x: 4.05, y: 4.65, w: 8.78, h: 2.17, rectRadius: 0.06, fill: { color: C.light },
    line: { color: C.rule, width: 1 } });
  s.addText([
    { text: "成因句（text）", options: { bold: true, color: C.navy, breakLine: true } },
    { text: "熱點：推測旁路二極體發生異常，導致該區電池串被迫旁通而發熱。", options: { breakLine: true } },
    { text: "裂痕：表層結構出現破裂，模組完整性受損。", options: { breakLine: true } },
    { text: "評分＝0.7 × 框的 F1（面板、熱點、裂痕平均）＋ 0.3 × 成因句 F1（BERTScore）", options: { color: C.muted } }],
    { x: 4.3, y: 4.75, w: 8.4, h: 2.0, fontFace: F, fontSize: 17, color: C.body, valign: "middle", margin: 0,
      paraSpaceAfter: 6 });
  s.addNotes("同一場景兩種相機。任務：框出所有面板、標出瑕疵面板、為每個瑕疵寫一句成因。瑕疵框就是某一塊面板的框，所以面板框準，三類分數一起受惠。文字分數只對配對成功的瑕疵框計算。訓練集 IR 全是灰階，測試集有 200 張偽色。");
}

// 3 Architecture overview
{
  const s = base("四個模組依序處理，熱點與裂痕是兩條獨立管線");
  archBand(s);
  const cells = [
    ["模組一　面板框", "YOLOv8 分割模型框出每塊板；偽色圖先還原成灰階，遠景用兩種解析度取平均。"],
    ["模組二　熱點", "紅外線面板裁圖拉對比後，給 C-RADIO 判斷是不是熱點；3 個種子機率平均。"],
    ["模組三　裂痕", "可見光面板裁圖，給 C-RADIO 判斷是不是裂痕；3 個種子機率平均。"],
    ["模組四　成因句", "熱點、裂痕各配一句固定成因句。"],
  ];
  cells.forEach(([h, t], i) => {
    const x = M + (i % 2) * 6.27, y = 3.35 + Math.floor(i / 2) * 1.75;
    s.addText([{ text: h, options: { bold: true, color: C.navy, breakLine: true, fontSize: 18 } }, { text: t }],
      { x, y, w: 5.9, h: 1.5, fontFace: F, fontSize: 17, color: C.body, valign: "top", margin: 0, paraSpaceAfter: 4 });
  });
  s.addNotes("所有參數都用訓練集 4 折（依拍攝組別切分）決定，新的測試集照同一套程式跑。接下來四頁依序看每個模組，紅框標的是現在講的模組。");
}

// 4-7 Module focus slides
modSlide("模組一：偽色圖還原後再框，面板分數從 0.668 回到 0.867", 0,
  ["用比賽資料重訓 YOLO：紅外線 0.757 → 0.890", "刪掉重疊的框：可見光 0.832 → 0.866、紅外線 0.876 → 0.895",
   "沿亮度變化把框邊貼齊：可見光 +0.017、紅外線 +0.029", "偽色圖先還原成灰階再框：0.668 → 0.867",
   "遠景用 1408、1600 兩種解析度取平均：0.926 → 0.936"],
  ["大十倍的 YOLO：只多 0.0006", "另訓模型刪假框：會刪到真的板子", "兩個模型的框合併：框數加倍，−0.29",
   "CLAHE、gamma、紋路強化：框都變差"],
  { f: "rebox.jpg", r: 900 / 383 }, "左：直接在偽色圖上框。右：還原成灰階後重框。Public 面板 0.856 → 0.889。",
  "數字是同一驗證方式下的前後比較。偽色還原是 Public 面板分數最大的一步。", "YOLOv8-seg：Ultralytics (2023)");
modSlide("模組二：大模型全參數微調加上拉對比，熱點 4 折到 0.814", 1,
  ["小 CNN 換成 C-RADIO＋LoRA：Public 熱點 0.131 → 0.317", "改全參數微調：Public 0.374 → 0.434",
   "每張圖依自己的亮度拉對比：4 折 0.513 → 0.572，中景 0.09 → 0.74", "3 個種子機率平均：4 折 0.814",
   "外部資料（PVF-10、HF 弱標註）各加一個模型：0.804 → 0.830、0.831"],
  ["DINOv3 當骨幹：0.570，C-RADIO 0.763", "合成熱點：貼上 0.489 → 0.379；diffusion → 0.218",
   "近景縮小模擬遠景：0.572 → 0.517", "外部資料 InfraredSolarModules：0.750 → 0.656"],
  { f: "contrast.jpg", r: 1280 / 746 }, "紅框是熱點答案。拉對比後，中景的亮條紋和近景熱點一樣明顯。",
  "測試熱點只有 0.539（4 折 0.814）：測試 1,012 個熱點中 910 個在偽色圖，訓練集沒有偽色圖，4 折量不到。彭老師說：「學正常的東西跟還原瑕疵的會有分布不一致的狀況」，熱點就是這個情況。外部資料那一列：HF 弱標註＝只標整張圖有熱點，用不需訓練的亮點規則挑出熱點板。3 種子加 PVF-10 是 0.830，對照組（3 種子加一個普通種子）是 0.804。InfraredSolarModules 樣子和比賽面板不同，最難的那一折崩到 0.07。",
  "C-RADIOv4：NVIDIA (2026)；PVF-10：Wang et al. (2024)；InfraredSolarModules：Millendorf et al. (2020)");
modSlide("模組三：全參數微調讓裂痕進步最多，模擬遠景反而掉分", 2,
  ["改全參數微調：Public 裂痕 0.475 → 0.588（單步進步最多）", "調低學習率：換種子時結果最穩定",
   "3 個種子機率平均（4 折）：裂痕 0.902"],
  ["只訓練最後一層：Public 裂痕 0、總分掉到 0.28", "近景縮小模擬遠景：模擬驗證 0.51 → 0.90，Public 0.588 → 0.482",
   "紋路強化：4 折小幅進步，Public 0.588 → 0.527", "白點規則：0.13，模型 0.957"],
  { f: "farsim.jpg", r: 608 / 380 }, "左：近景原圖。右：縮小再放大模擬遠景，和真正遠景拍到的樣子仍不同。",
  "遠景照片在訓練集完全沒有裂痕答案，模擬資料在本地驗證很好看，但 Public 掉分。", "C-RADIOv4：NVIDIA (2026)");
modSlide("模組四：每類一句固定成因句，文字分數維持 1.0", 3,
  ["熱點、裂痕各一句固定成因句：文字分數 1.0", "只加框、不拿掉已配對的框：文字分數不受影響"],
  ["依拍攝距離換不同成因句：1.0 → 0.396"],
  null, "",
  "文字分數跟著配對成功的瑕疵框算，拿掉一個對的瑕疵框，文字分數也會一起掉。", "BERTScore：Zhang et al. (2020)", 22);

// 8-9 Other papers' full defect detectors, reproduced on the same 4 folds
function flow(s, x, y, w, steps) {
  const n = steps.length, gap = 0.28, bw = (w - gap * (n - 1)) / n;
  steps.forEach((t, i) => {
    const bx = x + i * (bw + gap);
    box(s, bx, y, bw, 1.15, t, { size: 14, size2: 12 });
    if (i < n - 1) arrow(s, bx + bw, y + 0.575, bx + bw + gap, y + 0.575);
  });
}
function paperCol(s, x, name, steps, pts, acc) {
  s.addText(name, { x, y: 1.2, w: 5.95, h: 0.45, fontFace: F, fontSize: 19, bold: true, color: C.navy, margin: 0 });
  flow(s, x, 1.8, 5.95, steps);
  bullets(s, pts, { x, y: 3.3, w: 5.95, h: 1.6, fontSize: 19 });
  s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x, y: 5.15, w: 5.95, h: 1.4, rectRadius: 0.06, fill: { color: C.light },
    line: { color: C.rule, width: 1 } });
  s.addText([{ text: "同一套 4 折的準確度（F1）", options: { bold: true, color: C.navy, breakLine: true, fontSize: 15 } },
             { text: acc }], { x: x + 0.2, y: 5.2, w: 5.55, h: 1.3, fontFace: F, fontSize: 19, color: C.body,
                               valign: "middle", margin: 0 });
}
{
  const s = base("復現兩種異常偵測方法：只學正常板子，抓到的多是非瑕疵的異常");
  paperCol(s, M, "PatchCore（Roth et al., CVPR 2022）",
    [["正常面板", "訓練集"], ["凍結骨幹", "小塊特徵"], ["記憶庫", "coreset"], ["最近鄰距離", "＝異常分數"]],
    ["只記住正常板子的小塊特徵，離正常越遠越可疑", "不需要瑕疵標註", "污漬、反光、陰影也會被當成異常"],
    "裂痕 0.177（取它自己最佳門檻）\n我的方法 0.902");
  paperCol(s, 6.88, "Attention MIL（Ilse et al., ICML 2018）",
    [["面板裁圖", "高解析"], ["切成 2×2", "小塊"], ["共用骨幹", "每塊特徵"], ["注意力加權", "→ 熱點機率"]],
    ["整塊板只有一個標籤，讓模型自己找可疑的小塊", "適合瑕疵只占一小區的情況", "熱點常是整塊板發熱，切小反而稀釋訊號"],
    "熱點 0.530（取它自己最佳門檻）\n我的方法 0.814");
  cite(s, "Roth et al. (2022) Towards Total Recall in Industrial Anomaly Detection；Ilse et al. (2018) Attention-based Deep Multiple Instance Learning");
  s.addNotes("兩個方法都在我們的資料上用同一套 4 折重跑。它們的分數取各自最佳門檻（對它們有利），我的方法用實際部署的 0.5 門檻。架構圖依原論文重畫。");
}
{
  const s = base("復現兩種多模態方法：問大型語言視覺模型、合併可見光與紅外線");
  paperCol(s, M, "VLM 零樣本（Qwen2.5-VL, Bai et al., 2025）",
    [["面板裁圖", "紅外線"], ["提問", "有沒有熱點？"], ["Qwen2.5-VL", "7B，不訓練"], ["P(Yes)", "→ 排序"]],
    ["完全不用訓練，直接問模型", "分得出好壞，但排不出誰最像熱點", "每秒約 12 塊面板"],
    "熱點 0.167（取它自己最佳設定）\n我的方法 0.814");
  paperCol(s, 6.88, "EO＋IR 跨模態融合",
    [["IR 面板", "裁圖"], ["同位置 EO", "裁圖"], ["兩路骨幹", "特徵串接"], ["熱點機率", ""]],
    ["同一塊板的可見光一起判斷熱點", "最難的那一折比我的單一模型好（0.670 對 0.417）", "其他折較低，平均仍輸"],
    "熱點 0.771（取它自己最佳門檻）\n我的方法 0.814");
  cite(s, "Bai et al. (2025) Qwen2.5-VL Technical Report；融合做法參考 Pinho et al. (2025) IEEE Access");
  s.addNotes("同一套 4 折重跑，分數取各自最佳設定。VLM 的 P(Yes) 幾乎都很低，用固定比例排序最好也只有 0.167。跨模態融合在最難的折 2 比較好，值得之後再試。");
}

// 10 Dinomaly
{
  const s = base("Dinomaly 只學正常板子：裂痕 AP 0.715，縮到遠景大小掉到 0.17");
  s.addText("架構（依原論文重畫）", { x: M, y: 1.2, w: 6.4, h: 0.4, fontFace: F, fontSize: 17, bold: true, color: C.navy, margin: 0 });
  flow(s, M, 1.7, 6.4, [["正常面板", ""], ["凍結 DINOv2", "多層特徵"], ["雜訊瓶頸", "dropout"], ["解碼器", "重建特徵"]]);
  s.addText("異常分數＝編碼器特徵與重建特徵的 cosine 距離", { x: M, y: 2.95, w: 6.4, h: 0.35, fontFace: F, fontSize: 15,
    color: C.muted, margin: 0 });
  s.addImage({ path: IMG("dino.jpg"), x: M, y: 3.45, w: 6.4, h: 6.4 * 483 / 1000 });
  label(s, "我做的實驗", 7.3, 1.2, 5.5, C.navy);
  bullets(s, ["用作者原版程式，依官方拍攝組別切 4 折，共 16 個模型",
    "原圖：完整版 AP 0.715；拿掉雜訊瓶頸 0.643（消融）",
    "面板短邊縮到 85 px：0.50；42 px：0.17", "對照：正常樣板最近鄰只有 0.210",
    "用正常板子定門檻時漏抓很多，還不能直接用在比賽"], { x: 7.3, y: 1.75, w: 5.5, h: 5.0, fontSize: 21, paraSpaceAfter: 14 });
  cite(s, "Guo et al. (2025) Dinomaly: The Less Is More Philosophy in Multi-Class Unsupervised Anomaly Detection, CVPR");
  s.addNotes("左下圖是 4 折平均 AP 隨面板解析度下降。遠景面板短邊大約 85 px 以下，解析度本身就讓裂痕看不太到。單一種子，結果只說明排序能力。");
}

// 11 AttributionScanner
{
  const s = base("AttributionScanner 把模型判錯的圖依歸因分群，找出共同原因");
  s.addText("架構（依原論文重畫）", { x: M, y: 1.2, w: 12.3, h: 0.4, fontFace: F, fontSize: 17, bold: true, color: C.navy, margin: 0 });
  flow(s, M, 1.7, 12.33, [["熱點／裂痕", "分類模型"], ["Grad-CAM", "每塊板的歸因圖"], ["歸因特徵", "向量化"],
                          ["分群", "相似的看法一群"], ["每群錯誤率", "找出容易錯的群"]]);
  label(s, "準備怎麼用", M, 3.3, 6.0, C.navy);
  bullets(s, ["對象：熱點、裂痕兩個分類模型的 4 折驗證結果", "問題：判錯的板子是不是集中在偽色、遠景或某種場景",
    "比較：拉對比前後，模型看的位置有沒有改變"], { x: M, y: 3.8, w: 6.0, h: 2.6, fontSize: 18 });
  s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x: 6.88, y: 3.3, w: 5.95, h: 3.4, rectRadius: 0.06, fill: { color: C.light },
    line: { color: C.rule, width: 1, dashType: "dash" } });
  s.addText([{ text: "結果", options: { bold: true, color: C.navy, breakLine: true } },
             { text: "待補：分群結果與各群錯誤率" }], { x: 7.1, y: 3.4, w: 5.5, h: 3.2, fontFace: F, fontSize: 18,
             color: C.muted, valign: "middle", align: "center", margin: 0 });
  cite(s, "Xuan et al. (2025) AttributionScanner, IEEE TVCG；Selvaraju et al. (2017) Grad-CAM, ICCV");
  s.addNotes("這部分還沒有跑，右邊結果區先預留。");
}

pres.writeFile({ fileName: path.join(__dirname, "太陽能板瑕疵偵測_期末報告.pptx") }).then((f) => console.log("wrote", f));
