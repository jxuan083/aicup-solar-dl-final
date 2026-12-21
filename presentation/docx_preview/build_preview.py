"""Build the Word narrative and evidence preview from already generated figures."""
from pathlib import Path
import json
from PIL import Image
from docx import Document
from docx.shared import Inches, Pt, RGBColor
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.enum.text import WD_ALIGN_PARAGRAPH
ROOT = Path(__file__).resolve().parents[2]
OUT = Path(__file__).resolve().parent
AS = OUT / 'assets'
AS.mkdir(exist_ok=True)
FIG = ROOT / 'outputs/figures'
RUN = ROOT / 'outputs/dinomaly-1130/pilot500-official/fold0'
# Layout crops of existing authored figures only; no new processing of competition images.
def excerpt(name, box, out):
    im=Image.open(FIG/name); im.crop(box).save(AS/out)
    return AS/out
ir=Image.open(FIG/'ir_contrast_before_after_2026-11-28.jpg')
print('figure dimensions',ir.size,Image.open(FIG/'crack_fullres_2026-11-28.jpg').size)
excerpt('ir_contrast_before_after_2026-11-28.jpg',(0,0,808,702),'ir_two_cases.png')
excerpt('ir_contrast_before_after_2026-11-28.jpg',(0,702,808,1410),'ir_two_more.png')
for i,(a,b) in enumerate([(0,455),(455,911),(911,1362)]):
    im=Image.open(FIG/'crack_fullres_2026-11-28.jpg')
    excerpt('crack_fullres_2026-11-28.jpg',(0,a,im.width,min(b,im.height)),f'crack_pair_{i}.png')
doc=Document(); s=doc.sections[0]
s.page_width=Inches(8.5); s.page_height=Inches(11)
s.top_margin=s.bottom_margin=Inches(.65); s.left_margin=s.right_margin=Inches(.75)
for name in ['Normal','Title','Subtitle','Heading 1','Heading 2','Caption']:
    st=doc.styles[name]; st.font.name='Arial Unicode MS'; st.font.color.rgb=RGBColor(0,0,0)
    st.element.get_or_add_rPr().rFonts.set(qn('w:eastAsia'),'Arial Unicode MS')
    pp=st.element.find(qn('w:pPr'))
    if pp is not None:
        for border in list(pp.findall(qn('w:pBdr'))): pp.remove(border)
    st.paragraph_format.space_after=Pt(7)
doc.styles['Normal'].font.size=Pt(11)
doc.styles['Normal'].paragraph_format.line_spacing=1.17
doc.styles['Title'].font.size=Pt(23)
doc.styles['Heading 1'].font.size=Pt(18)
doc.styles['Heading 2'].font.size=Pt(14)
doc.styles['Heading 3'].font.size=Pt(12)
for name in ['Heading 3']:
    st=doc.styles[name]; st.font.name='Arial Unicode MS'; st.font.color.rgb=RGBColor(0,0,0)
    st.element.get_or_add_rPr().rFonts.set(qn('w:eastAsia'),'Arial Unicode MS')
doc.styles['Caption'].font.size=Pt(9)
doc.core_properties.author='潘振軒'
doc.core_properties.title='太陽能板裂痕辨識與 Dinomaly 實驗'
footer=s.footer.paragraphs[0]; footer.alignment=WD_ALIGN_PARAGRAPH.RIGHT
r=footer.add_run(); fld=OxmlElement('w:fldSimple'); fld.set(qn('w:instr'),'PAGE'); r._r.append(fld)
def p(text): return doc.add_paragraph(text)
def h(text): doc.add_heading(text,2)
def page(title): h(title)
def chapter(text): doc.add_page_break(); doc.add_heading(text,1)
import re
FIGN=[0]
def numbered(caption):
    if re.match(r'^圖 \d+　',caption):
        FIGN[0]+=1; return re.sub(r'^圖 \d+　',f'圖 {FIGN[0]}　',caption)
    return caption
def img(path,caption,maxh=2.7):
    maxh=maxh*0.72
    im=Image.open(path); w=min(6, maxh*im.width/im.height)
    q=doc.add_paragraph(); q.alignment=WD_ALIGN_PARAGRAPH.CENTER
    q.paragraph_format.space_after=Pt(3)
    q.add_run().add_picture(str(path),width=Inches(w))
    c=doc.add_paragraph(numbered(caption),'Caption'); c.paragraph_format.space_after=Pt(8)
def nob(t):
    for row in t.rows:
        for c in row.cells:
            pr=c._tc.get_or_add_tcPr(); b=OxmlElement('w:tcBorders')
            for k in ['top','left','bottom','right']:
                e=OxmlElement('w:'+k); e.set(qn('w:val'),'nil'); b.append(e)
            pr.append(b)
def side(path,caption,texts,iw=3.0):
    t=doc.add_table(rows=1,cols=2); t.autofit=False; nob(t)
    a,b=t.rows[0].cells; a.width=Inches(iw+0.1); b.width=Inches(7-iw-0.1)
    q=a.paragraphs[0]; q.add_run().add_picture(str(path),width=Inches(iw))
    a.add_paragraph(numbered(caption),'Caption')
    b.paragraphs[0].text=texts[0]
    for x in texts[1:]: b.add_paragraph(x)
    doc.add_paragraph('').paragraph_format.space_after=Pt(2)
def grid(items,iw=3.3):
    rows=(len(items)+1)//2
    t=doc.add_table(rows=rows,cols=2); t.autofit=False; nob(t)
    for i,(path,cap) in enumerate(items):
        c=t.rows[i//2].cells[i%2]; c.width=Inches(3.5)
        c.paragraphs[0].add_run().add_picture(str(path),width=Inches(iw))
        c.add_paragraph(numbered(cap),'Caption')
    doc.add_paragraph('').paragraph_format.space_after=Pt(2)
def table(headers,rows):
    t=doc.add_table(rows=1, cols=len(headers)); t.autofit=False
    for c,v in zip(t.rows[0].cells,headers): c.text=v
    for row in rows:
        for c,v in zip(t.add_row().cells,row): c.text=str(v)
    for n,row in enumerate(t.rows):
        for c in row.cells:
            pr=c._tc.get_or_add_tcPr(); borders=OxmlElement('w:tcBorders')
            for k in ['top','left','bottom','right']:
                edge=OxmlElement('w:'+k); edge.set(qn('w:val'),'single'); edge.set(qn('w:sz'),'4'); edge.set(qn('w:color'),'D9D9D9'); borders.append(edge)
            pr.append(borders)
            if n==0:
                shade=OxmlElement('w:shd'); shade.set(qn('w:fill'),'E8EEF3'); pr.append(shade)
            for q in c.paragraphs:
                q.paragraph_format.space_before=Pt(3); q.paragraph_format.space_after=Pt(3)
                for r in q.runs: r.font.size=Pt(10)
    p('')

doc.add_paragraph('太陽能板裂痕辨識與 Dinomaly 實驗','Title')
p('期末報告圖文稿　潘振軒　112306034　2026 年 11 月 30 日')
doc.add_heading('1　Introduction',1)
h('任務定義：輸入、輸出與 ground truth')
p('本專題來自 AI CUP 2026 太陽能板瑕疵與成因競賽。完整競賽流程包含面板框、熱點、裂痕與成因句四個模組；這份報告聚焦其中最難的一段：可見光（EO）空拍影像中的裂痕面板辨識，並以 Dinomaly 這篇 CVPR 2025 論文的方法進行移植與實驗。')
table(['項目','內容'],[
    ['輸入','EO 空拍影像中一片太陽能板的整片校正裁圖，縮放至 392 × 392，RGB 並做 ImageNet 正規化'],
    ['輸出','每片面板一個異常分數與一張異常熱圖；分數高於門檻即判為 crack'],
    ['Ground truth','主辦方的整片面板標籤（crack 或正常）；沒有裂縫的逐像素標註'],
    ['訓練資料','只使用正常面板；crack 標籤只用於驗證評估']])
h('問題的重要性')
p('太陽能電廠以無人機空拍巡檢，面板數量動輒上萬片，人工逐片判讀成本高且容易疲勞漏看。裂痕會降低模組發電效率並可能擴大成熱點或安全問題，但它在可見光影像中常是細微、不連續的紋理，容易與格線、反光、污漬混淆。裂痕正例也很少（本資料四折合計 352 片 crack 對 29,553 片正常），收集更多標註成本高。因此，「只學正常外觀，再找出偏離的面板」是值得檢驗的方向。')
h('研究目標')
p('目標一：把 Dinomaly 移植到太陽能板整片裁圖，在不跨官方拍攝群組的四折驗證下，量測它的裂痕排序能力（AP）與固定門檻下的召回率與誤報。')
p('目標二：以消融與對照檢驗設計選擇：關閉瓶頸雜訊（noisy bottleneck）、比較 500 與 5,000 步訓練預算、模擬遠景解析度，以及只替換參考特徵產生方式的正常樣板最近鄰對照。')
p('目標三：區分「排序有訊號」與「可直接告警」，並以熱圖案例說明模型的成功與失敗型態。')
h('研究從肉眼也難判讀的裂痕開始')
p('在太陽能板巡檢影像中，部分紅外線熱點可以透過對比調整，讓原本就存在的亮度差異更容易觀察。但可見光影像中的裂痕不一定呈現清楚、連續的細線；面板格線、反光和影像解析度都會干擾判讀。我想研究的是：在裂痕標註少、外觀又不容易描述的情況下，模型能否先學正常面板，再找出偏離正常外觀的面板？')
side(AS/'ir_two_cases.png','圖 1　IR 案例 train_0343 與 train_0760。左為原圖，右為對比調整後及既有紅框標示。',['這兩個例子提供研究動機：顯示調整能幫助觀察部分熱點，但調色只改變顯示方式，沒有增加量測資訊，不能因此假設裂痕也能用同樣方法解決。','後面會以 EO 面板案例、正常資料訓練及解析度實驗，逐步檢查這個問題。'],iw=2.6)

page('整張影像中裂痕面板並不容易找')
side(FIG/'crack_examples_2026-11-28.jpg','圖 3　四個 EO 場景。紅框為資料集標成 crack 的整片面板。',['先不看紅框時，面板之間往往很相似。加上紅框後，我們知道資料集把哪一片標為裂痕，卻還不能確定真正裂縫位在哪裡。','這也是本題的困難：標註告訴模型「這片有問題」，沒有提供逐像素的裂縫輪廓。放大後可觀察到的亮斑、紋理或格線差異，本身也不能直接證明就是物理裂縫。'],iw=3.0)
p('因此，這份研究先把問題縮小成整片面板的正常與裂痕辨識。定位誤差不在本研究範圍，以避免同時混入「裁錯面板」與「裁對但判錯」兩種原因。')

chapter('2　Related Works')
h('監督式太陽能板瑕疵辨識')
p('過去的太陽能板瑕疵研究多以監督式分類或偵測為主，例如 Deitsch 等人在電致發光（EL）影像上以 CNN 與 SVM 分類瑕疵電池片 [4]。這類方法需要足量瑕疵標註，且多在近距離、成像條件一致的 EL 影像上驗證。我們競賽主流程的裂痕模組也屬監督式：以 C-RADIO [5] 視覺基礎模型全參數微調，同一套官方群組四折的裂痕 F1 為 0.902。它的限制是依賴 crack 標註，且無法說明模型看的是否為裂縫本身。')
h('無監督異常偵測')
p('工業異常偵測以 MVTec AD [6] 為主要 benchmark，只用正常樣本訓練，主要分成三類。重建式方法用 autoencoder 等模型重建影像，以重建誤差當異常分數，但模型容易連異常也一起重建。特徵嵌入式方法以 PatchCore [7] 為代表：凍結預訓練骨幹，把正常影像的 patch 特徵存成 coreset 記憶庫，以最近鄰距離作為異常分數。知識蒸餾式方法如 Reverse Distillation [8]，讓學生網路重建教師網路的多層特徵。UniAD [9] 進一步用單一模型處理多類別。')
p('我在競賽中實際復現了 PatchCore：用正常面板建立記憶庫，在同一套四折下裂痕 F1 只有 0.177（取其自身最佳門檻），遠低於監督式的 0.902。檢視案例發現它抓到的多是污漬、反光與陰影等「非瑕疵的異常」，與裂痕不完全對應。這是本研究要回答的核心問題：較新的特徵重建方法能否在同樣只用正常資料的條件下，提供更好的裂痕排序訊號。')
h('Dinomaly 與預訓練視覺特徵')
p('Dinomaly [1] 屬於特徵重建路線，以自監督的 DINOv2 [10] 作為凍結編碼器，搭配 noisy bottleneck、linear attention 與 loose reconstruction，主張「少即是多」：不需要複雜模組，也能在 MVTec AD 等多類別 benchmark 取得領先結果。它的優點是只用正常資料，且輸出可視化的異常熱圖。')
h('弱標註與多模態方法')
p('本題的標籤是整片面板層級，沒有瑕疵位置。Attention MIL [11] 把一片面板切成多個小塊，以注意力加權聚合，讓模型自己找可疑區域；我在熱點任務嘗試後發現熱點常是整片發熱，切小反而稀釋訊號。另一條路線是大型視覺語言模型零樣本判讀，例如 Qwen2.5-VL [12]：不需訓練，但在同一套四折的熱點 F1 只有 0.167（我的監督式方法為 0.814），分得出好壞卻排不出誰最像瑕疵。')
h('本研究補上的部分')
p('既有異常偵測方法主要在 MVTec AD 這類近拍、背景單純的工業影像上驗證，沒有回答三個問題：在背景與光照隨場景變化的空拍太陽能板上是否仍有效；當驗證場景與訓練場景完全隔離時表現如何；面板在遠景中只剩幾十個像素時訊號還剩多少。本研究在這三點上補充證據：以官方拍攝群組隔離四折、只用訓練側正常面板校準門檻、加入解析度退化條件，並用消融與正常樣板最近鄰對照檢驗 Dinomaly 的設計選擇。')

chapter('3　Presented Method')
h('Dinomaly 如何利用正常資料')
p('主論文為 Guo 等人的 Dinomaly，發表於 CVPR 2025。它研究只使用正常影像訓練的異常偵測，重建的是預訓練視覺模型的特徵，而不是把破損照片修成正常照片。[1][2]')
doc.add_heading('訓練流程',3)
p('正常面板裁圖 → 凍結的 DINOv2 特徵編碼器 → 帶有 dropout 的特徵瓶頸 → Transformer 解碼器 → 讓重建特徵接近原特徵')
doc.add_heading('推論流程',3)
p('待檢面板 → 原特徵與重建特徵的差異 → 異常熱圖 → 整片異常分數 → 與預先校準的門檻比較')
p('直覺上，模型反覆看正常面板，學習重建正常特徵；遇到偏離學習分布的內容時，重建差異可能變大。但反光、髒污或場景變化也可能讓分數變大，所以異常分數不等於裂痕機率。')
img(RUN/'full/native_train_0004_7.jpg','圖 7　實際 Dinomaly 輸出。左為輸入，右為異常熱圖疊圖。此面板 GT 為 crack，但分數 0.2192 低於門檻 0.2455，實際判為正常，屬於漏檢。',2.4)
p('論文的價值是提供一個可驗證的假說：正常樣本多時，特徵重建可能提供瑕疵排序訊號。是否能用於本賽裂痕，需要另外實驗，不能直接沿用作者在工業資料集上的結論。')

page('論文架構與本研究的改動')
img(AS/'dinomaly_author_main_flow.png','作者架構圖主流程，裁切自官方程式庫公開圖片。灰色上排是凍結的特徵編碼器，藍色下排是可訓練解碼器；右側細節完整圖見來源 [2]。本圖不是我們的太陽能板實驗結果。',3.6)
p('讀圖時先跟著方向走：輸入影像由左進入上排編碼器，形成多層特徵；最右側的瓶頸接到下排解碼器，再由右往左重建特徵。上下兩排對應的特徵群會被比較，產生異常差異。')
p('Noisy bottleneck：作者在瓶頸使用 dropout 注入雜訊。我們的消融只關閉這裡的 dropout，其他模型元件保留，檢查它是否幫助本資料的辨識。')
p('Linear attention 與 loose reconstruction：作者使用線性注意力及特徵群的重建設計，減少逐層逐點精確對齊的限制。本研究直接沿用作者實作，沒有另外修改這兩個元件。')
p('我們改變的是資料與評估：輸入換成太陽能板整片裁圖，外層驗證隔離官方群組，門檻只用訓練側正常板校準。這些條件與作者的工業 benchmark 不同，所以必須重新量測效果。')

chapter('4　Experimental Results')
h('實驗如何避免看過相似場景')
p('我依主辦方提供的連拍群組切分四折，讓同一官方群組不跨訓練與驗證。已完成的初測只使用 fold 0，整個 G04 留出，共 2,368 片面板，其中 310 片標為 crack，2,058 片為正常。')
p('訓練只取其他群組的正常面板，最多 4,096 片；再另外保留訓練側群組的正常面板作校準，最多 512 片。門檻固定為正常校準分數的第 99 百分位，不使用外層驗證集挑門檻。')
table(['控制項目','本輪設定'],[['兩組方法','full dropout 0.2 與 no_noise dropout 0'],['共同條件','seed 1、500 steps、batch 16、完整面板縮放至 392 × 392'],['辨識單位','GT 整片面板裁圖，不評估完整偵測流程'],['解析度條件','原始解析度，以及模擬面板短邊 85 px 與 42 px']])
img(FIG/'far_sim_crack_2026-11-29.jpg','圖 8　既有解析度示意。左為較清楚的面板，右為縮小再放大的模擬結果。這是合成退化，不是真實遠距拍攝的實驗結果。',2.2)
p('本輪只訓練 500 步，是短預算初測；作者範例為 5,000 步。另保留完整面板，沒有沿用中央裁切，避免刪掉邊緣訊號。因此我將它稱為論文方法移植與消融，不宣稱已重現原論文的 benchmark 成績。')

page('初測顯示排序訊號與解析度限制')
img(ROOT/'artifacts/experiments/dinomaly-1130/fold0_report.png','圖 9　已完成的一折 500 步結果。左為 PR 曲線，中為不同解析度的 AP，右為正常特徵重建訓練 loss。',2.45)
table(['方法','原圖 AP','85 px AP','42 px AP'],[['Dinomaly full','0.8339','0.7316','0.4703'],['移除瓶頸雜訊','0.8346','0.7532','0.4467']])
p('AP 衡量異常分數能否把裂痕面板排在正常面板前面，會綜合不同門檻下的 precision 與 recall；它不是分類正確率。這一折裂痕占比約 13.1%，原圖 AP 約 0.834，顯示模型有排序訊號。')
p('兩組在解析度降低後 AP 都下降。這與細微外觀訊號變少的假說一致，但目前只能說合成退化影響本輪結果，不能推論真實遠景的準確率。')
p('full 在 42 px 較高，no_noise 在原圖及 85 px 較高；單一種子的一折結果沒有呈現雜訊機制的一致優勢，還不能判定此元件在本資料上有用或無用。')

page('排序表現與固定門檻的結果不同')
table(['方法','門檻','抓到裂痕','正常誤報','裂痕召回率'],[['full','0.2455','5 / 310','0 / 2058','1.61%'],['no_noise','0.1755','19 / 310','0 / 2058','6.13%']])
p('依正常資料設定的門檻在這一折非常保守，雖然沒有正常誤報，卻漏掉大部分裂痕。這是目前最重要的限制：模型有排序能力，仍未得到可直接使用的判定門檻。')
k='native_train_0022_9'
meta=next(x for x in json.loads((RUN/'full/native_examples.json').read_text()) if x['id']==k)
side(RUN/f'full/{k}.jpg',f'圖 10　train_0022_9，GT crack；full 分數 {meta["score"]:.4f}，低於 0.2455，漏檢。左輸入，右異常圖。',['熱圖即使看起來很紅，也不表示通過分類門檻。每張熱圖各自正規化顏色，不能拿不同圖片的紅色面積直接比較異常程度。','正常面板的格線、邊緣或局部紋理也會產生重建差異；資料沒有裂縫像素標註，因此熱圖只是診斷工具，不能驗證是否精準覆蓋物理裂縫。'],iw=3.0)

page('雜訊消融檢查的是特定機制')
p('作者用瓶頸雜訊限制重建時直接複製輸入特徵的能力。我用相同資料、種子與批次順序，只關閉瓶頸 dropout，檢查這個設計在太陽能板資料上的影響。[2]')
p('目前數字沒有顯示 full 一致勝出。這個結果值得報告，因為它把「論文提出的理由」轉成了本資料上能檢驗的問題；四折與較長訓練的結果見後文。')

page('目前能回答的問題')
p('目前可以回答：只用正常面板訓練的 Dinomaly，在留出的 G04 場景有裂痕排序訊號；有效解析度降低時，兩組方法的 AP 都下降。固定正常校準門檻仍漏掉多數裂痕，現階段不適合直接拿來做自動告警。')
p('目前還不能回答：它是否優於既有監督式裂痕模型、是否能定位真正裂縫、是否能改善競賽測試集成績。這些問題需要各自對應的比較或標註，不能由這一折結果代替。')
# Append the completed four-fold study only after independent remote audit succeeds.
report_path=ROOT/'outputs/dinomaly-1201/verified-1201-report.json'
completed=False
if report_path.exists():
    report=json.loads(report_path.read_text())
    completed=report.get('complete') is True
if completed:
    for paragraph in doc.paragraphs:
        if paragraph.text.startswith('期末報告圖文稿'):
            paragraph.text='期末報告完整實驗版　潘振軒　112306034　2026 年 12 月 1 日'
        elif paragraph.text=='雜訊消融檢查的是特定機制':
            paragraph.text='初測中的雜訊消融'
        elif paragraph.text.startswith('目前數字沒有顯示 full'):
            paragraph.text=paragraph.text.replace('目前數字','初測數字',1).replace('接著要完成','當時規劃完成')
        elif paragraph.text.startswith('本輪只訓練 500 步'):
            paragraph.text=paragraph.text.replace('本輪只訓練','初測只訓練',1)
        elif paragraph.text=='目前能回答的問題':
            paragraph.text='初測時的結論'
        elif paragraph.text.startswith('目前可以回答：'):
            paragraph.text=paragraph.text.replace('目前可以回答：','初測時可以回答：').replace('現階段不適合','初測階段不適合')
        elif paragraph.text.startswith('[3] 本專案初測紀錄'):
            paragraph.text=paragraph.text.replace('四折與 5,000 步結果尚未完成，不列為已驗證結果。','初測當時四折與 5,000 步尚未完成；完整結果另列於後文。')
    page('四折完整實驗與初測的差異')
    p('以下為 2026 年 12 月 1 日完成的 H100 實驗，四折、兩種瓶頸設定、500 與 5,000 步均完整執行。前面的桌機第一折數字保留作研究過程紀錄；正式比較訓練長度時，使用這一輪 H100 的配對結果，避免把 GPU 與軟體環境差異混入比較。')
    p('500 與 5,000 步使用相同資料與模型，但 warmup 步數及 cosine 學習率曲線會隨總步數改變。因此這是訓練預算與排程的合併比較，不能把差異完全歸因於多跑幾步。每個預算內的 noise 消融則使用相同排程。')
    p('這裡的 macro AP 是各個有裂痕正例的驗證折 AP 的平均。沒有正例的 fold 2 不計算 AP，但正常面板誤報仍納入統計。不同折是不同模型，不能直接把原始異常分數混在一起計算 AP。')
    lines=[]
    for x in report['aggregates']:
        lines.append([str(x['steps']),x['arm'],{'native':'原圖','short_side85':'85 px','short_side42':'42 px'}[x['condition']],f"{x['macro_ap_positive_folds']:.4f}",f"{x['recall']:.1%}",str(x['false_positives'])])
    table(['步數','設定','解析度','Macro AP','召回率','誤報數'],lines)
    p('召回率與誤報數使用每折獨立的正常資料校準門檻，再加總判定結果。AP 衡量排序，門檻指標衡量實際二元判定，兩者應分開解讀。每種設定的驗證面板皆為同一批，合計包含 352 片 crack。')

    page('不同場景的裂痕辨識差異')
    lines=[]
    for x in report['rows']:
        if x['steps']!=5000 or x['condition']!='native':continue
        ap='不適用' if x['average_precision'] is None else f"{x['average_precision']:.4f}"
        lines.append([str(x['fold']),x['arm'],str(x['positives']),str(x['samples']-x['positives']),ap,str(x['true_positives']),str(x['false_positives'])])
    table(['折','設定','裂痕','正常','AP','抓到裂痕','正常誤報'],lines)
    p('這張表比單一平均值更重要。裂痕數量高度不均，fold 0 有 310 片，fold 1 有 34 片，fold 3 有 8 片；整體召回率容易被 fold 0 主導。若某一折表現不好，即使平均數看起來可接受，也不能宣稱已適用於所有場景。')
    xfull=next(x for x in report['aggregates'] if x['steps']==5000 and x['arm']=='full' and x['condition']=='native')
    xnone=next(x for x in report['aggregates'] if x['steps']==5000 and x['arm']=='no_noise' and x['condition']=='native')
    p(f"5,000 步原圖條件下，full 的 macro AP 為 {xfull['macro_ap_positive_folds']:.4f}，no_noise 為 {xnone['macro_ap_positive_folds']:.4f}。這是單一種子的配對消融結果，沒有多種子誤差範圍。")
    p('無正例的 fold 2 提供另一個重要問題：模型面對整批正常面板時，是否仍會大量告警？它不提供裂痕召回率證據，但不能因此略過誤報。')

    page('完整訓練後的各折案例')
    p('以下使用 full 設定、5,000 步，每折取一個事後診斷案例；案例依判定類型取標註順序第一筆，用來解釋成功或失敗，不是平均表現的代表性抽樣。熱圖由對應 checkpoint 重新產生，分數已與原評估結果比對；顏色各自正規化，分類依據是分數與固定門檻。')
    items=[]
    for fold,want in [(0,'TP'),(1,'FN'),(2,'FP'),(3,'TP')]:
        worker='a' if fold in (0,2) else 'b'
        folder=ROOT/f'outputs/dinomaly-1201/verified-1201-{worker}/full5000-official/fold{fold}/full'
        x=next(c for c in json.loads((folder/'diagnostic/cases.json').read_text())['cases'] if c['category']==want)
        truth='crack' if x['label'] else '正常'
        result={'TP':'抓到裂痕','FN':'漏檢','FP':'誤報','TN':'正確判正常'}[x['category']]
        items.append((folder/'diagnostic'/x['file'],f"圖 19　第 {fold} 折 {x['file_id']}_{x['object_index']}，GT {truth}，分數 {x['score']:.4f}，門檻 {x['threshold']:.4f}，{result}。"))
    grid(items,iw=2.5)

    page('完整實驗後的研究結論')
    img(ROOT/'artifacts/experiments/dinomaly-1201/study_summary.png','圖 27　完整四折的解析度與訓練預算比較。AP 取有正例三折的平均，誤報統計另外保留無正例折。虛線為 500 步，實線為 5,000 步。',2.55)
    for arm in ('full','no_noise'):
        small=next(x for x in report['aggregates'] if x['steps']==500 and x['arm']==arm and x['condition']=='native')
        large=next(x for x in report['aggregates'] if x['steps']==5000 and x['arm']==arm and x['condition']=='native')
        p(f"{arm} 在原圖條件下，500 步的 macro AP 為 {small['macro_ap_positive_folds']:.4f}，5,000 步為 {large['macro_ap_positive_folds']:.4f}。較長訓練後，固定門檻共抓到 {large['true_positives']}／{large['positives']} 片裂痕，正常面板誤報 {large['false_positives']}／{large['normals']} 片。")
    p('在本輪單一種子的 5,000 步實驗中，full 在三種解析度的 macro AP 均高於 no_noise；500 步原圖條件則相反。但原圖的平均優勢主要由 fold 1 驅動，fold 0 與 fold 3 的 AP 反而是 no_noise 較高，不能宣稱雜訊在每個場景都有效。兩組在解析度降低時仍明顯退步；短預算的消融也不能直接否定作者的雜訊設計。')
    p('full 的 macro AP 較高，但在這個固定門檻下，no_noise 的召回率較高、正常誤報也較少。兩種評估衡量的問題不同，不能只憑 AP 選擇告警模型。正常校準資料的第 99 百分位，也不保證新場景的正常誤報率只有 1%。')
    p('目前證據限於這個太陽能板資料集、官方群組切分與單一種子。方法沒有使用 crack 作特徵重建訓練，但評估仍依賴資料集的整片 crack 標註；沒有證明模型找到了物理裂縫，也還沒有同協議的監督式模型比較。因此不把論文移植結果寫成競賽成績提升。')
    p('逐片分數與資料協議保存在 12 月 1 日的實驗附件，已獨立重算 AP、AUROC、門檻與誤報。各折保留訓練紀錄與實際圖片，可追溯結果。')

# The method control is appended only after its saved scores pass the paired audit.
control_path=ROOT/'artifacts/experiments/dinomaly-control-1203/control_report.json'
if control_path.exists():
    control=json.loads(control_path.read_text())
    assert control['complete'] and control['paired_identity_verified']
    for paragraph in doc.paragraphs:
        if paragraph.text.startswith('期末報告完整實驗版'):
            paragraph.text='期末書面報告　潘振軒　112306034　2026 年 12 月 16 日'
    page('只替換參考特徵產生方式的方法對照')
    p('前面的消融比較了 Dinomaly 內部設計，仍無法回答另一個問題：辨識訊號是否只靠預訓練 DINOv2 就能取得？因此，我加入不訓練解碼器的正常樣板最近鄰對照，檢查學習式重建相對於簡單參考機制的表現。')
    table(['項目','固定條件'],[
        ['影像表示','相同凍結 DINOv2reg ViT B/14 權重與第 2 至 9 層特徵融合'],
        ['資料','相同官方四折、seed 1、正常 fit 與 calibration 物件及驗證物件'],
        ['輸入','相同整片面板校正裁圖、392 平方像素、RGB 與 ImageNet 正規化'],
        ['評分','相同兩組 cosine 異常圖、縮放、Gaussian 平滑及 top 1% 平均'],
        ['校準','相同正常校準第 99 百分位規則，分數嚴格大於門檻才告警'],
        ['主比較','原圖條件，既有 Dinomaly full 5000 步與正常樣板最近鄰']])
    p('唯一替換的是參考特徵：Dinomaly 用正常面板訓練出的解碼器重建輸入特徵；對照方法保存同一批正常訓練面板的特徵，為每片驗證面板選出平均對齊 cosine 相似度最高的正常樣板。選定整片樣板後，仍使用相同逐位置差異與分數聚合。')
    p('這是整片對齊樣板的最近鄰，並非 PatchCore 的 patch 記憶庫。沒有調整骨幹、標籤資訊、裁圖、解析度或校準規則；NN 不需要梯度步數，因此只固定正常物件集合，不宣稱計算成本相同。兩種方法的數值門檻各自由相同校準規則產生，不能共用一個數值。')
    p('評估前逐折比對原實驗的資料 manifest、分組與前處理程式雜湊；評估後再核對逐片物件 ID、重算 AP、正常校準門檻與誤報。外層驗證分數沒有用於選擇 NN 參數。')

    doc.add_page_break(); page('固定條件後的方法比較結果')
    lines=[]
    for row in control['rows']:
        for method,label in [('dinomaly','Dinomaly'),('normal_template_nn','樣板 NN')]:
            x=row[method];ap='不適用' if x['average_precision'] is None else f"{x['average_precision']:.4f}"
            lines.append([str(row['fold']),label,str(x['positives']),ap,str(x['true_positives']),str(x['false_positives'])])
    table(['折','方法','裂痕數','AP','抓到裂痕','正常誤報'],lines)
    d=control['aggregate']['dinomaly'];n=control['aggregate']['normal_template_nn']
    p(f"有正例三折的 macro AP，Dinomaly 為 {d['macro_ap']:.4f}，正常樣板 NN 為 {n['macro_ap']:.4f}。相同校準規則下，兩者分別抓到 {d['true_positives']}／{d['positives']} 與 {n['true_positives']}／{n['positives']} 片裂痕；正常誤報分別為 {d['false_positives']}／{d['negatives']} 與 {n['false_positives']}／{n['negatives']}。")
    img(ROOT/'artifacts/experiments/dinomaly-control-1203/control_summary.png','圖 28　固定條件下的原圖方法對照。左為有正例各折 AP，右保留全部四折的正常誤報；各方法獨立以相同正常資料與 P99 規則校準。',2.5)
    wins=sum(row['dinomaly']['average_precision']>row['normal_template_nn']['average_precision'] for row in control['rows'] if row['dinomaly']['average_precision'] is not None)
    p(f"Dinomaly 在 {wins}／3 個有正例的折取得較高 AP。這個結果只支持它相對於本輪整片正常樣板對照的比較，不能推論所有最近鄰方法都較差。固定門檻的漏檢與誤報仍需獨立判讀；排序改善不等於已能可靠告警。")

    page('正常樣板對照的漏檢與誤報案例')
    selected=[]
    for fold,category in [(0,'FN'),(1,'FP')]:
        folder=ROOT/f'outputs/dinomaly-control-1203/controlled-nn-1201/fold{fold}/diagnostic'
        cases=json.loads((folder/'cases.json').read_text())['cases']
        candidates=[x for x in cases if x['category']==category]
        if candidates:selected.append((fold,folder,candidates[0]))
    for i,(fold,folder,x) in enumerate(selected):
        truth='crack' if x['label'] else '正常'
        state='告警' if x['dinomaly_score']>x['dinomaly_threshold'] else '正常'
        img(folder/x['file'],f"圖 29　第 {fold} 折，{x['file_id']}_{x['object_index']}，GT {truth}。左為輸入，中為 NN 異常圖，右為實際選中的正常訓練樣板 {x['template_file_id']}_{x['template_object_index']}。",2.15)
        p(f"NN 分數 {x['score']:.4f}，門檻 {x['threshold']:.4f}，屬於{'漏檢' if x['category']=='FN' else '誤報'}；同一片的 Dinomaly 分數 {x['dinomaly_score']:.4f}，門檻 {x['dinomaly_threshold']:.4f}，判為{state}。")
    p('案例各取該判定類型的標註順序第一筆，只作事後解釋。原解碼器與 NN 特徵路徑的 teacher 輸出已在這些實際輸入上逐值核對一致，兩種分數也由保存權重與選中樣板重新計算核對。熱圖各自正規化，沒有裂縫像素答案，不能把中間的紅色區域當成真實裂縫輪廓。')
    p('這輪補上簡單方法對照，讓「重建是否比正常樣板參考更有用」成為可驗證的問題。證據仍限於單一種子、三個有正例的驗證折與整片標註；還不能宣稱已證明裂縫定位、跨資料集泛化或競賽分數提升。')

if completed and control_path.exists():
    chapter('5　Conclusion')
    h('主要發現')
    p('第一，只用正常面板訓練的 Dinomaly 在場景隔離的四折驗證中具有裂痕排序訊號：5,000 步 full 設定的原圖 macro AP 為 0.7150；隨機排序的 AP 約等於該折裂痕占比，三個有正例的折分別約為 13.1%、1.4% 與 0.2%。')
    p('第二，學習式特徵重建確實比簡單參考機制有用：在相同 DINOv2 特徵、裁圖與校準規則下，只把解碼器換成正常樣板最近鄰，macro AP 從 0.7150 降到 0.2101，Dinomaly 在 3／3 個有正例的折都較高。')
    p('第三，有效解析度是關鍵限制：面板短邊模擬縮到 85 px 時 macro AP 降為 0.5035，42 px 時降為 0.1670，接近無訊號。')
    p('第四，noisy bottleneck 的效果不一致：5,000 步時 full 在三種解析度的 macro AP 都高於 no_noise，但 500 步原圖相反，且優勢主要來自 fold 1，無法宣稱此設計在每個場景都有效。')
    p('第五，排序能力不等於可用的告警：以正常資料第 99 百分位為門檻時，full 只抓到 18／352 片裂痕，正常誤報 600／29,553 片。')
    h('貢獻與意義')
    p('本研究把一篇工業異常偵測論文放到真實空拍巡檢資料上重新檢驗，建立了不洩漏場景的評估協議（官方群組四折、門檻只用訓練側正常資料校準、外層驗證不參與任何選擇），並用消融與受控對照把論文的設計主張轉成可檢驗的問題。結果顯示，在缺乏瑕疵標註時，特徵重建可作為排序與人工複檢優先順序的工具；但要直接取代監督式模型做自動判定，門檻與解析度兩個問題都尚未解決。這也說明論文在 benchmark 上的結論不能直接沿用到成像條件不同的場域。')
    h('限制')
    p('所有結果皆為單一種子，沒有多種子的誤差範圍；有正例的驗證折只有三折，且裂痕數極不平均（310、34、8 片），平均值容易被單一折主導。資料沒有裂縫像素標註，無法驗證熱圖是否覆蓋物理裂縫。解析度實驗是縮小再放大的合成退化，不等於真實遠距拍攝。沒有在相同協議下與監督式裂痕模型做逐片比較，PatchCore 與監督式模型的數字使用 F1，與本研究的 AP 不是同一指標。500 與 5,000 步的比較同時改變了學習率排程，不能完全歸因於訓練步數。')

doc.add_page_break()
doc.add_heading('參考資料與圖像來源',1)
p('[1] Guo et al. Dinomaly: The Less Is More Philosophy in Multi-Class Unsupervised Anomaly Detection. CVPR 2025, pp. 20405–20415. https://openaccess.thecvf.com/content/CVPR2025/html/Guo_Dinomaly_The_Less_Is_More_Philosophy_in_Multi-Class_Unsupervised_Anomaly_CVPR_2025_paper.html')
p('[2] 作者程式庫 https://github.com/guojiajeremy/Dinomaly 。實驗固定版本 1f252be03a918789b19848f0ca37166e7c28dada；模型元件與評估方式以該版本為準。')
p('[3] 本專案初測紀錄 artifacts/experiments/dinomaly-1130/first_fold_pilot.json 與 outputs/dinomaly-1130/pilot500-official。2026 年 11 月 30 日完成，RTX 5080，一折、seed 1、500 steps。四折與 5,000 步結果尚未完成，不列為已驗證結果。')
p('背景案例圖與解析度示意圖使用專案既有案例圖，僅裁切排版；熱圖案例為實際驗證輸入及 Dinomaly 或正常樣板 NN 的輸出；統計圖為同輪結果。案例圖不是用生成式影像製作，並非全體樣本的代表性抽樣。')
p('[4] Deitsch et al. Automatic classification of defective photovoltaic module cells in electroluminescence images. Solar Energy, 185, 2019.')
p('[5] Ranzinger et al. AM-RADIO: Agglomerative Vision Foundation Model — Reduce All Domains Into One. CVPR 2024.')
p('[6] Bergmann et al. MVTec AD — A Comprehensive Real-World Dataset for Unsupervised Anomaly Detection. CVPR 2019.')
p('[7] Roth et al. Towards Total Recall in Industrial Anomaly Detection (PatchCore). CVPR 2022.')
p('[8] Deng and Li. Anomaly Detection via Reverse Distillation from One-Class Embedding. CVPR 2022.')
p('[9] You et al. A Unified Model for Multi-class Anomaly Detection (UniAD). NeurIPS 2022.')
p('[10] Oquab et al. DINOv2: Learning Robust Visual Features without Supervision. TMLR 2024.')
p('[11] Ilse et al. Attention-based Deep Multiple Instance Learning. ICML 2018.')
p('[12] Bai et al. Qwen2.5-VL Technical Report. arXiv 2025.')

path=OUT/('太陽能板裂痕研究_期末報告完整版.docx' if completed else '太陽能板裂痕研究_期末報告圖文稿.docx')
doc.save(path); print(path)
