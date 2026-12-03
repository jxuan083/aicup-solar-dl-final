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
doc.styles['Heading 2'].font.size=Pt(12)
doc.styles['Caption'].font.size=Pt(9)
doc.core_properties.author='潘振軒'
doc.core_properties.title='太陽能板裂痕辨識與 Dinomaly 實驗'
footer=s.footer.paragraphs[0]; footer.alignment=WD_ALIGN_PARAGRAPH.RIGHT
r=footer.add_run(); fld=OxmlElement('w:fldSimple'); fld.set(qn('w:instr'),'PAGE'); r._r.append(fld)
def p(text): return doc.add_paragraph(text)
def h(text): doc.add_heading(text,1)
def page(title): doc.add_page_break(); h(title)
def img(path,caption,maxh=2.7):
    im=Image.open(path); w=min(7, maxh*im.width/im.height)
    q=doc.add_paragraph(); q.alignment=WD_ALIGN_PARAGRAPH.CENTER
    q.paragraph_format.space_after=Pt(3)
    q.add_run().add_picture(str(path),width=Inches(w))
    c=doc.add_paragraph(caption,'Caption'); c.paragraph_format.space_after=Pt(10)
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
h('研究從肉眼也難判讀的裂痕開始')
p('在太陽能板巡檢影像中，部分紅外線熱點可以透過對比調整，讓原本就存在的亮度差異更容易觀察。但可見光影像中的裂痕不一定呈現清楚、連續的細線；面板格線、反光和影像解析度都會干擾判讀。我想研究的是：在裂痕標註少、外觀又不容易描述的情況下，模型能否先學正常面板，再找出偏離正常外觀的面板？')
img(AS/'ir_two_cases.png','圖 1　IR 案例 train_0343 與 train_0760。左為原圖，右為對比調整後及既有紅框標示。調色改變顯示方式，沒有增加量測資訊。來源為專案既有案例圖。',3.8)
p('這兩個例子提供研究動機：顯示調整能幫助觀察部分熱點，但不能因此假設裂痕也能用同樣方法解決。後面會以 EO 面板案例、正常資料訓練及解析度實驗，逐步檢查這個問題。')

page('熱點案例能說明什麼')
img(AS/'ir_two_more.png','圖 2　IR 案例 train_0790 與 train_0653。左為原圖，右為調整後。紅框涵蓋的是面板區域，不是溫度量測或逐像素瑕疵答案。',4.2)
p('可以看到某些面板的局部亮區，與周圍正常紋理有可辨識的差異。這說明影像呈現方式會影響人工判讀，也提醒我把「看得更清楚」與「辨識是否正確」分開評估。')
p('這些案例用來解釋研究背景，沒有用來計算 Dinomaly 的裂痕分數。個別案例可見，不代表所有距離、所有成像條件下的熱點都容易辨認。')

page('整張影像中裂痕面板並不容易找')
img(FIG/'crack_examples_2026-11-28.jpg','圖 3　四個 EO 場景 train_0135、train_0029、train_0839、train_0887。既有圖中的紅框表示資料集標成 crack 的整片面板。這些背景案例不等於本輪 fold 0 驗證樣本。',4.4)
p('先不看紅框時，面板之間往往很相似。加上紅框後，我們知道資料集把哪一片標為裂痕，卻還不能確定真正裂縫位在哪裡。這也是本題的困難：標註告訴模型「這片有問題」，沒有提供逐像素的裂縫輪廓。')
p('因此，這份研究先把問題縮小成整片面板的正常與裂痕辨識。定位誤差留到後續處理，避免同時混入「裁錯面板」與「裁對但判錯」兩種原因。')

page('放大後仍需要正常面板作比較')
for i,name in enumerate(['train_0135','train_0029','train_0839']):
    img(AS/f'crack_pair_{i}.png',f'圖 {4+i}　{name}。左為資料集標成 crack 的面板，右為相鄰正常面板；使用既有面板裁圖。',2.05)
p('有些例子可觀察到亮斑、紋理或格線差異，但這些差異本身不能直接證明就是物理裂縫。報告要說明的是標註與外觀之間的不確定性，而不是替每個亮點自行命名。')

page('Dinomaly 如何利用正常資料')
p('主論文為 Guo 等人的 Dinomaly，發表於 CVPR 2025。它研究只使用正常影像訓練的異常偵測，重建的是預訓練視覺模型的特徵，而不是把破損照片修成正常照片。[1][2]')
doc.add_heading('訓練流程',2)
p('正常面板裁圖 → 凍結的 DINOv2 特徵編碼器 → 帶有 dropout 的特徵瓶頸 → Transformer 解碼器 → 讓重建特徵接近原特徵')
doc.add_heading('推論流程',2)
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

page('實驗如何避免看過相似場景')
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
for k,num in [('native_train_0001_0',10),('native_train_0022_9',11)]:
    meta=next(x for x in json.loads((RUN/'full/native_examples.json').read_text()) if x['id']==k)
    img(RUN/f'full/{k}.jpg',f'圖 {num}　{k.removeprefix("native_")}，GT 為 crack；full 分數 {meta["score"]:.4f}，低於 0.2455，因此漏檢。左輸入，右異常圖。',1.85)
p('熱圖即使看起來很紅，也不表示通過分類門檻。每張熱圖各自正規化顏色，不能拿不同圖片的紅色面積直接比較異常程度。')

page('正常面板也可能出現局部熱圖反應')
for k,num in [('native_train_0001_1',12),('native_train_0001_3',13)]:
    meta=next(x for x in json.loads((RUN/'full/native_examples.json').read_text()) if x['id']==k)
    img(RUN/f'full/{k}.jpg',f'圖 {num}　{k.removeprefix("native_")}，GT 為正常；full 分數 {meta["score"]:.4f}，低於門檻，判為正常。左輸入，右異常圖。',2.35)
p('正常面板的格線、邊緣或局部紋理也會產生重建差異。這些圖提醒我們，模型熱圖是診斷工具，不能單靠顏色宣稱已找到裂縫。這兩張是正確判為正常的案例，不是誤報案例。')
p('目前資料沒有裂縫像素標註，因此不能計算裂縫輪廓 IoU，也不能驗證熱圖是否精準覆蓋物理裂縫。本研究先評估整片正常與 crack 的標籤。')

page('同一片面板在縮小後如何變化')
for mode,desc,num in [('native','原始解析度',14),('short_side85','模擬短邊 85 px',15),('short_side42','模擬短邊 42 px',16)]:
    k=f'{mode}_train_0004_7'
    img(RUN/f'full/{k}.jpg',f'圖 {num}　train_0004_7，同一 GT crack 面板，{desc}。左輸入，右模型異常圖；不同圖的色階獨立正規化。',1.85)
p('三張圖使用同一個模型，改變的是輸入面板的有效解析度。放大回模型輸入尺寸，不會把原本縮掉的細節重新補回來。定量結論要看上一頁的整批 AP，不能只依單張熱圖的外觀判輸贏。')

page('雜訊消融檢查的是特定機制')
img(RUN/'full/native_train_0004_7.jpg','圖 17　full，瓶頸 dropout 為 0.2。train_0004_7，左輸入，右異常圖。',2.15)
img(RUN/'no_noise/native_train_0004_7.jpg','圖 18　no_noise，僅將瓶頸 dropout 設為 0。相同面板，兩張熱圖色階各自正規化。',2.15)
p('作者用瓶頸雜訊限制重建時直接複製輸入特徵的能力。我用相同資料、種子與批次順序，只關閉瓶頸 dropout，檢查這個設計在太陽能板資料上的影響。[2]')
p('目前數字沒有顯示 full 一致勝出。這個結果值得報告，因為它把「論文提出的理由」轉成了本資料上能檢驗的問題。接著要完成多折與較長訓練，才能判斷差異是否穩定。')

page('目前能回答的問題與後續實驗')
p('目前可以回答：只用正常面板訓練的 Dinomaly，在留出的 G04 場景有裂痕排序訊號；有效解析度降低時，兩組方法的 AP 都下降。固定正常校準門檻仍漏掉多數裂痕，現階段不適合直接拿來做自動告警。')
p('目前還不能回答：它是否優於既有監督式裂痕模型、是否能定位真正裂縫、是否能改善競賽測試集成績。這些問題需要各自對應的比較或標註，不能由這一折結果代替。')
p('接下來完成官方群組四折與 5,000 步實驗，保留沒有裂痕正例的折來檢查誤報；再以相同裁圖與場景切分比較監督式 C-RADIO。兩種方法使用的標籤資訊不同，報告時會一併說明。若探索新門檻，必須只在訓練側校準，另外留出資料評估。')
doc.add_heading('參考資料與圖像來源',2)
p('[1] Guo et al. Dinomaly: The Less Is More Philosophy in Multi-Class Unsupervised Anomaly Detection. CVPR 2025, pp. 20405–20415. https://openaccess.thecvf.com/content/CVPR2025/html/Guo_Dinomaly_The_Less_Is_More_Philosophy_in_Multi-Class_Unsupervised_Anomaly_CVPR_2025_paper.html')
p('[2] 作者程式庫 https://github.com/guojiajeremy/Dinomaly 。實驗固定版本 1f252be03a918789b19848f0ca37166e7c28dada；模型元件與評估方式以該版本為準。')
p('[3] 本專案初測紀錄 artifacts/experiments/dinomaly-1130/first_fold_pilot.json 與 outputs/dinomaly-1130/pilot500-official。2026 年 11 月 30 日完成，RTX 5080，一折、seed 1、500 steps。四折與 5,000 步結果尚未完成，不列為已驗證結果。')
p('圖 1 至 6 與圖 8 使用專案既有案例圖，僅裁切排版；圖 7 與圖 10 至 18 為實際驗證輸入及 Dinomaly 輸出；圖 9 為同輪結果統計。案例圖不是用生成式影像製作。模型案例沿用既有依標註順序輸出的樣本，並非全體樣本的代表性抽樣。')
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
        elif paragraph.text=='目前能回答的問題與後續實驗':
            paragraph.text='初測時的結論與後續計畫'
        elif paragraph.text.startswith('目前可以回答：'):
            paragraph.text=paragraph.text.replace('目前可以回答：','初測時可以回答：').replace('現階段不適合','初測階段不適合')
        elif paragraph.text.startswith('接下來完成官方群組四折'):
            paragraph.text=paragraph.text.replace('接下來完成','初測後規劃完成',1)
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
    p(f"5,000 步原圖條件下，full 的 macro AP 為 {xfull['macro_ap_positive_folds']:.4f}，no_noise 為 {xnone['macro_ap_positive_folds']:.4f}。這是單一種子的配對消融結果，尚沒有多種子誤差範圍；是否穩定仍需後續驗證。")
    p('無正例的 fold 2 提供另一個重要問題：模型面對整批正常面板時，是否仍會大量告警？它不提供裂痕召回率證據，但不能因此略過誤報。')

    figure_num=19
    for fold in (0,1,2,3):
        page(f'完整訓練後的第 {fold} 折案例')
        worker='a' if fold in (0,2) else 'b'
        folder=ROOT/f'outputs/dinomaly-1201/verified-1201-{worker}/full5000-official/fold{fold}/full'
        examples=json.loads((folder/'diagnostic/cases.json').read_text())['cases']
        priorities={0:['TP','FN','TN','FP'],1:['FN','FP','TP','TN'],2:['FP','TN'],3:['TP','FP','FN','TN']}[fold]
        selected=[]
        for category in priorities:
            selected.extend([x for x in examples if x['category']==category])
        selected=selected[:2]
        p('這頁使用 full 設定，5,000 步。案例依事後診斷的判定類型挑選，每種類型取標註順序第一筆；它們用來解釋成功或失敗，不是平均表現的代表性抽樣。')
        for x in selected:
            truth='crack' if x['label'] else '正常'
            result={'TP':'抓到裂痕','FN':'漏檢','FP':'誤報','TN':'正確判正常'}[x['category']]
            img(folder/'diagnostic'/x['file'],f"圖 {figure_num}　{x['file_id']}_{x['object_index']}，GT {truth}，分數 {x['score']:.4f}，門檻 {x['threshold']:.4f}，結果為{result}。左輸入，右異常圖。",2.35)
            figure_num+=1
        p('熱圖由對應 checkpoint 重新產生，分數已與原評估結果比對。不同圖的顏色各自正規化；分類依據是分數與固定門檻。沒有裂縫像素答案，紅色區域不能當成已驗證的裂縫位置。')

    page('完整實驗後的研究結論')
    img(ROOT/'artifacts/experiments/dinomaly-1201/study_summary.png','圖 27　完整四折的解析度與訓練預算比較。AP 取有正例三折的平均，誤報統計另外保留無正例折。虛線為 500 步，實線為 5,000 步。',2.8)
    for arm in ('full','no_noise'):
        small=next(x for x in report['aggregates'] if x['steps']==500 and x['arm']==arm and x['condition']=='native')
        large=next(x for x in report['aggregates'] if x['steps']==5000 and x['arm']==arm and x['condition']=='native')
        p(f"{arm} 在原圖條件下，500 步的 macro AP 為 {small['macro_ap_positive_folds']:.4f}，5,000 步為 {large['macro_ap_positive_folds']:.4f}。較長訓練後，固定門檻共抓到 {large['true_positives']}／{large['positives']} 片裂痕，正常面板誤報 {large['false_positives']}／{large['normals']} 片。")
    p('在本輪單一種子的 5,000 步實驗中，full 在三種解析度的 macro AP 均高於 no_noise；500 步原圖條件則相反。但原圖的平均優勢主要由 fold 1 驅動，fold 0 與 fold 3 的 AP 反而是 no_noise 較高，不能宣稱雜訊在每個場景都有效。兩組在解析度降低時仍明顯退步；短預算的消融也不能直接否定作者的雜訊設計。')
    p('full 的 macro AP 較高，但在這個固定門檻下，no_noise 的召回率較高、正常誤報也較少。兩種評估衡量的問題不同，不能只憑 AP 選擇告警模型。正常校準資料的第 99 百分位，也不保證新場景的正常誤報率只有 1%。若要用於巡檢告警，還需要在訓練側設計校準方式，再用未參與調整的場景驗證。')
    p('目前證據限於這個太陽能板資料集、官方群組切分與單一種子。方法沒有使用 crack 作特徵重建訓練，但評估仍依賴資料集的整片 crack 標註；沒有證明模型找到了物理裂縫，也還沒有同協議的監督式模型比較。因此不把論文移植結果寫成競賽成績提升。')
    p('本輪結果已由獨立匯出程序重新核算逐片 AP、AUROC、門檻與誤報。完整數字與來源在 outputs/dinomaly-1201/verified-1201-report.json；各折保留資料協議、訓練曲線、逐片分數與實際輸出圖片，方便報告時追溯。')

# The method control is appended only after its saved scores pass the paired audit.
control_path=ROOT/'artifacts/experiments/dinomaly-control-1203/control_report.json'
if control_path.exists():
    control=json.loads(control_path.read_text())
    assert control['complete'] and control['paired_identity_verified']
    for paragraph in doc.paragraphs:
        if paragraph.text.startswith('期末報告完整實驗版'):
            paragraph.text='期末報告實驗與方法對照　潘振軒　112306034　2026 年 12 月 3 日'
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

    page('固定條件後的方法比較結果')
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
        img(folder/x['file'],f"圖 {29+i}　第 {fold} 折，{x['file_id']}_{x['object_index']}，GT {truth}。左為輸入，中為 NN 異常圖，右為實際選中的正常訓練樣板 {x['template_file_id']}_{x['template_object_index']}。",2.15)
        p(f"NN 分數 {x['score']:.4f}，門檻 {x['threshold']:.4f}，屬於{'漏檢' if x['category']=='FN' else '誤報'}；同一片的 Dinomaly 分數 {x['dinomaly_score']:.4f}，門檻 {x['dinomaly_threshold']:.4f}，判為{state}。")
    p('案例各取該判定類型的標註順序第一筆，只作事後解釋。原解碼器與 NN 特徵路徑的 teacher 輸出已在這些實際輸入上逐值核對一致，兩種分數也由保存權重與選中樣板重新計算核對。熱圖各自正規化，沒有裂縫像素答案，不能把中間的紅色區域當成真實裂縫輪廓。')
    p('這輪補上簡單方法對照，讓「重建是否比正常樣板參考更有用」成為可驗證的問題。證據仍限於單一種子、三個有正例的驗證折與整片標註；還不能宣稱已證明裂縫定位、跨資料集泛化或競賽分數提升。')

path=OUT/('太陽能板裂痕研究_期末報告完整版.docx' if completed else '太陽能板裂痕研究_期末報告圖文稿.docx')
doc.save(path); print(path)
