"""Image-led experiment report using existing, verified outputs only."""
from pathlib import Path
import json
from PIL import Image,ImageDraw,ImageFont
from docx import Document
from docx.shared import Inches,Pt,RGBColor
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.enum.text import WD_ALIGN_PARAGRAPH,WD_LINE_SPACING

ROOT=Path(__file__).resolve().parents[2];OUT=Path(__file__).resolve().parent
AS=OUT/'visual_assets';AS.mkdir(exist_ok=True)
FONT='/System/Library/Fonts/Supplemental/Arial Unicode.ttf'
def font(n):return ImageFont.truetype(FONT,n)
report=json.loads((ROOT/'artifacts/experiments/dinomaly-control-1203/control_report.json').read_text())
assert report['complete'] and report['paired_identity_verified'] and report['teacher_path_identical']
manifest=[]

def board(fold,case,old,nn_folder,old_folder):
    assert (case['file_id'],case['object_index'],case['label'])==(old['file_id'],old['object_index'],old['label'])
    a=Image.open(nn_folder/case['file']).convert('RGB');b=Image.open(old_folder/old['file']).convert('RGB')
    assert a.size==(1176,392) and b.size==(784,392)
    tiles=[a.crop((0,0,392,392)),b.crop((392,0,784,392)),a.crop((392,0,784,392)),a.crop((784,0,1176,392))]
    labels=['輸入面板','Dinomaly 異常圖','正常樣板 NN 異常圖','NN 選中的正常訓練樣板']
    canvas=Image.new('RGB',(816,888),'white');d=ImageDraw.Draw(canvas)
    for k,(im,label) in enumerate(zip(tiles,labels)):
        x=(k%2)*424;y=(k//2)*452
        d.text((x,y),label,font=font(20),fill='black');canvas.paste(im,(x,y+32))
    path=AS/f'paired_fold{fold}_{case["file_id"]}_{case["object_index"]}.png';canvas.save(path)
    manifest.append(dict(file=path.name,fold=fold,case=case,original=old,source_nn=str((nn_folder/case['file']).relative_to(ROOT)),source_dinomaly=str((old_folder/old['file']).relative_to(ROOT))))
    return path

# A diagram expresses the controlled branch, rather than rasterizing paragraphs.
flow=Image.new('RGB',(1400,690),'white');d=ImageDraw.Draw(flow)
def node(box,title,detail):
    d.rectangle(box,outline='#777777',width=2)
    x1,y1,x2,y2=box
    for offset,text,size in [(20,title,30),(69,detail,23)]:
        d.text(((x1+x2)/2,y1+offset),text,font=font(size),fill='black',anchor='mt')
def arrow(x1,y1,x2,y2):
    d.line((x1,y1,x2,y2),fill='#555555',width=4)
    d.polygon([(x2,y2),(x2-10,y2-16),(x2+10,y2-16)],fill='#555555')
node((370,10,1030,120),'同一片面板與同一組 DINOv2 特徵','相同裁圖 392 × 392　相同凍結權重')
d.line((700,120,700,150,350,150,350,175),fill='#555555',width=4)
d.line((700,150,1050,150,1050,175),fill='#555555',width=4)
node((30,175,670,300),'Dinomaly','正常資料訓練的解碼器重建特徵')
node((730,175,1370,300),'正常樣板最近鄰','從相同正常訓練物件挑選參考特徵')
d.text((700,330),'唯一替換　參考特徵的產生方式',font=font(28),fill='#17648d',anchor='mt')
d.line((350,300,350,395,700,395),fill='#555555',width=4)
d.line((1050,300,1050,395,700,395),fill='#555555',width=4);arrow(700,395,700,425)
node((290,425,1110,535),'相同異常評分管線','cosine 異常圖 → 平滑 → top 1% 分數')
arrow(700,535,700,565)
d.text((700,590),'相同正常校準物件與 P99 規則 → 同一批驗證物件',font=font(29),fill='black',anchor='mt')
flow.save(AS/'controlled_flow.png')

# Confusion matrices retain the misses and false alarms alongside the ranking result.
conf=Image.new('RGB',(1300,1280),'white');d=ImageDraw.Draw(conf)
for j,(key,name) in enumerate([('dinomaly','Dinomaly full 5000'),('normal_template_nn','正常樣板 NN')]):
    v=report['aggregate'][key];y0=30+j*620
    d.text((650,y0),name,font=font(39),fill='black',anchor='mt')
    d.text((650,y0+60),f"抓到裂痕 {v['recall']:.2%}　正常誤報率 {v['false_positive_rate']:.2%}",font=font(27),fill='black',anchor='mt')
    d.text((610,y0+125),'判為正常',font=font(27),fill='black',anchor='mt');d.text((1035,y0+125),'判為裂痕',font=font(27),fill='black',anchor='mt')
    for row,label in enumerate(['實際正常','實際裂痕']):d.text((95,y0+245+row*180),label,font=font(28),fill='black',anchor='mm')
    values=[[v['negatives']-v['false_positives'],v['false_positives']],[v['positives']-v['true_positives'],v['true_positives']]]
    names=[['正確判正常','誤報'],['漏檢','抓到裂痕']]
    for row in range(2):
        for col in range(2):
            x=395+col*425;y=y0+170+row*180
            d.rectangle((x,y,x+410,y+165),fill='#edf3f7' if row==col else '#f7ebe4',outline='#d9d9d9',width=2)
            d.text((x+205,y+42),names[row][col],font=font(27),fill='black',anchor='mt')
            d.text((x+205,y+88),f'{values[row][col]:,}',font=font(45),fill='black',anchor='mt')
conf.save(AS/'operating_point.png')

doc=Document();sec=doc.sections[0]
sec.page_width=Inches(8.5);sec.page_height=Inches(11)
sec.top_margin=sec.bottom_margin=Inches(.55);sec.left_margin=sec.right_margin=Inches(.75)
for name,size in [('Normal',10),('Title',23),('Heading 1',18),('Caption',9)]:
    st=doc.styles[name];st.font.name='Arial Unicode MS';st.font.size=Pt(size);st.font.color.rgb=RGBColor(0,0,0)
    st.element.get_or_add_rPr().rFonts.set(qn('w:eastAsia'),'Arial Unicode MS')
    st.paragraph_format.space_after=Pt(6);st.paragraph_format.line_spacing=1.1
    borders=st.element.xpath('./w:pPr/w:pBdr')
    for border in borders:border.getparent().remove(border)
doc.core_properties.author='潘振軒';doc.core_properties.title='太陽能板裂痕實驗圖像報告'
f=sec.footer.paragraphs[0];f.alignment=WD_ALIGN_PARAGRAPH.RIGHT
field=OxmlElement('w:fldSimple');field.set(qn('w:instr'),'PAGE');f._p.append(field)
page_count=0;areas=[]
def page(title,first=False):
    global page_count
    if page_count:doc.add_page_break()
    doc.add_paragraph(title,'Title' if first else 'Heading 1');page_count+=1;areas.append(0.)
def text(s):doc.add_paragraph(s)
def picture(path,caption,maxheight=7.45,width=7):
    im=Image.open(path);w=min(width,maxheight*im.width/im.height);h=w*im.height/im.width
    p=doc.add_paragraph();p.alignment=WD_ALIGN_PARAGRAPH.CENTER;p.paragraph_format.space_before=Pt(6);p.paragraph_format.space_after=Pt(4)
    p.paragraph_format.line_spacing=Pt(h*72+4);p.paragraph_format.line_spacing_rule=WD_LINE_SPACING.AT_LEAST
    shape=p.add_run().add_picture(str(path),width=Inches(w));shape._inline.docPr.set('descr',caption)
    doc.add_paragraph(caption,'Caption');areas[-1]+=w*h

page('太陽能板裂痕實驗圖像報告',True)
text('潘振軒　112306034　2026 年 12 月 3 日')
picture(OUT/'assets/crack_pair_0.png','背景案例 train_0135：左為 crack 標註面板，右為相鄰正常面板；標的是整片面板，沒有裂縫像素答案。',5.8)
text('研究問題：相同預訓練特徵下，學習式重建是否比正常樣板參考更有助於辨識 crack 標註面板？')
text('Dinomaly 的排序較好，但固定校準規則仍漏掉多數裂痕。以下以真實輸出、同片比較與統計圖說明。')

page('只替換參考特徵的產生方式')
picture(OUT/'assets/dinomaly_author_main_flow.png','Dinomaly 作者架構圖：凍結 encoder，利用正常資料訓練重建路徑。來源 Guo et al.，CVPR 2025；作者圖，非本研究結果。',3.25)
picture(AS/'controlled_flow.png','本輪方法對照：相同正常資料集合，替換重建與整片樣板參考；NN 沒有梯度訓練，不宣稱計算成本相同。',3.5)
text('四折官方場景分組、seed 1、正常 fit 最多4096片、校準最多512片、相同特徵融合與 float32/TF32。數值門檻各依同一 P99 規則校準，驗證分數不用於調參。')

page('排序改善與誤報分布一起看')
picture(ROOT/'artifacts/experiments/dinomaly-control-1203/control_summary.png','原圖主比較：三個正例折 Dinomaly 的 AP 皆較高；無正例 fold 2 的正常誤報仍保留。',3.05)
picture(ROOT/'artifacts/experiments/dinomaly-1201/study_summary.png','既有研究診斷：較長預算與合成解析度退化。這些是前輪結果，沒有加入本輪最近鄰控制的變因。',3.5)
text('原圖 macro AP：Dinomaly 0.715，正常樣板 NN 0.210。AP 平均有正例三折；352片裂痕高度集中於 fold 0，只有一個種子。')
text('前輪 full/no_noise 的平均優勢由 fold 1 驅動；500/5000步亦改變 warmup/cosine 排程，不能解讀為純步數因果效果。')

plans=[(3,'train_0007',3,'Dinomaly 抓到但正常樣板漏掉'),(3,'train_0007',0,'正常面板被樣板方法誤報'),(0,'train_0001',0,'兩種方法都漏掉的裂痕'),(1,'train_0136',6,'另一個場景仍有共同漏檢'),(0,'train_0001',1,'正常面板也會出現熱圖反應'),(1,'train_0003',0,'另一場景的正常面板對照'),(2,'train_0005',0,'無正例場景中的正常面板')]
for fold,fid,index,title in plans:
    nn_folder=ROOT/f'outputs/dinomaly-control-1203/controlled-nn-1201/fold{fold}/diagnostic'
    old_folder=ROOT/f'outputs/dinomaly-1201/verified-1201-{"a" if fold in (0,2) else "b"}/full5000-official/fold{fold}/full/diagnostic'
    c=next(c for c in json.loads((nn_folder/'cases.json').read_text())['cases'] if c['file_id']==fid and c['object_index']==index)
    old=next(c for c in json.loads((old_folder/'cases.json').read_text())['cases'] if c['file_id']==fid and c['object_index']==index)
    page(title)
    picture(board(fold,c,old,nn_folder,old_folder),f"第{fold}折 {fid}_{index}，GT {'crack' if c['label'] else '正常'}；正常參考為 {c['template_file_id']}_{c['template_object_index']}。",7.45)
    dp='裂痕' if c['dinomaly_score']>c['dinomaly_threshold'] else '正常';np='裂痕' if c['score']>c['threshold'] else '正常'
    text(f"Dinomaly {c['dinomaly_score']:.4f}／門檻 {c['dinomaly_threshold']:.4f} → {dp}；NN {c['score']:.4f}／門檻 {c['threshold']:.4f} → {np}。")
    text('各圖色階獨立正規化，紅色不是已驗證的裂縫位置。案例為事後診斷，不能代替整體統計。')

page('Dinomaly 也會對正常面板誤報')
for fold,category in [(2,'FP'),(1,'FP')]:
    folder=ROOT/f'outputs/dinomaly-1201/verified-1201-{"a" if fold in (0,2) else "b"}/full5000-official/fold{fold}/full/diagnostic'
    c=next(c for c in json.loads((folder/'cases.json').read_text())['cases'] if c['category']==category)
    picture(folder/c['file'],f"第{fold}折 {c['file_id']}_{c['object_index']}，GT正常；分數 {c['score']:.4f} > 門檻 {c['threshold']:.4f}，誤報。左輸入，右Dinomaly異常圖。",3.5)
text('Dinomaly 的600片正常誤報中，584片來自無裂痕正例的 fold 2；校準的P99不保證新場景誤報率為1%。')

page('抓到裂痕與判對正常都要檢查')
for fold,category in [(0,'TP'),(2,'TN')]:
    folder=ROOT/f'outputs/dinomaly-1201/verified-1201-{"a" if fold in (0,2) else "b"}/full5000-official/fold{fold}/full/diagnostic'
    c=next(c for c in json.loads((folder/'cases.json').read_text())['cases'] if c['category']==category)
    picture(folder/c['file'],f"第{fold}折 {c['file_id']}_{c['object_index']}，GT {'crack' if c['label'] else '正常'}；分數 {c['score']:.4f}，門檻 {c['threshold']:.4f}，{'抓到裂痕' if category=='TP' else '正確判正常'}。左輸入，右異常圖。",3.5)
text('每種判定類型取標註順序第一筆。熱圖用來解釋模型反應，分類是否正確仍依整片標籤與校準門檻判定。')

page('排序較好仍不等於可靠告警')
picture(AS/'operating_point.png','相同正常P99校準規則的四折判定總計。顏色區分正確與錯誤格子，不表示數值強度。',6.65)
text('Dinomaly 多抓到14片裂痕，也多誤報137片正常面板；兩者仍漏掉大多數裂痕。不能宣稱全面勝出、物理裂縫定位或競賽分數提升。')
text('資料與核算：control_report.json、study_report.json；逐片分數與案例保存在對應實驗附件。11個NN案例已重算，teacher路徑逐值一致，分數差小於2e-4。')
text('論文：Guo et al. Dinomaly. CVPR 2025, pp. 20405–20415。作者程式 github.com/guojiajeremy/Dinomaly，固定版 1f252be03a918789b19848f0ca37166e7c28dada。全部面板與熱圖均來自既有真實輸出，沒有生成式案例圖。')

path=OUT/'太陽能板裂痕實驗_圖像版.docx';doc.save(path)
(AS/'sources.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2))
print(json.dumps(dict(path=str(path),planned_pages=page_count,inline_images=len(doc.inline_shapes),image_area_fraction_of_content=round(sum(areas)/(page_count*7*9.9),3)),ensure_ascii=False))
