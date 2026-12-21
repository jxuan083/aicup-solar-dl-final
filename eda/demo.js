// Uploads stay separate from the immutable atlas and its panel counts.
const refCount=REFERENCES.ids.length;
$("coverage").textContent="參考照片 "+refCount.toLocaleString("en-US")+" 張"+
  (refCount===2788?"（缺 test EO）。":"。");
let referenceRows;
function allReferences(){
  if(referenceRows) return referenceRows;
  const bytes=Uint8Array.from(atob(REFERENCES.f16),c=>c.charCodeAt(0));
  const half=new DataView(bytes.buffer);
  function float(i){
    const h=half.getUint16(i*2,true), exponent=h>>10&31;
    return (h>>15?-1:1)*(exponent?1024+(h&1023):h&1023)*2**((exponent||1)-25);
  }
  referenceRows=REFERENCES.ids.map((id,i)=>{
    const photo=byId.get(id);
    const vector=Float32Array.from({length:768},(_,k)=>float(i*768+k));
    return {photo,vector,norm:Math.hypot(...vector),groups:DATA.slices.filter(s=>inSlice(photo,s))};
  });
  return referenceRows;
}

function locate(photo){
  const ranked=[];
  for(const row of allReferences()){
    if(row.photo.m!==photo.m) continue;
    let dot=0;
    for(let i=0;i<768;i++) dot+=row.vector[i]*photo.vector[i];
    ranked.push({...row,score:dot/row.norm});
  }
  ranked.sort((a,b)=>b.score-a.score);
  const top=ranked.slice(0,15);
  const weight=r=>Math.max(0,r.score);
  const total=d3.sum(top,weight);
  for(const axis of ["u","v"]){
    photo[axis]=total?d3.sum(top,r=>weight(r)*r.photo[axis])/total:d3.mean(top,r=>r.photo[axis]);
  }
  photo.sim=ranked.find(r=>r.photo.s==="train").score;
  // Test photos have no panel labels. Vote separately among labelled neighbours.
  const votes=new Map();
  for(const r of ranked.filter(r=>r.groups.length).slice(0,15)){
    for(const s of r.groups) votes.set(s,(votes.get(s)||0)+weight(r)/r.groups.length);
  }
  photo.slice=d3.greatest(votes,entry=>entry[1])[0];
}

async function walk(entry){
  if(entry.isFile){
    const file=await new Promise((ok,fail)=>entry.file(ok,fail));
    return [[entry.fullPath,file]];
  }
  const reader=entry.createReader(), files=[];
  while(true){
    const items=await new Promise((ok,fail)=>reader.readEntries(ok,fail));
    if(!items.length) return files;
    for(const child of items) files.push(...await walk(child));
  }
}

async function unzip(blob){
  const archive=await JSZip.loadAsync(blob);
  const entries=[];
  for(const f of Object.values(archive.files)){
    if(!f.dir && !f.name.includes("__MACOSX/")) entries.push([f.name,await f.async("blob")]);
  }
  return entries;
}

function shapes(items,sx=1,sy=1){
  return items.map(item=>{
    let points=item.points.map(([x,y])=>[x*sx,y*sy]);
    if(points.length===2){
      const [[a,b],[c,d]]=points;
      points=[[a,b],[c,b],[c,d],[a,d]];
    }
    const score=item.score??item.confidence;
    if(!points.length||!points.flat().every(Number.isFinite)||(score!=null&&(!Number.isFinite(score)||score<0||score>1)))
      throw Error("標註座標或預測分數錯誤");
    return {label:item.label,points,score,box:bounds({points})};
  });
}

async function decode(entries){
  const files=new Map();
  for(const [path,file] of entries){
    const key=path.replaceAll("\\","/").match(/(?:^|\/)((?:gt|images|heat)\/[^/]+|(?:embeddings|pred)\.json)$/)?.[1];
    if(!key) continue;
    if(files.has(key)) throw Error("有重複的檔名："+key);
    files.set(key,file);
  }
  const read=async path=>files.has(path)?JSON.parse(await files.get(path).text()):null;
  const records=await read("embeddings.json"), pred=await read("pred.json");
  const source=(await files.get("heat/SOURCE.txt")?.text())?.trim();
  const names=[...files.keys()].filter(k=>/^images\/.+\.jpg$/i.test(k));
  if(!names.length || !records || Object.keys(records).length!==names.length)
    throw Error("請確認 images/ 內的 JPG 與 embeddings.json 逐一對應。");
  const batch=[];
  for(const [name,{modality:m,path,vector}] of Object.entries(records)){
    if(!/^[\p{L}\p{N} _.()-]+$/u.test(name)||!["IR","EO"].includes(m)||!Array.isArray(vector)||
       vector.length!==768||!vector.every(Number.isFinite)||Math.abs(Math.hypot(...vector)-1)>.001)
      throw Error("請確認檔名、模態與 768 維單位向量："+name);
    const file=files.get("images/"+name+".jpg");
    if(!file) throw Error("找不到照片："+name);
    const img=await createImageBitmap(file);
    const label=await read("gt/"+name+".json");
    const gt=label&&shapes(label.shapes,img.width/(label.imageWidth||img.width),img.height/(label.imageHeight||img.height));
    const predictions=pred?.[path] && shapes(pred[path]);
    const png=files.get("heat/"+name+".png");
    let heat=null;
    if(png && source){
      const raw=await createImageBitmap(png);
      if(Math.abs((raw.width/raw.height)/(img.width/img.height)-1)<.01){
        heat=await createImageBitmap(raw,{resizeWidth:img.width,resizeHeight:img.height});
      }
      raw.close();
    }
    const thumb=document.createElement("canvas");
    thumb.width=160; thumb.height=128;
    thumb.getContext("2d").drawImage(img,0,0,160,128);
    let sat=0,count=0;
    const rgb=pixels(thumb);
    for(let i=0;i<rgb.length;i+=4){
      const hi=Math.max(rgb[i],rgb[i+1],rgb[i+2]);
      if(hi>8){count++;sat+=hi-Math.min(rgb[i],rgb[i+1],rgb[i+2]);}
    }
    thumb.width=320; thumb.height=Math.round(img.height/img.width*320);
    thumb.getContext("2d").drawImage(img,0,0,thumb.width,thumb.height);
    const photo={id:"upload/"+m+"/"+name,m,f:name,s:"upload",vector,t:thumb.toDataURL("image/jpeg"),
      p:m==="IR"&&sat/count>30,layers:[img,gt,predictions,heat,source]};
    locate(photo);
    batch.push(photo);
  }
  return batch;
}

let loading,stage=0,timer;
function loadPack(getEntries){
  if(loading) return loading;
  $("packError").textContent="";
  $("summary").textContent="讀取照片與向量中…";
  loading=(async()=>{
    try {
      const batch=await decode(await getEntries());
      pause();
      for(const p of uploads){
        byId.delete(p.id); p.layers[0].close(); p.layers[3]?.close();
      }
      uploads=batch;
      uploads.forEach(p=>byId.set(p.id,p));
      queue.clear(); showQueue();
      togglePlacement(false);
      $("sample").replaceChildren(...batch.map(p=>new Option(p.m+" / "+p.f+(p.p?" · 偽色":"")+(p.layers[1]?" · GT":""),p.id)));
      const counts=["原圖","GT","預測","熱圖"].map((name,i)=>name+" "+batch.filter(p=>p.layers[i]).length);
      const mods=["IR","EO"].map(m=>m+" "+batch.filter(p=>p.m===m).length);
      $("summary").textContent=batch.length+" 張　"+mods.join(" / ")+"　｜　"+counts.join(" · ")+" · 向量 "+batch.length;
      $("flow").hidden=false;
      pipeline(0);
      return true;
    }catch(e){
      $("summary").textContent="";
      $("packError").textContent="載入失敗 · "+e.message;
      return false;
    }finally{ loading=null; }
  })();
  return loading;
}
for(const id of ["folder","zip"]){
  $(id==="zip"?"chooseZip":"chooseFolder").onclick=()=>$(id).click();
  $(id).onchange=e=>{
    const files=[...e.target.files];
    if(files.length) loadPack(()=>id==="zip"?unzip(files[0]):files.map(f=>[f.webkitRelativePath,f]));
    e.target.value="";
  };
}
$("drop").ondragover=e=>{e.preventDefault();$("drop").classList.add("over");};
$("drop").ondragleave=()=>$("drop").classList.remove("over");
$("drop").ondrop=e=>{
  e.preventDefault(); $("drop").classList.remove("over");
  const file=e.dataTransfer.files[0], entries=[...e.dataTransfer.items].map(i=>i.webkitGetAsEntry());
  loadPack(async()=>/\.zip$/i.test(file?.name)?unzip(file):(await Promise.all(entries.map(walk))).flat());
};
function fallback(){
  return loadPack(async()=>{
    if(bundle) return unzip(Uint8Array.from(atob(bundle.zip),c=>c.charCodeAt(0)));
    if(location.protocol==="file:") throw Error("直接開檔請使用 solarlens-offline.html，或在此選擇示範 ZIP。");
    const res=await fetch("demo_upload.zip");
    if(!res.ok) throw Error("請提供 demo_upload.zip 或開啟 solarlens-offline.html");
    return unzip(await res.blob());
  });
}
$("fallback").onclick=fallback;

function togglePlacement(on){
  placed=on;
  $("placed").hidden=!on;
  const mod=on?byId.get($("sample").value)?.m||uploads[0].m:state.mod;
  document.querySelector('#modSeg [data-v="'+mod+'"]').click();
  if(on){
    gallery(uploads.filter(d=>d.m===mod),"上傳的照片 · 點選以檢視圖層");
    gPts.selectAll(".uploaded").attr("cy",-12).transition().duration(850).attr("cy",d=>y(d.v));
    if(!tour) $("map").scrollIntoView({behavior:"smooth"});
  }
  placedSummary();
}
// Which slices the uploads landed in; stays visible until the user clears the placement.
function placedSummary(){
  const host=$("placedSlices");
  host.textContent="";
  if(!placed) return;
  const counts=d3.rollups(uploads,v=>v.length,p=>p.slice).sort((a,b)=>b[1]-a[1]);
  host.append("落點切片（估計）：");
  for(const [s,n] of counts){
    const b=host.appendChild(document.createElement("button"));
    b.textContent=s.id+" × "+n+" 張";
    b.onclick=()=>focusSlice2(s);
  }
}
function focusSlice2(s){
  if(state.mod!==s.modality) document.querySelector('#modSeg [data-v="'+s.modality+'"]').click();
  if(state.slice!==s) pickSlice(s);
}
function pipeline(n){
  stage=n;
  if(n===3&&!placed) togglePlacement(true);
  const p=byId.get($("sample").value), img=p.layers[0];

  $("original").src=p.t;
  const patch=$("patches").getContext("2d"), chart=$("vector").getContext("2d");
  // DINOv2: shortest edge 256, centre crop 224, patch size 14.
  const k=Math.min(img.width,img.height)/256;
  for(let i=0;i<256;i++){
    const a=i%16,b=i>>4;
    patch.drawImage(img,(img.width-224*k)/2+a*14*k,(img.height-224*k)/2+b*14*k,14*k,14*k,a*16,b*16,15,15);
  }
  const max=d3.max(p.vector,Math.abs);
  p.vector.forEach((v,i)=>{
    chart.fillStyle=d3.interpolatePRGn(.5+.5*Math.sign(v)*Math.sqrt(Math.abs(v)/max));
    chart.fillRect(i%32*10,(i>>5)*10,9,9);
  });
  [...$("stages").children].forEach((el,i)=>{
    el.classList.toggle("pending",i>n);
    el.classList.toggle("active",i===n);
  });
  $("caption").textContent="向量由模型端事前輸出 · "+[
    "從上傳的照片開始，選單可切換照片。",
    "中央裁切為 224 × 224 像素，每塊為 14 × 14 像素。",
    "CLS 與小塊平均各 384 維，串接後 L2 正規化。紫為負、綠為正，深色代表絕對值較大。",
    "依最近鄰落點，未重跑 UMAP"
  ][n];
  $("prevStage").disabled=n===0;
  $("nextStage").disabled=n===3||(tour===2&&n===2);
  $("play").textContent=timer?"暫停":n?"重播":"開始分析";
}
function pause(){clearInterval(timer);timer=null;}
function play(last){
  pause();
  timer=setInterval(()=>{if(stage+1===last) pause(); pipeline(stage+1);},1500);
  pipeline(0);
}
$("play").onclick=()=>{if(timer){pause();pipeline(stage);}else play(tour?2:3);};
$("prevStage").onclick=()=>{pause();pipeline(stage-1);};
$("nextStage").onclick=()=>{pause();pipeline(stage+1);};
$("sample").onchange=()=>{pause();pipeline(0);};
$("rewind").onclick=()=>{pause();pipeline(2);$("flow").scrollIntoView({block:"center"});};
$("unplace").onclick=()=>{pause();togglePlacement(false);pipeline(2);};
$("showUploads").onclick=()=>{
  gallery(uploads.filter(p=>p.m===state.mod),"上傳的照片");
  $("gallery").scrollIntoView({block:"center"});
};

function showGrid(s){
  $("attribution").hidden=!s;
  if(!s) return;
  const count=assets.grids?.[s.id];
  $("gridName").textContent=s.id+(count?" · "+count+" 片":"");
  $("heatGrid").hidden=!count;
  if(count) $("heatGrid").src=assets.embedded?.[s.id]||"inspector/mosaic/"+s.id+".jpg";
  $("gridSource").textContent=count?"拼貼來源 · "+assets.heatSource:"未提供這群面板的熱圖拼貼";
}
function heatPreview(p){
  const [img,,,heat,source]=p.layers;
  const c=$("heatSample"), context=c.getContext("2d");
  c.width=img.width; c.height=img.height;
  context.drawImage(img,0,0);
  if(heat){
    const overlay=context.getImageData(0,0,c.width,c.height), raw=pixels(heat);
    for(let i=0;i<raw.length;i+=4){
      const rgb=tables.viridis[raw[i]];
      overlay.data.set([rgb.r,rgb.g,rgb.b,155],i);
    }
    const layer=document.createElement("canvas");
    layer.width=c.width; layer.height=c.height;
    layer.getContext("2d").putImageData(overlay,0,0);
    context.drawImage(layer,0,0);
  }
  $("heatName").textContent=p.id+" · "+(heat?source:"缺少熱圖或來源，僅顯示原圖");
}

let queue=new Set(Object.keys(marks).filter(id=>marks[id]==="虛假"));
const labels={"核心":"core","虛假":"spurious","標註有雜訊":"noisy"};
function requestFor(id){
  const s=sliceById.get(id);
  const batch=uploads.filter(p=>p.slice===s);
  const image_ids=batch.length?batch.filter(p=>p.layers[3]).map(p=>p.id):
    s.files.map(f=>"train/"+s.modality+"/"+f).filter(k=>assets.images[k]?.includes("heat"));
  const model=batch.length?batch[0].layers[4]:assets.heatSource;
  return {model,row:{slice_id:id,label:labels[marks[id]],image_ids,core_mask:{source:"heatmap",keep_top_percent:20}}};
}
function enqueue(s){
  queue.add(s.id);
  showQueue();
  if(!tour){
    if(!$("inspector").hidden) $("back").click();
    $("queue").scrollIntoView({block:"center"});
  }
}
function showQueue(){
  const list=$("requests");
  list.textContent=queue.size?"":"尚未加入切片";
  const items=Array.from(queue,requestFor);
  const models=new Set(items.map(i=>i.model));
  for(const {row} of items){
    const line=list.appendChild(document.createElement("div"));
    line.className="tools";
    line.textContent=row.slice_id+"　"+(marks[row.slice_id]||"請先標註")+"　·　"+row.image_ids.length+" 張有熱圖的照片";
    const remove=line.appendChild(document.createElement("button"));
    remove.textContent="移除";
    remove.onclick=()=>{queue.delete(row.slice_id);showQueue();};
  }
  const model=items[0]?.model;
  $("queueSource").textContent=!items.length?"":models.size>1?"不同來源模型請分開匯出":
    !model||items.some(i=>!i.row.image_ids.length)?"缺少熱圖或來源，無法產生核心遮罩":"熱圖來源 · "+model;
  $("download").disabled=!model||models.size!==1||items.some(i=>!i.row.label||!i.row.image_ids.length);
  $("download").onclick=()=>{
    const payload={created:new Date().toISOString(),model,slices:items.map(i=>i.row)};
    const a=document.createElement("a");
    a.href=URL.createObjectURL(new Blob([JSON.stringify(payload,null,2)],{type:"application/json"}));
    a.download="retrain_request.json";a.click();
    setTimeout(()=>URL.revokeObjectURL(a.href),1000);
  };
}
showQueue();

const steps=[
  ["drop","輸入：資料集＋訓練好的模型，不需 metadata","拖進模型跑完的結果資料夾"],
  ["flow","特徵擷取","每張照片變成 768 維向量（模型端事前輸出）"],
  ["map","表徵空間","新照片落在最像的舊照片旁邊（最近鄰落點），綠圈會一直留在地圖上"],
  ["map","表徵空間全貌（UMAP）","3,484 張照片，相似的聚在一起，偽色 IR 自成一群"],
  ["mainViews","切片發現（Slice Finding）＋多視圖連動","面積＝張數、顏色＝瑕疵比例；點一邊，另一邊同步亮起"],
  ["attribution","歸因圖（Grad-CAM）＋Attribution Mosaic","單張看模型在看哪；整群熱圖拼在一起看共通點"],
  ["slices","切片標註（核心／虛假）＋虛假性擴散","請在下方把這群標為「虛假」，會自動加入再訓練清單；相近的群會亮起「建議檢查」"],
  ["queue","CoRM 再訓練","虛假區域加雜訊再訓練，匯出清單，下一步離線執行"]
];
function align(){
  if(!tour) return;
  const r=$(steps[tour-1][0]).getBoundingClientRect();
  Object.assign($("spot").style,{left:r.left-6+"px",top:r.top-6+"px",width:r.width+12+"px",height:r.height+12+"px"});
}
const observer=new ResizeObserver(align);
window.addEventListener("resize",align);
window.addEventListener("scroll",align);
let savedTour, changing=false;
function exitTour(){
  pause(); observer.disconnect();
  tour=0;
  delete document.body.dataset.tour;
  $("tourCard").hidden=$("spot").hidden=true;
  // The tour only guides; marks, queue and placement made during it are kept.
  document.querySelector('#colorSeg [data-v="'+savedTour.color+'"]').click();
  if(uploads.length) pipeline(placed?3:stage);
  drawTiles(); showQueue();
}
async function go(n){
  if((!tour&&n!==1)||changing) return;
  if(n>8){exitTour();return;}
  if(n<1) return;
  changing=true;
  try{
    if(!tour){
      savedTour={color:state.color};
      $("back").click();
    }
    if(n>1){
      await ready;
      if(loading) await loading;
      if(!tour) return;
      if(!uploads.length && !await fallback()) return;
      if(!tour) return;
    }
    const previous=tour;
    pause();
    tour=n;
    document.body.dataset.tour=n;
    window.scrollTo(0,0);
    $("tourCard").hidden=$("spot").hidden=false;
    const [id,concept,practice]=steps[n-1];
    $("concept").textContent=n+" / 8　"+concept;
    const p=byId.get($("sample").value)||uploads[0];
    const landed=p&&placed?"這批照片落在 "+[...new Set(uploads.map(u=>u.slice.id))].join("、")+"（估計）。":"";
    $("practice").textContent=n===8&&!queue.size?"清單還是空的：回上一步把切片標為「虛假」":
      (n===3||n===5)&&landed?practice+"　"+landed:practice;
    $("tourBack").disabled=n===1;
    $("tourNext").textContent=n===8?"完成":"→";
    if(n===2) play(2);
    if(n===3) pipeline(3);
    if(n>=4 && n<8){
      if(!placed) pipeline(3);
      if(state.mod!==p.m) document.querySelector('#modSeg [data-v="'+p.m+'"]').click();
      document.querySelector('#colorSeg [data-v="'+(n===4?"pseudo":"split")+'"]').click();
      if(n===4){
        if(state.slice) clearSlice();
        $("mapSvg").animate([{opacity:0,transform:"scale(.82)"},{opacity:1,transform:"scale(1)"}],{duration:700});
      }
      if(n>=5){
        focusSlice2(p.slice);
        if(n===6) heatPreview(p);
      }
    }
    observer.disconnect(); observer.observe($(id)); align();
  }finally{changing=false;}
}
$("tourStart").onclick=()=>go(1);
$("tourBack").onclick=()=>go(tour-1);
$("tourNext").onclick=()=>go(tour+1);
$("exit").onclick=exitTour;
document.addEventListener("keydown",e=>{
  if(!tour) return;
  if(e.key==="Escape") exitTour();
  else if(e.key==="ArrowRight") go(tour+1);
  else if(e.key==="ArrowLeft") go(tour-1);
  else return;
  e.preventDefault(); e.stopImmediatePropagation();
},true);
if(new URLSearchParams(location.search).get("demo")==="1") queueMicrotask(()=>go(1));

