// Start a static HTTP server at artifacts/visuals, then run node eda/demo_qa.cjs [base URL].
const {chromium}=require("playwright");
const path=require("node:path"), assert=require("node:assert/strict");
const root=path.resolve(__dirname,"../artifacts/visuals");
const qa=path.join(root,"inspector/qa");
const base=process.argv[2]||"http://127.0.0.1:8000";
require("node:fs").mkdirSync(qa,{recursive:true});
const errors=[];
(async()=>{
  const browser=await chromium.launch({executablePath:process.env.CHROME,headless:true});
  try{
    const p=await browser.newPage({viewport:{width:1366,height:768}});
    p.setDefaultTimeout(15000);
    p.on("console",m=>{if(m.type()==="error"){console.log(m.text());errors.push(m.text());}});
    p.on("pageerror",e=>{console.log(e);errors.push(e.message);});
    await p.route("**/*",r=>{
      if(new URL(r.request().url()).origin===base) return r.continue();
      errors.push(r.request().url());return r.abort();
    });
    const click=id=>p.click("#"+id), key=k=>p.keyboard.press(k), ev=f=>p.evaluate(f);
    const shot=name=>p.screenshot({path:path.join(qa,"demo-"+name+".png")});
    const waitPack=async()=>{
      await p.waitForFunction(()=>uploads.length===15&&!loading);
      console.log(await p.textContent("#summary"));
      assert(await ev(()=>uploads.filter(p=>p.p).length===10&&uploads.filter(p=>p.layers[1]).length===5
        &&uploads.every(p=>p.layers[3]&&!p.layers[2]&&p.slice.modality===p.m&&Number.isFinite(p.u+p.v))));
    };
    const url=base+"/solarlens.html";
    // Missing optional layers must not block placement or inspection.
    await p.goto(url);
    await ev(async()=>{
      const entries=await unzip(await (await fetch("demo_upload.zip")).blob());
      await loadPack(()=>entries.filter(([name])=>name.startsWith("images/")||name==="embeddings.json"));
      pipeline(3);inspect(uploads[0]);
    });
    await p.waitForFunction(()=>frame.img);
    assert(await ev(()=>["heat","gt","pred"].every(k=>$(k).disabled&&$(k+"Reason").textContent)));
    for(const input of ["folder","zip","fallback"]){
      await p.goto(url);
      if(input==="fallback") await click(input);
      else await p.setInputFiles("#"+input,path.join(root,"demo_upload"+(input==="zip"?".zip":"")));
      await waitPack();
      await click("nextStage");await click("nextStage");await click("prevStage");
      assert.equal(await ev(()=>stage),1);
      await click("nextStage");await click("nextStage");
      await p.waitForTimeout(1100);
      assert.equal(await p.locator(".uploaded").count(),15);
      assert(await p.locator(".incoming").count()>0);
      await click("rewind");
      assert(await ev(()=>stage===2&&!placed));
    }
    // Chromium's native file drag also exercises DirectoryEntry.readEntries().
    const cdp=await p.context().newCDPSession(p);
    for(const suffix of ["",".zip"]){
      await p.goto(url);
      const box=await p.locator("#drop").boundingBox();
      for(const type of ["dragEnter","dragOver","drop"]){
        await cdp.send("Input.dispatchDragEvent",{type,x:box.x+20,y:box.y+20,
          data:{items:[],files:[path.join(root,"demo_upload"+suffix)],dragOperationsMask:1}});
      }
      await waitPack();
    }
    await click("play");await p.mouse.move(0,0);
    await p.waitForFunction(()=>stage===3);
    await p.waitForTimeout(1000);
    assert(await ev(()=>uploads.every(photo=>{
      const ranked=allReferences().filter(r=>r.photo.m===photo.m).map(r=>({
        ref:r.photo, score:d3.sum(photo.vector,(v,i)=>v*r.vector[i])/Math.hypot(...r.vector)
      })).sort((a,b)=>b.score-a.score).slice(0,15);
      return ranked[0].ref.f===photo.f && ranked[0].score>.999 &&
        ["u","v"].every(k=>Math.abs(photo[k]-d3.sum(ranked,r=>r.score*r.ref[k])/d3.sum(ranked,r=>r.score))<1e-8);
    })));
    await shot("placement");
    await click("showUploads");
    await p.locator("#galGrid figure").filter({hasText:"train_"}).first().click();
    await p.waitForFunction(()=>frame.heat&&frame.gt);
    assert(await ev(()=>state.photo.s==="upload"&&$("pred").disabled&&$("predReason").textContent));
    await click("gt");await click("heat");await click("compare");
    await p.selectOption("#inspectMark select",{label:"虛假"});
    await shot("inspector");
    await click("inspectMark button");
    const download=p.waitForEvent("download");
    await click("download");
    const file=await download;
    assert.equal(file.suggestedFilename(),"retrain_request.json");
    const payload=JSON.parse(require("fs").readFileSync(await file.path()));
    assert(Date.parse(payload.created)&&payload.model.includes("DINOv2"));
    const row=payload.slices[0];
    assert(row.label==="spurious"&&row.image_ids.length&&row.image_ids.every(k=>k.startsWith("upload/IR/")));
    assert.deepEqual(row.core_mask,{source:"heatmap",keep_top_percent:20});
    await p.mouse.move(0,0);
    await p.locator(".incoming").first().click();
    await p.waitForFunction(()=>$("heatGrid").naturalWidth>0);
    await p.locator("#attribution").scrollIntoViewIfNeeded();
    await shot("mosaic");
    assert(await ev(()=>DATA.slices.every(s=>assets.grids[s.id]===s.n)));
    console.log("manual flows pass");
    for(const [width,height] of [[1366,768],[1920,1080]]){
      await p.setViewportSize({width,height});
      await p.goto(width===1366?url+"?demo=1":base+"/solarlens-offline.html");
      if(width===1920) await click("tourStart");
      await p.mouse.move(0,0);
      for(let n=1;n<=8;n++){
        if(n>1) await key("ArrowRight");
        await p.waitForFunction(n=>tour===n,n);
        if(n===2) await p.waitForFunction(()=>stage===2);
        if(n===3||n===4) await p.waitForTimeout(1000);
        if(n===6) await p.waitForFunction(()=>$("heatGrid").naturalWidth>0);
        if(n===7) assert(await ev(()=>suggestions().size===3));
        if(n===8) assert(await ev(()=>!$("download").disabled));
        if(n===4) assert(await ev(()=>!placed&&DATA.images.length===3484&&pts().length===1742));
        for(const w of [width-50,width]){
          await p.setViewportSize({width:w,height});
          await p.waitForTimeout(110);
          const pos=await ev(()=>{
            const r=$(steps[tour-1][0]).getBoundingClientRect(), b=$("spot").getBoundingClientRect();
            return [r.left-b.left,r.top-b.top,b.right-r.right,b.bottom-r.bottom,b.left,b.top,innerWidth-b.right,$("tourCard").getBoundingClientRect().top-b.bottom];
          });
          console.log(width,n,pos.map(Math.round).join(","));
          assert(pos.slice(0,4).every(v=>Math.abs(v-6)<1)&&pos.slice(4).every(v=>v>=4));
        }
        await shot(width+"-"+n);
      }
      await click("tourBack");assert.equal(await ev(()=>tour),7);
      await key("ArrowLeft");assert.equal(await ev(()=>tour),6);
      await click("tourNext");await key("Escape");
      assert(await ev(()=>!tour&&$("spot").hidden));
    }
    // Opening the private bundle directly must not need even a localhost request.
    await p.unroute("**/*");
    const local=require("node:url").pathToFileURL(path.join(root,"solarlens-offline.html")).href;
    await p.route("**/*",r=>{
      if(r.request().url()===local) return r.continue();
      errors.push(r.request().url());return r.abort();
    });
    await p.goto(local);
    await click("fallback");await waitPack();
    await ev(()=>{pipeline(3);inspect(uploads[0]);});
    await p.waitForFunction(()=>frame.heat);
    await click("heat");
    await key("Escape");
    await click("tourStart");
    for(let i=2;i<=8;i++){
      await key("ArrowRight");
      await p.waitForFunction(i=>tour===i,i);
      if(i===6) await p.waitForFunction(()=>$("heatGrid").naturalWidth>0);
    }
    assert(await ev(()=>!$("download").disabled));
    assert.deepEqual(errors,[]);console.log("PASS");
  }finally{await browser.close();}
})().catch(e=>{console.error(e);process.exitCode=1;});
