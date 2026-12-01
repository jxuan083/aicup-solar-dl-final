"""Render predeclared classification categories from completed fold scores.

Selection is post-evaluation and descriptive: first annotation-order TP/FN/FP/TN,
not a representative sample and never used for selecting models or thresholds.
"""
import argparse
import json
import os
from pathlib import Path
import sys
from functools import partial

from protocol import rectify_panel


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--folder',type=Path,required=True)
    p.add_argument('--upstream',type=Path,required=True)
    p.add_argument('--project',type=Path,required=True)
    a=p.parse_args();sys.path.insert(0,str(a.upstream));os.chdir(a.upstream)
    import cv2
    import numpy as np
    import torch
    from torch import nn
    from torch.nn import functional as F
    from PIL import Image
    from models import vit_encoder
    from models.uad import ViTill
    from models.vision_transformer import Block,bMlp,LinearAttention2
    from utils import cal_anomaly_maps,get_gaussian_kernel
    if not torch.cuda.is_available():raise RuntimeError('CUDA only')
    torch.set_num_threads(8);cv2.setNumThreads(0)
    torch.backends.cuda.matmul.allow_tf32=True;torch.backends.cudnn.allow_tf32=True
    folder=a.folder
    protocol=json.loads((folder/'protocol.json').read_text())
    assert not protocol['smoke_only'] and protocol['steps']==5000
    metrics=json.loads((folder/'metrics.json').read_text())
    validation=json.loads((folder/'validation_manifest.json').read_text())
    scores=np.load(folder/'native_scores.npz');y=scores['labels'];s=scores['scores'];pred=s>metrics['threshold']
    selected=[]
    for label,mask in [('TP',(y==1)&pred),('FN',(y==1)&~pred),('FP',(y==0)&pred),('TN',(y==0)&~pred)]:
        indices=np.flatnonzero(mask)
        if len(indices):selected.append((label,int(indices[0])))
    bn=nn.ModuleList([bMlp(768,3072,768,drop=.2 if protocol['arm']=='full' else 0.)])
    dec=nn.ModuleList([Block(dim=768,num_heads=12,mlp_ratio=4.,qkv_bias=True,
        norm_layer=partial(nn.LayerNorm,eps=1e-8),attn_drop=0.,attn=LinearAttention2) for _ in range(8)])
    enc=vit_encoder.load('dinov2reg_vit_base_14');enc.requires_grad_(False)
    model=ViTill(enc,bn,dec,target_layers=list(range(2,10)),mask_neighbor_size=0,
        fuse_layer_encoder=[[0,1,2,3],[4,5,6,7]],fuse_layer_decoder=[[0,1,2,3],[4,5,6,7]]).cuda().eval()
    state=torch.load(folder/'decoder.pt',map_location='cpu',weights_only=False)
    assert state['protocol']==protocol
    nn.ModuleList([bn,dec]).load_state_dict(state['trainable'],strict=True)
    gaussian=get_gaussian_kernel(kernel_size=5,sigma=4).cuda()
    out=folder/'diagnostic';out.mkdir(exist_ok=True)
    results=[];size=protocol['size']
    for category,index in selected:
        row=validation[index]
        assert row['file_id']==str(scores['file_ids'][index]) and row['object_index']==int(scores['indices'][index])
        source=a.project/'9_16_train_set/train/EO/image'/f"{row['file_id']}.jpg"
        rgb=cv2.cvtColor(rectify_panel(cv2.imread(str(source)),row['points'],size),cv2.COLOR_BGR2RGB)
        tensor=torch.from_numpy(rgb.transpose(2,0,1).copy()).float().div(255)
        mean=torch.tensor([.485,.456,.406])[:,None,None];std=torch.tensor([.229,.224,.225])[:,None,None]
        with torch.inference_mode():
            en,de=model(((tensor-mean)/std)[None].cuda())
            maps,_=cal_anomaly_maps(en,de,size)
            maps=gaussian(F.interpolate(maps,size=256,mode='bilinear',align_corners=False))
            recalculated=float(maps.flatten(1).topk(max(1,int(256*256*.01)),dim=1).values.mean())
        if abs(recalculated-float(s[index]))>2e-4:
            raise RuntimeError(f'Checkpoint/map score mismatch {recalculated} vs {s[index]}')
        heat=maps[0,0].cpu().numpy();heat=(heat-heat.min())/max(float(heat.max()-heat.min()),1e-8)
        heat=cv2.resize(cv2.applyColorMap((heat*255).astype(np.uint8),cv2.COLORMAP_JET),(size,size))[:,:,::-1]
        overlay=(.6*rgb+.4*heat).astype(np.uint8)
        filename=f"{category}_{row['file_id']}_{row['object_index']}.jpg"
        Image.fromarray(np.concatenate([rgb,overlay],axis=1)).save(out/filename)
        results.append(dict(category=category,file=filename,file_id=row['file_id'],object_index=row['object_index'],
            label=int(y[index]),score=float(s[index]),recomputed_score=recalculated,threshold=metrics['threshold']))
    (out/'cases.json').write_text(json.dumps(dict(selection='First annotation-order example per available TP/FN/FP/TN category; post-hoc descriptive only',cases=results),indent=2))
    print(json.dumps({'fold':protocol['fold'],'categories':[x['category'] for x in results]}),flush=True)


if __name__=='__main__':main()
