"""Post-hoc paired score verification and first-case illustrations on CUDA only."""
import argparse
import csv
import json
import os
from pathlib import Path
import sys
from functools import partial
from protocol import deterministic_limit,partitions,records,rectify_panel,write_json
from nn_control import manifest_hash


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--root',type=Path,required=True);a=p.parse_args()
    root=a.root;upstream=root/'upstream';os.chdir(upstream);sys.path.insert(0,str(upstream))
    import cv2
    import numpy as np
    import torch
    from torch import nn
    from torch.nn import functional as F
    from PIL import Image
    from torchvision import transforms
    from models import vit_encoder
    from models.uad import ViTill
    from models.vision_transformer import Block,bMlp,LinearAttention2
    from utils import cal_anomaly_maps,get_gaussian_kernel
    assert torch.cuda.is_available(),'CUDA required'
    torch.set_num_threads(8);cv2.setNumThreads(0)
    torch.backends.cuda.matmul.allow_tf32=True;torch.backends.cudnn.allow_tf32=True
    project=root/'project';label_dir=project/'9_16_train_set/train/EO/label';image_dir=project/'9_16_train_set/train/EO/image'
    with (root/'code/train_groups.csv').open(encoding='utf-8-sig',newline='') as f:groups={r['frame_id']:r['group'] for r in csv.DictReader(f)}
    transform=transforms.Compose([transforms.ToTensor(),transforms.Normalize([.485,.456,.406],[.229,.224,.225])])
    def crop(row):return cv2.cvtColor(rectify_panel(cv2.imread(str(image_dir/f"{row['file_id']}.jpg")),row['points'],392),cv2.COLOR_BGR2RGB)
    class PassThrough(nn.Module):
        def forward(self,x,attn_mask=None):return x
    encoder=vit_encoder.load('dinov2reg_vit_base_14');encoder.requires_grad_(False)
    bn=nn.ModuleList([bMlp(768,3072,768,drop=.2)])
    dec=nn.ModuleList([Block(dim=768,num_heads=12,mlp_ratio=4.,qkv_bias=True,norm_layer=partial(nn.LayerNorm,eps=1e-8),attn_drop=0.,attn=LinearAttention2) for _ in range(8)])
    common=dict(target_layers=list(range(2,10)),mask_neighbor_size=0,fuse_layer_encoder=[[0,1,2,3],[4,5,6,7]],fuse_layer_decoder=[[0,1,2,3],[4,5,6,7]])
    original=ViTill(encoder,bn,dec,**common).cuda().eval()
    extractor=ViTill(encoder,nn.ModuleList([]),nn.ModuleList([PassThrough() for _ in range(8)]),**common).cuda().eval()
    gaussian=get_gaussian_kernel(kernel_size=5,sigma=4).cuda()
    def post(en,de):
        maps,_=cal_anomaly_maps(en,de,392)
        maps=gaussian(F.interpolate(maps,size=256,mode='bilinear',align_corners=False))
        return maps,maps.flatten(1).topk(int(256*256*.01),dim=1).values.mean(1)
    output=root/'controlled-nn-1201'
    for fold in range(4):
        ref=root/f'verified-1201-{"a" if fold in (0,2) else "b"}/full5000-official/fold{fold}/full'
        folder=output/f'fold{fold}';identity=json.loads((folder/'protocol.json').read_text());protocol=identity['reference_protocol']
        checkpoint=torch.load(ref/'decoder.pt',map_location='cpu',weights_only=False)
        assert checkpoint['protocol']==protocol
        nn.ModuleList([bn,dec]).load_state_dict(checkpoint['trainable'],strict=True);del checkpoint
        split=json.loads((root/f'code/splits/ck_fold{fold}.json').read_text(encoding='utf-8-sig'))
        fit_ids,_,_=partitions(split,1,groups)
        fit=deterministic_limit(records(label_dir,fit_ids,True),4096,1)
        assert manifest_hash(fit)==protocol['fit_manifest_sha256']
        val=json.loads((folder/'validation_manifest.json').read_text());s=np.load(folder/'native_scores.npz');old=np.load(ref/'native_scores.npz')
        metric=json.loads((folder/'metrics.json').read_text());oldmetric=json.loads((ref/'metrics.json').read_text())
        pred=s['scores']>metric['threshold'];y=s['labels']
        categories=[('TP',(y==1)&pred),('FN',(y==1)&~pred),('FP',(y==0)&pred),('TN',(y==0)&~pred)]
        out=folder/'diagnostic';out.mkdir(exist_ok=True);cases=[]
        for category,mask in categories:
            candidates=np.flatnonzero(mask)
            if not len(candidates):continue
            idx=int(candidates[0]);query=val[idx];template=fit[int(s['nearest'][idx])];assert template['label']==0
            rgb=crop(query);normal=crop(template)
            x=torch.stack([transform(Image.fromarray(rgb)),transform(Image.fromarray(normal))]).cuda()
            with torch.inference_mode():
                teacher,decoder=original(x)
                extracted,_=extractor(x)
                teacher_delta=max(float((a-b).abs().max()) for a,b in zip(teacher,extracted))
                assert teacher_delta==0.,teacher_delta
                _,full_scores=post([e[:1] for e in teacher],[d[:1] for d in decoder])
                maps,nn_scores=post([e[:1] for e in teacher],[F.normalize(e[1:2],dim=1) for e in teacher])
            nn_value=float(nn_scores[0]);full_value=float(full_scores[0])
            assert abs(nn_value-float(s['scores'][idx]))<2e-4,(fold,idx,'NN',nn_value,s['scores'][idx])
            assert abs(full_value-float(old['scores'][idx]))<2e-4,(fold,idx,'full',full_value,old['scores'][idx])
            heat=maps[0,0].cpu().numpy();heat=(heat-heat.min())/max(float(heat.max()-heat.min()),1e-8)
            heat=cv2.resize(cv2.applyColorMap((heat*255).astype(np.uint8),cv2.COLORMAP_JET),(392,392))[:,:,::-1]
            overlay=(.6*rgb+.4*heat).astype(np.uint8)
            name=f'{category}_{query["file_id"]}_{query["object_index"]}.jpg'
            Image.fromarray(np.concatenate([rgb,overlay,normal],axis=1)).save(out/name)
            cases.append(dict(category=category,file=name,file_id=query['file_id'],object_index=query['object_index'],label=query['label'],
                template_file_id=template['file_id'],template_object_index=template['object_index'],
                score=float(s['scores'][idx]),recomputed_score=nn_value,threshold=metric['threshold'],
                dinomaly_score=float(old['scores'][idx]),recomputed_dinomaly_score=full_value,dinomaly_threshold=oldmetric['threshold'],teacher_max_abs_difference=teacher_delta))
        write_json(out/'cases.json',dict(selection='First annotation-order example per available NN TP/FN/FP/TN; descriptive post-hoc only',
            panels='query | NN anomaly overlay | selected normal fit template; heatmaps normalized individually',cases=cases))
        print(json.dumps({'fold':fold,'verified_cases':len(cases),'teacher_path_identical':True}),flush=True)
    write_json(output/'diagnostics_DONE.json',dict(complete=True,folds=4,teacher_path_identical=True,score_absolute_tolerance=2e-4))


if __name__=='__main__':main()
