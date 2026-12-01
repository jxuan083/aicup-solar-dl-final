"""One-factor reference-feature control for the completed Dinomaly experiment."""
import argparse
import csv
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import subprocess
import sys

from protocol import UPSTREAM_SHA, deterministic_limit, digest, partitions, records, rectify_panel, write_json


def manifest_hash(rows):
    return hashlib.sha256(json.dumps(rows,sort_keys=True).encode()).hexdigest()


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,required=True)
    p.add_argument('--folds',default='0,1,2,3')
    a=p.parse_args();root=a.root;upstream=root/'upstream';project=root/'project'
    assert subprocess.check_output(['git','-C',str(upstream),'rev-parse','HEAD'],text=True).strip()==UPSTREAM_SHA
    os.chdir(upstream);sys.path.insert(0,str(upstream))
    import cv2
    import numpy as np
    import torch
    from torch import nn
    from torch.nn import functional as F
    from torch.utils.data import Dataset,DataLoader
    from torchvision import transforms
    from PIL import Image
    from sklearn.metrics import average_precision_score,roc_auc_score,precision_recall_fscore_support
    from models import vit_encoder
    from models.uad import ViTill
    from utils import cal_anomaly_maps,get_gaussian_kernel
    if not torch.cuda.is_available():raise RuntimeError('CUDA required')
    torch.set_num_threads(8);cv2.setNumThreads(0)
    torch.backends.cuda.matmul.allow_tf32=True;torch.backends.cudnn.allow_tf32=True
    torch.manual_seed(1);np.random.seed(1)
    labels=project/'9_16_train_set/train/EO/label';images=project/'9_16_train_set/train/EO/image'
    groups_file=root/'code/train_groups.csv'
    with groups_file.open(encoding='utf-8-sig',newline='') as f:
        groups={r['frame_id']:r['group'] for r in csv.DictReader(f)}
    transform=transforms.Compose([transforms.ToTensor(),transforms.Normalize([.485,.456,.406],[.229,.224,.225])])
    class Panels(Dataset):
        def __init__(self,items):self.items=items;self.cached_fid=None;self.cached_image=None
        def __len__(self):return len(self.items)
        def __getitem__(self,i):
            row=self.items[i]
            if self.cached_fid!=row['file_id']:
                self.cached_image=cv2.imread(str(images/f"{row['file_id']}.jpg"));self.cached_fid=row['file_id']
            if self.cached_image is None:raise FileNotFoundError(row['file_id'])
            crop=rectify_panel(self.cached_image,row['points'],392)
            return transform(Image.fromarray(cv2.cvtColor(crop,cv2.COLOR_BGR2RGB))),i
    def loader(items):
        return DataLoader(Panels(items),batch_size=16,shuffle=False,num_workers=4,pin_memory=True,
            persistent_workers=True,generator=torch.Generator().manual_seed(1))
    class PassThrough(nn.Module):
        def forward(self,x,attn_mask=None):return x
    encoder=vit_encoder.load('dinov2reg_vit_base_14');encoder.requires_grad_(False)
    # Use the author's exact encoder forward/fusion. Dummy decoder output is discarded;
    # it never supplies the reference feature used for any score.
    feature_model=ViTill(encoder,nn.ModuleList([]),nn.ModuleList([PassThrough() for _ in range(8)]),
        target_layers=list(range(2,10)),mask_neighbor_size=0,
        fuse_layer_encoder=[[0,1,2,3],[4,5,6,7]],fuse_layer_decoder=[[0,1,2,3],[4,5,6,7]]).cuda().eval()
    gaussian=get_gaussian_kernel(kernel_size=5,sigma=4).cuda()
    output=root/'controlled-nn-1201';output.mkdir(exist_ok=True)
    expected = dict(line.split('==',1) for line in (root/'code/control-requirements.txt').read_text().splitlines())
    installed = {name: importlib.metadata.version(name) for name in expected}
    assert installed == expected, 'Package versions differ from the completed reference'
    write_json(output/'packages.json',installed)
    summaries=[]
    for fold in map(int,a.folds.split(',')):
        worker='a' if fold in (0,2) else 'b'
        reference=root/f'verified-1201-{worker}/full5000-official/fold{fold}/full'
        old=json.loads((reference/'protocol.json').read_text())
        assert old['steps']==5000 and old['seed']==1 and old['size']==392 and old['batch']==16 and old['arm']=='full'
        assert old['environment']['torch']==torch.__version__ and old['environment']['cuda']==torch.version.cuda
        split_file=root/f'code/splits/ck_fold{fold}.json'
        split=json.loads(split_file.read_text(encoding='utf-8-sig'))
        fit_ids,cal_ids,val_ids=partitions(split,1,groups)
        fit=deterministic_limit(records(labels,fit_ids,True),4096,1)
        calibration=deterministic_limit(records(labels,cal_ids,True),512,1)
        validation=records(labels,val_ids)
        for name,items in [('fit',fit),('calibration',calibration),('validation',validation)]:
            assert manifest_hash(items)==old[f'{name}_manifest_sha256'],f'Manifest changed: {name}'
        assert digest(split_file)==old['split_sha256'] and digest(groups_file)==old['official_groups_sha256']
        assert digest(Path(__file__).with_name('protocol.py'))==old['protocol_sha256']
        out=output/f'fold{fold}';out.mkdir(exist_ok=True)
        identity=dict(reference_protocol=old,reference_metrics=json.loads((reference/'metrics.json').read_text()),
            changed_variable='reference feature: learned reconstruction -> nearest aligned normal-panel template',
            normal_samples=len(fit),calibration_samples=len(calibration),validation_samples=len(validation),
            source_sha256=digest(__file__),score_rule='same cosine maps, resize, gaussian and top1%; native only',
            upstream_sha=UPSTREAM_SHA,environment={'torch':torch.__version__,'cuda':torch.version.cuda,'gpu':torch.cuda.get_device_name(0)})
        write_json(out/'protocol.json',identity);write_json(out/'validation_manifest.json',validation)
        # Keep every fit normal, every spatial location, both feature groups, and float32.
        bank=torch.empty((len(fit),2*768*28*28),device='cuda',dtype=torch.float32)
        with torch.inference_mode():
            for x,idx in loader(fit):
                en,_=feature_model(x.cuda(non_blocking=True))
                flat=torch.cat([F.normalize(v,dim=1).flatten(1) for v in en],dim=1)
                bank[idx.to('cuda')]=flat
        bank_maps=bank.view(len(fit),2,768,28,28)
        print(json.dumps({'fold':fold,'phase':'bank_ready','normal_samples':len(fit),'bank_gib':bank.numel()*4/2**30}),flush=True)
        def evaluate(items,tag):
            scores=np.full(len(items),np.nan);nearest=np.full(len(items),-1,dtype=np.int64)
            with torch.inference_mode():
                for batch_index,(x,idx) in enumerate(loader(items)):
                    en,_=feature_model(x.cuda(non_blocking=True))
                    flat=torch.cat([F.normalize(v,dim=1).flatten(1) for v in en],dim=1)
                    selected=(flat@bank.T).argmax(dim=1)
                    chosen=bank_maps[selected]
                    maps,_=cal_anomaly_maps(en,[chosen[:,0],chosen[:,1]],392)
                    maps=gaussian(F.interpolate(maps,size=256,mode='bilinear',align_corners=False))
                    s=maps.flatten(1).topk(max(1,int(256*256*.01)),dim=1).values.mean(1)
                    scores[idx.numpy()]=s.cpu().numpy();nearest[idx.numpy()]=selected.cpu().numpy()
                    if batch_index % 100 == 0:
                        print(json.dumps({'fold':fold,'phase':tag,'processed':int(idx[-1])+1,'total':len(items)}),flush=True)
            assert np.isfinite(scores).all() and (nearest>=0).all()
            np.savez_compressed(out/f'{tag}_scores.npz',scores=scores,labels=np.array([r['label'] for r in items]),
                file_ids=np.array([r['file_id'] for r in items]),indices=np.array([r['object_index'] for r in items]),nearest=nearest)
            return scores
        cal=evaluate(calibration,'calibration');threshold=float(np.quantile(cal,.99,method='higher'))
        s=evaluate(validation,'native');y=np.array([r['label'] for r in validation]);pred=s>threshold
        pr,re,f1,_=precision_recall_fscore_support(y,pred,average='binary',zero_division=0)
        both=len(set(y.tolist()))==2
        values=dict(fold=fold,method='normal_template_nn',threshold=threshold,average_precision=float(average_precision_score(y,s)) if both else None,
            auroc=float(roc_auc_score(y,s)) if both else None,precision=float(pr),recall=float(re),f1=float(f1),
            true_positives=int((pred&(y==1)).sum()),false_positives=int((pred&(y==0)).sum()),positives=int(y.sum()),samples=len(y))
        reference_scores=np.load(reference/'native_scores.npz')
        assert np.array_equal(y,reference_scores['labels'])
        assert np.array_equal(np.array([r['file_id'] for r in validation]),reference_scores['file_ids'])
        assert np.array_equal(np.array([r['object_index'] for r in validation]),reference_scores['indices'])
        write_json(out/'metrics.json',values);summaries.append(values);write_json(output/'summary.json',summaries)
        print('FOLD_DONE '+json.dumps(values),flush=True)
        del bank_maps,bank
        torch.cuda.empty_cache()
    write_json(output/'DONE.json',{'complete':True,'folds':a.folds,'changed_variable':'reference feature generation only'})


if __name__=='__main__':main()
