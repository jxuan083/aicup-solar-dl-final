"""Author-code Dinomaly transfer to EO panel classification; CUDA only.

Fits normal panels only. Outer-fold crack labels are used solely for evaluation.
The original ViTill, decoder, StableAdamW, loss and scheduler are imported from
the pinned author repository, which must live on the remote compute machine.
This is a transfer experiment, not a reproduction of MVTec benchmark numbers.
"""
import argparse
import csv
import hashlib
import json
import math
import random
import subprocess
import sys
import time
from pathlib import Path

from protocol import UPSTREAM_SHA, deterministic_limit, digest, partitions, records, write_json


def arguments():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--project", type=Path, required=True)
    p.add_argument("--upstream", type=Path, required=True)
    p.add_argument("--splits", type=Path, required=True)
    p.add_argument("--official-groups", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--folds", default="0,1,2,3")
    p.add_argument("--arms", default="full,no_noise")
    p.add_argument("--steps", type=int, default=5000)
    p.add_argument("--size", type=int, default=392)
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--max-fit", type=int, default=0)
    p.add_argument("--max-calibration", type=int, default=1024)
    p.add_argument("--smoke-eval", type=int, default=0,
                   help="nonzero caps eval per class; marks result as smoke, not a fold result")
    return p.parse_args()


def main():
    a = arguments()
    if a.steps < 1 or a.size % 14 or a.batch < 2:
        raise ValueError("Positive steps, size divisible by 14, and batch >=2 required")
    upstream_sha = subprocess.check_output(["git", "-C", str(a.upstream), "rev-parse", "HEAD"], text=True).strip()
    if upstream_sha != UPSTREAM_SHA:
        raise ValueError(f"Unexpected upstream revision {upstream_sha}")
    sys.path.insert(0, str(a.upstream))
    import cv2
    import numpy as np
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from functools import partial
    from PIL import Image
    from torch.utils.data import DataLoader, Dataset
    from torchvision import transforms
    from sklearn.metrics import average_precision_score, roc_auc_score, precision_recall_fscore_support
    from models.uad import ViTill
    from models import vit_encoder
    from models.vision_transformer import Block, bMlp, LinearAttention2
    from dinov1.utils import trunc_normal_
    from optimizers import StableAdamW
    from utils import global_cosine_hm_percent, WarmCosineScheduler, cal_anomaly_maps, get_gaussian_kernel

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA required; do not run competition-data inference on the Mac")
    sys.path.insert(0, str(a.project / "src"))
    from defect_linear_probe import rectify
    torch.set_num_threads(8)
    cv2.setNumThreads(0)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    label_dir = a.project / "9_16_train_set/train/EO/label"
    image_dir = a.project / "9_16_train_set/train/EO/image"
    with a.official_groups.open(encoding="utf-8-sig", newline="") as stream:
        official_groups = {r["frame_id"]:r["group"] for r in csv.DictReader(stream)}
    transform = transforms.Compose([transforms.ToTensor(), transforms.Normalize(
        [0.485, 0.456, 0.406], [0.229, 0.224, 0.225])])

    class Panels(Dataset):
        def __init__(self, items, target=0):
            self.items, self.target = items, target
            self.cached_fid, self.cached_image = None, None

        def __len__(self):
            return len(self.items)

        def __getitem__(self, i):
            row = self.items[i]
            if self.cached_fid != row["file_id"]:
                self.cached_image = cv2.imread(str(image_dir / f"{row['file_id']}.jpg"))
                self.cached_fid = row["file_id"]
            if self.cached_image is None:
                raise FileNotFoundError(row["file_id"])
            image = self.cached_image
            # Degradation happens at native frame resolution, before the model resize.
            if self.target:
                short = min(cv2.minAreaRect(np.asarray(row["points"], np.float32))[1])
                factor = max(1.0, short / self.target)
                h, w = image.shape[:2]
                small = cv2.resize(image, (max(1, round(w/factor)), max(1, round(h/factor))),
                                   interpolation=cv2.INTER_AREA)
                image = cv2.resize(small, (w, h), interpolation=cv2.INTER_LINEAR)
            crop = rectify(image, row["points"], size=(a.size, a.size))
            # Preserve the full panel: no center crop that could remove edge defects.
            return transform(Image.fromarray(cv2.cvtColor(crop, cv2.COLOR_BGR2RGB))), i

    def loader(items, training=False, target=0):
        workers = 0 if sys.platform == "win32" else 4
        return DataLoader(Panels(items, target), batch_size=min(a.batch, len(items)),
                          shuffle=training, num_workers=workers, pin_memory=True,
                          drop_last=training, persistent_workers=bool(workers),
                          generator=torch.Generator().manual_seed(a.seed))

    def build(arm):
        random.seed(a.seed)
        np.random.seed(a.seed)
        torch.manual_seed(a.seed)
        torch.cuda.manual_seed_all(a.seed)
        enc = vit_encoder.load("dinov2reg_vit_base_14")
        enc.requires_grad_(False)
        bn = nn.ModuleList([bMlp(768, 768*4, 768, drop=.2 if arm == "full" else 0.)])
        dec = nn.ModuleList([Block(dim=768, num_heads=12, mlp_ratio=4., qkv_bias=True,
            norm_layer=partial(nn.LayerNorm, eps=1e-8), attn_drop=0., attn=LinearAttention2)
            for _ in range(8)])
        model = ViTill(enc, bn, dec, target_layers=list(range(2, 10)),
                      mask_neighbor_size=0, fuse_layer_encoder=[[0,1,2,3],[4,5,6,7]],
                      fuse_layer_decoder=[[0,1,2,3],[4,5,6,7]]).cuda()
        trainable = nn.ModuleList([bn, dec])
        for m in trainable.modules():
            if isinstance(m, nn.Linear):
                trunc_normal_(m.weight, std=.01, a=-.03, b=.03)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.LayerNorm):
                nn.init.zeros_(m.bias)
                nn.init.ones_(m.weight)
        return model, trainable

    gaussian = get_gaussian_kernel(kernel_size=5, sigma=4).cuda()

    def evaluate(model, items, output, tag, target=0):
        scores = np.full(len(items), np.nan, dtype=np.float64)
        model.eval()
        examples = []
        with torch.inference_mode():
            for images, indices in loader(items, target=target):
                en, de = model(images.cuda(non_blocking=True))
                maps, _ = cal_anomaly_maps(en, de, a.size)
                maps = gaussian(F.interpolate(maps, size=256, mode="bilinear", align_corners=False))
                batch_scores = maps.flatten(1).topk(max(1, int(256*256*.01)), dim=1).values.mean(1)
                scores[indices.numpy()] = batch_scores.float().cpu().numpy()
                for j, idx in enumerate(indices.tolist()):
                    row = items[idx]
                    # Fixed annotation order, not best-looking examples selected after scoring.
                    if len(examples) < 12 and (row["label"] or len(examples) < 4):
                        name = f"{tag}_{row['file_id']}_{row['object_index']}"
                        np.savez_compressed(output / f"{name}.npz", anomaly_map=maps[j,0].cpu().numpy())
                        mean = torch.tensor([.485,.456,.406])[:,None,None]
                        std = torch.tensor([.229,.224,.225])[:,None,None]
                        rgb = (images[j]*std+mean).clamp(0,1).permute(1,2,0).numpy()
                        heat = maps[j,0].cpu().numpy()
                        heat = (heat-heat.min()) / max(float(heat.max()-heat.min()), 1e-8)
                        heat = cv2.resize(cv2.applyColorMap((heat*255).astype(np.uint8), cv2.COLORMAP_JET),
                                          (a.size,a.size))[:, :, ::-1]
                        overlay = (.6*rgb*255+.4*heat).astype(np.uint8)
                        Image.fromarray(np.concatenate([(rgb*255).astype(np.uint8),overlay],axis=1)).save(output/f"{name}.jpg")
                        examples.append({"id":name,"label":row["label"],"score":float(scores[idx])})
        if not np.isfinite(scores).all():
            raise RuntimeError("Missing or nonfinite evaluation scores")
        np.savez_compressed(output/f"{tag}_scores.npz", scores=scores,
            labels=np.array([r["label"] for r in items]),
            file_ids=np.array([r["file_id"] for r in items]),
            indices=np.array([r["object_index"] for r in items]))
        write_json(output/f"{tag}_examples.json", examples)
        return scores

    summaries = []
    for fold in map(int, a.folds.split(",")):
        split_path = a.splits / f"ck_fold{fold}.json"
        split = json.loads(split_path.read_text(encoding="utf-8-sig"))
        fit_ids, cal_ids, val_ids = partitions(split, a.seed, official_groups)
        fit = deterministic_limit(records(label_dir, fit_ids, True), a.max_fit, a.seed)
        calibration = deterministic_limit(records(label_dir, cal_ids, True), a.max_calibration, a.seed)
        validation = records(label_dir, val_ids)
        if a.smoke_eval:
            validation = sum([deterministic_limit([r for r in validation if r["label"] == lab],
                                                  a.smoke_eval, a.seed) for lab in (0,1)], [])
        if min(len(fit),len(calibration)) < 2 or not validation:
            raise ValueError("Insufficient fit/calibration/validation samples")
        protocol = {"upstream_sha": upstream_sha, "split_sha256":digest(split_path),
            "official_groups_sha256":digest(a.official_groups),
            "runner_sha256":digest(__file__), "protocol_sha256":digest(Path(__file__).with_name("protocol.py")),
            "fold":fold,"seed":a.seed,"steps":a.steps,"size":a.size,"batch":a.batch,
            "fit_images":fit_ids,"calibration_images":cal_ids,"validation_images":val_ids,
            "fit_panels":len(fit),"calibration_panels":len(calibration),"validation_panels":len(validation),
            "validation_cracks":sum(r["label"] for r in validation),
            "fit_manifest_sha256":hashlib.sha256(json.dumps(fit,sort_keys=True).encode()).hexdigest(),
            "calibration_manifest_sha256":hashlib.sha256(json.dumps(calibration,sort_keys=True).encode()).hexdigest(),
            "validation_manifest_sha256":hashlib.sha256(json.dumps(validation,sort_keys=True).encode()).hexdigest(),
            "smoke_only":bool(a.smoke_eval), "short_budget_pilot":a.steps<5000,
            "deviations":["GT whole-panel crops isolate classification; no detector or competition test",
                "Resize full rectified panel to square without the upstream center crop",
                "Normal-only threshold calibration holds out 20% of training scenes",
                "No pixel-level GT; anomaly heatmaps are qualitative only"],
            "environment":{"torch":torch.__version__,"cuda":torch.version.cuda,
                           "gpu":torch.cuda.get_device_name(0)}}
        print(json.dumps({k:protocol[k] for k in ("fold","fit_panels","calibration_panels","validation_panels","validation_cracks")}),flush=True)
        for arm in a.arms.split(","):
            if arm not in {"full","no_noise"}:
                raise ValueError(arm)
            out = a.out / f"fold{fold}" / arm
            out.mkdir(parents=True, exist_ok=True)
            identity = dict(protocol, arm=arm)
            if (out/"metrics.json").exists():
                if json.loads((out/"protocol.json").read_text(encoding="utf-8")) != identity:
                    raise ValueError("Existing result has a different protocol; choose a new output path")
                summaries.append(json.loads((out/"metrics.json").read_text(encoding="utf-8")))
                continue
            write_json(out/"protocol.json",identity)
            write_json(out/"validation_manifest.json",validation)
            model, trainable = build(arm)
            optimizer = StableAdamW([{"params":trainable.parameters()}], lr=.002,
                betas=(.9,.999),weight_decay=.0001,amsgrad=True,eps=1e-8)
            scheduler = WarmCosineScheduler(optimizer,base_value=.002,final_value=.0002,
                total_iters=a.steps,warmup_iters=min(100,max(1,a.steps//10)))
            train_loader = loader(fit,training=True)
            iterator = iter(train_loader)
            start = time.time()
            with (out/"training.jsonl").open("w", encoding="utf-8") as log:
                for step in range(a.steps):
                    try:
                        images,_ = next(iterator)
                    except StopIteration:
                        iterator = iter(train_loader)
                        images,_ = next(iterator)
                    model.train()
                    model.encoder.eval()
                    en,de = model(images.cuda(non_blocking=True))
                    loss = global_cosine_hm_percent(en,de,p=min(.9*step/1000,.9),factor=.1)
                    if not torch.isfinite(loss):
                        raise RuntimeError("Nonfinite loss")
                    optimizer.zero_grad(set_to_none=True)
                    loss.backward()
                    nn.utils.clip_grad_norm_(trainable.parameters(),max_norm=.1)
                    optimizer.step()
                    scheduler.step()
                    if step == 0 or (step+1)%25 == 0 or step+1 == a.steps:
                        row={"fold":fold,"arm":arm,"step":step+1,"loss":float(loss),"seconds":time.time()-start}
                        print(json.dumps(row),flush=True)
                        log.write(json.dumps(row)+"\n");log.flush()
            torch.save({"trainable":trainable.state_dict(),"protocol":identity},out/"decoder.pt")
            cal_scores = evaluate(model,calibration,out,"calibration")
            threshold = float(np.quantile(cal_scores,.99,method="higher"))
            metrics={"fold":fold,"arm":arm,"threshold":threshold,"threshold_rule":"99th percentile of held-out training normal scores",
                     "training_seconds":time.time()-start,"smoke_only":bool(a.smoke_eval),"short_budget_pilot":a.steps<5000,"conditions":{}}
            for condition,target in [("native",0),("short_side85",85),("short_side42",42)]:
                scores=evaluate(model,validation,out,condition,target)
                labels=np.array([r["label"] for r in validation])
                precision,recall,f1,_=precision_recall_fscore_support(labels,scores>threshold,average="binary",zero_division=0)
                binary_support = len(set(labels.tolist())) == 2
                metrics["conditions"][condition]={"auroc":float(roc_auc_score(labels,scores)) if binary_support else None,
                    "average_precision":float(average_precision_score(labels,scores)) if binary_support else None,
                    "precision":float(precision),"recall":float(recall),"f1":float(f1),
                    "false_positives":int(((scores>threshold)&(labels==0)).sum()),
                    "false_positive_rate":float((scores[labels==0]>threshold).mean()) if (labels==0).any() else None,
                    "ranking_metrics_defined":binary_support,
                    "positives":int(labels.sum()),"samples":len(labels)}
            metrics["total_seconds"]=time.time()-start
            write_json(out/"metrics.json",metrics)
            summaries.append(metrics)
            write_json(a.out/"summary.json",summaries)
            print("ARM_DONE "+json.dumps(metrics),flush=True)
            del iterator,train_loader,model,trainable,optimizer,scheduler
            torch.cuda.empty_cache()
    write_json(a.out/"DONE.json",{"completed":True,"folds":a.folds,"arms":a.arms,"steps":a.steps})


if __name__ == "__main__":
    main()
