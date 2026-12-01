"""Audit completed GPU results and export report artifacts without model weights."""
import argparse
import json
from pathlib import Path
import zipfile


def audit(root, require_complete=True):
    import numpy as np
    from sklearn.metrics import average_precision_score, roc_auc_score
    rows=[]
    for budget,steps in [('pilot500-official',500),('full5000-official',5000)]:
        for fold in range(4):
            worker='a' if fold in (0,2) else 'b'
            for arm in ('full','no_noise'):
                folder=root/f'verified-1201-{worker}'/budget/f'fold{fold}'/arm
                if not (folder/'metrics.json').exists():
                    if require_complete:
                        raise RuntimeError(f'Incomplete result: {folder}')
                    continue
                protocol=json.loads((folder/'protocol.json').read_text())
                metrics=json.loads((folder/'metrics.json').read_text())
                assert protocol['steps']==steps and protocol['seed']==1 and not protocol['smoke_only']
                assert protocol['fold']==fold and protocol['arm']==arm
                assert not set(protocol['fit_images']) & set(protocol['validation_images'])
                assert not set(protocol['calibration_images']) & set(protocol['validation_images'])
                cal=np.load(folder/'calibration_scores.npz')
                assert not cal['labels'].any()
                threshold=float(np.quantile(cal['scores'],.99,method='higher'))
                assert abs(threshold-metrics['threshold'])<1e-10
                for condition in ('native','short_side85','short_side42'):
                    data=np.load(folder/f'{condition}_scores.npz')
                    labels,scores=data['labels'],data['scores']
                    assert len(labels)==protocol['validation_panels'] and np.isfinite(scores).all()
                    assert int(labels.sum())==protocol['validation_cracks']
                    values=metrics['conditions'][condition]
                    binary=len(set(labels.tolist()))==2
                    if binary:
                        assert abs(average_precision_score(labels,scores)-values['average_precision'])<1e-10
                        assert abs(roc_auc_score(labels,scores)-values['auroc'])<1e-10
                    else:
                        assert values['average_precision'] is None and values['auroc'] is None
                    predicted=scores>threshold
                    tp=int((predicted & (labels==1)).sum())
                    fp=int((predicted & (labels==0)).sum())
                    assert fp==values['false_positives']
                    rows.append(dict(steps=steps,fold=fold,arm=arm,condition=condition,
                        samples=len(labels),positives=int(labels.sum()),threshold=threshold,
                        true_positives=tp,false_positives=fp,**values))
    # Compare paired arms and budgets only when exact held-out records match.
    for fold in range(4):
        worker='a' if fold in (0,2) else 'b'
        protocols=[]
        for budget in ('pilot500-official','full5000-official'):
            for arm in ('full','no_noise'):
                p=root/f'verified-1201-{worker}'/budget/f'fold{fold}'/arm/'protocol.json'
                if p.exists():protocols.append(json.loads(p.read_text()))
        for p in protocols[1:]:
            for key in ('split_sha256','official_groups_sha256','validation_manifest_sha256','fit_manifest_sha256','calibration_manifest_sha256','runner_sha256'):
                assert p[key]==protocols[0][key],(fold,key)
    aggregates=[]
    for steps in (500,5000):
        for arm in ('full','no_noise'):
            for condition in ('native','short_side85','short_side42'):
                subset=[r for r in rows if (r['steps'],r['arm'],r['condition'])==(steps,arm,condition)]
                positives=sum(r['positives'] for r in subset)
                normal=sum(r['samples']-r['positives'] for r in subset)
                tp=sum(r['true_positives'] for r in subset);fp=sum(r['false_positives'] for r in subset)
                ap=[r['average_precision'] for r in subset if r['average_precision'] is not None]
                aggregates.append(dict(steps=steps,arm=arm,condition=condition,completed_folds=len(subset),
                    macro_ap_positive_folds=float(np.mean(ap)) if ap else None,
                    true_positives=tp,positives=positives,false_positives=fp,normals=normal,
                    recall=tp/positives if positives else None,false_positive_rate=fp/normal if normal else None))
    return dict(complete=len(rows)==48,scope='Official-group GT panel classification; seed 1; no pixel ground truth',
                ranking_aggregation='Macro AP over folds with both classes; no cross-fold raw-score pooling',rows=rows,aggregates=aggregates)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,required=True)
    p.add_argument('--allow-partial',action='store_true')
    a=p.parse_args()
    report=audit(a.root,not a.allow_partial)
    (a.root/'verified-1201-report.json').write_text(json.dumps(report,ensure_ascii=False,indent=2))
    target=a.root/'verified-1201-artifacts.zip'
    with zipfile.ZipFile(target,'w',compression=zipfile.ZIP_DEFLATED) as z:
        z.write(a.root/'verified-1201-report.json','verified-1201-report.json')
        for worker in ('a','b'):
            for path in sorted((a.root/f'verified-1201-{worker}').rglob('*')):
                if not path.is_file() or 'smoke-official' in path.parts:continue
                if path.suffix in {'.json','.jsonl','.jpg','.png','.txt','.log'} or path.name.endswith('_scores.npz'):
                    z.write(path,path.relative_to(a.root))
    print(json.dumps({'complete':report['complete'],'condition_rows':len(report['rows']),'archive':str(target),'bytes':target.stat().st_size}),flush=True)


if __name__=='__main__':main()
