"""Recompute the paired native-only control from saved scores; no model execution."""
import argparse
import json
from pathlib import Path
import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score
from protocol import write_json


def summarize(scores, calibration):
    y=scores['labels'];s=scores['scores'];c=calibration['scores']
    if not np.isfinite(s).all() or not np.isfinite(c).all():raise ValueError('Nonfinite score')
    if not np.all(calibration['labels']==0):raise ValueError('Calibration must be normal-only')
    threshold=float(np.quantile(c,.99,method='higher'));pred=s>threshold
    tp=int(np.sum(pred&(y==1)));fp=int(np.sum(pred&(y==0)))
    positives=int(y.sum());negatives=int(np.sum(y==0))
    return dict(threshold=threshold,average_precision=float(average_precision_score(y,s)) if positives and negatives else None,
        auroc=float(roc_auc_score(y,s)) if positives and negatives else None,
        true_positives=tp,false_positives=fp,positives=positives,negatives=negatives,
        recall=tp/positives if positives else None,false_positive_rate=fp/negatives if negatives else None)


def assert_paired(left,right):
    for key in ('labels','file_ids','indices'):
        if not np.array_equal(left[key],right[key]):raise ValueError(f'Paired object identity differs: {key}')


def audit(root,reference_root):
    done=json.loads((root/'DONE.json').read_text())
    assert done['complete'] and done['folds']=='0,1,2,3'
    diagnostic=json.loads((root/'diagnostics_DONE.json').read_text())
    assert diagnostic['complete'] and diagnostic['folds']==4 and diagnostic['teacher_path_identical']
    verified_cases=0
    rows=[]
    for fold in range(4):
        new=root/f'fold{fold}';old=reference_root/f'verified-1201-{"a" if fold in (0,2) else "b"}/full5000-official/fold{fold}/full'
        identity=json.loads((new/'protocol.json').read_text());old_protocol=json.loads((old/'protocol.json').read_text())
        assert identity['reference_protocol']==old_protocol
        with np.load(new/'native_scores.npz') as ns,np.load(old/'native_scores.npz') as os,\
             np.load(new/'calibration_scores.npz') as nc,np.load(old/'calibration_scores.npz') as oc:
            assert_paired(ns,os);assert_paired(nc,oc)
            assert np.all((ns['nearest']>=0)&(ns['nearest']<identity['normal_samples']))
            pair={method:summarize(scores,cal) for method,scores,cal in [('dinomaly',os,oc),('normal_template_nn',ns,nc)]}
        saved=json.loads((new/'metrics.json').read_text())
        for key in ('threshold','average_precision','auroc','true_positives','false_positives','positives'):
            a=pair['normal_template_nn'][key];b=saved[key]
            assert a==b or (a is not None and b is not None and abs(a-b)<1e-12),(fold,key,a,b)
        old_metrics=json.loads((old/'metrics.json').read_text())
        for key in ('average_precision','auroc','false_positives','positives'):
            actual=pair['dinomaly'][key];expected=old_metrics['conditions']['native'][key]
            assert actual==expected or (actual is not None and expected is not None and abs(actual-expected)<1e-12)
        assert pair['dinomaly']['threshold']==old_metrics['threshold']
        cases=json.loads((new/'diagnostic/cases.json').read_text())['cases']
        assert cases
        for case in cases:
            assert case['teacher_max_abs_difference']==0.
            assert abs(case['score']-case['recomputed_score'])<2e-4
            assert abs(case['dinomaly_score']-case['recomputed_dinomaly_score'])<2e-4
            verified_cases+=1
        rows.append(dict(fold=fold,**pair))
    totals={}
    for method in ('dinomaly','normal_template_nn'):
        x=[r[method] for r in rows];tp=sum(r['true_positives'] for r in x);fp=sum(r['false_positives'] for r in x)
        pos=sum(r['positives'] for r in x);neg=sum(r['negatives'] for r in x)
        totals[method]=dict(macro_ap=float(np.mean([r['average_precision'] for r in x if r['average_precision'] is not None])),
            true_positives=tp,false_positives=fp,positives=pos,negatives=neg,recall=tp/pos,false_positive_rate=fp/neg)
    return dict(complete=True,paired_identity_verified=True,verified_cases=verified_cases,teacher_path_identical=True,execution_date='2026-12-03',condition='native',factor='reference feature generation',
        reference='Dinomaly full 5000 steps',rows=rows,aggregate=totals,
        limitations=['One seed; three positive validation folds; correlated panels within scenes',
            'Whole-panel crack labels, no crack-pixel localization ground truth',
            'Template NN has no optimization steps; equal normal object set, not equal compute',
            'P99 calibration rule is identical; numerical thresholds are method-specific'])


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--control',type=Path,required=True)
    p.add_argument('--reference',type=Path,required=True);p.add_argument('--out',type=Path,required=True)
    a=p.parse_args();result=audit(a.control,a.reference);write_json(a.out,result)
    print(json.dumps(result['aggregate'],indent=2))


if __name__=='__main__':main()
