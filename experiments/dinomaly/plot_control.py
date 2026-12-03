"""Plot the audited one-factor control; no model or competition image loading."""
import argparse
import json
from pathlib import Path


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--report',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
    r=json.loads(a.report.read_text());assert r['complete'] and r['paired_identity_verified']
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(1,2,figsize=(9,3.3))
    for method,label,color,offset in [('dinomaly','Dinomaly full (5000)','#17648d',-.18),('normal_template_nn','Normal-template NN','#b45a31',.18)]:
        positive=[row for row in r['rows'] if row[method]['average_precision'] is not None]
        axes[0].bar([i+offset for i in range(len(positive))],[row[method]['average_precision'] for row in positive],width=.34,color=color,label=label)
        axes[1].bar([row['fold']+offset for row in r['rows']],[row[method]['false_positives'] for row in r['rows']],width=.34,color=color)
    axes[0].set(xticks=range(3),xticklabels=['Fold 0 (310)','Fold 1 (34)','Fold 3 (8)'],ylim=(0,1),ylabel='Average precision',title='Ranking on crack-positive folds')
    axes[1].set(xticks=range(4),xticklabels=['Fold 0','Fold 1','Fold 2','Fold 3'],ylabel='False-positive panels',title='Same P99 calibration rule')
    for ax in axes:ax.spines[['top','right']].set_visible(False);ax.grid(axis='y',alpha=.15)
    axes[0].legend(frameon=False,fontsize=8)
    fig.text(.02,.02,'Native only; same encoder, normal fit objects, crops, feature groups and scoring. One seed.\nNumbers in parentheses are crack counts; fold 2 has no crack positives and remains in false-positive counts.',fontsize=7.5,color='#555555')
    fig.tight_layout(rect=(0,.11,1,1));a.out.parent.mkdir(parents=True,exist_ok=True);fig.savefig(a.out,dpi=230,bbox_inches='tight');print(a.out)


if __name__=='__main__':main()
