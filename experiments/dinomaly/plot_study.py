"""Draw the audited study summary, without loading models or competition images."""
import argparse
import json
from pathlib import Path


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--report',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    a=p.parse_args();report=json.loads(a.report.read_text())
    if not report.get('complete'):raise RuntimeError('Only a complete audited study can produce the final chart')
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,ax=plt.subplots(figsize=(7.4,3.5))
    for arm,label,color in [('full','Dinomaly full','#17648d'),('no_noise','Without bottleneck noise','#b45a31')]:
        for steps,style in [(500,'--'),(5000,'-')]:
            rows=[x for x in report['aggregates'] if x['arm']==arm and x['steps']==steps]
            by={x['condition']:x for x in rows}
            values=[by[c]['macro_ap_positive_folds'] for c in ('native','short_side85','short_side42')]
            ax.plot(range(3),values,style,marker='o',color=color,label=f'{label}, {steps} steps',linewidth=1.8)
    ax.set(xticks=range(3),xticklabels=['Native','85 px','42 px'],ylim=(0,1),
           xlabel='Simulated panel short side',ylabel='Macro average precision',
           title='Official-group evaluation across all four folds')
    ax.spines[['top','right']].set_visible(False);ax.grid(axis='y',alpha=.18)
    ax.legend(frameon=False,fontsize=8,loc='lower left')
    fig.text(.02,.015,'Macro AP uses the three positive folds. The negative-only fold remains in false-alarm counts.\nOne seed; GT panel crops; simulated degradation; no pixel-level ground truth.',fontsize=7.5,color='#555555')
    fig.tight_layout(rect=(0,.10,1,1))
    a.out.parent.mkdir(parents=True,exist_ok=True);fig.savefig(a.out,dpi=230,bbox_inches='tight')
    print(a.out)


if __name__=='__main__':main()
