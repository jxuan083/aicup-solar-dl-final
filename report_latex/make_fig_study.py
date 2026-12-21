import json,sys
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager as fm
fm.fontManager.addfont('/System/Library/Fonts/Supplemental/Songti.ttc')
plt.rcParams['font.family']=['Times New Roman','Songti TC']
r=json.load(open(sys.argv[1]))
cond=['native','short_side85','short_side42']; x=[0,1,2]
fig,ax=plt.subplots(figsize=(4.2,2.6),dpi=300)
sty={('full',5000):('#b2182b','-','o','Dinomaly，5,000 步'),('no_noise',5000):('#2166ac','-','s','無雜訊瓶頸，5,000 步'),
     ('full',500):('#b2182b','--','o','Dinomaly，500 步'),('no_noise',500):('#2166ac','--','s','無雜訊瓶頸，500 步')}
for (arm,st),(c,ls,m,lab) in sty.items():
    y=[next(a['macro_ap_positive_folds'] for a in r['aggregates'] if a['arm']==arm and a['steps']==st and a['condition']==k) for k in cond]
    ax.plot(x,y,ls=ls,marker=m,color=c,lw=1.4,ms=4,label=lab,alpha=1 if st==5000 else .6)
ax.set_xticks(x,['原圖','短邊 85 px','短邊 42 px']); ax.set_ylabel('Macro AP'); ax.set_ylim(0,0.8)
ax.grid(axis='y',alpha=.3); ax.legend(fontsize=7,frameon=False); 
for s in ['top','right']: ax.spines[s].set_visible(False)
fig.tight_layout(); fig.savefig(sys.argv[2])
