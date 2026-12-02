"""Plot all six paired test cases, including unsuccessful outcomes if present."""
from pathlib import Path
import csv
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
R=Path(__file__).parent
rows=list(csv.DictReader((R/'results/test/metrics.csv').open()))
fig,axes=plt.subplots(1,2,figsize=(10,4),facecolor='#f5f6f0')
for ax,metric,title in zip(axes,['waiting_s','elapsed_s'],['Waiting time (all episodes)','Termination time (all episodes)']):
    pairs={}
    for row in rows:
        if row['method'] in ['D','E']:
            pairs.setdefault((row['behavior'],row['seed']),{})[row['method']]=float(row[metric])
    for key,values in pairs.items():
        ax.plot([0,1],[values['D'],values['E']],color='#9aa89f',alpha=.65,zorder=1)
    for i,m in enumerate(['D','E']):
        vals=[p[m] for p in pairs.values()]
        ax.scatter([i]*len(vals),vals,s=36,color=['#a38650','#23796a'][i],zorder=2)
        mean=sum(vals)/len(vals);ax.plot([i-.12,i+.12],[mean,mean],lw=3,color='#243e35');ax.annotate(f'mean {mean:.2f}s',(i,mean),xytext=(12,3),textcoords='offset points',fontsize=9)
    ax.set_xticks([0,1],['D baseline','E conservative']);ax.set_xlim(-.4,1.7);ax.set_ylabel('seconds');ax.set_title(title,fontsize=12);ax.set_facecolor('#fbfcf6');ax.grid(axis='y',alpha=.18)
    for spine in ['top','right']:ax.spines[spine].set_visible(False)
fig.suptitle('MuJoCo v10: six paired cases per method',fontsize=15,color='#234b40')
fig.text(.5,.015,'2 seeds × 3 behaviors; same scene templates. Descriptive results, not a safety guarantee.',ha='center',fontsize=9,color='#52665b')
fig.tight_layout(rect=[0,.05,1,.93]);fig.savefig(R/'results/test/paired_results.png',dpi=170);fig.savefig(R/'results/test/paired_results.svg');print('Saved paired results figure')
