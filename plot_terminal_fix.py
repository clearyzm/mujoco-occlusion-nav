from pathlib import Path
import json,csv
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
R=Path(__file__).parent;before=json.loads((R/'results/motion_before_terminal_fix/summary.json').read_text());after=json.loads((R/'results/motion/summary.json').read_text());rows=[]
for m in after:
 old=next((x for x in before if x['seed']==m['seed'] and x['behavior']==m['behavior']),None)
 rows.append({'seed':m['seed'],'behavior':m['behavior'],'before_outcome':'timeout' if old else 'not_run','before_elapsed_s':old['elapsed_s'] if old else None,'after_outcome':'success' if m['success'] else 'failure','after_elapsed_s':m['elapsed_s'],'near_events':m['near_encounter_events']})
with (R/'results/motion/terminal_fix_comparison.csv').open('w') as f:
 w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
fig,ax=plt.subplots(figsize=(9,4),facecolor='#f3f5ee');ax.set_facecolor('#fafbf7')
for i,row in enumerate(rows):
 if row['before_elapsed_s'] is not None:
  ax.plot([i,i],[row['after_elapsed_s'],row['before_elapsed_s']],color='#bbc3b6');ax.scatter(i,row['before_elapsed_s'],color='#b08c59',marker='x',s=70,label='Before: timeout' if i==0 else None)
 ax.scatter(i,row['after_elapsed_s'],color='#247b68',s=55,label='After: arrived and settled' if i==0 else None)
 ax.text(i,row['after_elapsed_s']-2,f"{row['after_elapsed_s']:.2f}s",ha='center',fontsize=9)
ax.set_xticks(range(len(rows)),[f"{r['behavior']}\nseed {r['seed']}" for r in rows]);ax.set_ylim(17,45);ax.set_ylabel('Episode termination time (seconds)');ax.legend(frameon=False);ax.set_title('Terminal approach repair — preserved failures and six development cases');ax.grid(axis='y',alpha=.18)
fig.text(.5,.02,'Risk threshold and arrival rule unchanged. Each repaired case still has one near event (<0.20 m).',ha='center',fontsize=9,color='#536c60');fig.tight_layout(rect=[0,.06,1,1]);fig.savefig(R/'results/motion/terminal_fix_comparison.png',dpi=170)
print('Saved terminal comparison')
