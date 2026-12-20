"""Calculate per-recording scores and export charts. Run --select before final evaluation."""
import csv
import sys
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

root = Path(__file__).resolve().parent / 'results'
names = ['lunge','pushup','squat']
def read(name):
    with (root/name).open() as f:
        return list(csv.DictReader(f))

def summarize(data):
    result=[]
    for split in dict.fromkeys(r["split"] for r in data):
        for mode in dict.fromkeys(r["mode"] for r in data):
            group = [r for r in data if r["mode"]==mode and r["split"]==split]
            per_seed=[]
            for seed in ['42','43','44']:
                rows = [r for r in group if r["seed"]==seed]
                per_seed.append([
                    np.mean([int(r['correct'])/int(r['n']) for r in rows]),
                    np.mean([r['truth']==r['vote'] for r in rows]),
                    sum(int(r['correct']) for r in rows)/sum(int(r['n']) for r in rows),
                    *[np.mean([int(r['correct'])/int(r['n']) for r in rows if int(r['truth'])==j])
                      for j in range(3)]])
            raw = np.array(per_seed)*100
            scores = np.r_[raw.mean(0),raw[:,0].std(),raw[:,0]]
            result.append(dict(mode=mode,split=split,**dict(zip(
                ['mean','video','pooled',*names,'sd','s42','s43','s44'],scores.round(5)))))
    return result

def save(filename,rows):
    with (root/filename).open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=rows[0].keys())
        w.writeheader()
        w.writerows(rows)

def matrix(rows,mode,split):
    cm = np.zeros((3,3),int)
    for r in rows:
        if r['seed']=='42' and r['mode']==mode and r['split']==split:
            cm[int(r['truth'])] += [int(r[c]) for c in names]
    return cm

def charts(data,scores,chosen):
    fig,axs=plt.subplots(2,2,figsize=(8,7),layout='constrained')
    records=[]
    for i,mode in enumerate(['base',chosen]):
        for j,split in enumerate(['self','youtube']):
            cm=matrix(data,mode,split)
            ax=axs[i,j]
            ax.imshow(cm/cm.sum(1,keepdims=True),cmap='Blues',vmin=0,vmax=1)
            ax.set(xticks=range(3),xticklabels=names,yticks=range(3),yticklabels=names,
                   title=f"{mode}  /  {split}   {cm.trace()}/{cm.sum()}",xlabel='Predicted',ylabel='Actual')
            for a,row in enumerate(cm):
                for b,n in enumerate(row):
                    ax.text(b,a,str(n),ha='center',va='center',fontsize=16,
                            color='white' if n/row.sum()>.55 else '#132035')
                tp=row[a]
                pr=tp/max(1,cm[:,a].sum())
                re=tp/row.sum()
                records.append(dict(mode=mode,split=split,label=names[a],precision=pr,recall=re,
                                    f1=2*tp/(row.sum()+cm[:,a].sum()),support=row.sum()))
    save('class_metrics42.csv',records)
    fig.savefig(root/'confusion.png',dpi=160)
    fig,ax=plt.subplots(figsize=(11,8),layout="constrained")
    for i,(split,color) in enumerate(zip(['cv','self','youtube'],['#637b95','#058576','#da7444'])):
        group=[r for r in scores if r["split"]==split]
        ax.barh(np.arange(len(group))+(i-1)*.25,[r['mean'] for r in group],.235,
                xerr=[r['sd'] for r in group],label=split,color=color)
    ax.set(yticks=np.arange(len(group)),yticklabels=[r["mode"] for r in group],
           xlabel='Mean within-video window accuracy (%)  /  mean and SD over 3 seeds',xlim=(0,110))
    ax.invert_yaxis()
    ax.legend(loc='lower center',bbox_to_anchor=(.5,1),ncol=3)
    fig.savefig(root/'accuracy.png',dpi=160)

if __name__=="__main__":
    scores=summarize(read("cv.csv"))
    # Fixed tie-breaker: first method in protocol order.
    chosen=max((r for r in scores if r['mode']!='local_only'),key=lambda r:r["mean"])["mode"]
    print('CV choice:',chosen)
    if '--select' in sys.argv:
        (root/'choice.txt').write_text(chosen)
        save('validation.csv',scores)
    else:
        assert chosen==(root/'choice.txt').read_text()
        test=read("test.csv")
        scores.extend(summarize(test))
        save('summary.csv',scores)
        charts(test,scores,chosen)
        if (root/'filtered_test.csv').exists():
            save('filtered_summary.csv',summarize(read('filtered_cv.csv'))+
                 summarize(read('filtered_test.csv')))
