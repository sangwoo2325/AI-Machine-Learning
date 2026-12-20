"""Post-hoc sensitivity on the frozen seed-42 model. Replace one group by training medians."""
from study import ROOT,OUT,features,windows,network,LABELS,write
import torch
import numpy as np
import csv

groups={"intact":[],"ankles":[7],"knees":[3,4],"hips":[5,6],"elbows":[1,2],"torso":[0]}
torch.set_num_threads(2)
mode="geometry_stance"
state=torch.load(OUT/(mode+".pth"),map_location="cpu",weights_only=True)
net=network(mode,8)
net.load_state_dict(state["weights"])
net.eval()
meta=list(csv.DictReader((ROOT/'manifest.csv').open()))
all_x={}
for r in meta:
    poses,start=windows(ROOT/'poses'/(r['id']+'.npz'))
    all_x[r['id']]=(features(poses,mode),start)
train=torch.cat([all_x[r['id']][0] for r in meta if r['split']=='train'])
reference=train.flatten(0,1).median(0).values
rows=[]
with torch.no_grad():
    for r in meta:
        if r['split']=='train':
            continue
        x,starts=all_x[r['id']]
        base=net(x).argmax(1)
        for key,cols in groups.items():
            masked=x.clone()
            masked[:,:,cols]=reference[cols]
            prob=net(masked).softmax(1)
            for i,(frame,p) in enumerate(zip(starts,prob)):
                rows.append(dict(id=r['id'],split=r['split'],frame=frame,group=key,truth=r['label'],
                                 pred=LABELS[int(p.argmax())],changed=int(p.argmax()!=base[i]),
                                 score=float(p.max()),gap=float(x[i,:,7].mean()),
                                 knee_deg=float(torch.rad2deg(x[i,:,3:5].clamp(-1,1).acos()).mean())))
write('sensitivity.csv',rows)
for split in ['self','youtube']:
    for key in groups:
        sel=[r for r in rows if r['group']==key and r['split']==split]
        print(split,key,len(sel),sum(r['changed'] for r in sel),sum(r['truth']==r['pred'] for r in sel))
for label in ['lunge','squat']:
    sel=[r for r in rows if r['group']=='intact' and r['id']=='t1' and r['pred']==label]
    print('t1',label,len(sel),np.mean([r['gap'] for r in sel]),np.mean([r['knee_deg'] for r in sel]))
