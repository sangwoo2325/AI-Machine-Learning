"""Video-disjoint cross-validation and locked evaluation on new recordings."""
from pathlib import Path
import csv
import sys
import numpy as np
from stabilize import load
import torch
from torch import nn
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "results"
LABELS = ["lunge", "pushup", "squat"]
MODES = ["base","smooth","dropout","cnn","yaw180","hip_axes","geometry",
         "elbow","hip","knee","stance","knee_stance","geometry_stance",
         "no_knee","no_hip","no_elbow","no_torso","fusion","local_only"]
SEEDS = (42,43,44)
FILTERS = {f"{method}_{name}":(method,name)
           for method in ("mean5","median3","stable") for name in ("base","geometry_stance")}
JOINTS = [(11,13,15),(12,14,16),(23,25,27),(24,26,28),(11,23,25),(12,24,26)]

def windows(path,method="raw"):
    data = load(path,method)
    frame = data[:,0,0].astype(int)
    assert np.isfinite(data).all() and (np.diff(frame)>0).all()
    starts = [i for i in range(0,len(frame)-29,15) if frame[i+29]-frame[i]==29]
    if not starts:
        raise ValueError(f"No complete window in {path}")
    x = np.stack([data[i:i+30,:,2:5] for i in starts])
    return torch.tensor(x,dtype=torch.float32), frame[starts]

def body_axes(p):
    # Right hip minus left hip defines the lateral axis in the horizontal plane.
    lateral = F.normalize((p[:,:,24]-p[:,:,23])[:,:,[0,2]],dim=-1).unsqueeze(2)
    plane = p[:,:,:,[0,2]]
    side = (plane*lateral).sum(-1)
    forward = plane[...,1]*lateral[...,0]-plane[...,0]*lateral[...,1]
    return torch.stack([side,p[...,1],forward],dim=-1)

def features(p,mode):
    flat = p.flatten(2)
    if mode in ("base","cnn","dropout","yaw180","local_only"):
        return flat
    if mode=="smooth":
        return F.avg_pool1d(F.pad(flat.transpose(1,2),(2,2),mode="replicate"),5,1).transpose(1,2)
    aligned = body_axes(p)
    if mode=="hip_axes":
        return aligned.flatten(2)
    stance = (aligned[:,:,27,2]-aligned[:,:,28,2]).abs().unsqueeze(-1)
    torso = F.normalize(p[:,:,11]+p[:,:,12]-p[:,:,23]-p[:,:,24],dim=-1)
    values = [torso[:,:,1].abs()]
    for a,b,c in JOINTS:
        values.append(F.cosine_similarity(p[:,:,a]-p[:,:,b],p[:,:,c]-p[:,:,b],dim=-1))
    g = torch.stack(values,dim=-1)
    groups = {"geometry":g, "elbow":g[:,:,1:3], "hip":g[:,:,5:7],
              "knee":g[:,:,3:5], "stance":stance, "no_torso":g[:,:,1:],
              "no_elbow":g[:,:,[0,3,4,5,6]],"no_hip":g[:,:,:5],
              "no_knee":g[:,:,[0,1,2,5,6]]}
    if mode in groups:
        return groups[mode]
    if mode=="fusion":
        return torch.cat([flat,g,stance],dim=2)
    if mode not in ("geometry_stance","knee_stance"):
        raise ValueError(mode)
    return torch.cat([groups[mode.split("_")[0]],stance],dim=2)

def network(mode,width):
    if mode=="cnn":
        return nn.Sequential(nn.Conv1d(width,64,5,padding=2), nn.ReLU(),
                             nn.Conv1d(64,32,3,padding=1),nn.ReLU(),
                             nn.AdaptiveAvgPool1d(1),nn.Flatten(),nn.Linear(32,3))
    layers = [nn.Flatten(), nn.Linear(width*30,128), nn.ReLU()]
    if mode=="dropout":
        layers.append(nn.Dropout(.3))
    return nn.Sequential(*layers,nn.Linear(128,64),nn.ReLU(),nn.Linear(64,3))

def inputs(x,mode):
    return x.transpose(1,2) if mode=="cnn" else x

def train(x,y,mode,seed):
    torch.manual_seed(seed)
    model = network(mode,x.size(2))
    optimizer = torch.optim.Adam(model.parameters(),lr=.001)
    log = []
    for epoch in range(30):
        total = 0.
        for ids in torch.randperm(len(y)).split(16):
            optimizer.zero_grad()
            loss = F.cross_entropy(model(inputs(x[ids],mode)),y[ids])
            loss.backward()
            optimizer.step()
            total += loss.item()*len(ids)
        log.append(round(total/len(y),7))
    return model.eval(), log

def write(name, rows):
    with (OUT/name).open('w',newline='') as file:
        writer = csv.DictWriter(file,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

def study(cv, corrections=False):
    torch.set_num_threads(2)
    OUT.mkdir(exist_ok=True)
    with (ROOT/'manifest.csv').open() as file:
        info = {r['id']:r for r in csv.DictReader(file) if not cv or r['split']=='train'}
    assert len(info)==(15 if cv else 27)
    assert len(set(r['sha256'] for r in info.values()))==len(info)
    targets = {k: LABELS.index(r['label']) for k,r in info.items()}
    results, details, curves = [], [], []
    previous = None
    for config in (FILTERS if corrections else MODES):
        method,mode=FILTERS.get(config,("raw",config))
        if method!=previous:
            poses = {k: windows(ROOT/'poses'/f'{k}.npz',method) for k in info}
            previous = method
        feat = {k:features(p,mode) for k,(p,_) in poses.items()}
        for fold in (range(1,6) if cv else [0]):
            train_ids = [k for k,r in info.items() if r['split']=='train' and int(r['fold'])!=fold
                         and not (mode=='local_only' and r['fold']=='5')]
            test_ids = [k for k,r in info.items() if (int(r['fold'])==fold if cv else r['split']!='train')]
            assert not set(train_ids).intersection(test_ids)
            x = torch.cat([feat[k] for k in train_ids])
            y = torch.cat([torch.full((len(feat[k]),),targets[k]) for k in train_ids])
            if mode=="yaw180":
                flipped = x.reshape(-1,30,33,3)*torch.tensor([-1.,1.,-1.])
                x = torch.cat([x,flipped.flatten(2)])
                y = y.repeat(2)
            for seed in SEEDS:
                model,loss = train(x,y,mode,seed)
                if not cv:
                    curves.append(dict(mode=config,seed=seed,**{f'e{i+1}':v for i,v in enumerate(loss)}))
                    if seed==42:
                        torch.save(dict(mode=mode,method=method,width=x.shape[-1],weights=model.state_dict()),
                                   OUT/f'{config}.pth')
                for k in test_ids:
                    with torch.no_grad():
                        prob = model(inputs(feat[k],mode)).softmax(1)
                    pred = prob.argmax(1)
                    counts = torch.bincount(pred,minlength=3).tolist()
                    row = dict(mode=config,seed=seed,fold=fold,split='cv' if cv else info[k]['split'],
                               id=k,truth=targets[k],n=len(pred),correct=counts[targets[k]],
                               vote=int(prob.mean(0).argmax()),**dict(zip(LABELS,counts)))
                    results.append(row)
                    if seed==42 and not cv:
                        for frame,score in zip(poses[k][1],prob.tolist()):
                            details.append(dict(mode=config,id=k,start=frame,truth=targets[k],
                                                **dict(zip(LABELS,score))))
        print(config,flush=True)
    prefix = 'filtered_' if corrections else ''
    write(prefix+('cv.csv' if cv else 'test.csv'),results)
    if not cv:
        write(prefix+'windows.csv',details)
        write(prefix+'loss.csv',curves)

if __name__=='__main__':
    study('--cv' in sys.argv,'--filters' in sys.argv)
