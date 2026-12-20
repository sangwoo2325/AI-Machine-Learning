"""Offline pose correction. Each take and each run of consecutive frames stays separate."""
from pathlib import Path
import csv
import numpy as np

USE_RETRACK = True
ROOT = Path(__file__).resolve().parent
EDGES = [(11,13),(12,14),(13,15),(14,16),(23,25),(24,26),(25,27),(26,28),
         (27,29),(28,30),(27,31),(28,32)]
VISIBLE = [0,11,12,13,14,15,16,23,24,25,26,27,28,29,30,31,32]
METHODS = ['raw','mean5','median3','stable']

def length(x):
    return np.linalg.norm(x,axis=-1)

def neighborhood(p,radius):
    padded = np.pad(p,((radius,radius),(0,0),(0,0)),mode="edge")
    return np.lib.stride_tricks.sliding_window_view(padded,2*radius+1,axis=0)

def median3(p):
    return np.median(neighborhood(p,1),axis=-1)

def short_spikes(p):
    # A joint jumps away and returns to nearby endpoints within 2-4 frames.
    result = p.copy()
    for size in (2,3,4):
        if len(p)<size+2:
            break
        left,right = result[:-size-1],result[size+1:]
        distance = length(right-left)
        before = length(result[1:-size]-left)
        after = length(right-result[size:-1])
        excursions = np.minimum(before,after) > np.maximum(.095,1.35*distance)
        for t,joint in zip(*np.where(excursions)):
            result[t+1:t+size+1,joint] = np.linspace(result[t,joint],result[t+size+1,joint],size+2)[1:-1]
    return result

def consistent_sides(data):
    # Only resolve large, abrupt left/right inversions. Keep the majority orientation.
    result = data.copy()
    for start,end in ((11,23),(23,25),(25,33)):
        block = result[:,start:end,2:6]
        x = block[:,:,:3]
        flip = np.arange(end-start)^1
        if start < 25:
            axis = x[:,0]-x[:,1]
            nearby = np.median(neighborhood(axis[:,None],6)[:,0],axis=-1)
            reverse = (axis*nearby).sum(1) < 0
            block[reverse] = block[reverse][:,flip]
            continue
        reference = [0,1,2,3,6,7]
        pair = x[:,reference]
        same = length(pair[1:]-pair[:-1]).mean(1)
        switched = length(pair[1:,np.arange(len(reference))^1]-pair[:-1]).mean(1)
        change = (same>.12) & (switched < same*.55)
        reverse = np.r_[False,np.cumsum(change)%2==1]
        if reverse.sum()>len(reverse)/2:
            reverse = ~reverse
        block[reverse] = block[reverse][:,flip]
    return result

def stabilize(p,visibility):
    clean = short_spikes(median3(p))
    if len(p)<4:
        return clean
    # Downweight large deviations from the local trajectory, especially in depth.
    for sequence in (clean,clean[::-1]):
        jump = length(sequence[0]-sequence[1])>.14
        sequence[0,jump] = sequence[1,jump]
    context = neighborhood(clean,4)
    center = np.median(context,axis=-1)
    deviation = length(clean-center)
    confidence = (.45+.55*visibility) / (1+(deviation/.085)**2)
    weights = neighborhood(confidence[...,None],4)
    weights = weights*np.exp(-.5*(np.arange(-4,5)/np.array([1.45,1.45,1.9])[:,None])**2)
    smooth = (context*weights).sum(-1)/weights.sum(-1)
    # When a change still exceeds plausible interframe travel, ease only its vicinity.
    speed = length(np.diff(smooth,axis=0))
    strength = np.clip((np.maximum(np.pad(speed,((1,0),(0,0))),
                                   np.pad(speed,((0,1),(0,0))))-.075)/.065,0,1)
    wide = neighborhood(smooth,6)
    kernel = np.exp(-.5*(np.arange(-6,7)/2.6)**2)
    blend = neighborhood(strength[...,None],4).max(-1)
    blend = neighborhood(blend,2).mean(-1)
    smooth += blend*(np.average(wide,axis=-1,weights=kernel)-smooth)
    # Limit limb-length drift using each recording's own proportions.
    for parent,child in EDGES:
        typical = np.median(length(clean[:,child]-clean[:,parent]))
        bone = smooth[:,child]-smooth[:,parent]
        factor = typical/np.maximum(length(bone),1e-6)
        adjustment = bone * (.80*(np.clip(factor,.65,1.6)-1))[:,None]
        smooth[:,child] += adjustment
        if child in (15,16):
            smooth[:,child+2:child+7:2] += adjustment[:,None]
    return smooth

def segments(data):
    frames = data[:,0,0].astype(int)
    return np.split(data,np.flatnonzero(np.diff(frames)!=1)+1)

def filtered(data,method):
    if method=='raw':
        return data.copy()
    if method not in METHODS:
        raise ValueError(method)
    out = data.copy()
    for run in segments(out):
        p = run[:,:,2:5]
        if method=='mean5':
            p[:] = neighborhood(p,2).mean(-1)
        elif method=='median3':
            p[:] = median3(p)
        else:
            matched = consistent_sides(run)
            run[:,:,5] = matched[:,:,5]
            p[:] = stabilize(matched[:,:,2:5],matched[:,:,5])
    return out

def load(path,method):
    data = np.load(path)['data'].reshape(-1,33,6)
    # One clip has a log across the head. The detector confuses arms with legs.
    # Re-use the original sample times so all runs have identical evaluation windows.
    if (USE_RETRACK and method=='stable' and Path(path).resolve()==ROOT/'poses'/'v_Lunges_g13_c01.npz'):
        source=np.load(ROOT/'retracked.npz')['data'].reshape(-1,33,6)
        frames=source[:,0,0]
        query=data[:,0,0]
        assert frames[0]<=query.min() and frames[-1]>=query.max() and np.diff(frames).max()<=5
        for j in range(33):
            for d in range(2,6):
                data[:,j,d]=np.interp(query,frames,source[:,j,d])
        data[~np.isin(query,frames),:,5]=0.
    return filtered(data,method)

def statistics(key,data,method):
    delta,accel,drift=[],[],[]
    for run in segments(data):
        if len(run)<2:
            continue
        p=run[:,:,2:5]
        velocity = np.diff(p[:,VISIBLE],axis=0)
        delta.extend(length(velocity).max(1))
        accel.extend(length(np.diff(velocity,axis=0)).ravel())
        bones=np.stack([length(p[:,a]-p[:,b]) for a,b in EDGES[:8]],axis=1)
        drift.extend(abs(bones-np.median(bones,axis=0)).ravel())
    return dict(id=key,method=method,frames=len(data),jump15=int((np.array(delta)>.15).sum()),
                peak_cm=100*max(delta),p95_mm=1000*np.percentile(accel,95),
                mean_mm=1000*np.mean(accel),bone_mm=1000*np.mean(drift))

if __name__=='__main__':
    output=ROOT/'corrected'
    output.mkdir(exist_ok=True)
    metrics=[]
    for path in sorted((ROOT/'poses').glob('*.npz')):
        for method in METHODS:
            data=load(path,method)
            metrics.append(statistics(path.stem,data,method))
            if method=='stable':
                np.savez_compressed(output/path.name,data=data.reshape(-1,6))
    with (ROOT/'results'/'quality.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=metrics[0])
        w.writeheader()
        w.writerows(metrics)
    for method in METHODS:
        rows=[r for r in metrics if r['method']==method]
        print(method,'jumps',sum(r['jump15'] for r in rows),'mean accel, p95, bone (mm)',
              [round(np.mean([r[k] for r in rows]),2) for k in ('mean_mm','p95_mm','bone_mm')])
    for r in metrics:
        if r['method']=='stable' and r['jump15']:
            print(r['id'],r['jump15'],round(r['peak_cm'],2))
