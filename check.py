"""Check all 25 saved checkpoints against the released test predictions."""
import csv
import numpy as np
import torch
from study import ROOT, OUT, MODES, FILTERS, LABELS, windows, features, network, inputs
from stabilize import load

torch.set_num_threads(2)
def rows(path):
    with path.open() as f:
        return list(csv.DictReader(f))

meta=rows(ROOT/"manifest.csv")
assert len(set(r['sha256'] for r in meta))==len(meta)==27
assert all(sum(r['split']==s and r['label']==label for r in meta)==n
           for label in LABELS for s,n in [('train',5),('self',1),('youtube',3)])
records=rows(OUT/'windows.csv')+rows(OUT/'filtered_windows.csv')
poses={}
for r in meta:
    poses[r["id"]]=windows(ROOT/"poses"/(r['id']+".npz"))
    assert len(poses[r['id']][0])==int(r['windows'])
for item in meta:
    name=item['id']+'.npz'
    expected=load(ROOT/'poses'/name,'stable')
    np.testing.assert_allclose(expected,load(ROOT/'corrected'/name,'raw'),atol=1e-7)
for config in MODES+list(FILTERS):
    state=torch.load(OUT/f"{config}.pth",map_location="cpu",weights_only=True)
    mode=state["mode"]
    model=network(mode,state["width"])
    model.load_state_dict(state["weights"])
    model.eval()
    for r in meta:
        if r["split"]=="train":
            continue
        x,starts=poses[r['id']]
        if config in FILTERS:
            x,starts=windows(ROOT/'poses'/(r["id"]+'.npz'),state["method"])
        ref=[v for v in records if v['mode']==config and v['id']==r['id']]
        assert [int(v["start"]) for v in ref]==starts.tolist()
        with torch.no_grad():
            scores=model(inputs(features(x,mode),mode)).softmax(1).numpy()
        np.testing.assert_allclose(scores,[[float(v[k]) for k in LABELS] for v in ref],atol=1e-5)
print(f'Checked {len(meta)} distinct videos, {len(MODES)+len(FILTERS)} checkpoints, {len(records)} window predictions.')
