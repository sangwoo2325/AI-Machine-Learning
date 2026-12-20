"""Classify one NPZ file using a saved model, including the window boundaries."""
import argparse
from pathlib import Path
import torch
from study import ROOT, OUT, LABELS, windows, features, network, inputs

@torch.no_grad()
def predict(path,mode):
    state = torch.load(OUT/f'{mode}.pth',map_location="cpu",weights_only=True)
    model = network(state["mode"],state["width"])
    model.load_state_dict(state["weights"])
    method=state.get("method","raw")
    if Path(path).resolve().parent==ROOT/"corrected":
        if method!="stable":
            raise ValueError("For an unfiltered model, supply the original NPZ in poses/")
        method="raw"
    x,frame=windows(path,method)
    scores=model.eval()(inputs(features(x,state["mode"]),state["mode"])).softmax(1)
    return frame,scores

if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("file",type=str)
    parser.add_argument("--mode",default="stable_geometry_stance")
    args=parser.parse_args()
    starts,prob=predict(args.file,args.mode)
    for start,row in zip(starts,prob):
        print(f'{start:04d}-{start+29:04d} {LABELS[row.argmax()]} {row.max():.1%}')
    print("Mean softmax prediction:",LABELS[prob.mean(0).argmax()])
