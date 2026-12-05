"""Replay and benchmark the installed/source-selected public v0.55 API."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import time
import warnings

import numpy as np
from lebre import Lebre

ROOT=Path(__file__).resolve().parents[1]
def fixture_inputs():
    base=ROOT/"tests"
    for p in sorted((base/"fixtures_v055").glob("*.json")):
        m=json.loads(p.read_text(encoding="utf-8"))
        folder=p.parent if m["inputs"]=="here" else base/m["inputs"]
        with np.load(folder/(p.stem+".npz")) as a:
            yield p.stem,a["X"],a["y"],a["q"],{k:m[k] for k in ("season","season2","reference")}

def real_inputs(folder):
    for p in sorted(folder.glob("*.npz")):
        with np.load(p) as a:
            yield p.stem,a["X"],a["y"],a["q"],dict(season=24,season2=168,reference="seasonal")

def replay(case):
    name,X,y,q,kwargs=case
    m=Lebre(X.shape[1],**kwargs);f=np.empty((len(y),3))
    with warnings.catch_warnings(record=True) as ws:
        warnings.simplefilter("always",RuntimeWarning)
        for j,(x,z,a) in enumerate(zip(X,y,q)):
            pred=m.step(x,float(z) if np.isfinite(z) else None,quarantine=bool(a))
            f[j]=pred.value,pred.lower,pred.upper
    assert np.isfinite(f[:,0]).all(),name
    w=Counter(f"{Path(z.filename).name}: {z.message}" for z in ws)
    return dict(steps=len(y),point_sha256=hashlib.sha256(f[:,0].tobytes()).hexdigest(),
         interval_sha256=hashlib.sha256(f[:,1:].tobytes()).hexdigest(), events=[str(e) for e in m.events],
         structure=m.structure,flops=m.cost_per_step,warnings=dict(w))

def bench(focus):
    n=8000; rng=np.random.default_rng(5510)
    d={"ordinary":2,"structure":8,"constant":2}[focus]
    X=rng.normal(size=(n,d)); noise=rng.normal(size=n)
    if focus=="ordinary": y=17+np.sin(np.arange(n)*2*np.pi/24)*2+X[:,0]+noise
    elif focus=="structure": y=np.convolve(X[:,2],[.7,.4,.2],mode="full")[:n]+noise*.2+np.roll(X[:,5],2)*(np.arange(n)>n//2)
    else: y=np.zeros(n);y[2000::10]=1
    model=Lebre(d,season=24)
    t=time.perf_counter()
    for x,z in zip(X,y):model.step(x,float(z))
    return time.perf_counter()-t

def main():
    p=argparse.ArgumentParser();p.add_argument("mode",choices=("replay","bench"))
    p.add_argument("--real",type=Path);p.add_argument("--case",choices=("ordinary","structure","constant"))
    a=p.parse_args()
    if a.mode=="replay":
        cases=list(fixture_inputs())
        if a.real:cases+=list(real_inputs(a.real))
        print(json.dumps({c[0]:replay(c) for c in cases},indent=2))
    else:
        print(bench(a.case))
if __name__=="__main__":main()
