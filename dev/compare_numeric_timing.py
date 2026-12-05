"""Paired, alternating wall-time benchmark. Run in an otherwise idle environment."""
import argparse,json,os,statistics,subprocess,sys
from pathlib import Path
from random import Random

def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--baseline",type=Path,required=True);cli.add_argument("--candidate",type=Path,required=True)
    cli.add_argument("--reps",type=int,default=9);args=cli.parse_args()
    runner=Path(__file__).with_name("verify_numeric.py").resolve()
    roots=[args.baseline.resolve(),args.candidate.resolve()]
    def measure(i,case):
        env=dict(os.environ,PYTHONPATH=str(roots[i]/"src"),OPENBLAS_NUM_THREADS="1",OMP_NUM_THREADS="1")
        return float(subprocess.check_output([sys.executable,str(runner),"bench","--case",case],env=env))
    out={}
    scenarios=["ordinary","structure","constant"]
    for case in scenarios:
        for i in [0,1]:measure(i,case)
    results={s:[] for s in scenarios}
    rng=Random(5510)
    for j in range(args.reps):
        order=scenarios.copy();rng.shuffle(order)
        for case in order:
            a={}
            for i in ([0,1] if j%2==0 else [1,0]):
                a[i]=measure(i,case)
            results[case].append([a[0],a[1]])
    for case,vals in results.items():
        ratio=[new/old for old,new in vals]
        out[case]=dict(seconds=vals,ratios=ratio,median=statistics.median(ratio),passes=statistics.median(ratio)<=1.05)
    print(json.dumps(out,indent=2))

if __name__=="__main__":main()
