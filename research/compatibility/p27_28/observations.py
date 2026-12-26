"""Research-side P25–P26 summaries. This module is never part of server dispatch."""
from pathlib import Path
import pandas as pd
import numpy as np
from ..p25_26 import observations as prior

HERE = Path(__file__).resolve().parent
OUT = HERE / "observed"
LAST = HERE.parent / "p25_26"
R = LAST / "results"
KEY = ["train_seed", "action_offset"]


def save(frame, name):
    frame.to_csv(OUT / (name + ".csv"), index=False, float_format="%.9g")


def main():
    OUT.mkdir(exist_ok=True)
    stages = ["Noise", "Transfer", "Swap", "Reset", "Side", "Source"]
    raw = pd.concat([pd.read_csv(R / s / "episodes.csv") for s in stages], ignore_index=True)
    old = pd.read_csv(LAST / "design/prior.csv")
    earlier = pd.concat([pd.read_csv(HERE.parent / path) for path in old.path.unique()])
    reuse = earlier[earlier.job.isin(old.job)].copy()
    reuse["stage"] = "Source"
    frame = pd.concat([raw, reuse], ignore_index=True)
    frame["fault"] = frame.termination.eq("contact_at_fault").astype(int)
    frame["other"] = frame.termination.eq("contact_not_at_fault").astype(int)
    frame["off"] = frame.termination.eq("off_drivable").astype(int)
    frame["strict"] = (frame.success.eq(1) & frame.goal.eq(1) & frame.contacts.eq(0)).astype(int)
    frame["prior"] = frame.job.isin(old.job).astype(int)
    cases = frame.groupby(["stage","case","arm"]).agg(
        n=("job","size"),prior=("prior","sum"),ok=("success","sum"),strict=("strict","sum"),
        goal=("goal","sum"),DS=("DS","mean"),route=("route","mean"),
        fault=("fault","sum"),other=("other","sum"),off=("off","sum"))
    save(cases.reset_index(),"per_case")
    d = frame[frame.stage.eq("Source")]
    save(d[["job","case","train_seed","action_offset","arm","prior","success","strict",
            "goal","DS","route","termination","contacts","fault"]],"source")
    z = frame[frame.stage.isin(["Transfer","Noise"]) & frame.arm.ne("root")].copy()
    panels = []
    for stage, row in z.groupby("stage"):
        x = row.pivot(index=KEY, columns="arm", values="success")
        for base in (["B100","PoolOK"] if stage=="Transfer" else ["B100","FirstOK"]):
            for arm in x:
                if base == arm:
                    continue
                a,b = x[base], x[arm]
                panels.append(dict(stage=stage,base=base,arm=arm,start=a.sum(),end=b.sum(),
                    kept=(a*b).sum(),lost=(a*(1-b)).sum(),gain=((1-a)*b).sum(),miss=((1-a)*(1-b)).sum()))
    save(pd.DataFrame(panels),"transitions")
    c = frame[frame.case.eq("c080")].pivot(index=KEY+["rep"], columns="arm",values="success")
    save(c.reset_index(),"cells")
    k = ["head","action_offset","case","train_seed","arm"]
    repeat = frame[frame.stage.eq("Reset")].merge(z,on=k,suffixes=("_r2","_r1"))
    save(repeat[k+["success_r1","success_r2","DS_r1","DS_r2","termination_r1","termination_r2"]],"repeat")
    save(z.groupby(["action_offset","stage"]).success.agg(["size","sum"]).reset_index(),"offsets")
    geometry(z)
    probes(z)


def geometry(z):
    ticks = {}
    for src,pat in [(prior.OLD,"Capture/ticks*.gz"),(R,"Noise/ticks*.gz"),(R,"Transfer/ticks*.gz")]:
        for r in prior.stream(src,pat):
            if r["frame"]==53:
                ticks[r["job"]]=r["pre"]
    u=ticks[prior.REF["c080"]]
    rows=[]
    for r in z.itertuples():
        t=ticks.get(r.job)
        if t is None:
            continue
        dx,dy=np.subtract(t["position"],u["position"])[:2]
        s,c=np.sin(u["heading"]),np.cos(u["heading"])
        rows.append(dict(job=r.job,y=-s*dx+c*dy,distance=np.hypot(dx,dy),along=c*dx+s*dy,
                         speed=t["speed"]-u["speed"]))
    b=z.merge(pd.DataFrame(rows),how="left")
    save(b[["job","train_seed","action_offset","arm","success","termination","terminal_frame",
            "y","distance","along","speed"]],"geometry")
    m=b.pivot(index=KEY,columns="arm",values="y")
    save(m[["Both","Peers"]].reset_index(),"paired_y")
    out=[]
    for event in ("early","late"):
        for (sd,offset),g in b.groupby(KEY):
            passed=g[g.success.eq(1)]
            cond=(g.termination.str.startswith("contact") & g.terminal_frame.between(58,90)
                  if event=="early" else g.termination.eq("off_drivable") & g.terminal_frame.ge(150))
            failed=g[cond]
            d=dict(event=event,seed=sd,offset=offset,passed=len(passed),failed=len(failed))
            for col in ("y","distance","speed"):
                delta=passed[col].dropna().to_numpy()[:,None]-failed[col].dropna().to_numpy()
                if col=="y" and event=="late":
                    delta=-delta
                d[col]=((delta<0)+0.5*(delta==0)).mean() if delta.size else np.nan
                d[col+"_wins"]=(delta<0).sum()
                d["pairs"]=delta.size
            out.append(d)
    save(pd.DataFrame(out),"rank")


def probes(z):
    # Keep the same FM4 vector metric and dense weighting as P23–P24.
    prior.OUT = OUT
    original = prior.stream
    def records(root, pattern):
        yield from original(root, pattern)
        if root == prior.R:
            yield from original(R, pattern)
    prior.stream = records
    try:
        prior.probes(z)
    finally:
        prior.stream = original
    f=pd.read_csv(OUT/"fm4.csv")
    cols=["paired_mse","mse90","energy","energy90"]
    for arm in ("PoolAll","PoolFail"):
        ref=f[f.arm.eq(arm)].set_index("seed")[cols].reindex(f.seed).to_numpy()
        x=f[cols].to_numpy()
        f["pct_vs_"+arm]=(200*np.abs(x-ref)/(x+ref)).max(axis=1)
    save(f,"fm4")


if __name__ == "__main__":
    main()
