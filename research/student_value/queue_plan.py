"""Materialize already decided physical jobs only. No results are read or jobs launched."""
import argparse
import csv
import random
from pathlib import Path

# (maximum distinct arms, maximum newly trained arms per order)
LIMITS = {2:(8,8),3:(8,3),4:(6,6),5:(2,2),6:(5,5)}
DEV=["1222251","1222252"]
FRESH=["1222253","1222254","1222255"]

def read(path):
    with path.open(newline="",encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))

def save(path,rows,cols):
    with path.open("x",newline="",encoding="utf-8") as f:
        out=csv.DictWriter(f,fieldnames=cols.split(),lineterminator="\n")
        out.writeheader()
        out.writerows(rows)

def plan(stage,arms,panel):
    count,new=LIMITS[stage]
    arms=sorted(arms,key=lambda a:a['arm'])
    names=[a['arm'] for a in arms]
    if not (2<=len(arms)<=count) or len(names)!=len(set(names)):
        raise ValueError("Provide distinct physical arms within the stage limit")
    if sum(a["source"]=="train" for a in arms)>new:
        raise ValueError("New fits exceed the fixed queue")
    cases=sorted(p["case"] for p in panel)
    if not cases or len(set(cases))!=len(cases):
        raise ValueError("Expected case IDs unique within this domain")
    random.Random(241223+stage).shuffle(cases)
    orders=FRESH if stage==6 else DEV
    jobs=[];heads=[];episodes=[]
    for j,k in enumerate(orders):
        by={}
        for a in arms:
            key=f"S{stage}_{k}_{a['arm']}"
            h=dict(head=key,arm=a["arm"],parent=a["parent"],recipe=a["recipe"],
                   source=a["source"],order=k,step=3000)
            if h['source']=='train':
                jobs.append(h)
            heads.append(h)
            by[a['arm']]=key
        for i,c in enumerate(cases):
            # Rotations balance lane positions within each training order.
            offset=(i+j)%len(names)
            seq=names[offset:]+names[:offset]
            for pos,name in enumerate(seq,1):
                head=by[name]
                episodes.append(dict(job=f"{head}_{c}",block=f"S{stage}_{k}_{c}",
                                     position=pos,case=c,head=head,arm=name,order=k,
                                     eval_seed=0,action_offset=0))
    return jobs,heads,episodes

if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("stage",type=int,choices=LIMITS)
    ap.add_argument("arms",type=Path)
    ap.add_argument("panel",type=Path)
    ap.add_argument("dest",type=Path)
    a=ap.parse_args()
    jobs,heads,episodes=plan(a.stage,read(a.arms),read(a.panel))
    a.dest.mkdir(parents=True,exist_ok=False)
    save(a.dest/"train.csv",jobs,"head arm parent recipe source order step")
    save(a.dest/"heads.csv",heads,"head arm parent recipe source order step")
    save(a.dest/"episodes.csv",episodes,"job block position case head arm order eval_seed action_offset")
    print("new updates",3000*len(jobs),"heads",len(heads),"episodes",len(episodes))
