"""Emit fixed inputs without consulting any student outcome."""
import argparse
import csv
import random
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
PREV = HERE.parent / "p13_14" / "design"
SEEDS = (1222240, 1222241)
SOLOS = (("D1_1000",2), ("D1_1101",2), ("D1_1000",3), ("D1_1010",3),
         ("D2_1100",2), ("D3_1110",1), ("D3_1110",4))
PANELS = {"D1_1001": ("D1_1011", "D1_0001"), "D2_1100": ("D2_1000",),
          "D3_1110": ("D3_1111",)}
PHASES = "0 1 2 3 4 5 6 7 8 9"


def read(path):
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def build():
    out = defaultdict(list)
    for tag in ('keep', 'retain'):
        out[tag] = read(PREV / (tag + '.csv'))
    scores = {r['assignment']:r for r in read(PREV / "scores.csv")}
    origin = {r["head"]:r["stage"] for r in read(PREV / "aliases.csv")}
    heads = {}
    seq = 0

    def branches(aid):
        return [scores[aid][f"b{i}"] for i in range(1,5)]

    def register(h, source, seed, aid, parent=""):
        heads[h] = dict(head=h, source=source, seed=seed, assignment=aid, step=100,
                        parent=parent, group=aid[:2])
        return h

    def old(seed, aid):
        return register(f"p14_{seed}_{aid}", "P14", seed, aid)

    def dense(stage, h, step, bs, use_keep):
        out["dense"].append(dict(stage=stage, head=h, step=step, branches=" ".join(bs),
                                 keep_panel=int(use_keep), phases=PHASES, K=1))

    def train(stage, seed, aid, positions, label):
        draw = seed if seed in SEEDS else seed-2
        ref = f"p14_{draw}_{aid[:2]}_" + {"D1":"1000","D2":"1100","D3":"1110"}[aid[:2]]
        h = register(f"{stage.lower()}_{seed}_{label}", "new", seed, aid)
        bs = branches(aid)
        out["train"].append(dict(stage=stage, head=h, seed=seed, draw_seed=draw, role="four",
             positions=" ".join(map(str,positions)), template=f"wide1_{draw}_AB", steps=100,
             source="new", init="root", group=aid[:2], arm=aid, padding_ref=ref,
             **{f"b{i+1}": b for i,b in enumerate(bs)}))
        obs = [bs[i-1] for i in positions]
        if stage == "P16b":
            anchor = next(a for a in PANELS if a[:2] == aid[:2])
            obs = sorted(set(bs+branches(anchor)))
        for k in (50,100):
            dense(stage,h,k,obs,True)
        out["fm4"].append(dict(stage=stage, head=h, step=100, panel='keep',
                       noise='62001 62002 62003 62004', inference_step=10))
        return h

    def schedule(stage, tag, seed, names, cases, reps=2, mode="full"):
        nonlocal seq
        for rep in range(1,reps+1):
            for case in cases:
                block = f"{stage.lower()}_{tag}_{seed}_{case}_r{rep}"
                order = list(names)
                if (seed%2 + rep-1) % 2:
                    order.reverse()
                for i,h in enumerate(order,1):
                    seq += 1
                    out["episodes"].append(dict(job=f"{block}_p{i}", stage=stage, head=h,
                        case=case, purpose="keep" if case=="c108" else "source",
                        rep=rep,eval_seed=0,mode=mode,reuse_job="",train_seed=seed,block=block,
                        position=i,initial_head=h,swap_before_query="",first_control=8,
                        group=heads[h]["group"],assignment=heads[h]["assignment"],
                        queue_index=seq))

    for seed in SEEDS:
        for aid,i in SOLOS:
            b = branches(aid)[i-1]
            h = train("P15a",seed,aid,[i],"solo_"+b)
            schedule("P15a",b,seed,[h],[b[:4]])
        drop = train("P15b",seed,"D1_1000",[1,2,4],"drop_c256")
        combo = [old(seed,'D1_1000'),drop,old(seed,'D1_1010')]
        schedule("P15b","triplet",seed,combo,["c215","c256"])
        new_seed = seed+2
        perm = list(range(1,101))
        random.Random(new_seed).shuffle(perm)
        for k,src in enumerate(perm,1):
            out["order"].append(dict(seed=new_seed,draw_seed=seed,step=k,source_step=src))
        duo = [train("P15c",new_seed,x,[1,2,3,4],x) for x in ('D1_1000','D1_1010')]
        schedule("P15c","reorder",new_seed,duo,["c215","c256"])

    for anchor, swaps in PANELS.items():
        g = anchor[:2]
        base = branches(anchor)
        cases = [b[:4] for b in base]
        extra = sorted({b for x in swaps for b in branches(x)} - set(base))
        dense("P16b","root",0,extra,False)
        for choice in (anchor, *swaps):
            out["menu"].append(dict(anchor=anchor, changed=next(
                (i+1 for i,(l,r) in enumerate(zip(base,branches(choice))) if l!=r),0),
                **scores[choice]))
        for seed in SEEDS:
            h0 = old(seed,anchor)
            actual = [h0]
            virtual = []
            for aid in swaps:
                hv = register(f"virtual_{seed}_{aid}", "virtual", seed, aid, h0)
                ht = train("P16b",seed,aid,[1,2,3,4],aid)
                virtual.append(hv)
                actual.append(ht)
                out["links"].append(dict(seed=seed,group=g,anchor=anchor,trial=aid,
                    baseline_head=h0,virtual_head=hv,trained_head=ht))
            for case in cases:
                out['anchor_inputs'].append(dict(seed=seed, group=g, assignment=anchor, head=h0,
                                  source_stage=origin[h0],case=case, rep=1, mode='full'))
            # Only these proxy episodes may form new predictions.
            schedule("P16a",g,seed,virtual,cases,reps=1,mode="virtual")
            schedule("P16b",g,seed,actual,cases)
            schedule("P16b",g,seed,actual,["c108"],reps=1)
    out["heads"] = list(heads.values())
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("dest",type=Path)
    root = parser.parse_args().dest
    root.mkdir(parents=True, exist_ok=True)
    for name,rows in build().items():
        with (root / (name+".csv")).open("w",newline="") as f:
            w = csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator="\n")
            w.writeheader()
            w.writerows(rows)


if __name__ == "__main__":
    main()
