"""P17/P18 fixed schedules. Only P15/P16 design inputs are read."""
from collections import defaultdict
from pathlib import Path
import csv
import sys

HERE = Path(__file__).resolve().parent
SOURCE = HERE.parent / "p15_16" / "design"
SPECS = (
    ("P17a", "D1_1001", "D1_1011", (40,41), "AZB", ("c215","c238")),
    ("P17b", "D2_1100", "D2_1000", (42,43), "AZB", ()),
    ("P18a", "D2_1100", "D2_1000", (40,41), "AZBULG", ()),
    ("P18b", "D3_1110", "D3_1111", (40,41), "ABULG", ()),
)


def read(name):
    with (SOURCE / (name+'.csv')).open(newline='') as f:
        return list(csv.DictReader(f))


def build():
    out = defaultdict(list)
    for k in ['order', 'keep', 'retain']:
        out[k] = read(k)
    tab = {m['assignment']:m for m in read('menu')}
    links = {(int(z['seed']),z['trial']):z for z in read('links')}
    for stage,a,b,orders,arms,subset in SPECS:
        g = a[:2]
        donor = int(tab[b]['changed'])
        aa = [tab[a][f'b{i}'] for i in range(1,5)]
        bb = [tab[b][f'b{i}'] for i in range(1,5)]
        branches = aa+[bb[donor-1]]
        cases = list(subset) or [v[:4] for v in aa]
        for suffix in orders:
            seed = 1222200+suffix
            draw = seed if suffix<42 else seed-2
            origin = links[draw,b]
            names = {}
            for arm in arms:
                assignment = a if arm=='A' else b if arm=='B' else g+'_'+arm
                old = arm in 'AB' and suffix<42
                source = ('P14' if arm=='A' else 'P16b') if old else 'new'
                h = (origin['baseline_head' if arm=='A' else 'trained_head']
                     if old else f'{stage.lower()}_{seed}_{g}_{arm}')
                names[arm] = (h,assignment)
                meta = dict(stage=stage,head=h,source=source,group=g,seed=seed,
                            assignment=assignment,arm=arm,step=100,donor=donor,
                            donor_case=aa[donor-1][:4],a=a,b=b)
                out['heads'].append(meta)
                if old:
                    continue
                train = dict(meta,draw_seed=draw,template=f'wide1_{draw}_AB',
                             init='root',padding_ref=origin['baseline_head'],
                             alternate=bb[donor-1],steps=100,max_trial_steps=400 if arm in 'LG' else 100,
                             **{f'b{i+1}':v for i,v in enumerate(aa)})
                out['train'].append(train)
                out['fm4'].append(dict(stage=stage,head=h,step=100,panel='keep',
                             noise='62001 62002 62003 62004',inference_step=10))
                out['dense'].append(dict(stage=stage,head=h,step=100,branches=' '.join(branches),
                              keep_panel=1,phases='0 1 2 3 4 5 6 7 8 9',K=1))
            def schedule(case, pos, rep, letters):
                n = len(letters)
                k = (pos+suffix)%n
                order = letters[k:]+letters[:k]
                if rep==2:
                    order = order[::-1]
                block = f'{stage.lower()}_{seed}_{case}_r{rep}'
                for j,arm in enumerate(order,1):
                    h,ass = names[arm]
                    purpose = ('keep' if case=='c108' else
                               'own' if case==aa[donor-1][:4] else 'peer')
                    out['episodes'].append(dict(job=f'{block}_p{j}',stage=stage,head=h,
                          case=case,purpose=purpose,rep=rep,eval_seed=0,mode='full',
                          train_seed=seed,block=block,position=j,initial_head=h,
                          swap_before_query='',first_control=8,group=g,assignment=ass,
                          arm=arm,queue_index=len(out['episodes'])+1))
            for i,case in enumerate(cases):
                for rep in (1,2):
                    schedule(case,i,rep,arms)
            if stage.startswith('P18'):
                schedule('c108',4,1,'AULG')
    return out


def main():
    dest = Path(sys.argv[1]) if len(sys.argv)>1 else HERE/'design'
    dest.mkdir(parents=True,exist_ok=True)
    for name,rows in build().items():
        with (dest/(name+'.csv')).open('w',newline='') as f:
            w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n')
            w.writeheader()
            w.writerows(rows)


if __name__=='__main__':
    main()
