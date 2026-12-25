"""Research-side P15/P16 tables. No server dependency or input to the next plan."""
from pathlib import Path
import csv
import gzip
import json
import numpy as np

HERE = Path(__file__).resolve().parent
PRE = HERE.parent / 'p15_16'
R = PRE / 'results'
OLD = HERE.parent / 'p13_14' / 'results'


def read(p):
    with p.open(newline='') as f:
        return list(csv.DictReader(f))


def lines(p, pattern):
    for path in sorted(p.glob(pattern)):
        with gzip.open(path, 'rt') as f:
            for row in f:
                yield json.loads(row)


def write(tag, rows):
    folder = HERE / 'observed'
    folder.mkdir(exist_ok=True)
    with (folder / (tag+'.csv')).open('w', newline='') as f:
        out = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator='\n')
        out.writeheader()
        out.writerows(rows)


def metrics(rr):
    return np.mean([[float(t['success']), t['termination']=='contact_at_fault',
                     t['termination']=='off_drivable', float(t['DS'])] for t in rr], axis=0)


def first():
    out = {}
    for p in [R/'P16a',R/'P16b', OLD/'P14a',OLD/'P14b']:
        for z in lines(p,'queries*.gz'):
            if int(z['frame'])==8:
                out[z['job']] = np.asarray(z['plan'])[:, :2]
    return out


def gap(x):
    return np.linalg.norm(x,axis=1).mean()


def cos(x,y):
    denom = np.linalg.norm(x)*np.linalg.norm(y)
    return (x*y).sum()/denom if denom else ''


def p16():
    from ..p15_16.virtual import decision
    menu = {t['assignment']: t for t in read(PRE/'design/menu.csv')}
    hist = [dict(z['result'],assignment=z['assignment']) for z in lines(R/'P16a','anchors*.gz')]
    virtual = read(R/'P16a/episodes.csv')
    real = read(R/'P16b/episodes.csv')
    plans = first()
    def get(data, a, s, c=None):
        return [z for z in data if z['assignment']==a and int(z['train_seed'])==s
                and z['case']!='c108' and (not c or z['case']==c)]
    def xy(rr):
        return np.mean([plans[z['job']] for z in rr], axis=0)
    pairs, choices = [], []
    for s in [1222240,1222241]:
        for anchor in dict.fromkeys(t['anchor'] for t in menu.values()):
            ids = [a for a,t in menu.items() if t['anchor']==anchor]
            before = {a:get(hist+virtual,a,s) for a in ids}
            after = {a:get(real,a,s) for a in ids}
            pick = decision(before, anchor)
            best = decision(after, anchor)
            for a in ids:
                prob = metrics(before[a])
                ans = metrics(after[a])
                choices.append(dict(seed=s,assignment=a,anchor=anchor,selected=int(pick==a),
                            hindsight=int(best==a),predicted_success=round(4*prob[0]),
                            predicted_fault=round(4*prob[1]),predicted_off=round(4*prob[2]),
                            success=round(8*ans[0]),fault=round(8*ans[1]),off=round(8*ans[2]),
                            DS=ans[3],rep1=round(4*metrics([z for z in after[a] if z['rep']=='1'])[0])))
                if a==anchor:
                    continue
                for i in range(1,5):
                    t = menu[a]
                    c = t[f'b{i}'][:4]
                    is_self = int(t['changed'])==i
                    h,v,b,r = (get(rr,name,s,c) for rr,name in
                               [(hist,anchor),(virtual,a),(real,anchor),(real,a)])
                    dv,dt = metrics(v)-metrics(h), metrics(r)-metrics(b)
                    d = float(t[f'D{i}'])-float(menu[anchor][f'D{i}'])
                    p,q,u,w = map(xy, (h,v,b,r))
                    x,y = q-u,w-u
                    pairs.append(dict(seed=s,assignment=a,anchor=anchor,case=c,own=int(is_self),
                        hist=metrics(h)[0],virtual=metrics(v)[0],fresh_anchor=metrics(b)[0],
                        trained=metrics(r)[0],pred_delta=dv[0],true_delta=dt[0],
                        fault_pred=dv[1],fault_delta=dt[1],off_pred=dv[2],off_delta=dt[2],
                        DS_pred=dv[3],DS_delta=dt[3],D_delta=d,
                        D_direction=-int(np.sign(d)) if abs(d)>.01 else 0,
                        virtual_error_m=gap(q-w),zero_error_m=gap(y),virtual_move_m=gap(x),
                        old_shift_m=gap(p-u),frozen_delta_error_m=gap(q-p-y),
                        cos64=cos(x,y),frozen_cos64=cos(q-p,y),cos5=cos(x[:5],y[:5]),
                        virtual_error5_m=gap((q-w)[:5]),zero_error5_m=gap(y[:5])))
    write('p16_effects',pairs)
    write('p16_choices',choices)


def p15():
    out = []
    for stage in ['P15b','P15c']:
        d = R/stage
        jobs = {r['job']:r for r in read(d/'episodes.csv') if r['case']=='c215'}
        workers = {r['job']:r['worker'] for r in read(d/'dispatch.csv')}
        gaps = {j:{} for j in jobs}
        for z in lines(d,'ticks*.gz'):
            if z['job'] in jobs and 37<=z['frame']<=43:
                gaps[z['job']][z['frame']] = z['traffic']['nearest_polygon_distance']*100
        for j,r in jobs.items():
            g = gaps[j]
            out.append(dict(job=j,head=r['head'],worker=workers[j],rep=r['rep'],success=r['success'],
                            reason=r['termination'],frame=r['terminal_frame'],DS=r['DS'],
                            pre39_cm=g.get(39,''),min_pre37_43_cm=min(g.values())))
    write('p15_geometry',out)


if __name__ == '__main__':
    p15()
    p16()
