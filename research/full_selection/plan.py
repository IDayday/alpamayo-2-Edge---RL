"""Build only the approved full-panel run list. No old scores, model imports or checksums."""
import argparse
import csv
import random
from pathlib import Path

HERE = Path(__file__).resolve().parent
RESEARCH = HERE.parent
ORDERS = (1222241, 1222242)
DRAWS = {'R1': 715311, 'R2': 715337}
FITS = ('N', 'R1', 'R2', 'X', 'Y')
ARMS = ('L', 'J', 'N', 'N2k', 'R1', 'R2', 'X', 'Y')
# A balanced order for eight heads. Rotate labels, not the slots of the model.
WILLIAMS = (0, 1, 7, 2, 6, 3, 5, 4)


def read(path):
    with path.open(newline='', encoding='utf-8-sig') as src:
        return list(csv.DictReader(src))


def write(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('w', encoding='utf-8', newline='') as file:
        w = csv.DictWriter(file, fieldnames=rows[0], lineterminator='\n')
        w.writeheader()
        w.writerows(rows)


def menus():
    # The original, per-case zero-based inventory. No later filtering.
    branches = [r for r in read(RESEARCH/'results/assignments.csv')
                if r['bank']=='A' and r['arm'] in ('L','J')]
    drives = {r['case']:r['drive'] for r in read(RESEARCH/'h2h3/stage1/design/cases.csv')}
    count = {r['case']:int(r['choices']) for r in branches if r['arm']=='L'}
    picks = {a:{r['case']:int(r['candidate']) for r in branches if r['arm']==a}
             for a in ('L','J')}
    cases = sorted(count)
    for arm, seed in DRAWS.items():
        rng = random.Random(seed)
        picks[arm] = {c:rng.randrange(count[c]) for c in cases}
    diff = [c for c in cases if picks['L'][c] != picks['J'][c]]
    blocks = {}
    for c in diff:
        blocks.setdefault(drives[c], []).append(c)
    sizes = [0,0]
    side = {}
    for drive in sorted(blocks, key=lambda d:(-len(blocks[d]),d)):
        k = int(sizes[1] < sizes[0])
        side[drive] = k
        sizes[k] += len(blocks[drive])
    for k, name in enumerate(('X','Y')):
        picks[name] = {c:picks['J' if side.get(drives[c])==k else 'L'][c] for c in cases}
    return [dict(case=c,drive=drives[c],choices=count[c],
                 split=('A' if side[drives[c]]==0 else 'B') if c in diff else 'same',
                 **{arm:m[c] for arm,m in picks.items()}) for c in cases]


def runs():
    new, heads = [], []
    for seed in ORDERS:
        n = seed-1222200
        for arm in FITS:
            new.append(dict(run=f'fullA_{n}_{arm}',bank='A',arm=arm,seed=seed,parent='root',
                            source='training/nearest/design.json' if arm=='N' else 'menus.csv',
                            steps=3000,save_for_eval='2000 3000' if arm=='N' else '3000',
                            mode='tracking',world=2,depth=5,ns=4,lr='8e-6',warm=80,cool=900,
                            preserve=1,cap=0))
        for arm in ARMS:
            prior = arm in ('L','J')
            if prior:
                run = ('local' if arm=='L' else 'joint')+str(n-39)
            else:
                run = f"fullA_{n}_{'N' if arm=='N2k' else arm}"
            heads.append(dict(head=f'A{n}_{arm}',arm=arm,seed=seed,
                              source='Y' if prior else 'O',run=run,
                              step=2000 if arm=='N2k' else 3000,episodes=280,eval_seed=0))
    return new, heads


def episodes(heads):
    by = {(r['seed'],r['arm']):r for r in heads}
    cases = [f'c{i:03d}' for i in range(1,281)]
    random.Random(241223).shuffle(cases)
    rows = []
    for i,c in enumerate(cases):
        for j in (i%2,1-i%2):
            seed=ORDERS[j]
            block=f"A{seed-1222200}_{c}"
            for pos,offset in enumerate(WILLIAMS,1):
                arm=ARMS[(offset+i+4*j)%8]
                h=by[seed,arm]
                rows.append(dict(job=f"{h['head']}_{c}",block=block,position=pos,case=c,
                                 head=h['head'],train_seed=seed,arm=arm,
                                 eval_seed=0,action_offset=0,rep=1,mode='full'))
    return rows


def generate(dest):
    train, heads = runs()
    write(dest/'train.csv',train)
    write(dest/'heads.csv',heads)
    write(dest/'menus.csv',menus())
    write(dest/'episodes.csv',episodes(heads))


if __name__ == '__main__':
    p=argparse.ArgumentParser()
    p.add_argument('dest',type=Path)
    generate(p.parse_args().dest)
