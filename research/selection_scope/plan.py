"""Emit only the fixed C41 jobs. No scores, model access or scheduler actions."""
import argparse
import csv
from pathlib import Path
from random import Random

SEED = 1222241
CAP = '0.2068367600440979'
# 46 full sets of six permutations + four. Every head has 93 or 94
# appearances in each position. Permutations refer only to run order.
ORDERS = ('BJP', 'JPB', 'PBJ', 'BPJ', 'PJB', 'JBP')
SOURCES = {'B': 'u_either2', 'J': 'u_main', 'P': 'u_team'}


def write(path, rows):
    with path.open('w', newline='', encoding='utf-8') as stream:
        w = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator='\n')
        w.writeheader()
        w.writerows(rows)


def generate(dest):
    dest.mkdir(parents=True, exist_ok=True)
    train, heads, episodes = [], {}, []
    for arm, template in SOURCES.items():
        existing = arm == 'B'
        run = template if existing else 'scopeC_41_' + arm
        if not existing:
            train.append(dict(run=run, arm=arm, bank='C', template=template,
                              parent='j_protected', seed=SEED, steps=3000,
                              save_for_eval=3000, world=2, depth=5, ns=4,
                              lr='8e-6', warm=80, cool=900, cap=CAP))
        heads[arm] = dict(head='C41_' + arm, arm=arm, seed=SEED,
                          source='Y_C' if existing else 'O', run=run,
                          template=template, step=3000, episodes=280, eval_seed=0)
    cases = [f'c{i:03d}' for i in range(1, 281)]
    Random(241223).shuffle(cases)
    for i, case in enumerate(cases):
        for pos, arm in enumerate(ORDERS[i % len(ORDERS)], 1):
            head = heads[arm]['head']
            episodes.append(dict(job=f'{head}_{case}', block=f'C41_{case}',
                                 position=pos, case=case, head=head, train_seed=SEED,
                                 arm=arm, eval_seed=0, action_offset=0, rep=1, mode='full'))
    write(dest / 'train.csv', train)
    write(dest / 'heads.csv', list(heads.values()))
    write(dest / 'episodes.csv', episodes)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('dest', type=Path)
    generate(parser.parse_args().dest)
