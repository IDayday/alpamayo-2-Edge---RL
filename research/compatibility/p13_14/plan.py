"""Write the fixed run queues and pre-outcome P14 predictions. Standard library only."""
import argparse
import csv
from collections import defaultdict
from pathlib import Path
from .slots import matched_removals, original

HERE = Path(__file__).resolve().parent
OLD = HERE.parent / "p10_12"
P12 = OLD / "results/P12a"
SEEDS = (1222240, 1222241)
S = 'mix_n038_1_S'
METHODS = ('nearest', 'local_L', 'action', 'joint_J', 'tail', 'tail_at_J')
PHASES = '0 1 2 3 4 5 6 7 8 9'


def read(p):
    with p.open(newline='') as f:
        return list(csv.DictReader(f))


def allocations():
    # Read only P12a forward quantities. No student outcomes.
    rows = []
    for r in read(P12 / 'selector_rows.csv'):
        if r['method'] != 'joint_J':
            continue
        d = [float(r[f'D{i}']) for i in range(1, 5)]
        rows.append(dict(block=r['block'], assignment=r['assignment'],
                         **{f'b{i}': r[f'b{i}'] for i in range(1, 5)},
                         **{f'D{i}': r[f'D{i}'] for i in range(1, 5)},
                         J=r['objective'], tail_at_J=max(d)+0.1*sum(d)/4,
                         retention=r['retention'], norm2=r['norm2'], solver=r['solver']))
    legacy = {(r['block'], r['method']): r['assignment'] for r in read(P12 / 'choices.csv')}
    chosen = []
    for b in ('D1', 'D2', 'D3'):
        group = [r for r in rows if r['block'] == b]
        best = min(r['tail_at_J'] for r in group)
        winner = min(r['assignment'] for r in group if r['tail_at_J'] <= best + 1e-8)
        for method in METHODS:
            aid = winner if method == 'tail_at_J' else legacy[b, method]
            chosen.append(dict(block=b, method=method, assignment=aid))
    return rows, chosen


def build():
    q = defaultdict(list)
    q['keep'] = read(OLD / 'design/keep.csv')
    q['retain'] = read(P12 / 'retain.csv')
    q['scores'], q['choices'] = allocations()
    grid = {(int(r['seed']), r['a'][:4], r['b']): r['joint']
            for r in read(OLD / 'design/joint_matrix.csv')}
    used = {}

    def use(h, src, seed, parent='', alpha=''):
        used[h] = dict(head=h, source=src, seed=seed, step=100, parent=parent, alpha=alpha)

    def queue(stage, block, seed, case, purpose, rep, names, group='', rotate=False):
        names = list(names)
        if rep == 2 and not rotate:
            names.reverse()
        if rotate:
            i = (seed-SEEDS[0]) % len(names)
            names = names[i:] + names[:i]
            if rep == 2:
                names.reverse()
        for pos, h in enumerate(names, 1):
            first, target, swap = h if isinstance(h, tuple) else (h, h, '')
            job = f'{block}_p{pos}'
            q['episodes'].append(dict(job=job, stage=stage, head=target, case=case,
                purpose=purpose, rep=rep, eval_seed=0, mode='swap' if swap else 'full',
                reuse_job='', train_seed=seed, block=block, position=pos, initial_head=first,
                swap_before_query=swap, first_control=8, group=group))

    def probes(stage, h, branches):
        for k in (50, 100):
            q['dense'].append(dict(stage=stage, head=h, step=k, branches=' '.join(branches),
                                   keep_panel=1, phases=PHASES, K=1))
        fm(stage, h)

    def fm(stage, h):
        q['fm4'].append(dict(stage=stage, head=h, step=100, panel='keep',
                             noise='62001 62002 62003 62004', inference_step=10))

    for seed in SEEDS:
        for a, src12, srcs in (('c140','P5','P8'), ('c242','P3','P11')):
            base, mix = grid[seed,a,'c065-12'], grid[seed,a,S]
            use(base, src12, seed)
            use(mix, srcs, seed)
            heads = [base, mix]
            if seed == SEEDS[1] and a == 'c140':
                scaled = 'p13a_1222241_c140_12_alpha085'
                use(scaled, 'interpolate', seed, base, 0.85)
                fm('P13a', scaled)
                heads.append(scaled)
            for rep in (1, 2):
                for case, role in ((a,'A'),('c065','B')):
                    queue('P13a', f'p13a_{seed}_{a}_{case}_r{rep}', seed, case,
                          role, rep, heads, group=a)
        for role in ('AB','B'):
            ab = role == 'AB'
            a = 'c140-0' if ab else 'c242-7'
            template = f'wide1_{seed}_{role}'
            base = f'p5_{seed}_AB' if ab else template
            use(base, 'P5' if ab else 'P3', seed)
            heads = [base]
            if not ab:
                fm('P13b', base)
            for target, (other, row) in sorted(matched_removals(original(template)).items()):
                q['mask_pairs'].append(dict(template=template, seed=seed, role=role,
                    k=target[0], rank=target[1], slot=target[2], target_row='c065-14@193',
                    sham_k=other[0], sham_rank=other[1], sham_slot=other[2], sham_row=row))
            for arm in ('mask193','sham'):
                if ab and arm == 'mask193':
                    h = f'p11c_{seed}_AB_c140-0_c065-14_mask193'
                    use(h, 'P11', seed)
                else:
                    h = f'p13b_{seed}_{role}_{arm}'
                    use(h, 'new', seed)
                    q['train'].append(dict(stage='P13b', head=h, seed=seed, role=role, arm=arm,
                        a=a, b='c065-14', active_a=int(ab), active_b=1, template=template,
                        init='root', steps=100, source='new', control_head=base))
                    probes('P13b', h, ([a] if ab else []) + ['c065-14'])
                heads.append(h)
            for rep in (1,2):
                for case in (['c065', 'c140'] if ab else ['c065']):
                    queue('P13b', f'p13b_{seed}_{role}_{case}_r{rep}', seed, case,
                          'B' if case == 'c065' else 'A', rep, heads, group=role)
                if ab and seed == SEEDS[1]:
                    for f in (148,173):
                        queue('P13c', f'p13c_{seed}_{f}_r{rep}', seed, 'c065', 'switch', rep,
                              [(heads[0],heads[1],f),(heads[1],heads[0],f)], group='AB')

    mapping = defaultdict(list)
    for r in q['choices']:
        mapping[r['assignment']].append(r['method'])
    for b in ('D1', 'D2', 'D3'):
        group = [r for r in q['scores'] if r['block'] == b and r['assignment'] in mapping]
        cases = [group[0][f'b{i}'].split('-')[0] for i in range(1,5)]
        branches = sorted({r[f'b{i}'] for r in group for i in range(1,5)})
        q['dense'].append(dict(stage='P14a', head='root', step=0, branches=' '.join(branches),
                               keep_panel=0, phases=PHASES, K=1))
        for seed in SEEDS:
            stages = {}
            for r in group:
                aid = r['assignment']
                methods = mapping[aid]
                stage = 'P14a' if set(methods) & {'tail','tail_at_J'} else 'P14b'
                h = f'p14_{seed}_{aid}'
                use(h, 'new', seed)
                stages[h] = stage
                q['train'].append(dict(stage=stage, head=h, seed=seed, role='four',
                    arm=aid, template=f'wide1_{seed}_AB', init='root', steps=100, source='new',
                    group=b, methods=' '.join(methods),
                    **{f'b{i}': r[f'b{i}'] for i in range(1,5)}))
                probes(stage, h, branches)
                for method in methods:
                    q['aliases'].append(dict(method=method, block=b, assignment=aid,
                                             stage=stage, seed=seed, head=h))
            for rep in (1,2):
                for i, case in enumerate(cases + (['c108'] if rep == 1 else [])):
                    block = f'p14_{seed}_{b}_{case}_r{rep}'
                    queue('P14', block, seed, case, 'keep' if i==4 else f'F{i+1}', rep,
                          sorted(stages), group=b, rotate=True)
                    for r in q['episodes'][-len(stages):]:
                        r['stage'] = stages[r['head']]
    q['heads'] = list(used.values())
    return q


def main():
    p = argparse.ArgumentParser()
    p.add_argument('out', type=Path)
    dest = p.parse_args().out
    dest.mkdir(parents=True, exist_ok=True)
    for name, rows in build().items():
        fields = list(dict.fromkeys(k for r in rows for k in r))
        with (dest / (name+'.csv')).open('w', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=fields, lineterminator='\n')
            writer.writeheader()
            writer.writerows(rows)


if __name__ == '__main__':
    main()
