"""Expand P13b and P14 schedules from the original draws and private bank."""
from bisect import bisect_left
from functools import lru_cache
from itertools import accumulate

from ..p456.slots import original, branch_data
from ..p789.slots import materialize as paired_slots


def key(r):
    return tuple(int(r[k]) for k in ("k", "rank", "slot"))


def matched_removals(slots):
    """Match without replacement. Reserve within-step matches before spillover."""
    repair = [s for s in slots if s['role'] == 'B' and s['sample'] == 'repair']
    targets = sorted(key(s) for s in repair if s['row'] == 'c065-14@193')
    pool = {key(s): s['row'] for s in repair if s['row'] != 'c065-14@193'}
    matches = {}
    for local in (True, False):
        for k, rank, slot in targets:
            t = k, rank, slot
            if t in matches:
                continue
            options = [i for i in pool if not local or i[0] == k]
            if not options:
                continue
            j = min(options, key=lambda i: (abs(i[0]-k), abs(i[1]-rank), abs(i[2]-slot), *i))
            matches[t] = j, pool.pop(j)
    return matches


def pair(job, book, ts, entries):
    rows = paired_slots(job, book, ts, entries)
    matches = matched_removals(rows)
    reverse = {v[0]: t for t, v in matches.items()}
    for s in rows:
        t = key(s)
        drop = (job['arm'] == 'mask193' and t in matches) or (
            job['arm'] == 'sham' and t in reverse)
        target = reverse.get(t, t if t in matches else None)
        s.update(original_active=s['active'], masked=int(drop), intervention=job['arm'],
                 matched_target='' if target is None else '/'.join(map(str, target)))
        if drop:
            s['active'] = '0'
    return rows


def four(job, book, ts, entries, retain):
    """Allocate 125 of the 500 source slots to each case, 300 to retention."""
    pool = sorted((ts[r['case']], r['case']) for r in retain)

    @lru_cache(None)
    def dist(branch):
        data = branch_data(branch, book, ts)
        before = data['before']
        after = list(entries(data))[len(before):]
        return before, [r for r, _ in after], list(accumulate(p for _, p in after))

    def at(seq, u):
        return seq[min(int(u * len(seq)), len(seq)-1)]

    result = []
    cursor = int(job['seed']) - 1222240
    for s in original(job['template']):
        # Decode previously stored sampling fractions as in P8.
        u, v, w = ((int(s['quantile'][j:j+13], 16) + 0.5) / 2**52 for j in (0, 13, 26))
        if s['role'] == 'K':
            token, branch = at(pool, w)
            r = at(book['keep'][token], v)
            position = 0
        else:
            position = cursor % 4 + 1
            cursor += 1
            branch = job[f'b{position}']
            before, suffix, cdf = dist(branch)
            if before and u < 0.12:
                r = at(before, v)
            else:
                r = suffix[bisect_left(cdf, v * cdf[-1])]
        s.update(run=job['head'], original_role=s['role'], position=position,
                 role='K' if position == 0 else f'F{position}', sample=r['role'],
                 row=f"{branch}@{r['f']}", active='1')
        result.append(s)
    return result


def materialize(job, book, ts, entries, retain):
    if job['stage'] == 'P13b':
        return pair(job, book, ts, entries)
    if job['stage'] in ('P14a', 'P14b'):
        return four(job, book, ts, entries, retain)
    raise ValueError(job['stage'])
