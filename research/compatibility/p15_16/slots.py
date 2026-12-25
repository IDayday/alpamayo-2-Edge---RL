"""P14 sampling with a position mask or a new ordering of the same batches."""
from collections import defaultdict
from ..p13_14.slots import four


def materialize(job, book, ts, entries, retain, order):
    template = dict(job, seed=int(job["draw_seed"]))
    original = four(template, book, ts, entries, retain)
    active = set(map(int, str(job["positions"]).split()))
    per_step = defaultdict(list)
    for r in original:
        per_step[int(r["k"])].append(r)
    perm = {int(r["step"]): int(r["source_step"]) for r in order
            if int(r["seed"]) == int(job["seed"])}
    ordered = []
    for k in range(1, 101):
        old = perm[k] if job['stage'] == "P15c" else k
        for r in per_step[old]:
            pos = int(r["position"])
            ordered.append(dict(r, k=k, phase=per_step[k][0]['phase'],
                                source_step=old, source_phase=r['phase'],
                                active=str(int(pos == 0 or pos in active))))
    return ordered
