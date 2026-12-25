"""Translate a planned head into the 800 native fit slots, without a server import.

Provide private book and ts, learn.entries, and an overlay mapping mix_* IDs to
A-library shaped records. Only new B rows and P9 retention need new mappings.
"""
from bisect import bisect_left
from functools import lru_cache
from itertools import accumulate

from ..p456.slots import branch_data, original
from .plan import HERE, read

P9_EXCLUDE = {"d06", "d17", "d31", "d16", "d33", "d35", "d42", "d08", "d30"}


def p9_pool(book, ts):
    held = {r["case"] for r in read(HERE.parent / "results/plan/keep.csv")}
    cases = read(HERE.parents[1] / "h2h3/stage1/design/cases.csv")
    return sorted((ts[r["case"]], r["case"]) for r in cases
                  if r["drive"] not in P9_EXCLUDE and r["case"] not in held
                  and ts[r["case"]] in book["keep"])


def _at(rows, u):
    return rows[min(int(u * len(rows)), len(rows)-1)]


def materialize(job, book, ts, entries, overlay=None):
    """Return the ordered per-rank training records for P8 or P9."""
    overlay = overlay or {}
    is9 = job["stage"] == "P9"
    retained = p9_pool(book, ts) if is9 else None

    @lru_cache(None)
    def dist(branch):
        data = overlay[branch] if branch in overlay else branch_data(branch, book, ts)
        before = data["before"]
        suffix = list(entries(data))[len(before):]
        return before, [r for r, _ in suffix], list(accumulate(p for _, p in suffix))

    slots = []
    for row in original(job["template"]):
        role = row["role"]
        s = dict(row, run=job["head"])
        if role != "K":
            s["active"] = str(job["active_" + role.lower()])
        if not is9 and (role == "K" or (role == "A" and job["a"] == "c242-7")
                        or (role == "B" and job["b"] in ("c065-14", "c065-12"))):
            slots.append(s)
            continue
        # Decode only the already archived uniform draws, as in p456/slots.py.
        q = row["quantile"]
        u, v, w = ((int(q[j:j+13], 16)+0.5) / 2**52 for j in (0, 13, 26))
        if role == "K":
            token, branch = _at(retained, w)
            r = _at(book["keep"][token], v)
        else:
            branch = job[role.lower()]
            before, suffix, cdf = dist(branch)
            if before and u < 0.12:
                r = _at(before, v)
            else:
                r = suffix[bisect_left(cdf, v * cdf[-1])]
        s.update(row=f"{branch}@{r['f']}", sample=r["role"])
        slots.append(s)
    return slots
