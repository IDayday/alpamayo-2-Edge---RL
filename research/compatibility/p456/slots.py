"""Materialize a P5 or P6 training schedule using the existing private A bank.

Pass the parsed library, the case -> token mapping, and the original learn.entries.
No imports from the earlier server launchers or their startup code are needed.
"""

from functools import lru_cache
from itertools import accumulate
from bisect import bisect_left

from .plan import HERE, PREVIOUS, read


@lru_cache(maxsize=1)
def _templates():
    slots = {}
    for r in read(PREVIOUS / "P3/slots.csv"):
        if r["run"].startswith("wide1_"):
            slots.setdefault(r["run"], []).append(r)
    for rows in slots.values():
        rows.sort(key=lambda r: (int(r["k"]), int(r["rank"]), int(r["slot"])))
    return slots


def original(run):
    """Original P3 rows, also usable for a missing wide1 single-task head."""
    return [dict(r) for r in _templates()[run]]


def branch_data(branch, book, ts):
    case, j = branch.split("-")
    owner = book["groups"][ts[case]][int(j)]
    return book["samples"][owner]


def _retain(book, ts):
    keep_out = {r["case"] for r in read(PREVIOUS / "plan/keep.csv")}
    drives = {"d06", "d17", "d31", "d16", "d33", "d35", "d42", "d08"}
    cases = read(HERE.parents[1] / "h2h3/stage1/design/cases.csv")
    return sorted((ts[r["case"]], r["case"]) for r in cases
                  if r["drive"] not in drives and r["case"] not in keep_out
                  and ts[r["case"]] in book["keep"])


def _at(seq, quantile):
    return seq[min(int(quantile * len(seq)), len(seq) - 1)]


def materialize(job, book, ts, entries):
    """Return 800 fit-style rows for one job from plan.build()['train'] or train.csv."""
    stage = job["stage"]
    retain = _retain(book, ts) if stage == "P6" else []
    branches = {"A": job["a"], "B": job["b"]}

    @lru_cache(None)
    def distribution(branch):
        data = branch_data(branch, book, ts)
        before = data["before"]
        suffix = list(entries(data))[len(before):]
        return before, [r for r, _ in suffix], list(accumulate(w for _, w in suffix))

    result = []
    for old in original(job["template"]):
        role = old["role"]
        slot = dict(old, run=job["head"])
        if role in branches:
            slot["active"] = str(job["active_" + role.lower()])
        if stage == "P5" and role in ("K", "B"):
            result.append(slot)
            continue
        # These are the existing P3 uniform draws, reused as numbers.
        q = old["quantile"]
        u, v, w = ((int(q[i:i + 13], 16) + 0.5) / 2**52 for i in (0, 13, 26))
        if role == "K":
            token, branch = _at(retain, w)
            r = _at(book["keep"][token], v)
        else:
            branch = branches[role]
            before, suffix, cdf = distribution(branch)
            if before and u < 0.12:
                r = _at(before, v)
            else:
                r = suffix[bisect_left(cdf, v * cdf[-1])]
        slot.update(row=f"{branch}@{r['f']}", sample=r["role"])
        result.append(slot)
    return result
