"""Audit uses parent and A teachers only, never predictions or endpoint outcomes."""

from common15 import *
from itertools import combinations
from collections import Counter
import numpy as np

d = O / "D"
d.mkdir(exist_ok=True)


def split(v):
    j = int(hashlib.sha256(("stage15-split-241223/" + v).encode()).hexdigest()[:8], 16) % 10
    return ["candidate", "calibration", "confirmation"][int(j >= 5) + int(j >= 7)]


drive = {c: x["drive"] for c, x in cases.items()}
used = {drive[cs[t]] for t in book["groups"]}
kept = {drive[cs[t]] for t in book["keep"]}
old = set(drive.values())
catalog = []
pairs = []
archive = []
grids = []
assert len(book["samples"]) == 562
for c, t in ts.items():
    parent = root[t]
    strict = int(
        parent["success"] and parent["contacts"] == 0 and parent["reason"] == "goal_reached"
    )
    g = drive[c]
    s = split(g)
    qual = []
    prescreen = 0
    banks = sorted((Y / "bank/root/grid" / t).glob("*/result.json"))
    for src in banks:
        q = js(src)
        for prog, z in sorted(q["records"].items()):
            grids.append(
                dict(
                    case=c,
                    switch=int(src.parent.name),
                    program=prog,
                    teacher_success=z["success"],
                    reason=z["reason"],
                    contacts=z["contacts"],
                    ds=z["ds"],
                    admitted=int(t + "-" + src.parent.name + "-" + prog in book["aliases"]),
                )
            )
    for i, key in enumerate(book["groups"].get(t, [])):
        _, f, p = key.split("-", 2)
        b = Y / "bank/root/grid" / t / f
        record = js(b / "result.json")["records"][p]
        q = b / p / t
        file = q / "plan_records.json"
        m = js(q / "navsafe_metrics.json")
        assert sha(file) == record["plans_sha"] == book["samples"][key]["teacher_sha"]
        assert (
            record["reason"] == m["termination"]["reason"]
            and record["contacts"] == m["termination"]["collision_count"]
        )
        ds = float(m["metrics"]["driving_score"])
        route = float(m["driving_score_breakdown"]["route_completion_pct"])
        ok = int(
            record["ok"]
            and m["metrics"]["success"]
            and m["termination"]["reason"] == "goal_reached"
            and not m["termination"]["collision_count"]
        )
        passed = int(ok and ds >= 95 and route >= 95 and not strict)
        r = dict(
            case=c,
            idx=i,
            switch=int(f),
            ds=ds,
            route=route,
            physical=ok,
            qualified=passed,
            teacher_sha=sha(file),
        )
        archive.append(r)
        if passed:
            qual.append((r, np.array([v["position"][:2] for v in js(file)["executed"]])))
    accept = 0
    for (a, x), (b, y) in combinations(qual, 2):
        start = min(a["switch"], b["switch"])
        end = min(len(x), len(y))
        assert end > start
        rms = np.sqrt(np.square(x[start:end] - y[start:end]).sum(1).mean())
        dt = abs(a["switch"] - b["switch"])
        ds = abs(a["ds"] - b["ds"])
        route = abs(a["route"] - b["route"])
        ok = ds <= 2 and route <= 2
        prescreen += int(ok)
        cause = "score_gap" if not ok else ("similar" if dt < 10 and rms < 0.5 else "pass")
        accept += int(cause == "pass")
        pairs.append(
            dict(
                case=c,
                drive=g,
                split=s,
                i=a["idx"],
                j=b["idx"],
                switch_gap=dt,
                common_ticks=end - start,
                rms=float(rms),
                ds_gap=ds,
                route_gap=route,
                screen=cause,
            )
        )
    reason = (
        "parent_strict"
        if strict
        else "no_bank"
        if t not in book["groups"]
        else "few_teachers"
        if len(qual) < 2
        else "score_gap"
        if not prescreen
        else "similar"
        if not accept
        else "pass"
    )
    catalog.append(
        dict(
            case=c,
            drive=g,
            split=s,
            strict=strict,
            grids=len(banks),
            in46=int(t in book["groups"]),
            keep_train=int(t in book["keep"]),
            drive46=int(g in used),
            drive_keep=int(g in kept),
            drive_seen=int(g in old),
            teachers=len(book["groups"].get(t, [])),
            qualified=len(qual),
            comparable=prescreen,
            pairs=accept,
            result=reason,
            independent=int(accept > 0 and g not in old | used | kept),
        )
    )
for name, tab in zip(("catalog", "pairs", "teachers", "grid"), (catalog, pairs, archive, grids)):
    writecsv(d / (name + ".csv"), tab)
print(
    len(grids),
    sum(x["admitted"] for x in grids),
    len(archive),
    sum(x["qualified"] for x in archive),
)
print(
    len(old),
    len(used),
    len(kept),
    Counter(x["result"] for x in catalog),
    Counter(x["screen"] for x in pairs),
)
print(
    Counter(split(x) for x in old),
    Counter(x["split"] for x in catalog if x["pairs"]),
    len({x["drive"] for x in catalog if x["pairs"]}),
)
