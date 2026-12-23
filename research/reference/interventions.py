"""Verify the one-decision diagnostics independently of autonomous scoring.

The inputs are de-identified readouts. Raw simulator histories are not in this package.
"""

import json
from collections import Counter, defaultdict
from itertools import combinations
from math import fsum, isclose, prod
from statistics import mean

from .report import RESULTS, drive_bootstrap, read, require


def token(r):
    return (r["case"], int(r["entry"]), r["program"])


def selected(name, bank):
    return [r for r in read(name) if r["bank"] == bank]


def blind_errors(groups, field):
    """Smallest number of errors when every member of each group gets one label."""
    total = errors = 0
    for g in groups:
        count = sum(int(r[field]) for r in g)
        errors += min(count, len(g) - count)
        total += len(g)
    return errors, total


def audit(bank):
    rows = selected("substitutions", bank)
    groups = defaultdict(list)
    traces = defaultdict(list)
    idx = {}
    for r in rows:
        key = token(r)
        t = int(r["tick"])
        require((key, t) not in idx and t >= key[1] and (t - key[1]) % 5 == 0, "Substitution clock")
        idx[key, t] = r
        traces[key].append(r)
        if r["matched_set"]:
            groups[r["matched_set"]].append(r)
        if r["qualified"] == "1":
            require(
                r["success"] == "1"
                and r["contact"] == r["fallback"] == "0"
                and float(r["ds"]) >= 80
                and float(r["comfort"]) >= 0.8,
                "Qualification",
            )
    safe = hidden = 0
    for key, seq in traces.items():
        entry = idx[key, key[1]]
        if entry["qualified"] == "1":
            safe += 1
            hidden += any(r["qualified"] == "0" for r in seq)
    pairs = selected("matched_pairs", bank)
    expected = set()
    for key, g in groups.items():
        for attr in ["case", "drive", "entry", "tick", "expert"]:
            require(len({v[attr] for v in g}) == 1, "Broken match")
        require(len({v["program"] for v in g}) == len(g) > 1, "Duplicate program")
        expected.update((key, tuple(sorted(p))) for p in combinations([v["program"] for v in g], 2))

    def split(r):
        return (r["matched_set"], tuple(sorted((r["program_1"], r["program_2"]))))

    require(
        len(pairs) == len(expected) and set(map(split, pairs)) == expected,
        "Incomplete matched pairs",
    )
    fields = ("qualified", "success", "contact", "goal")
    changes = Counter()
    seen = defaultdict(set)
    rect = defaultdict(list)
    reached = 0
    for p in pairs:
        a, b = [
            idx[(p["case"], int(p["entry"]), p[k]), int(p["tick"])]
            for k in ("program_1", "program_2")
        ]
        require(
            a["matched_set"] == b["matched_set"] == p["matched_set"]
            and a["drive"] == b["drive"] == p["drive"]
            and p["prefix_equal"] == "1"
            and int(p["tick"]) < int(p["split_tick"]),
            "Prefix",
        )
        reached += int(p["both_reached"])
        for key in fields:
            if a[key] != b[key]:
                changes[key] += 1
                seen[key].add(p["case"])
        changes["both"] += a["qualified"] != b["qualified"] and a["success"] != b["success"]
        if p["entry"] == p["tick"]:
            rect[(p["case"], p["program_1"], p["program_2"])].append(
                {k: float(a[k]) - float(b[k]) for k in (*fields, "ds")}
            )
    crosses = [(x, y) for g in rect.values() for x, y in combinations(g, 2)]
    return dict(
        rows=len(rows),
        paths=len(traces),
        entry_pass=safe,
        later_loss=hidden,
        matched=len(groups),
        pairs=len(pairs),
        reached=reached,
        differences=dict(changes),
        affected_cases={k: len(v) for k, v in seen.items()},
        errors={k: blind_errors(groups.values(), k) for k in fields},
        rectangles=len(crosses),
        reversals={k: sum(a[k] * b[k] < 0 for a, b in crosses) for k in (*fields, "ds")},
    )


def minimum(distributions):
    """Exact integral of the survivor function of a minimum of independent draws."""
    axis = sorted(set().union(*distributions))
    require(all(distributions) and axis, "Empty distribution")
    return axis[0] + fsum(
        (b - a) * prod(sum(v > a for v in d) / len(d) for d in distributions)
        for a, b in zip(axis, axis[1:])
    )


def query_budget(bank):
    """Keep the original student fixed. Do not read any refitted coefficient matrices."""
    meta = json.loads((RESULTS / "query_cost.json").read_text())[bank]
    outcomes = {(token(r), r["tick"]): r for r in selected("substitutions", bank)}
    draws = selected("queries", bank)
    paths = defaultdict(list)
    rounds = Counter()
    for r in draws:
        k = token(r)
        q = outcomes[k, r["tick"]]
        r.update(valid=int(q["qualified"]), ticks=int(q["remaining_ticks"]))
        paths[k].append(r)
        require(bool(r["round"]) == bool(int(r["active"])), "Inconsistent adaptive call")
        if r["round"]:
            rounds[k[0], int(r["round"])] += 1
    require(len(paths) == meta["screened"] and len(draws) == meta["histories"], "Coverage")
    require(
        max(rounds.values()) == 1 and all(1 <= i <= 4 for t, i in rounds), "Adaptive call limit"
    )
    result = {}
    for method, target in meta["checks"].items():
        totals = Counter()
        loss = defaultdict(list)
        for (case, _, _), seq in paths.items():
            n = min(2, len(seq))
            if method == "random":
                opts = list(combinations(seq, n))
            elif method == "all":
                opts = [seq]
            elif method == "none":
                opts = [[]]
            else:
                opts = [[x for x in seq if int(x[method])]]
                if method != "active":
                    require(len(opts[0]) == n, "Budget mismatch")
            if method == "preview":
                rank = sorted(seq, key=lambda r: (-float(r["preview_loss"]), int(r["tick"])))
                require(
                    {x["tick"] for x in opts[0]} == {x["tick"] for x in rank[:n]}, "Preview order"
                )
            (cost,) = {float(x["total_loss"]) for x in seq}
            benefit = [
                max([0.0] + [float(r["preview_loss"]) for r in o if r["valid"]]) for o in opts
            ]
            loss[case].append([cost - x for x in benefit])
            totals["trajectory_mean"] += mean(benefit) / len(paths)
            totals["calls"] += mean(len(o) for o in opts)
            for k, col in [
                ("passed", "valid"),
                ("ticks", "ticks"),
                ("seconds", "continuation_sec"),
            ]:
                totals[k] += mean(fsum(float(x[col]) for x in o) for o in opts)
        require(len(loss) == meta["cases"], "Scene coverage")
        totals["achievable"] = fsum(minimum(v) for v in loss.values())
        for k, v in totals.items():
            require(isclose(target[k], v, rel_tol=1.0e-9, abs_tol=1.0e-9), f"{bank} {method} {k}")
        result[method] = dict(totals)
    return result


def paired():
    """Matched conditional differences, averaged over orders before resampling drives."""
    rows = read("student_history")
    z = defaultdict(dict)
    for r in rows:
        key = r["case"], r["drive"]
        order = int(r["order"])
        require(order not in z[key], "Repeated case and order")
        z[key][order] = [
            float(r[s + "_joint"]) - float(r[s + "_local"]) for s in ("entry", "repair")
        ] + [float(r["paired_entry_pass_delta"])]
    require(len(z) == 46 and all(set(v) == {1, 2, 3} for v in z.values()), "Order coverage")

    def summary(x, labels):
        return dict(mean=mean(x), ci=drive_bootstrap(x, labels))

    res = {}
    for i, key in enumerate(("entry", "repair", "entry_pass")):
        res[key] = summary(
            [mean(row[i] for row in tab.values()) for tab in z.values()], [d for t, d in z]
        )
    old = read("retention")
    require(len(old) == len({r["case"] for r in old}) == 221, "Retention coverage")
    res["drift"] = summary(
        [mean(float(r["shift_delta_" + str(i)]) for i in range(1, 4)) for r in old],
        [r["drive"] for r in old],
    )
    return res


if __name__ == "__main__":
    for label in ["A", "C"]:
        print(label, audit(label))
        for k, rec in query_budget(label).items():
            print(k, round(rec["calls"]), round(rec["achievable"], 6))
    print(paired())
