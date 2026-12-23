"""Diagnostics for choosing supervision before or after seeing a fitted response.

Recompute the fixed-history comparison from de-identified branch losses.
The quadratic model is a separate, pretraining diagnostic.
"""

import json
from collections import defaultdict
from math import fsum, isclose

import numpy as np

from .report import RESULTS, read, require


def matched(gain, assigned):
    """Return casewise gains. Axes are policy, reference, case."""
    gain = np.asarray(gain, dtype=float)
    require(gain.ndim == 3 and np.isfinite(gain).all(), "Expected a finite 3-D gain array")
    m, b, n = gain.shape
    require(
        m >= 2 and b * n > 0 and m == len(assigned),
        "At least two policies with casewise supervision are required",
    )
    require(
        all(isinstance(k, (int, np.integer)) and 0 <= k < b for k in assigned),
        "Invalid assigned reference",
    )
    fixed = gain.mean(axis=0).max(axis=0)
    rematched = gain.max(axis=1).mean(axis=0)
    chosen = gain[np.arange(m), assigned].mean(axis=0)
    selected = (gain.sum(axis=0, keepdims=True) - gain).argmax(axis=1)
    held = gain[np.arange(m)[:, None], selected, np.arange(n)[None, :]].mean(axis=0)
    return dict(
        committed=fixed,
        adaptive=rematched,
        optimism=rematched - fixed,
        assigned=chosen,
        leave_one=held,
        leave_gap=rematched - held,
    )


def interval(values, drives):
    """Use the original multinomial drive bootstrap, with repeated cases kept together."""
    _, index = np.unique(drives, return_inverse=True)
    k = len(set(drives))
    require(k > 1 and len(drives) == len(values), "Insufficient paired drives")
    rng = np.random.default_rng(122328)
    weights = rng.multinomial(k, np.full(k, 1 / k), size=20000)
    return np.quantile(
        (weights @ np.bincount(index, weights=values)) / (weights @ np.bincount(index)),
        [0.025, 0.975],
    )


def check_vector(vec, drives, target):
    require(len(vec) == target["n"] and len(set(drives)) == target["drives"], "Invalid support")
    require(
        int((vec > 1e-9).sum()) == target["positive"]
        and int((vec < -1e-9).sum()) == target["negative"],
        "Unexpected sign counts",
    )
    np.testing.assert_allclose(
        [vec.mean(), vec.min(), *interval(vec, drives)],
        [target["mean"], target["min"], *target["ci"]],
        rtol=1e-9,
        atol=1e-10,
    )


def check_replay(info):
    refs = {
        (r["case"], r["arm"]): int(r["candidate"])
        for r in read("assignments")
        if r["bank"] == "A" and r["arm"] in ("J", "L")
    }
    index = {r["case"]: r["drive"] for r in read("navsafe") if r["run"] == "root"}
    ids = sorted(set(t for t, _ in refs))
    require(len(ids) == 46 and len(refs) == 92, "Expected 46 cases")
    by_id = {k: i for i, k in enumerate(ids)}
    inputs = np.full((2, len(ids)), np.nan)
    fitted = np.full((6, 2, len(ids)), np.nan)
    runs = ["joint", "joint2", "joint3", "local", "local2", "local3"]
    for row in read("fixed_references"):
        k = row["case"]
        i = runs.index(row["run"])
        j = ("J", "L").index(row["reference"])
        h = by_id[k]
        require(
            index[k] == row["drive"]
            and row["rule"] == "JL"[i // 3]
            and int(row["order"]) == i % 3 + 1,
            "Mismatched assignment",
        )
        require(int(row["candidate"]) == refs[k, row["reference"]], "Candidate mismatch")
        a, b = float(row["parent"]), float(row["student"])
        require(a >= 0 and b >= 0 and np.isfinite([a, b]).all(), "Invalid loss")
        require(
            np.isnan(fitted[i, j, h]) and (np.isnan(inputs[j, h]) or inputs[j, h] == a),
            "Duplicate or conflicting observation",
        )
        inputs[j, h] = a
        fitted[i, j, h] = b
    require(np.isfinite(fitted).all(), "Incomplete reference grid")
    varied = np.array([refs[k, "J"] != refs[k, "L"] for k in ids])
    require(varied.sum() == 15, "The two assignments should differ on 15 cases")
    np.testing.assert_allclose(fitted[:, 0, ~varied], fitted[:, 1, ~varied], atol=1e-5, rtol=0)
    np.testing.assert_allclose(inputs[0, ~varied], inputs[1, ~varied], atol=1e-5, rtol=0)
    gain = inputs - fitted
    floor = np.quantile(inputs[inputs > 0], 0.25)
    require(isclose(floor, info["gain_floor"], abs_tol=1e-12), "Incorrect denominator floor")
    summary = {}
    for scale, x in (("raw", gain), ("relative", gain / np.maximum(inputs, floor))):
        for scope, keep in (("all", np.ones(len(ids), bool)), ("contrast", varied)):
            block = x[:, :, keep]
            labs = [index[k] for k, ok in zip(ids, keep) if ok]
            original = info["tables"][scale][scope]
            for rule, policies in [
                ("joint", range(3)),
                ("local", range(3, 6)),
                ("mixed", range(6)),
            ]:
                out = matched(block[list(policies)], [i // 3 for i in policies])
                target = original[rule]
                for key, v in out.items():
                    check_vector(v, labs, target[key])
                require(
                    isclose(
                        out["adaptive"].min() - out["committed"].min(),
                        target["worst_gap"],
                        abs_tol=1e-10,
                    ),
                    "Minimum mismatch",
                )
                require(np.min(out["optimism"]) >= -1e-10, "Invalid order of optimization")
                summary[(scale, scope, rule)] = float(out["optimism"].mean())
            check_vector(
                block[:3].mean((0, 1)) - block[3:].mean((0, 1)), labs, original["common_references"]
            )
            check_vector(
                block[:3, 0].mean(0) - block[3:, 1].mean(0), labs, original["matched_to_rule"]
            )
    return summary


def check_surrogate(info):
    branches = defaultdict(dict)
    locs = {
        (v["case"], v["arm"]): int(v["candidate"]) for v in read("assignments") if v["bank"] == "A"
    }
    constants = {}
    for r in read("surrogate_gains"):
        name, t = r["criterion"], r["case"]
        require(t not in branches[name], "Duplicate gain")
        if name in ("joint", "local"):
            require(
                locs[t, name[0].upper()] == int(r["candidate"]), "Inconsistent teacher reference"
            )
        val = float(r["menu_floor"]), float(r["scale"])
        require(
            val[0] >= 0 and val[1] > 0 and constants.setdefault(t, val) == val,
            "Mismatched reference cost or scale",
        )
        branches[name][t] = r
    require(
        set(branches) == set(info["margins"]) == {"joint", "local", "nearest", "balanced"}
        and len(constants) == 46,
        "Wrong proxy coverage",
    )
    summary = {}
    for name, rows in branches.items():
        require(rows.keys() == constants.keys(), "Missing case")
        ratios = [float(r["gain"]) / constants[t][1] for t, r in rows.items()]
        total = fsum(constants[t][0] - float(r["gain"]) for t, r in rows.items())
        free = sum(float(r["gain"]) + float(r["retention_share"]) <= 0 for r in rows.values())
        neg = sum(x <= 0 for x in ratios)
        gm = 0.0 if neg else float(np.exp(np.log(ratios).mean()))
        m = info["margins"][name]
        lo, hi = m["max_min"]["1.0"]
        expanded = m["expanded"]
        require(
            min(ratios) <= hi + 1e-7 and lo <= hi + 1e-7 and hi <= expanded["full"] + 1e-7,
            "Inconsistent numerical margin",
        )
        if name == "balanced":
            require(isclose(gm, expanded["geometric_mean"], abs_tol=1e-10), "Wrong geometric mean")
        summary[name] = (neg, free, total, min(ratios), gm)
    changed = sum(
        branches["joint"][k]["candidate"] != branches["balanced"][k]["candidate"] for k in constants
    )
    require(changed == 10, "Unexpected number of revised assignments")
    return summary


def verify():
    info = json.loads((RESULTS / "learnability.json").read_text(encoding="utf-8"))
    return check_replay(info), check_surrogate(info)


if __name__ == "__main__":
    gaps, proxies = verify()
    for label, v in gaps.items():
        print(*label, "rematched minus common", round(v, 7))
    for label, v in sorted(proxies.items()):
        print(
            label,
            "nonpositive with/without retention, total loss, min and geometric mean",
            *(round(x, 6) for x in v),
        )
