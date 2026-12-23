"""Recompute every reported NavSafe mean and paired effect from de-identified case rows."""

import csv
import json
import math
from collections import defaultdict
from pathlib import Path

import numpy as np

RESULTS = Path(__file__).resolve().parents[1] / "results"


def read(name):
    with (RESULTS / f"{name}.csv").open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def require(test, msg):
    if not test:
        raise ValueError(msg)


def verify():
    """Validate coverage, episode pairing, aggregate scores and the fold boundary."""
    rows = defaultdict(dict)
    labels = {}
    folds = {}
    for r in read("navsafe"):
        k, t, g, log_id = r["run"], r["case"], r["drive"], r["log"]
        require(t not in rows[k], "Duplicate case")
        require(labels.setdefault(t, (g, log_id)) == (g, log_id), "Mismatched pairing")
        if r["fold"] != "":
            require(folds.setdefault(g, r["fold"]) == r["fold"], "Split drive")
        require(0 <= float(r["ds"]) <= 100 and r["success"] in ("0", "1"), "Invalid metric")
        rows[k][t] = r
    runs = read("runs")
    require(
        len(labels) == 280
        and len(set(g for g, log_id in labels.values())) == 43
        and len(set(log_id for g, log_id in labels.values())) == 105,
        "Incomplete benchmark",
    )
    require(
        len(runs) == len(rows) and {r["run"] for r in runs} == rows.keys(),
        "Manifest does not match",
    )
    for r in runs:
        batch = rows[r["run"]]
        require(
            batch.keys() == labels.keys() and int(r["n"]) == len(labels), "Incomplete case list"
        )
        require(
            abs(sum(float(v["ds"]) for v in batch.values()) / len(batch) - float(r["ds"])) < 1e-7,
            "Mean",
        )
        require(sum(int(v["success"]) for v in batch.values()) == int(r["success"]), "Successes")
        if r["contacts"]:
            counts = [
                sum(float(v["contacts"]) > 0 for v in batch.values()),
                sum(
                    int(v["success"])
                    and v["termination"] == "goal_reached"
                    and int(v["contacts"]) == 0
                    for v in batch.values()
                ),
                sum(v["termination"] == "contact_at_fault" for v in batch.values()),
            ]
            require(counts == [int(r[k]) for k in ("contacts", "clean", "fault")], "Safety summary")
    return dict(rows)


def drive_bootstrap(values, groups, repeats=20000, seed=241223):
    """Resample whole drives and keep the scenario-weighted estimand."""
    _, inv = np.unique(groups, return_inverse=True)
    counts = np.bincount(inv)
    if len(counts) < 2:
        return [None, None]
    sums = np.bincount(inv, weights=values)
    sample = np.random.default_rng(seed).integers(len(sums), size=(repeats, len(sums)))
    totals = sums[sample].sum(1) / counts[sample].sum(1)
    return np.quantile(totals, [0.025, 0.975]).tolist()


def contrast(rows, coefficients, cases=None):
    require(coefficients and abs(sum(coefficients.values())) < 1e-9, "Use a paired contrast")
    ref = rows[next(iter(coefficients))]
    keys = sorted(ref if cases is None else cases)
    require(len(keys) > 0 and len(set(keys)) == len(keys), "Empty or repeated subset")

    def diff(key):
        return np.array(
            [sum(c * float(rows[k][t][key]) for k, c in coefficients.items()) for t in keys]
        )

    g = [ref[t]["drive"] for t in keys]
    d = diff("ds")
    s = diff("success")
    rec = {
        "n": len(keys),
        "drives": len(set(g)),
        "ds": float(d.mean()),
        "interval": drive_bootstrap(d, g),
        "success_count_delta": float(s.sum()),
    }
    if len(coefficients) == 2 and sorted(coefficients.values()) == [-1, 1]:
        rec.update(
            fixed=int((s > 0).sum()),
            regressed=int((s < 0).sum()),
            better=int((d > 1e-6).sum()),
            worse=int((d < -1e-6).sum()),
        )
    return rec


def selection():
    table = json.loads((RESULTS / "selection.json").read_text(encoding="utf-8"))
    rows = read("assignments")
    for bank, info in table.items():
        for label, meta in info["selection"].items():
            a = [r for r in rows if (r["bank"], r["arm"]) == (bank, label)]
            require(len(a) == len({v["case"] for v in a}) > 0, "Invalid assignment")
            require(
                math.isclose(
                    sum(float(r["teacher_ds"]) for r in a) / len(a),
                    meta["teacher_ds"],
                    abs_tol=1e-7,
                ),
                "Teacher score",
            )
            for key, column in [
                ("mixed", "mixed"),
                ("time_changes", "time_change"),
                ("program_changes", "program_change"),
            ]:
                require(sum(int(r[column]) for r in a) == meta[key], key)
            require(
                sum(int(r["time_change"]) * int(r["program_change"]) for r in a) == meta["both"],
                "both",
            )
            if label in {"T", "P", "B"}:
                require(meta["both"] == 0, "Infeasible restricted arm")
        if "bounds" in info:
            bound = info["bounds"]["B"]
            require(
                bound["closed"] and bound["combinations"] == bound["covered"], "B not certified"
            )
            loss = {k: v["loss"] for k, v in info["selection"].items()}
            print(
                bank,
                "B lower bound minus feasible J",
                round(loss["B"] - bound["tolerance"] - loss["J"], 6),
            )


def tests(rows):
    planned = {
        "A mean J minus L": {
            k + s: v / 3 for k, v in [("joint", 1), ("local", -1)] for s in ("", "2", "3")
        },
        "A first J minus nearest": {"joint": 1, "nearest": -1},
        "A held drives, incremental": {"cv_joint": 1, "cv_local": -1},
        "A held drives vs parent": {"cv_joint": 1, "root": -1},
        "B selected vs 85 replay": {"j_protected": 1, "root": -1},
        "B selected vs 80 replay": {"j_protected": 1, "rc40": -1},
        "B selected vs Edge": {"j_protected": 1, "edge_hist": -1},
        "B selected vs independent": {"j_protected": 1, "j_individual": -1},
        "B same weights replay": {"j_protected_rep": 1, "j_protected": -1},
        "B selected vs uncapped": {"j_protected": 1, "j_adapt": -1},
        "B larger library": {"j_more": 1, "j_adapt": -1},
    }
    for k in ("rect", "same", "bg"):
        planned[k + " interaction"] = {
            k + suffix + ("_rep" if k != "bg" else ""): coef
            for suffix, coef in zip(("00", "10", "01", "11"), (1, -1, -1, 1))
        }
    return {n: contrast(rows, c) for n, c in planned.items()}


if __name__ == "__main__":
    rows = verify()
    print(len(rows), "series of 280 episodes")
    selection()
    for name, res in tests(rows).items():
        low, high = res["interval"]
        print(f"{name:32s} {res['ds']:+8.4f} [{low:+8.4f}, {high:+8.4f}]")
