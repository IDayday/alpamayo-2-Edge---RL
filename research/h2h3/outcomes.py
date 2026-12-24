"""Paired H2 endpoints for complete, preassigned panels. Rates are per 100 group cases.

Use case,drive,group,train_seed,eval_repeat,arm,success,termination,contacts,ds.
Parent uses an empty train_seed, once per case and eval_repeat. Include A and B
for every train_seed and repeat. Group membership stays fixed through reruns.
Only aggregate scored, fallback-free runs after validating their identities.
"""

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from .design import SENTINELS

COLUMNS = "case drive group train_seed eval_repeat arm success termination contacts ds".split()
GROUPS = ("source", "keep", "other")
DRAW_SEED = 241223
DRAWS = 20000


def panel(path):
    """Return aligned [case, order, repeat, channel] arrays. Parent has one order."""
    labels, records, orders, repeats = {}, {}, set(), set()
    with path.open(encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        names = reader.fieldnames or []
        if set(COLUMNS) - set(names) or len(set(names)) != len(names):
            raise ValueError(f"expected non-duplicated header including {COLUMNS}")
        for i, row in enumerate(reader, 2):
            if None in row or any(row[k] is None or row[k].strip() != row[k] for k in COLUMNS):
                raise ValueError(f"malformed row {i}")
            case, drive, group, seed, rep, arm, ok, end, contacts, ds = (row[k] for k in COLUMNS)
            if not (case and drive and rep and end and group in GROUPS):
                raise ValueError(f"invalid case metadata at row {i}")
            if labels.setdefault(case, (drive, group)) != (drive, group):
                raise ValueError(f"drive or group changed for {case}")
            if arm not in ("parent", "A", "B") or (arm == "parent") != (seed == ""):
                raise ValueError(f"invalid arm or train_seed at row {i}")
            if ok not in ("0", "1") or int(contacts) < 0 or not 0 <= float(ds) <= 100:
                raise ValueError(f"invalid metrics at row {i}")
            if seed:
                orders.add(seed)
            repeats.add(rep)
            key = case, seed, rep, arm
            if key in records:
                raise ValueError(f"duplicate evaluation {key}")
            strict = ok == "1" and end == "goal_reached" and int(contacts) == 0
            records[key] = 100 * int(ok), 100 * int(strict), float(ds)
    if not orders or not {"keep", "source"} <= {g for d, g in labels.values()}:
        raise ValueError("need both source and keep and at least one training pair")
    cases, orders, repeats = sorted(labels), sorted(orders), sorted(repeats)
    expected = len(cases) * len(repeats) * (1 + 2 * len(orders))
    if len(records) != expected:
        raise ValueError(f"incomplete paired panel: expected {expected}, got {len(records)}")

    def align(arm):
        return np.asarray(
            [
                [
                    [records[c, s, r, arm] for r in repeats]
                    for s in ([""] if arm == "parent" else orders)
                ]
                for c in cases
            ]
        )

    return cases, labels, orders, repeats, align("parent"), align("A"), align("B")


def sign_flip(d):
    """Two-sided, exact under independent sign symmetry of the order differences."""
    if len(d) > 20:
        return None
    totals = np.array([0.0])
    for x in d:
        totals = np.concatenate((totals + x, totals - x))
    return float(np.mean(abs(totals) >= abs(np.sum(d)) - 1e-10))


def intervals(diff, drives):
    """Resample whole drives; retain equal weight per case within a resample."""
    _, idx = np.unique(drives, return_inverse=True)
    count = np.bincount(idx)
    if len(count) < 2:
        return [None, None], [None, None]
    sums = np.bincount(idx, weights=diff)
    rng = np.random.default_rng(DRAW_SEED)
    batches = []
    for start in range(0, DRAWS, 500):
        sample = rng.integers(len(count), size=(min(500, DRAWS - start), len(count)))
        batches.append(sums[sample].sum(axis=1) / count[sample].sum(axis=1))
    a, b, c, d = np.quantile(np.concatenate(batches), [0.025, 0.05, 0.95, 0.975]).tolist()
    return [a, d], [b, c]


def metrics(parent, learner):
    vals = {k: learner[..., j] for j, k in enumerate(("success", "strict", "ds"))}
    for j, prefix in enumerate(("", "strict_")):
        p, y = parent[..., j], learner[..., j]
        vals[prefix + "repair"] = (1 - p / 100) * y
        vals[prefix + "regress"] = p * (1 - y / 100)
    # Transitions first, then repeat means. Do not multiply marginal success rates.
    return {name: v.mean(axis=2) for name, v in vals.items()}


def cross_order(a, b, drives):
    """Same-case replication net of label instability at fixed assignment.

    a and b are case x training order, regressed fraction in [0,1].
    Compare *different* training orders in all four terms to avoid sharing
    order-specific noise only in the between-assignment contrast.
    """
    if a.shape[1] < 2:
        return None
    i, j = np.triu_indices(a.shape[1], 1)
    within = ((a[:, i] - a[:, j]) ** 2 + (b[:, i] - b[:, j]) ** 2) / 2
    between = ((a[:, i] - b[:, j]) ** 2 + (b[:, i] - a[:, j]) ** 2) / 2
    net = (between - within).mean(1)
    diff = b - a
    global_term = (diff.mean(0)[i] * diff.mean(0)[j]).mean()
    return dict(
        order_pairs=len(i),
        within=float(within.mean()),
        between=float(between.mean()),
        repeatable=float(net.mean()),
        ci95_drive=intervals(net, drives)[0],
        global_component=float(global_term),
        centered=float(net.mean() - global_term),
        same_direction_cases=int((((diff > 0).sum(1) >= 2) | ((diff < 0).sum(1) >= 2)).sum()),
        opposite_direction_cases=int(((diff.min(1) < 0) & (diff.max(1) > 0)).sum()),
    )


def export(path, rows):
    with path.open("x", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def run(path, out, source_pp=5.0, source_ds=2.0, min_source_rate=0.8):
    if not (0 < source_pp <= 100 and 0 < source_ds <= 100 and 0 <= min_source_rate <= 1):
        raise ValueError("positive margins up to 100 required, min-source-rate must be in [0,1]")
    cases, labels, orders, repeats, p, a, b = panel(path)
    arms = [metrics(p, m) for m in (a, b)]
    result = dict(
        input_rows="scored paired runs",
        effect="B minus A",
        primary="keep.strict_regress",
        unit="per 100 fixed-group cases except DS",
        orders=orders,
        repeats=repeats,
        drive_draws=DRAWS,
        drive_seed=DRAW_SEED,
        interpretation="Conditional drive intervals. Order sign flips assume symmetry, omitted over 20 orders. Descriptive screen only.",
        groups={},
    )
    order_rows, case_rows = [], []
    for group in GROUPS:
        ix = [i for i, c in enumerate(cases) if labels[c][1] == group]
        if not ix:
            continue
        drives = [labels[cases[i]][0] for i in ix]
        rows = [dict(group=group, train_seed=s) for s in orders]
        per_case = [dict(case=cases[i], drive=labels[cases[i]][0], group=group) for i in ix]
        info = dict(n_cases=len(ix), n_drives=len(set(drives)))
        for j, name in enumerate(("success", "strict", "ds")):
            rates = p[ix, 0, :, j]
            info["parent_" + name] = float(rates.mean())
            for row, rate in zip(per_case, rates.mean(1)):
                row["parent_" + name] = float(rate)
            if group != "other" and j < 2:
                info["parent_mismatch_" + name] = int(
                    np.sum(rates != (100 if group == "keep" else 0))
                )
        for name in arms[0]:
            x, y = [arm[name][ix] for arm in arms]
            diff = y - x
            if group == "keep" and name == "strict_regress":
                info["cross_order"] = cross_order(x / 100, y / 100, drives)
                sub = [j for j, i in enumerate(ix) if cases[i] not in SENTINELS]
                if sub and len(sub) < len(ix):
                    info["without_four"] = dict(
                        cases=len(sub),
                        delta_pp=float(diff[sub].mean()),
                        cross_order=cross_order(
                            x[sub] / 100, y[sub] / 100, [drives[j] for j in sub]
                        ),
                    )
            ci95, ci90 = intervals(diff.mean(axis=1), drives)
            info[name] = dict(
                A=float(x.mean()),
                B=float(y.mean()),
                delta=float(diff.mean()),
                ci95_drive=ci95,
                ci90_drive=ci90,
                p_sign_flip=sign_flip(diff.mean(axis=0)),
            )
            for prefix, values in (("A", x), ("B", y), ("delta", diff)):
                for collection, axis in ((rows, 0), (per_case, 1)):
                    for row, val in zip(collection, values.mean(axis=axis)):
                        row[prefix + "_" + name] = float(val)
        result["groups"][group] = info
        order_rows.extend(rows)
        case_rows.extend(per_case)

    source = result["groups"]["source"]

    def within(metric, threshold):
        lo, hi = source[metric]["ci90_drive"]
        return lo is not None and lo > -threshold and hi < threshold

    # Do not let uniformly unlearned or different sacrificed cases cancel in a mean.
    worst = min(v[k + "_strict"] for v in case_rows if v["group"] == "source" for k in ("A", "B"))
    quality = worst >= 100 * min_source_rate
    result["source_screen"] = dict(
        source_pp=source_pp,
        source_ds=source_ds,
        min_source_rate=min_source_rate,
        min_case_strict_pp=worst,
        both_reach_floor=quality,
        strict_inside=within("strict", source_pp),
        ds_inside=within("ds", source_ds),
        passed=quality and within("strict", source_pp) and within("ds", source_ds),
    )
    out.mkdir(parents=True, exist_ok=False)
    export(out / "per_case.csv", case_rows)
    export(out / "per_order.csv", order_rows)
    (out / "summary.json").write_text(
        json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True, help="Complete paired panel CSV")
    parser.add_argument("--out", type=Path, required=True, help="New output directory")
    parser.add_argument(
        "--source-pp", type=float, default=5.0, help="Strict success margin (percentage points)"
    )
    parser.add_argument("--source-ds", type=float, default=2.0, help="Driving score margin")
    parser.add_argument(
        "--min-source-rate",
        type=float,
        default=0.8,
        help="Minimum per-case strict source success for both arms (0..1)",
    )
    args = parser.parse_args()
    report = run(args.input, args.out, args.source_pp, args.source_ds, args.min_source_rate)
    print("Keep strict regression per 100, B-A", report["groups"]["keep"]["strict_regress"])
    print("Descriptive source screen", report["source_screen"])


if __name__ == "__main__":
    main()
