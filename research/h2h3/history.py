"""Recompute retrospective H2 contrasts and A order recurrence. No GPU or weights.

Rows are paired by anonymous case. The recurrence diagnostic reuses the same
cases and two already-trained alternatives. It cannot predict a new repair.
"""

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from research.reference.report import read, require, verify

BASE = Path(__file__).resolve().parents[1]
ORDERS = (1222240, 1222241, 1222242)
FOUR = ("c084", "c138", "c157", "c236")


def write(path, rows):
    with path.open("x", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def groups(cases, bank, left, right, parent):
    """Use the parent metric for kept/failed, including when the metric is strict."""

    def choices(name):
        data = [r for r in read("assignments") if r["bank"] == bank and r["arm"] == name]
        ids = {r["case"]: r["candidate"] for r in data}
        require(len(ids) == len(data) == {"A": 46, "C": 37}[bank], "Candidate IDs")
        return ids

    a, b = choices(left), choices(right)
    require(a.keys() == b.keys() and a.keys() <= set(cases), "Mismatched candidates")
    menu = np.isin(cases, list(a))
    require(not parent[menu].any(), "Parent success in repair group")
    changed = np.array([a.get(c) != b.get(c) for c in cases])
    return dict(
        all=np.ones(len(cases), bool),
        changed=changed,
        bank=menu,
        kept=parent == 1,
        failed=parent == 0,
    )


def contrast(rows, bank, names, seeds, metric, masks, left, right):
    """Report per-order counts and signed DS even if success is tied."""
    a, x = left
    b, y = right
    for group, g in masks.items():
        if not g.any():
            continue
        rows.append(
            dict(
                bank=bank,
                left=names[0],
                right=names[1],
                order_left=seeds[0],
                order_right=seeds[1],
                metric=metric,
                group=group,
                n=int(g.sum()),
                success_left=int(a[g].sum()),
                success_right=int(b[g].sum()),
                left_only=int((a[g] > b[g]).sum()),
                right_only=int((b[g] > a[g]).sum()),
                ds_left=float(x[g].mean()),
                ds_right=float(y[g].mean()),
                delta_ds=float((y[g] - x[g]).mean()),
            )
        )


def recurrence(cases, delta, shift):
    """Predict a given order only from the other orders' official J-L outcomes."""
    require(delta.shape == shift.shape == (3, len(cases)), "Recurrence shape")
    require(np.isin(delta, [-1, 0, 1]).all() and np.isfinite(shift).all(), "Recurrence data")
    pred = np.sign(delta.sum(axis=0) - delta).astype(int)
    small = -np.sign(shift).astype(int)  # Same-order, post-training comparison only.
    rows = [
        dict(
            case=c,
            held_order=s,
            predicted_sign=int(pred[i, j]),
            observed_sign=int(delta[i, j]),
            posthoc_smaller_shift_sign=int(small[i, j]),
        )
        for i, s in enumerate(ORDERS)
        for j, c in enumerate(cases)
    ]

    def score(keep):
        selected = (delta != 0) & keep
        outcome = delta[selected]
        vote = pred[selected]
        n = len(outcome)

        def accuracy(diff):
            return float((diff > 0).mean() + 0.5 * (diff == 0).mean()) if n else None

        return dict(
            pairs=int(keep.sum()) * 3,
            discordant=n,
            distinct_discordant_cases=int(selected.any(0).sum()),
            correct=int((vote * outcome > 0).sum()),
            wrong=int((vote * outcome < 0).sum()),
            tied=int((vote == 0).sum()),
            recurrence_accuracy=accuracy(vote * outcome),
            always_J_accuracy=accuracy(outcome),
            posthoc_smaller_shift_accuracy=accuracy(small[selected] * outcome),
        )

    return rows, {
        "all_kept": score(np.ones(len(cases), bool)),
        "posthoc_exclude_four": score(~np.isin(cases, FOUR)),
    }


def run(out):
    runs = verify()
    catalog = {r["run"]: r["weights_sha256"] for r in read("runs")}
    require(catalog["root"] == catalog["rootR"], "mismatched parent replay")
    keys = sorted(runs["root"])
    rows = []

    def A(name, strict=False):
        batch = [runs[name][c] for c in keys]
        ok = np.array([int(v["success"]) for v in batch])
        if strict:
            ok *= np.array(
                [v["termination"] == "goal_reached" and int(v["contacts"]) == 0 for v in batch]
            )
        return ok, np.array([float(v["ds"]) for v in batch])

    signs = []
    for strict in (False, True):
        masks = groups(keys, "A", "L", "J", A("root", strict)[0])
        for seed, suffix in zip(ORDERS, ("", "2", "3")):
            left, right = "local" + suffix, "joint" + suffix
            a, b = A(left, strict), A(right, strict)
            contrast(
                rows,
                "A",
                (left, right),
                (seed, seed),
                "strict" if strict else "official",
                masks,
                a,
                b,
            )
            if not strict:
                signs.append(b[0] - a[0])

    strict_rows = []
    parent_strict, replay_strict = A("root", True)[0], A("rootR", True)[0]
    margins = {
        "J_minus_L_" + str(seed): A("joint" + suffix, True)[0] - A("local" + suffix, True)[0]
        for seed, suffix in zip(ORDERS, ("", "2", "3"))
    }
    for i, c in enumerate(keys):
        if parent_strict[i]:
            strict_rows.append(
                dict(
                    case=c,
                    drive=runs["root"][c]["drive"],
                    rootR=int(replay_strict[i]),
                    **{key: int(values[i]) for key, values in margins.items()},
                )
            )
    kept = A("root")[0] == 1
    retention = read("retention")
    shifts = {r["case"]: [float(r[f"shift_delta_{i}"]) for i in (1, 2, 3)] for r in retention}
    selected = np.array(keys)[kept].tolist()
    require(
        len(retention) == len(selected) == 221 and set(shifts) == set(selected),
        "Retention mismatch",
    )
    predictions, scores = recurrence(
        selected, np.array(signs)[:, kept], np.array([shifts[c] for c in selected]).T
    )

    with (BASE / "cross_domain/NavSafe_all_runs.csv").open(encoding="utf-8-sig", newline="") as f:
        cross = list(csv.DictReader(f))
    indexed = {r["id"]: r for r in cross}
    require(sorted(indexed) == keys and len(cross) == len(keys), "Cross-domain case IDs")

    def C(name):
        ok = np.array([int(indexed[c][name + "_ok"]) for c in keys])
        ds = np.array([float(indexed[c][name]) for c in keys])
        require(np.isin(ok, [0, 1]).all() and ((0 <= ds) & (ds <= 100)).all(), "Invalid C metric")
        return ok, ds

    parent = C("P0")
    require(all(np.array_equal(a, b) for a, b in zip(parent, A("j_protected_rep"))), "C parent")
    for left, right, src, dst in [
        ("u_local", "u_team", "L", "P"),
        ("u_main", "U", "J", "B"),
        ("U", "u_either2", "B", "B"),
    ]:
        masks = groups(keys, "C", src, dst, parent[0])
        seeds = ORDERS[0], ORDERS[int(right == "u_either2")]
        contrast(rows, "C", (left, right), seeds, "official", masks, C(left), C(right))

    summary = dict(
        scope="Historical same-case recurrence, not a forecast for unseen demonstrations.",
        definitions=[
            "Changes are right minus left. Groups overlap. An empty changed group is omitted.",
            "Kept/failed use the parent under each metric. C lacks contact counts, so official only.",
            "Signs: +1 J only, -1 L only, 0 tie. Accuracy conditions on observed discordance.",
            "Other two orders predict the held order. Tied predictions score 0.5.",
            "Same-order control shift requires trained students. Four-case exclusion is post hoc.",
        ],
        A_recurrence=scores,
        root_replay={
            label: dict(
                changed=int(np.sum(A("root", strict)[0] != A("rootR", strict)[0])),
                lost=int(np.sum(A("root", strict)[0] > A("rootR", strict)[0])),
                gained=int(np.sum(A("root", strict)[0] < A("rootR", strict)[0])),
            )
            for label, strict in (("strict", True), ("official", False))
        },
        totals=[r for r in rows if r["group"] == "all"],
    )
    out.mkdir(parents=True, exist_ok=False)
    write(out / "contrasts.csv", rows)
    write(out / "recurrence.csv", predictions)
    write(out / "strict_signs.csv", strict_rows)
    (out / "summary.json").write_text(
        json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    return summary


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", required=True, type=Path, help="New output directory")
    data = run(p.parse_args().out)
    print(data["scope"])
    print(json.dumps(data["A_recurrence"], indent=2))


if __name__ == "__main__":
    main()
