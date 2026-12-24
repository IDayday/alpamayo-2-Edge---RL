"""Join verified historical runs and new G01/G10 results for the single-evaluation pilot.

Only supply complete, scored, fallback-free native rollouts with seed 0. A CSV
can check identifiers and consistency but cannot verify the checkpoint bytes.
"""

import argparse
import csv
import re
from collections import Counter
from pathlib import Path

from .design import BANK, ORDERS, RESEARCH, SOURCE, digest, plans, read, strict, write

FIELDS = ("success", "termination", "contacts", "ds")
REQUIRED = ("case", "plan", "train_seed", *FIELDS, "head_sha256", "assignment_digest")


def fresh_panel(path, orders, choices, parents, used):
    data, heads = {}, {}
    expected = {(plan, str(s)): digest(choices[plan]) for plan in ("G01", "G10") for s in orders}
    with path.open(encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        names = reader.fieldnames or []
        if set(REQUIRED) - set(names) or len(set(names)) != len(names):
            raise ValueError(f"expected non-duplicated header including {REQUIRED}")
        for row in reader:
            if None in row or any(not row[k] or row[k] != row[k].strip() for k in REQUIRED):
                raise ValueError(f"malformed row {reader.line_num}")
            c, head = row["case"], row["head_sha256"]
            job = row["plan"], row["train_seed"]
            if c not in parents or expected.get(job) != row["assignment_digest"]:
                raise ValueError(f"unknown case, order or wrong assignment: {job}, {c}")
            if (
                not re.fullmatch("[0-9a-f]{64}", head)
                or head in used
                or heads.setdefault(job, head) != head
            ):
                raise ValueError(f"invalid, reused or inconsistent head for {job}")
            if (job, c) in data:
                raise ValueError(f"duplicate row for {job}, {c}")
            if (
                row["success"] not in ("0", "1")
                or int(row["contacts"]) < 0
                or not 0 <= float(row["ds"]) <= 100
            ):
                raise ValueError(f"invalid metrics for {job}, {c}")
            data[job, c] = row
    if len(data) != len(expected) * len(parents) or len(set(heads.values())) != len(expected):
        raise ValueError("incomplete paired results or reused head across jobs")
    return data


def assemble(out, new=None, orders=ORDERS):
    if not orders or len(set(orders)) != len(orders) or not set(orders) <= set(ORDERS):
        raise ValueError("orders must be distinct bank A training seeds")
    choices = plans()
    base = RESEARCH / "results"
    catalog = {r["run"]: r["weights_sha256"] for r in read(base / "runs.csv")}
    history = {(r["run"], r["case"]): r for r in read(base / "navsafe.csv")}
    parents = {c: r for (run, c), r in history.items() if run == "root"}
    changed = {c for c, n in choices["G00"].items() if choices["G11"][c] != n}
    if (
        catalog["root"] != BANK["parent_sha256"]
        or len(parents) != 280
        or len(changed) != 15
        or not set(SOURCE) <= changed
    ):
        raise ValueError("unexpected parent or assignments")
    jobs = {
        (plan, str(s)): run + suffix
        for plan, run in [("G00", "local"), ("G11", "joint")]
        for s, suffix in zip(ORDERS, ("", "2", "3"))
    }
    extra = {} if new is None else fresh_panel(new, orders, choices, parents, set(catalog.values()))

    def paired(left, right, seeds, source):
        rows = []
        for c, p in sorted(parents.items()):
            group = "source" if c in source else "keep" if strict(p) else "other"
            common = dict(case=c, drive=p["drive"], group=group, eval_repeat=0)
            rows.append(dict(**common, arm="parent", train_seed="", **{k: p[k] for k in FIELDS}))
            for arm, plan in (("A", left), ("B", right)):
                for seed in seeds:
                    job = plan, str(seed)
                    r = history[jobs[job], c] if job in jobs else extra[job, c]
                    rows.append(
                        dict(**common, arm=arm, train_seed=seed, **{k: r[k] for k in FIELDS})
                    )
        if Counter(r["group"] for r in rows if r["arm"] == "parent") != {
            "source": len(source),
            "keep": 218,
            "other": 62 - len(source),
        }:
            raise ValueError("unexpected group sizes")
        return rows

    panels = {"retrospective": paired("G00", "G11", ORDERS, changed)}
    if new is not None:
        panels["bg0"] = paired("G00", "G01", orders, SOURCE)
        panels["bg1"] = paired("G10", "G11", orders, SOURCE)
    out.mkdir(parents=True, exist_ok=False)
    for name, rows in panels.items():
        write(out / (name + ".csv"), rows)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True, help="new directory")
    p.add_argument("--new", type=Path, help="G01 and G10 results CSV")
    p.add_argument(
        "--orders", nargs="+", type=int, choices=ORDERS, help="orders in --new (default all)"
    )
    args = p.parse_args()
    if args.orders and not args.new:
        p.error("--orders applies only to --new")
    assemble(args.out, args.new, args.orders or ORDERS)


if __name__ == "__main__":
    main()
