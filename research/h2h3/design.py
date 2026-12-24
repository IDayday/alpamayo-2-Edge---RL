"""Freeze the bank-A two-by-two design. Read historical labels only to audit the pilot."""

import argparse
import csv
import json
from collections import Counter
from hashlib import sha256
from pathlib import Path

RESEARCH = Path(__file__).resolve().parents[1]
SOURCE = ("c051", "c107", "c170", "c192", "c267")
SENTINELS = ("c084", "c138", "c157", "c236")
NAMES = ("G00", "G01", "G10", "G11")
BANK = {
    "parent_sha256": "18e54e4b60ca24103d5b23f91a6c90b7fb4ea02604668b77896b5c665bdb097c",
    "library_sha256": "681b0fda6d6ed10f5d0a9b48942ddaf198cc220df6104cd29dca715cf8fa0e2e",
}
ORDERS = (1222240, 1222241, 1222242)


def read(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def write(path, rows):
    with path.open("x", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def digest(obj):
    return sha256(json.dumps(obj, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def plans():
    # The prospective score uses only these frozen assignments, not student outcomes.
    result = RESEARCH / "results"
    if sha256((result / "assignments.csv").read_bytes()).hexdigest() != (
        "b4c192486ed18d7df6bab14d6a4e90f3b703bcee5cd125658743e234f40a2e23"
    ):
        raise ValueError("Bank assignments changed. Review the pilot design.")
    bank = next(r for r in read(result / "banks.csv") if r["bank"] == "A")
    if any(bank[k] != v for k, v in BANK.items()):
        raise ValueError("Parent or candidate bank mismatch")
    entries = read(result / "assignments.csv")
    arms = [
        {r["case"]: int(r["candidate"]) for r in entries if r["arm"] == name and r["bank"] == "A"}
        for name in ("L", "J")
    ]
    if len(arms[0]) != 46 or arms[0].keys() != arms[1].keys():
        raise ValueError("Unexpected coverage")
    return {
        name: {c: arms[int(name[2 if c in SOURCE else 1])][c] for c in sorted(arms[0])}
        for name in NAMES
    }


def strict(r):
    return r["success"] == "1" and r["termination"] == "goal_reached" and int(r["contacts"]) == 0


def probe_split(strata):
    """32 old cases to set a scale, 32 disjoint-drive checks. No student outcomes."""
    blocked = {r["drive"] for r in strata if r["case"] in SOURCE + SENTINELS + ("c019",)}
    keep = [r for r in strata if r["group"] == "keep"]

    def choose(exclude):
        pool = (r for r in keep if r["drive"] not in exclude)
        batch = sorted(pool, key=lambda r: (digest(r["drive"]), digest(r["case"])))[:32]
        if len(batch) != 32:
            raise ValueError("too few controls")
        return {r["case"] for r in batch}, {r["drive"] for r in batch}

    calibration, blocked_drives = choose(blocked)
    check, _ = choose(blocked | blocked_drives)
    return [
        dict(
            case=r["case"],
            drive=r["drive"],
            group="control" if r["case"] in calibration else r["group"],
            split=(
                "source"
                if r["group"] == "source"
                else "calibrate"
                if r["case"] in calibration
                else "reserve"
                if r["drive"] in blocked_drives
                else "audit32"
                if r["case"] in check
                else "audit_rest"
            ),
        )
        for r in strata
        if r["group"] != "other"
    ]


def build(out):
    choices = plans()
    rows = read(RESEARCH / "results/navsafe.csv")
    runs = {(r["run"], r["case"]): r for r in rows}
    available = [c for c in choices["G00"] if choices["G00"][c] != choices["G11"][c]]
    historical = tuple(
        c
        for c in available
        if all(
            strict(runs[n + s, c]) and float(runs[n + s, c]["ds"]) == 100
            for n in ("local", "joint")
            for s in ("", "2", "3")
        )
    )
    if len(available) != 15 or historical != SOURCE:
        raise ValueError("Historical screen has changed")
    recipe = json.loads((RESEARCH / "recipe.json").read_text(encoding="utf-8"))
    setup = next(v for v in recipe["rounds"] if v["bank"] == "A")
    if tuple(setup["order_seeds"]) != ORDERS or recipe["native_fit"]["updates"] != 3000:
        raise ValueError("Review training schedule")
    strata = []
    for c in sorted(c for n, c in runs if n == "root"):
        r = runs["root", c]
        group = "source" if c in SOURCE else "keep" if strict(r) else "other"
        strata.append(
            dict(
                case=c,
                drive=r["drive"],
                group=group,
                repeat_strict=int(strict(runs["rootR", c])),
                sentinel=int(c in SENTINELS),
                in_bank=int(c in choices["G00"]),
            )
        )
    if Counter(r["group"] for r in strata) != {"keep": 218, "source": 5, "other": 57}:
        raise ValueError("Unexpected parent strata")
    catalog = {r["run"]: r for r in read(RESEARCH / "results/runs.csv")}
    if catalog["root"]["weights_sha256"] != BANK["parent_sha256"]:
        raise ValueError("Wrong parent")
    out.mkdir(parents=True, exist_ok=False)
    write(out / "cases.csv", strata)
    write(out / "probes.csv", probe_split(strata))
    write(
        out / "choices.csv",
        [
            dict(
                case=c,
                block="source" if c in SOURCE else "background" if c in available else "fixed",
                **{n: choices[n][c] for n in NAMES},
            )
            for c in choices["G00"]
        ],
    )
    tasks = []
    for n, assignment in choices.items():
        data = dict(
            plan=n,
            bank="A",
            **BANK,
            source_cases=SOURCE,
            case_candidate=assignment,
            assignment_digest=digest(assignment),
            training=recipe["native_fit"],
            round=setup,
            evaluation=recipe["evaluation"],
        )
        (out / (n + ".json")).write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
        for order, suffix in zip(ORDERS, ("", "2", "3")):
            old = {"G00": "local", "G11": "joint"}.get(n)
            run = old + suffix if old else ""
            tasks.append(
                dict(
                    background=n[1],
                    arm="A" if n[2] == "0" else "B",
                    plan=n,
                    train_seed=order,
                    historical_run=run,
                    head_sha256=catalog[run]["weights_sha256"] if old else "",
                    assignment_digest=data["assignment_digest"],
                )
            )
    write(out / "jobs.csv", tasks)
    print(f"{out}: {len(strata)} fixed cases, four 46-case manifests. No training launched.")
    print("Pilot: G00 vs G01 and G10 vs G11, order 1222240. Source:", *SOURCE)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True, help="new directory")
    build(p.parse_args().out)


if __name__ == "__main__":
    main()
