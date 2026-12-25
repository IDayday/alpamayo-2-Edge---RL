"""Write run lists without loading a network, simulator, or any evaluation outcomes."""

import argparse
import csv
from pathlib import Path

HERE = Path(__file__).resolve().parent
PREVIOUS = HERE.parent / "results"
SEEDS = (1222240, 1222241)
ALL = ("A", "B", "Bp", "AB", "ABp")
P5 = ("c140-0", "c065-14", "c065-12")
P6 = ("c254-0", "c026-2", "c026-1")
P4 = ("c242-7", "c065-14", "c065-12", "c140-0", "c024-2", "c024-7",
      "c020-15", "c038-2", "c038-1")


def read(path):
    with path.open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def write(path, rows):
    with path.open("x", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def ordered(arms, seed):
    return arms if seed == SEEDS[0] else arms[::-1]


def build():
    train, dense, episodes, reuse = [], [], [], []
    keep = [r["row"] for r in read(PREVIOUS / "audit/probes.csv") if "-" not in r["branch"]]

    def measure(stage, head, branches, steps, include_keep=True):
        for step in steps:
            dense.append(dict(stage=stage, head=head, step=step, branches=" ".join(branches),
                              keep_panel=int(include_keep), phases="0 1 2 3 4 5 6 7 8 9", K=1))

    def native(stage, head, case, seed="", mode="full", rep=1):
        handover = mode == "root148"
        job = f"n{len(episodes)+1:03d}"
        episodes.append(dict(job=job, stage=stage, head=head, case=case, train_seed=seed,
                             mode=mode, rep=rep, eval_seed=0, first_control=8,
                             initial_head="root" if handover else head,
                             swap_before_query=148 if handover else ""))
        return job

    def roots(stage, cases):
        for rep in (1, 2):
            for c in cases:
                native(stage, "root", c, rep=rep)

    def new(stage, seed, arm, branches):
        head = f"{stage.lower()}_{seed}_{arm}"
        a, b, bp = branches
        train.append(dict(stage=stage, head=head, seed=seed, arm=arm, init="root",
                          steps=100, template=f"wide1_{seed}_{arm}", a=a,
                          b=bp if arm.endswith("Bp") else b,
                          active_a=int("A" in arm), active_b=int("B" in arm)))
        measure(stage, head, branches, (50, 100))
        return head

    # The first nine branches are measured once for root, including P5's targets.
    measure("P4", "root", P4, (0,))
    for job in read(PREVIOUS / "locked/train.csv"):
        measure("P4", job["head"], P4, (100,))
    roots("P4", ("c065", "c242"))
    for seed in SEEDS:
        for arm in ordered(("B", "Bp", "AB", "ABp"), seed):
            head = f"wide1_{seed}_{arm}"
            job = native("P4", head, "c065", seed)
            native("P4", head, "c065", seed, mode="root148")
            if arm in ("B", "Bp"):
                reuse.append(dict(stage="P5", seed=seed, arm=arm, head=head, case="c065",
                                  mode="full", source_stage="P4", source_job=job))
        for arm in ordered(("A", "AB", "ABp"), seed):
            native("P4", f"wide1_{seed}_{arm}", "c242", seed)

    for seed in SEEDS:
        for arm in ordered(ALL, seed):
            if arm in ("B", "Bp"):
                native("P5", f"wide1_{seed}_{arm}", "c140", seed)
            else:
                head = new("P5", seed, arm, P5)
                for c in ("c140", "c065"):
                    native("P5", head, c, seed)

    measure("P6", "root", P6, (0,), include_keep=False)
    roots("P6", ("c254", "c026"))
    for seed in SEEDS:
        for arm in ordered(ALL, seed):
            head = new("P6", seed, arm, P6)
            for c in ("c254", "c026"):
                native("P6", head, c, seed)

    return {"train": train, "dense": dense, "episodes": episodes, "reuse": reuse,
            "keep": [dict(row=x) for x in keep]}


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("out", type=Path, help="fresh private directory for generated CSVs")
    dest = cli.parse_args().out
    dest.mkdir(parents=True, exist_ok=False)
    for name, rows in build().items():
        write(dest / (name + ".csv"), rows)
        print(name, len(rows))


if __name__ == "__main__":
    main()
