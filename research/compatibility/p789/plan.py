"""Generate the P7–P9 run lists, then bind P8 once the selector has run.

Only uses the Python standard library. No model, simulator or outcome reads.
"""
import argparse
import csv
from pathlib import Path

HERE = Path(__file__).resolve().parent
P456 = HERE.parent / "p456" / "results" / "plan"
SEEDS = (1222240, 1222241)
P8_A = ("c140-0", "c242-7")
P9_A = ("c205-0", "c187-0")
OLD_B = ("c065-14", "c065-12")
METHODS = (("M0", "original", "J"), ("M1", "original", "tail"),
           ("M2", "expanded", "J"), ("M3", "expanded", "tail"))
# Previously identified disagreements. Only the two marked pairs enter training.
PANEL = {
    "c004-6": ("c080-4/8",),
    "c020-15": ("c267-0/1",),
    "c174-2": ("c004-4/6", "c080-4/8"),
    "c187-0": ("c026-1/2", "c024-2/7", "c065-12/14"),
    "c205-0": ("c026-1/2", "c024-2/7", "c065-12/14"),
    "c247-1": ("c116-0/1", "c026-1/2", "c024-2/7", "c065-12/14"),
    "c254-0": ("c267-0/1",),
}


def read(path):
    with path.open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def write(out, tables):
    out.mkdir(parents=True, exist_ok=True)
    for name, rows in tables.items():
        with (out / (name + ".csv")).open("w", encoding="utf-8", newline="") as f:
            dst = csv.DictWriter(f, fieldnames=list(rows[0]))
            dst.writeheader()
            dst.writerows(rows)


def branches(index):
    logical, physical, proposals = [], {}, []
    # job, possible starts, continuation and fixed second switch (if present)
    for sources, starts, actors, switch in (
        (("n032", "n034", "n036", "n038"), (143, 148, 153, 158), ("S", "R"), ""),
        (("n014", "n015", "n018", "n024"), (148,), ("S",), 188),
        (("n053", "n055", "n057", "n059"), (8,), ("R",), 48),
    ):
        for source in sources:
            item = index[source]
            for f in starts:
                for k in (0, 1, 2):
                    cut = f + 5 * k
                    for actor in actors:
                        key = f"p7_{source}_{cut}_{actor}"
                        physical[key] = dict(job=key, source=source, stage="P7",
                            case=item["case"], head=item["head"], seed=item["train_seed"],
                            prefix="student", cut=cut, actor=actor, switch_to_P=switch,
                            eval_seed=0)
                        logical.append(dict(logical_id=f"{key}_f{f}_k{k}", job=key,
                                            start=f, blocks=k))
            if item["case"] == "c065":
                for k in (1, 2):
                    for actor in actors:
                        proposals.append(dict(branch=f"mix_{source}_{k}_{actor}",
                            source=source, case="c065", prefix="root", start=148,
                            proposer=item["head"], blocks=k, cut=148 + 5*k,
                            actor=actor, eval_seed=0))
    return logical, list(physical.values()), proposals


def panel():
    for a, pairs in PANEL.items():
        for pair in pairs:
            x, suffix = pair.split("/")
            y = x.split("-")[0] + "-" + suffix
            yield dict(key=f"{a}_{x}-{suffix}", a=a, x=x, y=y,
                       train=int(a in P9_A and (x, y) == OLD_B[::-1]))


def job(stage, head, seed, a, b, role, source="new"):
    arm = role + ("p" if "B" in role and b == OLD_B[1] else "")
    return dict(stage=stage, head=head, seed=seed, role=role, a=a, b=b,
                active_a=int("A" in role), active_b=int("B" in role),
                template=f"wide1_{seed}_{arm}", init="root", steps=100, source=source)


def p9_heads():
    for seed in SEEDS:
        for b in OLD_B:
            yield job("P9", f"p9_{seed}_B_{b}", seed, P9_A[0], b, "B")
        for a in P9_A:
            yield job("P9", f"p9_{seed}_A_{a}", seed, a, OLD_B[0], "A")
            for b in OLD_B:
                yield job("P9", f"p9_{seed}_AB_{a}_{b}", seed, a, b, "AB")


def episodes(stage, heads, past):
    old = {(r["head"], r["case"]): r["job"] for r in past
           if r["head"] != "root" and r["mode"] == "full"}

    def add(head, case, role, rep, use=""):
        return dict(job=f"{stage.lower()}_{head}_{case}_r{rep}", stage=stage,
                    head=head, case=case, purpose=role, rep=rep, eval_seed=0,
                    mode="full", reuse_job=use)

    if stage == "P9":
        for case in ("c205", "c187", "c065"):
            for rep in (1, 2):
                use = ("n001", "n003")[rep-1] if case == "c065" else ""
                yield add("root", case, "parent", rep, use)
    for j in heads:
        cases = [(j[s.lower()].split("-")[0], s) for s in j["role"]]
        if j["role"] == "AB":
            cases.append(("c108", "keep"))
        for case, role in cases:
            for rep in (1, 2):
                use = old.get((j["head"], case), "") if rep == 1 else ""
                yield add(j["head"], case, role, rep, use)


def build():
    past = read(P456 / "episodes.csv")
    logical, physical, proposals = branches({r["job"]: r for r in past})
    arms = [dict(a=a, method=m, menu=menu, criterion=c)
            for a in P8_A for m, menu, c in METHODS]
    nine = list(p9_heads())
    return dict(p7_logical=logical, p7_jobs=physical, p8_proposals=proposals,
                p8_arms=arms, p9_panel=list(panel()), p9_heads=nine,
                p9_episodes=list(episodes("P9", nine, past)),
                keep=read(P456 / "keep.csv"))


def bind(choices):
    """Input rows have a, method, b. One fixed assignment for both orders."""
    heads, assignments = {}, []
    for row in choices:
        a, b, method = row["a"], row["b"], row["method"]
        for seed in SEEDS:
            group = "p5" if a == P8_A[0] else "wide1"
            src = "P5" if group == "p5" else "P3"
            single_a = f"{group}_{seed}_A"
            heads[single_a] = job("P8", single_a, seed, a, OLD_B[0], "A", src)
            if b in OLD_B:
                suffix = "B" if b == OLD_B[0] else "Bp"
                single_b, joint = f"wide1_{seed}_{suffix}", f"{group}_{seed}_A{suffix}"
                src_b, src_j = "P3", src
            else:
                single_b, joint = f"p8_{seed}_B_{b}", f"p8_{seed}_AB_{a}_{b}"
                src_b = src_j = "new"
            heads[single_b] = job("P8", single_b, seed, P8_A[1], b, "B", src_b)
            heads[joint] = job("P8", joint, seed, a, b, "AB", src_j)
            assignments.append(dict(method=method, seed=seed, a=a, b=b,
                                    joint=joint, solo_a=single_a, solo_b=single_b))
    jobs = list(heads.values())
    return dict(p8_assignments=assignments, p8_heads=jobs,
                p8_episodes=list(episodes("P8", jobs, read(P456 / "episodes.csv"))))


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("out", type=Path)
    cli.add_argument("--choices", type=Path, help="P8 selector output CSV, columns a,method,b")
    args = cli.parse_args()
    write(args.out, bind(read(args.choices)) if args.choices else build())


if __name__ == "__main__":
    main()
