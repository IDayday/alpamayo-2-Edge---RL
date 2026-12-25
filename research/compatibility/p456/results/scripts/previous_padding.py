"""Carry forward the wide1 bank lengths used for the reused B/Bp heads."""

from jobs import Y, js, cases, rows, read, R
from research.compatibility.p456.slots import original, branch_data
from research.compatibility.p456.plan import PREVIOUS, P4
import csv


def main():
    book = js(Y / "study/main/library.json")
    ts = cases()

    def length(key):
        branch, f = key.split("@")
        if "-" in branch:
            sample = branch_data(branch, book, ts)
            seq = sample["before"] + sample["decisions"]
        else:
            seq = book["keep"][ts[branch]]
        name = next(r["name"] for r in seq if int(r["f"]) == int(f))
        return js(Y / "features" / (name + ".json"))["n"]

    probes = {
        r["row"]
        for r in read(PREVIOUS / "audit/probes.csv")
        if "-" not in r["branch"] or r["branch"] in P4[:3]
    }
    with (R / "research/compatibility/p456/results/plan/reused_padding.csv").open("w") as out:
        w = csv.writer(out, lineterminator="\n")
        w.writerow(["head", "rank", "inactive_A", "pad_length", "source"])
        for seed in ("1222240", "1222241"):
            seq = [
                s
                for arm in ("A", "B", "Bp", "AB", "ABp")
                for s in original("wide1_" + seed + "_" + arm)
            ]
            for rank in ("0", "1"):
                keys = probes | {s["row"] for s in seq if s["rank"] == rank}
                dim = max(map(length, keys))
                for r in rows("reuse"):
                    if r["seed"] == seed:
                        w.writerow([r["head"], rank, "c242-7", dim, "P3 bank layout"])


if __name__ == "__main__":
    main()
