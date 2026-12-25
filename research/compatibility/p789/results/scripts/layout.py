from jobs import *
from research.compatibility.p789.plan import OLD_B, P9_A


def prepare(stage):
    jobs = rows(stage + "_heads")
    dense = []

    def add(head, k, branches, keep):
        dense.append(
            dict(
                stage=stage.upper(),
                head=head,
                step=k,
                branches=" ".join(branches),
                keep_panel=keep,
                phases="0 1 2 3 4 5 6 7 8 9",
                K=1,
            )
        )

    if stage == "p9":
        add("root", 0, P9_A, 0)
    else:
        for b in sorted({j["b"] for j in jobs if j["b"].startswith("mix_")}):
            add("root", 0, [b], 0)
    for j in jobs:
        if j["source"] != "new":
            continue
        for k in (50, 100):
            add(j["head"], k, [j[c.lower()] for c in j["role"]], 1)
    savecsv(O / "plan" / (stage + "_dense.csv"), dense)


if __name__ == "__main__":
    prepare(sys.argv[1])
