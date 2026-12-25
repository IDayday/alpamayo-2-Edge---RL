"""Condition repeat diagnostics on measured camera input equality. No regrouping of the main task."""

from report_b import read, write
from pathlib import Path
import sys


def run(folder, dest):
    tab = read(folder / "differences.csv")
    truth = {(x["case"], x["plan"]): x for x in read(folder / "by_head.csv")}
    pairs = []
    heads = []

    def align(r):
        return int(
            not any(
                int(r[f"d{f}_{k}"])
                for f in [0, 5, 8]
                for k in ["rgb", "ids", "timestamps", "hist", "nav", "noise"]
            )
        )

    for r in tab:
        c = r["case"]
        a = r["left"]
        b = r["right"]
        u = truth[c, a]
        v = truth[c, b]
        if a == b:
            heads.append(
                dict(
                    case=c,
                    plan=a,
                    group=u["group"],
                    input_match=align(r),
                    flip=int(u["repeat_disagreement"]),
                    initial=u["initial"],
                    r1=u["rep1"],
                    r2=u["rep2"],
                    **{k: r[k] for k in r if k.startswith("first_") and k.endswith("_0")},
                )
            )
        elif a[1] == b[1]:
            assert a[-1] == "0" and b[-1] == "1"
            rep = "rep" + r["rep1"]
            pairs.append(
                dict(
                    case=c,
                    group=u["group"],
                    bg=a[1],
                    rep=r["rep1"],
                    input_match=align(r),
                    initial=int(v["initial"]) - int(u["initial"]),
                    contrast=int(v[rep]) - int(u[rep]),
                )
            )
    write(dest / "within_head.csv", heads)
    write(dest / "within_pair.csv", pairs)


if __name__ == "__main__":
    run(Path(sys.argv[1]), Path(sys.argv[2]))
