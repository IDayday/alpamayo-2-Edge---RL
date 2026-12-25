"""C comparison. Inputs are archived scores; labels enter here only."""

from pathlib import Path
import numpy as np
from report_b import write, read
from research.h2h3.stage15.response import STAGE1
from research.h2h3 import assess
from collections import defaultdict


def run(src, dest):
    dest.mkdir(exist_ok=False, parents=True)
    labels = {r["case"]: r for r in read(STAGE1 / "scores/paired.csv")}
    raw = read(src / "margins.csv")
    table = defaultdict(dict)
    for r in raw:
        table[r["layer"]][r["case"], r["arm"]] = r
    full = {r["case"] for r in raw if r["full"] == "1"}
    split = {r["case"]: r["split"] for r in read(STAGE1 / "design/probes.csv")}
    output = []
    summary = []
    for layer, lookup in sorted(table.items()):
        for b in ["0", "1"]:
            A, B = "G" + b + "0", "G" + b + "1"
            rows = []
            for c in sorted({k[0] for k in lookup}):
                y = labels[c]
                aa = lookup[c, A]
                bb = lookup[c, B]
                assert y["root_strict"] == "1"
                rows.append(
                    dict(
                        case=c,
                        drive=y["drive"],
                        split=split[c],
                        sentinel=int(y["sentinel"]),
                        full=int(c in full),
                        layer=layer,
                        bg=b,
                        A=A,
                        B=B,
                        lossA=1 - int(y[A + "_strict"]),
                        lossB=1 - int(y[B + "_strict"]),
                        observed=int(y[B + "_strict"]) - int(y[A + "_strict"]),
                        frameA=aa["frame"],
                        frameB=bb["frame"],
                        marginA=float(aa["margin"]),
                        marginB=float(bb["margin"]),
                        score=float(bb["margin"]) - float(aa["margin"]),
                        frozenA=float(aa["frozen_rms"]),
                        frozenB=float(bb["frozen_rms"]),
                        measA=float(aa["anchor_rms"]),
                        measB=float(bb["anchor_rms"]),
                        fragile=float(aa["fragility"]),
                    )
                )
            output.extend(rows)
            for panel, cond in [
                ("old218", lambda r: True),
                ("full58", lambda r: r["full"]),
                ("expanded184", lambda r: r["split"].startswith("audit")),
            ]:
                if panel != "full58" and len(rows) != 218:
                    continue
                for remove in [0, 1]:
                    data = [r for r in rows if cond(r) and not (remove and r["sentinel"])]

                    def col(name):
                        return np.array([r[name] for r in data])

                    a = col("lossA")[:, None, None]
                    d = col("lossB")[:, None, None]
                    y = a - d
                    nA = (y < 0).sum()
                    nB = (y > 0).sum()
                    u = len(set(col("drive")[(y != 0).flatten()]))
                    for name, s1, s2, v in [
                        ("signed", -col("marginA"), -col("marginB"), col("score")),
                        ("swap", -col("marginB"), -col("marginA"), -col("score")),
                        (
                            "frozen_amplitude",
                            col("frozenA"),
                            col("frozenB"),
                            col("frozenA") - col("frozenB"),
                        ),
                        (
                            "measured_amplitude",
                            col("measA"),
                            col("measB"),
                            col("measA") - col("measB"),
                        ),
                        ("parent", col("fragile"), col("fragile"), np.zeros(len(a))),
                        ("always_A", np.zeros(len(a)), np.zeros(len(a)), -np.ones(len(a))),
                        ("always_B", np.zeros(len(a)), np.zeros(len(a)), np.ones(len(a))),
                    ]:
                        q = col("fragile") if name == "parent" else abs(v)
                        summary.append(
                            dict(
                                panel=panel,
                                exclude4=remove,
                                bg=b,
                                layer=layer,
                                method=name,
                                n=len(data),
                                drives=len(set(col("drive"))),
                                lossA=a.sum(),
                                lossB=d.sum(),
                                A_only=nA,
                                B_only=nB,
                                discordant=nA + nB,
                                event_drives=u,
                                screen=int(u >= 10 and min(nA, nB) >= 5),
                                AP_A=assess.ap(s1, a),
                                AP_B=assess.ap(s2, d),
                                AP_disagree=assess.ap(q, y != 0),
                                **assess.skill(v, y),
                            )
                        )
    write(dest / "paired.csv", output)
    write(dest / "summary.csv", summary)


if __name__ == "__main__":
    import sys

    run(Path(sys.argv[1]), Path(sys.argv[2]))
