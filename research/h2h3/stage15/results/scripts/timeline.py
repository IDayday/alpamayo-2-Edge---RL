"""Check continuous margin readouts at physical zero, without choosing an operating point."""

from pathlib import Path
import sys
from report_b import read, write


def run(root, dest):
    lookup = {(v["case"], v["plan"]): v for v in read(root / "events.csv") if v["rep"] == "0"}
    margin = read(root / "margins.csv")
    out = []
    for layer in sorted({r["layer"] for r in margin}):
        for full in (0, 1):
            q = [
                v
                for v in margin
                if v["arm"] != "root" and v["layer"] == layer and (not full or v["full"] == "1")
            ]
            if not full and len(q) != 872:
                continue
            for reason in ["contact_at_fault", "off_drivable", "goal_reached"]:
                sub = [v for v in q if lookup[v["case"], v["arm"]]["reason"] == reason]
                out.append(
                    dict(
                        layer=layer,
                        cases=len(q) // 4,
                        termination=reason,
                        n=len(sub),
                        negative=sum(float(v["margin"]) < 0 for v in sub),
                        worst_start_after_end=sum(
                            int(v["frame"]) > int(lookup[v["case"], v["arm"]]["end"]) for v in sub
                        )
                        if layer.startswith(("C2", "C3", "C4"))
                        else None,
                    )
                )
    write(dest / "timing.csv", out)


if __name__ == "__main__":
    run(Path(sys.argv[1]), Path(sys.argv[2]))
