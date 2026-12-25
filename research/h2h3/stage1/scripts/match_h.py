"""Calibration only, no outcomes. Run after both endpoints are measured."""

from common_h import *
from compile_fm import compare
import subprocess


def capture(tag, names):
    if not names:
        raise ValueError("no intermediate heads requested")
    subprocess.run(
        [
            "bash",
            str(O / "code/fm.sh"),
            tag,
            os.environ.get("FM_GPUS", "0,1,2,3,7"),
            "2",
            "root",
            *names,
        ],
        cwd=O,
        check=True,
    )


def gate(bg):
    rows = csvs(O / f"drift/pilot/bg{bg}/balance.csv")
    q = [
        float(r[k])
        for r in rows
        if r["group"] == "control" and r["metric"] != "energy_u"
        for k in ["relative_gap", "p90_relative_gap"]
    ]
    assert len(q) == 4
    return max(q)


if __name__ == "__main__":
    flags = [gate(i) > 0.1 for i in (0, 1)]
    print("diagnostics", flags, flush=True)
    if any(flags):
        names = []
        for flag, pair in zip(flags, [("G00", "G01"), ("G10", "G11")]):
            if not flag:
                continue
            for a in pair:
                for n in range(
                    1000 if a in ("G00", "G11") else 500, 3000, 1000 if a in ("G00", "G11") else 500
                ):
                    names.append(a + "_" + str(n))
        if not (O / "drift/pilot/grid.csv").exists():
            capture("match", names)
            compare("pilot", "match")
        selection = js(O / "drift/pilot/matched.json")
        audit = [row[k] for row in selection.values() for k in ("A", "B") if "_" in row[k]]
        if audit:
            capture("auditmatch", audit)
            compare("audit", "auditmatch")
    for phase in ["pilot", "audit", "diag"]:
        ident = js(O / f"drift/{phase}/identity.json")
        assert ident["prefix_error"] < 1e-5 and ident["repeat_error"] < 1e-5
    items = {str(p.relative_to(O)): sha(p) for p in sorted((O / "drift").rglob("*")) if p.is_file()}
    with (O / "DRIFT_LOCK").open("x") as f:
        json.dump(dict(time=time.time(), items=items), f, indent=2)
    (O / "DRIFT_LOCK").chmod(0o444)
