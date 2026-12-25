"""Verify all episode artifacts with the original A audit. Consume fresh labels only after drift lock."""

from common_h import *

sys.path.insert(0, str(Y))
import audit
from evaluation_h import policy
from concurrent.futures import ThreadPoolExecutor
from research.h2h3 import assemble, assess, outcomes
from research.h2h3.design import strict, digest


def evaluate(panel, a):
    d = O / "eval" / panel / a
    p = policy(a)
    assert p["sha256"] == sha(Path(p["snapshot"])) == js(d / "policy.json")[
        "sha256"
    ] and "extension" not in js(d / "policy.json")
    ids = sorted(
        js(O / "frozen_predictions/schedule.json")["repeat"] if panel == "repeat" else cases
    )
    assert sorted(cs[f.name] for f in (d / "done").iterdir()) == ids and not any(
        (d / "errors").iterdir()
    )
    assert js(d / "policy.json")["seed"] == 0

    def collect(c):
        t = ts[c]
        m = js(d / "done" / t)
        host = m["host"]
        assert host in (8, 3, 6, 5, 9)
        assert m["run"].startswith(f"rank{host}_native")
        # Original auditor expects d.name to be a host key. Bind it to the validated per-episode rank.
        fn = type(audit.record)(
            audit.record.__code__, dict(vars(audit), nodes={d.name: (None, None, host)})
        )
        v = fn((d, t))
        row = dict(
            case=c,
            plan=a,
            train_seed="" if a == "root" else 1222240,
            success=int(v["success"]),
            termination=v["reason"],
            contacts=v["contacts"],
            ds=v["ds"],
            head_sha256=v["sha"],
            assignment_digest="" if a == "root" else plans[a]["assignment_digest"],
            episode_sha=v["episode_sha"],
            trajectory_sha=v["path_sha"],
            decisions=v["steps"],
            elapsed=v["elapsed"],
        )
        row["strict"] = int(strict(dict(row, success=str(row["success"]))))
        return row

    with ThreadPoolExecutor(5) as pool:
        return list(pool.map(collect, ids))


def run():
    for name, h in js(O / "DRIFT_LOCK")["items"].items():
        assert sha(O / name) == h
    for f in ("frozen_predictions", "readonly_copy"):
        assert (O / "FREEZE_LOCK").read_text().strip() == sha(O / f / "SHA256SUMS")
        sp.run(["sha256sum", "--status", "-c", "SHA256SUMS"], cwd=O / f, check=True)
    out = O / "scored"
    out.mkdir(exist_ok=True)
    fresh = [r for a in ("G01", "G10") for r in evaluate("full", a)]
    writecsv(out / "fresh.csv", fresh)
    reps = [r for a in ["root", *arms] for r in evaluate("repeat", a)]
    writecsv(out / "repeats.csv", reps)
    assemble.assemble(out / "pilot", out / "fresh.csv", [1222240])
    for i in range(2):
        outcomes.run(out / f"pilot/bg{i}.csv", out / f"endpoint{i}")
    assess.run(O / "frozen_predictions", out / "pilot/bg0.csv", out / "pilot/bg1.csv", out / "h3")
    for i, ab in enumerate([("G00", "G01"), ("G10", "G11")]):
        subset = set(r["case"] for r in reps)
        rows = [r for r in csvs(out / f"pilot/bg{i}.csv") if r["case"] in subset]
        for r in reps:
            a = r["plan"]
            c = r["case"]
            if a != "root" and a not in ab:
                continue
            rows.append(
                dict(
                    case=c,
                    drive=cases[c]["drive"],
                    group=cases[c]["group"],
                    arm="parent" if a == "root" else "AB"[ab.index(a)],
                    eval_repeat=1,
                    **{k: r[k] for k in ["train_seed", "success", "termination", "contacts", "ds"]},
                )
            )
        writecsv(out / f"paired_repeat{i}.csv", rows)
        outcomes.run(out / f"paired_repeat{i}.csv", out / f"repeat{i}")


if __name__ == "__main__":
    run()
