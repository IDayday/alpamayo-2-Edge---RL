from common15 import *
import gzip
from concurrent.futures import ThreadPoolExecutor


def path(c, a):
    t = ts[c]
    if a == "root":
        return Y / "bank/root/orig" / t / "plan_records.json"
    if a in ["G01", "G10"]:
        d = H / "eval/full" / a
    else:
        b = dict(G00="local", G11="joint")[a]
        d = Y / "eval" / b / js(Y / f"reports/{b}/rows.json")[t]["host"]
    return d / "episodes" / t / "results/scenarios" / t / "plan_records.json"


def todo():
    critical = js(O / "plan/limits.json")["events"]
    return [
        (c, a)
        for c in critical
        + [c for c in sorted(cases) if cases[c]["group"] == "keep" and c not in critical]
        for a in ["root", *arms]
    ]


def one(key):
    c, a = key
    d = O / "C/states" / c / a
    d.mkdir(parents=True, exist_ok=True)
    if (d / "actors.gz").exists() or not (d / "error").exists() or (d / "recovery_error").exists():
        return
    try:
        lease = lockfile(d / "lease")
    except BlockingIOError:
        return
    with lease:
        guard(O / "C")
        if (
            (d / "actors.gz").exists()
            or not (d / "error").exists()
            or (d / "recovery_error").exists()
        ):
            return
        src = path(c, a)
        start = time.time()
        with (d / "recovery.log").open("a") as f:
            e = sp.run(
                ["bash", str(O / "code/constrained.sh"), c, ts[c], a, str(src)],
                stdout=f,
                stderr=sp.STDOUT,
            )
        if e.returncode or not (d / "actors.gz").exists():
            (d / "recovery_error").write_text(str(e.returncode))
            print("FAULT", c, a, flush=True)
        else:
            dump(
                d / "recovery_ok.json",
                dict(sha=sha(src), seconds=time.time() - start, utc=time.time()),
            )
            print("verified", c, a, round(time.time() - start, 2), flush=True)


if __name__ == "__main__":
    with ThreadPoolExecutor(int(sys.argv[1])) as pool:
        list(pool.map(one, todo()[: int(sys.argv[2])]))
