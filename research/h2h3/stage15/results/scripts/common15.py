from base import *
import csv, hashlib

O = Path(os.environ["O"])
R0 = O / "source"
H = Path(os.environ["H"])
S = Path(os.environ["S"])
D0 = S / "design"
L0 = Y / "study/main"


def csvs(p):
    return list(csv.DictReader(p.open()))


def dump(p, v):
    p.write_text(json.dumps(v, indent=2, ensure_ascii=False) + "\n")


def writecsv(p, rows):
    with p.open("w") as f:
        w = csv.DictWriter(f, fieldnames=rows[0])
        w.writeheader()
        w.writerows(rows)


root = js(Y / "reports/root/rows.json")
ts = {f"c{i:03d}": t for i, t in enumerate(sorted(root), 1)}
cs = {v: k for k, v in ts.items()}
book = js(L0 / "library.json")
plans = {a: js(D0 / (a + ".json")) for a in ["G00", "G01", "G10", "G11"]}
arms = {
    a: {ts[c]: book["groups"][ts[c]][j] for c, j in z["case_candidate"].items()}
    for a, z in plans.items()
}


def reverse(z):
    return {cs[t]: book["groups"][t].index(k) for t, k in z.items()}


def signature(obj):
    return hashlib.sha256(
        json.dumps(obj, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()


cases = {r["case"]: r for r in csvs(D0 / "cases.csv")}


def origin(a):
    return (
        Y / "training" / dict(G00="local", G11="joint")[a]
        if a in ["G00", "G11"]
        else H / "training" / a
    )


def policy(a):
    if a == "root":
        return M
    return js(origin(a) / "result.json")


def guard(*dirs):
    assert (
        os.environ["AUTHORIZED_HOST"] == socket.gethostname()
        and os.environ["AUTHORIZED_UID"] in Path("/proc/self/cgroup").read_text()
    )
    assert not any((d / s).exists() for d in [O, *dirs] for s in ("STOP", "PAUSE", "FAILED"))
    return socket.gethostname()


def atomic(p, v):
    t = p.with_suffix(".tmp")
    dump(t, v)
    t.replace(p)


def lockfile(f):
    import fcntl

    lease = f.open("a")
    fcntl.flock(lease, fcntl.LOCK_EX | fcntl.LOCK_NB)
    return lease
