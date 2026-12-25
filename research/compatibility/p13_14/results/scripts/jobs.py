"""Private paths are injected by the server. Job status doubles as a restart cursor."""

import json, os, sys, socket, time, csv, fcntl
from pathlib import Path
from contextlib import contextmanager

R, OLD, P, Y, O = (Path(os.environ[k]) for k in ("R", "OLD", "P", "Y", "O"))
sys.path.extend([str(R), str(Y), str(P.parent / "plugin")])
from research.compatibility.p456.plan import read


def js(p):
    return json.loads(p.read_text())


def write(p, data):
    tmp = p.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, allow_nan=False))
    tmp.replace(p)


def rows(name):
    return read(O / "plan" / f"{name}.csv")


def cases():
    return {f"c{i:03d}": t for i, t in enumerate(sorted(js(Y / "reports/root/rows.json")), 1)}


OLD789 = Path(os.environ["OLD789"])


OLD1012 = Path(os.environ["OLD1012"])


def spec(head):
    if head == "joint":
        return dict(head=head, source="multiple")
    if head == "root":
        return dict(head=head, source="RC102")
    return next(r for r in rows("heads") if r["head"] == head)


def source(head):
    return spec(head)["source"]


def checkpoint(head, step=100):
    src = source(head)
    if src == "RC102":
        return Path(js(OLD / "A/root.json")["snapshot"])
    if src == "P3":
        return OLD / "heads" / head / "head.pt"
    if src == "interpolate":
        return O / "interpolate" / (head + ".pt")
    base = {"P5": Path(os.environ["OLD456"]), "P8": OLD789, "P11": OLD1012, "new": O}[src]
    return base / "train" / head / f"{step}.pt"


def guard(*dirs):
    for d in (O, *dirs):
        for flag in ("STOP", "PAUSE", "FAILED", "USER_STOPPED", "ABORT"):
            if (d / flag).exists():
                if flag == "STOP" and d != O:
                    route = (d / flag).read_text().strip()
                    expected = "P13_P14_REDIRECT:" + os.getenv("BLOCK_ROUTE", "") + ":worker-1"
                    if (
                        route == expected
                        and os.getenv("BLOCK_ROUTE")
                        and socket.gethostname() == "zhangt-tsinghua-worker-1-worker-0"
                    ):
                        continue
                raise InterruptedError(flag)


def authorize():
    host = socket.gethostname()
    binding = js(Path(os.environ["POLICY"]))["container_bindings"][host.removesuffix("-worker-0")]
    if host != binding["pod"] or binding["uid"] not in Path("/proc/self/cgroup").read_text():
        raise PermissionError("Unbound worker")
    if (
        "10001" in host
        and os.environ["CUDA_VISIBLE_DEVICES"]
        and not set(os.environ["CUDA_VISIBLE_DEVICES"].split(","))
        <= set(os.environ["TWO_GPUS"].split(",")[:2])
    ):
        raise PermissionError("Outside reserved pair")
    guard()


@contextmanager
def claim(d):
    d.mkdir(parents=True, exist_ok=True)
    with (d / "lease").open("a") as f:
        fcntl.flock(f, fcntl.LOCK_EX)
        guard(d)
        yield


def mark(d, job, mode, state, progress, devices):
    path = d / "status.json"
    start = js(path)["start"] if path.exists() else time.time()
    write(
        path,
        dict(
            job=job.get("job", job["head"]),
            stage=job["stage"],
            head=job["head"],
            mode=mode,
            state=state,
            progress=progress,
            start=start,
            end=time.time() if state != "running" else None,
            devices=devices,
            source=source(job["head"]),
        ),
    )


def complete(d):
    return (d / "status.json").exists() and js(d / "status.json")["state"] == "done"


OLD456 = Path(os.environ["OLD456"])
S = Path(os.environ["S"])
D = Path(os.environ["D"])
CODE = Path(os.environ["CODE"])


def lines(p):
    with p.open() as f:
        for line in f:
            yield json.loads(line)


def savecsv(path, records):
    records = list(records)
    tmp = path.with_suffix(".writing")
    with tmp.open("w", newline="") as f:
        w = csv.DictWriter(
            f, fieldnames=list(dict.fromkeys(k for r in records for k in r)), lineterminator="\n"
        )
        w.writeheader()
        w.writerows(records)
    tmp.replace(path)


def oldpath(job):
    return next((OLD456 / "native" / job).glob("*/results")).parent
