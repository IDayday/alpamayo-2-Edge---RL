"""Private paths are injected by the server. Job status doubles as a restart cursor."""

import json, os, sys, socket, time, csv, fcntl
from pathlib import Path
from contextlib import contextmanager

R, OLD, P, Y, O = (Path(os.environ[k]) for k in ("R", "OLD", "P", "Y", "O"))
sys.path[:0] = [str(R), str(Y), str(P.parent / "plugin")]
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


def source(head):
    if head == "root":
        return "RC102"
    if head.startswith(("p5_", "p6_")):
        return "new"
    return "P3"


def checkpoint(head, step=100):
    if head == "root":
        return Path(js(OLD / "A/root.json")["snapshot"])
    if source(head) == "P3":
        return OLD / "heads" / head / "head.pt"
    return O / "train" / head / f"{step}.pt"


def guard(*dirs):
    for d in (O, *dirs):
        for flag in ("STOP", "PAUSE", "FAILED", "USER_STOPPED", "ABORT"):
            if (d / flag).exists():
                raise InterruptedError(flag)


def authorize():
    host = socket.gethostname()
    binding = js(Path(os.environ["POLICY"]))["container_bindings"][host.removesuffix("-worker-0")]
    if host != binding["pod"] or binding["uid"] not in Path("/proc/self/cgroup").read_text():
        raise PermissionError("Unbound worker")
    if "10001" in host and not set(os.environ["CUDA_VISIBLE_DEVICES"].split(",")) <= set(
        os.environ["TWO_GPUS"].split(",")[:2]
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
