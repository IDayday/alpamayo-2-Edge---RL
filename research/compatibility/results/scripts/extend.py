"""Extend the local watchdog only for the original two slow CPU processes.
Keep the full new interval reserved under cap.py and continue GPU metering.
No extra ticket, inference or reset. Leave the actual simulator and model running."""

from pathlib import Path
import os, sys, signal, time, json, subprocess

o = Path(os.environ["O"])
l = o / "ledger"
p = l / "pool2.json"
assert os.environ["AUTHORIZED_UID"] in Path("/proc/self/cgroup").read_text()
worker = int((l / "pool2.pid").read_text())


def proc(pid):
    return Path("/proc") / str(pid)


def stat(pid):
    return (proc(pid) / "stat").read_text().split()


timer = int(stat(worker)[3])
assert b"code/parallel.py" in (proc(worker) / "cmdline").read_bytes()
assert b"code/lease.py" in (proc(timer) / "cmdline").read_bytes()
a = json.loads(p.read_text())
assert a["status"] == "reserved" and a["devices"] == 2
deadline = a["start"] + 1350


def reserve(t, v):
    tmp = t.with_suffix(".new")
    tmp.write_text(json.dumps(v))
    tmp.replace(t)


reserve(
    o / "audit/extension.json",
    dict(
        job="pool2",
        original_limit_s=780,
        local_limit_s=1350,
        reason="CPU allocation stalls",
        utc=time.time(),
        extra_starts=0,
        extra_updates=0,
    ),
)
reserve(p, dict(a, seconds_charged=2720))


def alive(pid):
    return proc(pid).is_dir() and stat(pid)[2] not in ("Z", "X")


def active():
    return time.time() < deadline - 25 and all(
        not (o / d / k).exists() for d in ("", "A") for k in ("STOP", "PAUSE", "FAILED")
    )


ids = (proc(timer) / "environ").read_bytes().split(b"\0")
gpus = next(
    x.decode().split("=")[1].split(",") for x in ids if x.startswith(b"CUDA_VISIBLE_DEVICES=")
)
while time.time() < a["start"] + 700 and active() and alive(worker):
    time.sleep(2)
if not alive(worker):
    sys.exit()
# Only the two timer parents, never the benchmark wrappers or CUDA services.
children = [
    int(x) for x in subprocess.check_output(["pgrep", "-P", str(worker)], text=True).split()
]
episodes = [v for v in children if b"run_full_benchmark.sh" in (proc(v) / "cmdline").read_bytes()]
if not episodes:
    sys.exit()
print(time.time(), "managed", len(episodes), flush=True)


def resume(pid):
    if alive(pid):
        os.kill(pid, signal.SIGCONT)


with (l / "pool2_extra.csv").open("x", buffering=1) as f:
    print("epoch,slot,memory_MiB,util", file=f)
    try:
        os.kill(timer, signal.SIGSTOP)
        os.kill(worker, signal.SIGSTOP)
        while active() and any(alive(i) for i in episodes):
            try:
                sm = subprocess.check_output(
                    [
                        "nvidia-smi",
                        "--query-gpu=index,memory.used,utilization.gpu",
                        "--format=csv,noheader,nounits",
                    ],
                    timeout=3,
                    text=True,
                )
                for line in sm.splitlines():
                    i, m, u = line.split(",")
                    if i in gpus:
                        print(time.time(), gpus.index(i), int(m), int(u), sep=",", file=f)
            except Exception as e:
                print(type(e).__name__, flush=True)
            time.sleep(5)
    finally:
        resume(worker)
        try:
            while alive(worker) and time.time() < deadline:
                time.sleep(0.25)
        finally:
            resume(timer)
    print(time.time(), "released", flush=True)
