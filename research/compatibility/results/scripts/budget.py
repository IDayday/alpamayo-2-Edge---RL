"""Single serialized GPU lease per allocation. All devices charged from launch through exit."""

import sys, os, fcntl, time, subprocess as sp, json, socket, signal
from pathlib import Path

o = Path(os.environ["O"])
a = o / "ledger"
a.mkdir(exist_ok=True)
assert (
    os.environ["AUTHORIZED_HOST"] == socket.gethostname()
    and os.environ["AUTHORIZED_UID"] in Path("/proc/self/cgroup").read_text()
)
f = (a / "lock").open("a")
fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
tag = os.environ["GPU_JOB_NAME"]
ids = os.environ["CUDA_VISIBLE_DEVICES"].split(",")
mem = sp.check_output(
    ["nvidia-smi", "--query-gpu=memory.free", "--format=csv,noheader,nounits"], text=True
).splitlines()
assert len(set(ids)) == len(ids) and all(int(mem[int(i)]) > 78000 for i in ids)


def check():
    return not any(
        (o / d / k).exists()
        for d in ("", "P1", "P2", "P3", "A")
        for k in ("STOP", "PAUSE", "FAILED")
    )


assert check()
sec = sum(json.loads(p.read_text())["seconds_charged"] for p in a.glob("*.json"))
limit = min(int(sys.argv[1]), int((28800 - sec) / len(ids)) - 12)
assert limit > 30
started = time.time()
os.environ["GPU_END"] = str(started + limit)
p = a / (tag + ".json")
assert not p.exists()


def put(end, status):
    t = p.with_suffix(".part")
    t.write_text(
        json.dumps(
            dict(
                job=tag,
                devices=len(ids),
                start=started,
                end=end,
                seconds_charged=(end - started if end else limit + 10) * len(ids),
                status=status,
                command=sys.argv[2:],
            )
        )
    )
    t.replace(p)


put(None, "reserved")
q = sp.Popen(sys.argv[2:], start_new_session=True)
(a / (tag + ".pid")).write_text(str(q.pid))
hist = {i: [] for i in ids}
with (a / (tag + ".csv")).open("x", buffering=1) as out:
    print("epoch,slot,memory_MiB,util,avg300,avg900", file=out)
    while q.poll() is None:
        if time.time() > started + limit or not check():
            os.killpg(q.pid, signal.SIGTERM)
            try:
                q.wait(5)
            except sp.TimeoutExpired:
                os.killpg(q.pid, signal.SIGKILL)
                q.wait()
            break
        try:
            r = sp.check_output(
                [
                    "nvidia-smi",
                    "--query-gpu=index,memory.used,utilization.gpu",
                    "--format=csv,noheader,nounits",
                ],
                text=True,
                timeout=3,
            )
            now = time.time()
            for l in r.splitlines():
                i, m, u = l.split(",")
                if i in hist:
                    h = hist[i]
                    h.append((now, int(u)))

                    def avg(w):
                        v = [x for t, x in h if t >= now - w]
                        return sum(v) / len(v) if now - h[0][0] >= w else ""

                    print(now, ids.index(i), int(m), int(u), avg(300), avg(900), sep=",", file=out)
        except Exception as e:
            print(type(e).__name__, flush=True)
        try:
            q.wait(timeout=5)
        except sp.TimeoutExpired:
            pass
put(time.time(), q.returncode)
sys.exit(q.returncode)
