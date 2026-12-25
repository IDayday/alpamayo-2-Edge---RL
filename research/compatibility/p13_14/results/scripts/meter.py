import subprocess, time, sys
from jobs import O, authorize, os, Path

authorize()
ids = os.environ["CUDA_VISIBLE_DEVICES"].split(",")
hist = {i: [] for i in ids}
with (O / "logs" / ("gpu-" + sys.argv[1] + ".csv")).open("a", buffering=1) as f:
    while any((Path("/proc/"+pid+"/stat").exists() and Path("/proc/"+pid+"/stat").read_text().split()[2]!="Z") for pid in sys.argv[2:]):
        stats = subprocess.check_output(
            [
                "nvidia-smi",
                "--id=" + ",".join(ids),
                "--query-gpu=index,memory.used,utilization.gpu",
                "--format=csv,noheader,nounits",
            ],
            text=True,
        )
        now = time.time()
        for line in stats.splitlines():
            i, mem, u = map(str.strip, line.split(","))
            h = hist[i]
            h.append((now, int(u)))

            def avg(period):
                v = [u for t, u in h if now - t <= period]
                return sum(v) / len(v) if now - h[0][0] >= period else ""

            print(now, i, mem, u, avg(300), avg(900), sep=",", file=f)
        time.sleep(5)
