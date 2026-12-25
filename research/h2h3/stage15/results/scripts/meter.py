from common15 import *
import collections

limits = (300, 900)
hist = collections.defaultdict(collections.deque)
with Path(sys.argv[1]).open("x", buffering=1) as f:
    print("epoch,gpu,used_MiB,util,window_s,mean300,mean900", file=f)
    while Path(sys.argv[2]).exists():
        now = time.time()
        for row in sp.check_output(
            [
                "nvidia-smi",
                "--query-gpu=index,memory.used,utilization.gpu",
                "--format=csv,noheader,nounits",
            ],
            text=True,
        ).splitlines():
            i, m, u = map(int, row.split(","))
            if str(i) not in os.environ["CUDA_VISIBLE_DEVICES"].split(","):
                continue
            h = hist[i]
            h.append((now, u))
            while h[0][0] < now - 900:
                h.popleft()

            def avg(x):
                vals = [v for t, v in h if t >= now - x]
                return round(sum(vals) / len(vals), 2) if now - h[0][0] > x - 8 else ""

            print(now, i, m, u, round(now - h[0][0], 1), avg(300), avg(900), sep=",", file=f)
        time.sleep(5)
