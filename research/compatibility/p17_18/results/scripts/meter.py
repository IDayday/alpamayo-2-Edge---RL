"""A 600-second snapshot journal. It makes no continuous-utilization claim."""

from jobs import *
import subprocess

authorize()
ids = os.environ["CUDA_VISIBLE_DEVICES"].split(",")
with (O / "logs" / ("gpu-snapshot-" + sys.argv[1] + ".csv")).open("a", buffering=1) as f:
    while any(
        (
            Path("/proc/" + pid + "/stat").exists()
            and Path("/proc/" + pid + "/stat").read_text().split()[2] != "Z"
        )
        for pid in sys.argv[2:]
    ):
        data = subprocess.check_output(
            [
                "nvidia-smi",
                "--id=" + ",".join(ids),
                "--query-gpu=index,memory.used,utilization.gpu",
                "--format=csv,noheader,nounits",
            ],
            text=True,
        )
        now = time.time()
        for line in data.splitlines():
            i, mem, u = map(str.strip, line.split(","))
            print(now, i, mem, u, "", "", sep=",", file=f)
        time.sleep(600)
