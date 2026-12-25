from common_h import *
import fcntl
from concurrent.futures import ThreadPoolExecutor


def runone(c):
    if (O / "STOP").exists():
        return
    d = O / "geometry" / c
    d.mkdir(parents=True, exist_ok=True)
    with (d / "lock").open("a") as f:
        try:
            fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            return
        if (d / "raw.json").exists() or (d / "failed").exists():
            return
        with (d / "replay.log").open("w") as log:
            result = sp.run(
                ["bash", str(O / "code/geo.sh"), c, ts[c]], stdout=log, stderr=sp.STDOUT
            )
        ok = (d / "raw.json").exists()
        if not ok:
            (d / "failed").write_text(str(result.returncode))
        print(c, ok, time.time(), flush=True)
        if not ok and len(list((O / "geometry").glob("*/failed"))) >= 5:
            raise SystemExit(1)


if __name__ == "__main__":
    todo = [c for c, v in cases.items() if v["group"] == "keep"]
    random.Random(241223).shuffle(todo)
    with ThreadPoolExecutor(int(sys.argv[1])) as pool:
        list(pool.map(runone, todo))
