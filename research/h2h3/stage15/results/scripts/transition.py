"""Reserve only completely released, empty devices from A for remaining C history sampling."""

from common15 import *
from concurrent.futures import ThreadPoolExecutor


def transfer(g):
    guard(O / "C")
    label = "resume" + g
    markers = [x for x in (O / "A/services").glob("*/state.json") if js(x)["gpu"] == g]
    assert len(markers) == 4
    while not all(js(x)["state"] == "done" for x in markers):
        guard(O / "C")
        if list((O / "A/errors").iterdir()):
            return
        time.sleep(15)
    for _ in range(4):
        time.sleep(10)
        if (
            int(
                sp.check_output(
                    [
                        "nvidia-smi",
                        "-i",
                        g,
                        "--query-gpu=memory.used",
                        "--format=csv,noheader,nounits",
                    ],
                    text=True,
                )
            )
            < 50
        ):
            break
    else:
        print("busy", g, flush=True)
        return
    guard(O / "C")
    if (O / "logs" / ("fm." + label + ".csv")).exists():
        return
    print("start", g, time.time(), flush=True)
    sp.run(
        ["bash", str(O / "code/cgpu.sh"), label, "4"],
        check=True,
        env=dict(os.environ, CUDA_VISIBLE_DEVICES=g, TAG="single1"),
    )
    print("finish", g, time.time(), flush=True)


if __name__ == "__main__":
    assert (O / "B/smoke.ok").is_file() and (O / "C/smoke_single1.ok").is_file()
    with ThreadPoolExecutor(5) as pool:
        list(pool.map(transfer, "23457"))
