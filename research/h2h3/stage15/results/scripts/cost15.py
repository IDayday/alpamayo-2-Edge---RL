"""Time and cache accounting. Merge overlapping worker lifetimes by physical device on the two compute hosts."""

from common15 import *
import numpy as np
from collections import defaultdict, Counter


def main():
    windows = defaultdict(list)
    meter = []
    marks = sorted((O / "logs").glob("*.csv"))
    for path in marks:
        items = csvs(path)
        tag = path.stem
        key = 0 if tag not in ("fm.extra", "fm.anchors") else 1
        if tag.startswith("actor"):
            phase = "A"
        elif tag == "prefix":
            phase = "train"
        elif tag in ("fm.extra", "fm.anchors"):
            phase = "mixed"
        elif tag == "fm.prime":
            phase = "B"
        else:
            phase = "C"
        for gpu in sorted({x["gpu"] for x in items}):
            tab = [x for x in items if x["gpu"] == gpu]
            start = float(tab[0]["epoch"])
            end = float(tab[-1]["epoch"]) + 5
            windows[key, gpu].append((start, end, phase))

            def metric(k):
                values = [float(v[k]) for v in tab if v[k]]
                return min(values) if values else None

            meter.append(
                dict(
                    phase=phase,
                    log=len(meter),
                    seconds=end - start,
                    mean=np.mean([int(x["util"]) for x in tab]),
                    min300=metric("mean300"),
                    min900=metric("mean900"),
                    max_mem_mib=max(int(v["used_MiB"]) for v in tab),
                )
            )
    active = Counter()
    for intervals in windows.values():
        x = sorted({v for i, j, k in intervals for v in [i, j]})
        for i, j in zip(x, x[1:]):
            phase = "+".join(sorted({k for l, h, k in intervals if i < h and j > l}))
            if phase:
                active[phase] += j - i
    calls = []
    cache = Counter()
    times = Counter()
    rows = Counter()
    for tag in "BC":
        for p in sorted((O / tag / "samples").glob("*.npz")):
            with np.load(p) as z:
                assert int(z["used"]) + int(z["calls"]) == sum(z["counts"])
                label = (
                    "C3"
                    if tag == "C"
                    else (
                        "audit32"
                        if len(z["names"]) > 25
                        else "rest"
                        if len(z["names"]) == 25
                        else "anchors"
                    )
                )
                rows[label] += 1
                cache[label] += int(z["used"])
                times[label] += float(z["elapsed"])
                calls.append(
                    dict(
                        case=str(z["scene"]),
                        frame=int(z["frame"]),
                        panel=label,
                        head_noise_calls=int(z["calls"]),
                        cached=int(z["used"]),
                        seconds=float(z["elapsed"]),
                        digest=sha(p),
                    )
                )
    assert len(calls) == 3600
    out = Path(os.environ["W"]) / "audit"
    writecsv(out / "meter.csv", meter)
    writecsv(out / "calls.csv", calls)
    proc = sum(float(r["elapsed"]) for r in csvs(O / "B/agreement.csv")) * 2
    cpu = {}
    for n, k in [("replay", "states/*/*/*ok.json"), ("fork", "*react/*/ok.json")]:
        v = [js(p)["seconds"] for p in (O / "C").glob(k)]
        cpu[n] = [len(v), sum(v)]
    summary = dict(
        meter_gpu_h={k: v / 3600 for k, v in active.items()},
        total_gpu_h=sum(active.values()) / 3600,
        training_payload_gpu_h=proc / 3600,
        scene_workers=cpu,
        series={
            k: dict(
                frames=rows[k],
                reused=cache[k],
                fm_calls=sum(r["head_noise_calls"] for r in calls if r["panel"] == k),
                elapsed_process_s=times[k],
            )
            for k in rows
        },
        note="Metered worker allocation union, sampled at 5s; approximate. Excludes smoke tests outside meters. Frame calls exclude one full input generation per frame. Process seconds are concurrent, not GPU hours. Replay includes lane extractions, excludes failed attempts.",
    )
    dump(out / "cost.json", summary)
    print(summary)


if __name__ == "__main__":
    main()
