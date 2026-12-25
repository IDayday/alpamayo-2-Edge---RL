"""Read only on original authorized capture host. No student queries."""

from common15 import *
import numpy as np
from concurrent.futures import ThreadPoolExecutor


def run(c):
    t = ts[c]
    q = js(Y / "bank/root/orig" / t / "row.json")
    if q["k"] != sys.argv[1]:
        return
    d = Path(q["raw"])
    fs = q["frames"]
    out = O / "C/restored" / c
    out.mkdir(exist_ok=True, parents=True)
    if (out / "manifest.json").exists():
        return
    if not d.exists():
        return
    assert q["student"] == M["sha256"] and q["plans_sha"] == sha(
        Y / "bank/root/orig" / t / "plan_records.json"
    )
    orig = {
        x["frame"]: x for x in js(Y / "bank/root/orig" / t / "plan_records.json")["predictions"]
    }
    rows = []
    for i in fs:
        guard(O / "C")
        source = d / f"{i}.npy"
        v = js(d / f"{i}.json")
        assert v["frame"] == i and len(v["ids"]) == 22 and len(v["hist"]) == 20
        assert (
            np.max(abs(np.array(v["prediction"])[:, [1, 0]] - np.array(orig[i]["selected_ego"])))
            < 1e-5
        )
        key = Y / f"sensors/root/{t}/{i}.json"
        h = sha(source)
        if key.is_file():
            target = Path(js(key)["rgb"])
            assert js(key)["sha256"] == h
        else:
            target = out / f"{i}.npy"
            if not target.exists():
                tmp = target.with_suffix(".part")
                shutil.copyfile(source, tmp)
                tmp.replace(target)
            assert sha(target) == h
        rows.append(dict(v, rgb=str(target), expected=h))
    atomic(out / "manifest.json", rows)
    print(c, len(rows), flush=True)


if __name__ == "__main__":
    first = js(O / "plan/limits.json")["events"]
    with ThreadPoolExecutor(3) as pool:
        list(
            pool.map(
                run, first + [c for c in cases if cases[c]["group"] == "keep" and c not in first]
            )
        )
