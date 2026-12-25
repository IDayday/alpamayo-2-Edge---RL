from common_h import *
from research.h2h3.probe import read_rows
from concurrent.futures import ThreadPoolExecutor
import numpy as np

out = O / "inputs"
out.mkdir(exist_ok=True)
rows = []
repeat = []


def one(r):
    c = r["case"]
    t = ts[c]
    s = r["split"]
    g = r["group"]
    p = Y / "study/controller/root" / f"{t}.json"
    u = js(p)
    assert u["head"] == M["sha256"]
    fs = sorted(map(int, u["obs"]))
    if g != "source":
        assert fs == [x["f"] for x in book["keep"][t]]
    x = Y / "bank/root/orig" / t
    assert sha(x / "plan_records.json") == js(x / "row.json")["plans_sha"]
    result = []
    for f in fs:
        a = u["obs"][str(f)]
        v = js(Y / f"sensors/root/{t}/{f}.json")
        assert (
            v["frame"] == f
            and v["head"] == M["sha256"]
            and len(v["ids"]) == 22
            and v["nav"].strip()
        )
        ctx = [a["initial"]] + sum(a["obs"], []) + sum(a["cmd"], []) + a["mask"] + a["speed"]
        if g != "source":
            assert np.array_equal(
                np.array(ctx, dtype="float32"), book["keep"][t][fs.index(f)]["ctx"]
            )
        if g == "source" and f not in [fs[0], fs[-1]]:
            continue
        result.append(
            dict(
                scene=c,
                group=g,
                split=s,
                pilot=f in (fs[0], fs[-1]),
                ctx=ctx,
                expected=v["sha256"],
                **{k: v[k] for k in ("frame", "nav", "hist", "ids", "ts", "rgb")},
            )
        )
    return result


probes = csvs(D0 / "probes.csv")
with ThreadPoolExecutor(6) as pool:
    for v in pool.map(one, probes):
        rows += v
for r in probes:
    if r["split"] in ["audit32", "source"] or cases[r["case"]]["sentinel"] == "1":
        repeat.append(r["case"])
assert len(set(repeat)) == 41
info = dict(
    repeat=sorted(repeat),
    calibrate=[61001, 61002, 61003, 61004],
    source=[61001, 61002, 61003, 61004],
    audit32=[62001, 62002, 62003, 62004],
    diagnostic=[62001, 62002, 62003, 62004],
    text="frame",
    sampler_steps=10,
    seed=0,
)
dump(out / "schedule.json", info)
p = out / "rows.jsonl"
p.write_text("".join(json.dumps(r) + "\n" for r in rows))
print(len(rows), len(probes), len(repeat), flush=True)
v, h = read_rows(p)
assert all(r["expected"] == r["rgb_sha256"] for r in v)
writecsv(
    out / "anchors.csv",
    [{k: r[k] for k in ("scene", "frame", "group", "split", "pilot", "rgb_sha256")} for r in v],
)
dump(out / "input_check.json", dict(probe_sha256=h, frames=len(v), rows_sha256=sha(p)))
print(h)
