from common15 import *
from tracker import control_reference, unpack, solve
import numpy as np

rows = [json.loads(x) for x in (H / "inputs/rows.jsonl").open()]
old = {(x["scene"], x["frame"]): x for x in rows}
out = O / "C"
new = []
manifest = []
for mp in sorted((out / "restored").glob("*/manifest.json")):
    c = mp.parent.name
    t = ts[c]
    g = js(mp)
    z = js(Y / "bank/root/orig" / t / "plan_records.json")
    ex = z["executed"]
    assert cases[c]["group"] == "keep"
    lookup = {p["frame"]: p for p in z["predictions"] if p["frame"] >= 8}
    data = {x["frame"]: x for x in g if x["frame"] >= 8}
    assert list(lookup) == list(data), (c, len(lookup), list(data)[:5], len(data))
    delta = 0.0
    matched = 0
    for f, p in lookup.items():
        v = data[f]
        n = min(5, len(ex) - f)
        obs = unpack(p, ex, n)
        path, speed = control_reference(p, False)
        a, dnew = solve(obs, path, speed, delta)
        ctx = (
            [delta]
            + np.pad(obs, ((0, 5 - n), (0, 0)), mode="edge").flatten().tolist()
            + np.pad(a, ((0, 5 - n), (0, 0)), mode="edge").flatten().tolist()
            + [1] * n
            + [0] * (5 - n)
            + speed.tolist()
        )
        delta = dnew
        r = dict(
            scene=c,
            group=old[c, 8]["group"],
            split=old[c, 8]["split"],
            pilot=False,
            ctx=ctx,
            expected=v["expected"],
            **{k: v[k] for k in ("frame", "nav", "hist", "ids", "ts", "rgb")},
        )
        if (c, f) in old:
            u = old[c, f]
            for k in r:
                if k not in ("pilot", "rgb"):
                    assert u[k] == r[k], (c, f, k)
            matched += 1
        else:
            new.append(r)
    assert matched == 4
    manifest.append(dict(case=c, n=len(data), sha256=sha(mp)))
(out / "extra.jsonl").write_text("".join(json.dumps(r) + "\n" for r in new))
writecsv(out / "full.csv", manifest)
print(len(new), len(manifest))
