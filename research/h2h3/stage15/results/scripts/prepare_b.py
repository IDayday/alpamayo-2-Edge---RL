from common15 import *
import numpy as np, torch
from concurrent.futures import ThreadPoolExecutor


def prepare():
    info = js(O / "verified.json")
    out = O / "B"
    out.mkdir(exist_ok=True)

    def prep(a):
        target = O / "prefix" / a
        source = origin(a)
        load = lambda p: [json.loads(x) for x in (p / "training.jsonl").read_text().splitlines()]
        old, new = load(source), load(target)
        assert len(new) == max(info[a]["missing"]) and len(old) == 3000
        curves = []
        heads = {}
        for u, v in zip(old, new):
            assert u["k"] == v["k"] and u["lr"] == v["lr"] and u["stats"][6] == v["stats"][6]
            curves.append(
                dict(
                    arm=a,
                    step=u["k"],
                    lr=u["lr"],
                    orig_loss=u["loss"],
                    prefix_loss=v["loss"],
                    orig_grad=u["gnorm"],
                    prefix_grad=v["gnorm"],
                    elapsed_s=v["elapsed"],
                )
            )
        for k in [10, 50, 100, 300, 500, 3000]:
            orig = k not in info[a]["missing"]
            v = js((source if orig else target) / f"u{k:05}/policy.json")
            assert (
                v["updates"] == k
                and v["source"] == M["sha256"]
                and sha(Path(v["snapshot"])) == v["sha256"]
            )
            heads[a + "_" + str(k)] = dict(path=v["snapshot"], sha=v["sha256"], k=k, original=orig)
        timing = [js(target / f"timing{i}.json") for i in (0, 1)]
        meta = dict(
            plan=a,
            steps=len(new),
            elapsed=max(r["end"] for r in timing) - min(r["start"] for r in timing),
            peak=max(r["allocated"] for r in timing),
        )
        for field in ["loss", "gnorm"]:
            delta = np.abs([u[field] - v[field] for u, v in zip(old, new)])
            for name, q in [
                ("first", delta[0]),
                ("median", np.median(delta)),
                ("p90", np.quantile(delta, 0.9)),
                ("max", delta.max()),
            ]:
                meta[field + "_" + name] = q
        return meta, curves, heads

    with ThreadPoolExecutor(4) as pool:
        rows = list(pool.map(prep, arms))
    writecsv(out / "trajectory.csv", [v for m, c, h in rows for v in c])
    writecsv(out / "agreement.csv", [m for m, c, h in rows])
    allheads = {"root": dict(path=M["snapshot"], sha=M["sha256"], k=0, original=True)}
    for _, _, h in rows:
        allheads.update(h)
    dump(out / "heads.json", allheads)
    writecsv(
        out / "checkpoints.csv",
        [
            dict(label=k, step=r["k"], sha=r["sha"], original=int(r["original"]))
            for k, r in allheads.items()
        ],
    )


if __name__ == "__main__":
    prepare()
