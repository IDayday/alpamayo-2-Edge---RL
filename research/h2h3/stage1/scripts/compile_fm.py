from common_h import *
from research.h2h3 import drift
import numpy as np
from itertools import product


def collect(tag):
    data = []
    folder = O / "fm" / tag
    for f in sorted(folder.glob("*.npz")):
        z = dict(np.load(f, allow_pickle=False))
        data.append(z)
    assert len(data) == dict(pilot=74, match=64, audit=64, auditmatch=64, diag=16)[tag], (
        len(data),
        tag,
    )
    names = data[0]["names"].tolist()
    assert all(
        all(np.array_equal(r[k], data[0][k]) for k in ("names", "seed", "noise", "head"))
        for r in data
    )
    assert len(set((str(r["scene"]), int(r["frame"])) for r in data)) == len(data)
    cmds = np.stack([r["cmd"] for r in data], 1)
    meta = dict(
        scene=np.array([r["scene"] for r in data]),
        frame=np.array([r["frame"] for r in data]),
        group=np.array([r["group"] for r in data]),
        mask=np.array([r["mask"] for r in data]),
        noise_seed=data[0]["seed"],
        order_seed=1222240,
        text_sha256=np.array([r["text"] for r in data]),
        probe_sha256=signature([str(r["row_hash"]) for r in data]),
    )
    return names, data, cmds, meta


def summarize(tag):
    names, data, cmds, meta = collect(tag)
    dest = O / "drift" / tag
    dest.mkdir(exist_ok=False, parents=True)
    dump(
        dest / "identity.json",
        dict(
            prefix_error=max(float(r["cache_error"]) for r in data),
            repeat_error=max(float(r["repeat"]) for r in data),
            seeds=meta["noise_seed"].tolist(),
            noise_digest=data[0]["noise"].tolist(),
            names=names,
            hashes=data[0]["head"].tolist(),
            probe=str(meta["probe_sha256"]),
        ),
    )
    for bg, ix in enumerate([[0, 1, 2], [0, 3, 4]]):
        p = dest / f"bg{bg}.npz"
        np.savez(
            p, commands=cmds[ix], arm=data[0]["names"][ix], head_sha256=data[0]["head"][ix], **meta
        )
        drift.run(p, dest / f"bg{bg}")
        for r in csvs(dest / f"bg{bg}/balance.csv"):
            if r["group"] in ("control", "keep"):
                print(bg, r["group"], r["metric"], r["relative_gap"], r["p90_relative_gap"])
    return dest


def compare(tag, alt):
    names, data, cmds, meta = collect(tag)
    extra, others, add, info = collect(alt)
    idx = [i for i, r in enumerate(data) if str(r["group"]) != "source"]
    for i, j in enumerate(idx):
        assert all(
            np.array_equal(data[j][k], others[i][k])
            for k in ["row_hash", "seed", "scene", "frame", "noise", "text"]
        )
    assert np.array_equal(cmds[0, idx], add[0])
    allnames = names + extra[1:]
    values = np.concatenate([cmds[:, idx], add[1:]], 0)
    assert len(allnames) == len(set(allnames))
    stats = {}
    for i, a in enumerate(allnames[1:], 1):
        m = drift.estimate(values[0], values[i], info["mask"])
        stats[a] = np.array(
            [
                [v.reshape(-1, 2).mean(1).mean(), np.quantile(v.reshape(-1, 2).mean(1), 0.90)]
                for k, v in m.items()
                if k != "energy_u"
            ]
        ).ravel()
    result = []
    winners = {}
    for bg, (x, y) in enumerate([("G00", "G01"), ("G10", "G11")]):
        if tag == "pilot":
            pairs = product(
                [k for k in stats if k.startswith(x)], [k for k in stats if k.startswith(y)]
            )
        else:
            chosen = js(O / "drift/pilot/matched.json")[str(bg)]
            pairs = [(chosen["A"], chosen["B"])]
        eligible = []
        for a, b in pairs:
            u, v = stats[a], stats[b]
            g = 2 * np.abs(u - v) / np.maximum(u + v, 1e-30)
            entry = dict(
                bg=bg,
                A=a,
                B=b,
                small_mean=min(u[0], v[0]),
                max_gap=max(g),
                mse_mean=g[0],
                mse_p90=g[1],
                v_mean=g[2],
                v_p90=g[3],
                passes=int(max(g) <= 0.1),
            )
            result.append(entry)
            if entry["passes"]:
                eligible.append(entry)
        candidates = eligible or [r for r in result if r["bg"] == bg]
        winners[bg] = min(
            candidates,
            key=lambda r: (-r["small_mean"] if eligible else r["max_gap"], r["A"], r["B"]),
        )
    dest = O / "drift" / tag
    writecsv(dest / "grid.csv", result)
    dump(dest / "matched.json", winners)
    print(winners)


if __name__ == "__main__":
    if len(sys.argv) == 2:
        summarize(sys.argv[1])
    else:
        compare(*sys.argv[1:])
