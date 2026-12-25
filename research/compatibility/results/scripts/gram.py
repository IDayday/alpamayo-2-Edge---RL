from observe import *


def gram(d, bs):
    names = sorted(bs)
    layers = js(P1 / "layers.json")
    part = {}
    hashes0 = {}

    def load(b):
        r = js(d / (b + ".json"))
        f = d / (b + ".npy")
        assert sha(f) == r["sha"] and r["branch"] == b
        hashes0[b] = r["sha"]
        return np.load(f, mmap_mode="r")

    with ThreadPoolExecutor(6) as pool:
        vec = list(pool.map(load, names))
    for l, (i, j) in layers.items():
        x = np.zeros((len(vec), len(vec)), dtype=np.float64)
        for start in range(i, j, 32768):
            a = np.stack([v[start : min(j, start + 32768)] for v in vec])
            x += (a @ a.T).astype(np.float64)
        assert np.isfinite(x).all()
        part[l] = x
    total = sum(part.values())
    np.savez(
        P1 / (d.name + ".npz"),
        branch=names,
        gradient_sha=[hashes0[n] for n in names],
        total=total,
        **part,
    )
    return {b: dict(zip(names, row)) for b, row in zip(names, total)}


def go():
    verify_inputs()
    if sys.argv[1] == "core":
        g = gram(O / "grad/root", [*core, *keep])
        gram(O / "grad/replicate", [next(iter(core)), *keep])
        rows = []
        for r in csvs(O / "plan/edges.csv"):
            a = r["a"] + "-" + r["ia"]
            x = r["b"] + "-" + r["x"]
            y = r["b"] + "-" + r["y"]
            rows.append(
                dict(
                    key=r["key"],
                    status="ok" if min(g[a][a], g[x][x], g[y][y]) > 0 else "zero",
                    aa=g[a][a],
                    xx=g[x][x],
                    yy=g[y][y],
                    ax=g[a][x],
                    ay=g[a][y],
                )
            )
        plan.write(P1 / "root.csv", rows, plan.FIELDS)
    else:
        seal(O / "locked")
        for d in sorted((O / "grad").iterdir()):
            if d.name in ("root", "replicate"):
                continue
            gram(d, [b for b in selected() if not d.name.endswith("_before") or data(b)["before"]])
        emit(P1 / "measurements.jsonl", [js(p) for p in sorted((O / "grad").glob("*/*.json"))])
        from choose import Problem

        h = Problem(L0)
        ids = [h.idx[target(b)] for b in selected()]
        np.savez_compressed(
            P1 / "local.npz",
            branch=selected(),
            index=ids,
            H=h.H[ids],
            q=h.q[ids],
            d=h.d[ids],
            B=h.B,
            lam=h.lam,
            beta=h.beta,
            n=h.n,
            retain_count=h.A,
        )


if __name__ == "__main__":
    go()
