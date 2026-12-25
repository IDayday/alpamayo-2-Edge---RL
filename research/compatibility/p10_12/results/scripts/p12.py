"""Enumerate the fixed four-scene allocations in the frozen response coordinates."""

from jobs import *
import torch, numpy as np
from scipy.optimize import minimize
from research.compatibility.p456.slots import branch_data
from itertools import combinations

tol = 1e-8


def solve(H, q, c, G, b, r, tail=False):
    n = len(H)
    d = len(G)
    A = np.sum(H, axis=0)
    v = np.sum(q, axis=0)
    if not tail:
        w = np.linalg.solve(A, v)
        if w @ G @ w <= b + tol and w @ w <= r + tol:
            return w, "linear", "ok"

    def values(w):
        return np.einsum("i,kij,j->k", w, H, w) - 2 * q @ w + c

    def gradients(w):
        return 2 * (H @ w - q)

    def fun(z):
        x = z[:d]
        f = values(x)
        grad = gradients(x)
        return (
            (z[-1] + 0.1 * np.mean(f), np.r_[0.1 * np.mean(grad, axis=0), 1.0])
            if tail
            else (np.sum(f), np.sum(grad, axis=0))
        )

    def cons(z):
        x = z[:d]
        return (
            np.r_[b - x @ G @ x, r - x @ x, z[-1] - values(x)]
            if tail
            else np.array([b - x @ G @ x, r - x @ x])
        )

    def jac(z):
        x = z[:d]
        top = np.stack([-2 * G @ x, -2 * x])
        return (
            np.vstack([np.c_[top, np.zeros(2)], np.c_[-gradients(x), np.ones(n)]]) if tail else top
        )

    start = np.zeros(d)
    if tail:
        start = np.r_[start, max(c)]
    sol = minimize(
        fun,
        start,
        jac=True,
        method="SLSQP",
        constraints=dict(type="ineq", fun=cons, jac=jac),
        tol=tol,
        options=dict(maxiter=300, ftol=tol),
    )
    if sol.success and min(cons(sol.x)) >= -tol:
        return sol.x[:d], "SLSQP", "ok"

    # Dual multipliers for the two common budgets and the tail simplex.
    def dual(z):
        u, v = z[:2]
        p = z[2:] + 0.1 / n if tail else np.ones(n)
        mat = np.einsum("k,kij->ij", p, H) + u * G + v * np.eye(d)
        target = p @ q
        w = np.linalg.solve(mat, target)
        vals = values(w)
        bud = np.array([w @ G @ w - b, w @ w - r])
        val = p @ vals + u * bud[0] + v * bud[1]
        return -val, -np.r_[bud, vals] if tail else -bud, w

    if tail:
        initial = np.r_[0.0, 0.0, np.ones(n) / n]
        alt = minimize(
            lambda z: dual(z)[:2],
            initial,
            jac=True,
            method="SLSQP",
            bounds=[(0, None)] * 2 + [(0, 1)] * n,
            constraints=dict(
                type="eq", fun=lambda z: z[2:].sum() - 1, jac=lambda z: np.r_[0.0, 0.0, np.ones(n)]
            ),
            tol=tol,
            options=dict(maxiter=300, ftol=tol),
        )
    else:
        alt = minimize(
            lambda z: dual(z)[:2],
            np.zeros(2),
            jac=True,
            method="L-BFGS-B",
            bounds=[(0, None)] * 2,
            tol=tol,
            options=dict(maxiter=300, ftol=1e-15, gtol=tol),
        )
    w = dual(alt.x)[2]
    if alt.success and w @ G @ w <= b + tol and w @ w <= r + tol:
        return w, "dual", "ok"
    return None, "SLSQP+dual", "solver_error"


def main():
    authorize()
    dest = O / "P12a"
    if (dest / "choices.csv").exists():
        return
    ts = cases()
    book = js(Y / "study/main/library.json")
    packed = torch.load(Y / "study/main/Q192.pt", weights_only=True, map_location="cpu", mmap=True)
    proxy = torch.load(Y / "study/main/proxy.pt", weights_only=True, map_location="cpu", mmap=True)
    ix = {k: i for i, k in enumerate(packed["keys"])}
    offsets = np.r_[0, np.cumsum(proxy["lengths"])]
    G = np.mean([packed["H"][ix["retain/" + ts[r["case"]]]].numpy() for r in rows("p12_retain")], 0)
    savecsv(dest / "retain.csv", [dict(r, source="A_Q192/retain") for r in rows("p12_retain")])
    mats = {}
    records = []
    for panel in rows("p12_panel"):
        for b in (panel["left"], panel["right"]):
            branch = branch_data(b, book, ts)
            i = ix[branch["key"]]
            H = packed["H"][i].numpy() + np.eye(192) / 4 + 0.6 * G
            q = packed["q"][i].numpy()
            c = float(packed["d"][i])
            g = q @ np.linalg.solve(H, q)
            L = c - g
            weak = g <= tol * max(1, c)
            a, z = offsets[i : i + 2]
            yy = proxy["y"][a + len(branch["before"]) : z].numpy()
            seq = branch["decisions"]
            mass = np.array(
                [np.exp(-r["delta"] / 47) * (2.2 if j == 0 else 1.0) for j, r in enumerate(seq)]
            )
            mass /= mass.sum()
            vec = []
            for r, y in zip(seq, yy):
                valid = np.array(r["ctx"][31:36])
                vec.append(
                    [
                        np.average(y[1:6], weights=valid) * np.sqrt(0.5),
                        np.average(y[6:11], weights=valid) * 0.5,
                        y[0] * 0.5,
                    ]
                )
            vector = np.average(vec, axis=0, weights=mass)
            mats[b] = (H, q, c, g, L, weak, vector)
            records.append(
                dict(
                    block=panel["block"],
                    position=panel["position"],
                    case=panel["case"],
                    drive=panel["drive"],
                    branch=b,
                    entry=panel["entry"],
                    c=c,
                    g=g,
                    L=L,
                    weak_gain=int(weak),
                    action_steer=vector[0],
                    action_longitudinal=vector[1],
                    action_speed=vector[2],
                    source="A_Q192/proxy_native",
                    status="ok",
                )
            )
    savecsv(dest / "branches.csv", records)
    result = []
    budgets = []
    choices = []
    for block in ("D1", "D2", "D3"):
        assignments = [r for r in rows("p12_assignments") if r["block"] == block]

        def arrays(r):
            m = [mats[r["b" + str(i)]] for i in range(1, 5)]
            return (
                m,
                np.stack([v[0] for v in m]),
                np.stack([v[1] for v in m]),
                np.array([v[2] for v in m]),
            )

        initial = []
        for r in assignments:
            m, H, q, c = arrays(r)
            w = np.linalg.solve(H.sum(0), q.sum(0))
            initial.append((np.sum(np.einsum("i,kij,j->k", w, H, w) - 2 * q @ w + c), w))
        best = min(v[0] for v in initial)
        k = next(i for i, v in enumerate(initial) if v[0] <= best + tol)
        w0 = initial[k][1]
        b = w0 @ G @ w0
        r2 = w0 @ w0
        budgets.append(
            dict(
                block=block,
                base_assignment=assignments[k]["assignment"],
                n=4,
                b_limit=b,
                r2_limit=r2,
                retain_pool="retain.csv",
            )
        )
        blockrows = []
        for r in assignments:
            m, H, q, c = arrays(r)
            g = np.array([v[3] for v in m])
            L = np.array([v[4] for v in m])
            den = np.array([max(v[2], tol) if v[5] else v[3] for v in m])
            const = np.array([v[2] if v[5] else v[3] for v in m])
            w, solver, status = solve(H, q, c, G, b, r2)
            for method in (
                "nearest",
                "local_L",
                "action",
                "joint_J",
                "centered",
                "normalized",
                "tail",
            ):
                x = w
                so = solver
                st = status
                if method in ("normalized", "tail"):
                    x, so, st = solve(
                        H / den[:, None, None],
                        q / den[:, None],
                        const / den,
                        G,
                        b,
                        r2,
                        method == "tail",
                    )
                item = dict(
                    r,
                    method=method,
                    objective=None,
                    solver=so,
                    status=st,
                    tie=0,
                    chosen=0,
                    retention=None,
                    norm2=None,
                )
                if method in ("nearest", "local_L", "action"):
                    x = None
                    item.update(solver="direct", status="ok")
                    if method == "nearest":
                        item["objective"] = c.sum()
                    elif method == "local_L":
                        item["objective"] = L.sum()
                    else:
                        v = [e[6] for e in m]
                        if any(np.linalg.norm(e) == 0 for e in v):
                            item["status"] = "unavailable"
                        else:
                            item["objective"] = -np.mean(
                                [
                                    a @ z / np.linalg.norm(a) / np.linalg.norm(z)
                                    for a, z in combinations(v, 2)
                                ]
                            )
                    item["joint_reference"] = r["assignment"]
                if x is not None:
                    f = np.einsum("i,kij,j->k", x, H, x) - 2 * q @ x + c
                    residual = f - L
                    D = np.array(
                        [f[i] / den[i] if m[i][5] else residual[i] / den[i] for i in range(4)]
                    )
                    item.update(retention=x @ G @ x, norm2=x @ x)
                    item["objective"] = (
                        f.sum()
                        if method == "joint_J"
                        else residual.sum()
                        if method == "centered"
                        else D.mean()
                        if method == "normalized"
                        else D.max() + 0.1 * D.mean()
                    )
                    for i in range(4):
                        item.update(
                            {f"f{i + 1}": f[i], f"r{i + 1}": residual[i], f"D{i + 1}": D[i]}
                        )
                blockrows.append(item)
            print(block, r["assignment"], flush=True)
        for method in ("nearest", "local_L", "action", "joint_J", "centered", "normalized", "tail"):
            rr = [v for v in blockrows if v["method"] == method]
            ok = all(v["status"] == "ok" for v in rr)
            if ok:
                low = min(v["objective"] for v in rr)
                tied = [v for v in rr if v["objective"] <= low + tol]
                for v in tied:
                    v["tie"] = int(len(tied) > 1)
                tied[0]["chosen"] = 1
                chosen = tied[0]
                choices.append(
                    {
                        k: chosen[k]
                        for k in (
                            "block",
                            "method",
                            "assignment",
                            "b1",
                            "b2",
                            "b3",
                            "b4",
                            "status",
                            "tie",
                        )
                    }
                )
            else:
                choices.append(dict(block=block, method=method, status="solver_error"))
        result += blockrows
        savecsv(dest / "selector_rows.csv", result)
        savecsv(dest / "budgets.csv", budgets)
    savecsv(dest / "choices.csv", choices)


if __name__ == "__main__":
    main()
