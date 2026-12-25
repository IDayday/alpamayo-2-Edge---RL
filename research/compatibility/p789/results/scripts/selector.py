"""Fit the fixed two-task proxy in the frozen A basis."""

from jobs import *
import numpy as np, torch
from scipy.optimize import minimize
from research.compatibility.p789.slots import p9_pool, P9_EXCLUDE, branch_data
from research.compatibility.p789.plan import P8_A, OLD_B, METHODS

tol = 1e-8


def matrices(stage):
    ts = cases()
    book = js(Y / "study/main/library.json")
    packed = torch.load(Y / "study/main/Q192.pt", map_location="cpu", mmap=True, weights_only=True)
    ix = {k: i for i, k in enumerate(packed["keys"])}
    if stage == "P9":
        keep = p9_pool(book, ts)
    else:
        held = {r["case"] for r in read(D.parent / "results/plan/keep.csv")}
        keep = sorted(
            (ts[r["case"]], r["case"])
            for r in read(R / "research/h2h3/stage1/design/cases.csv")
            if r["case"] not in held
            and r["drive"] not in P9_EXCLUDE - {"d42", "d08", "d30"}
            and ts[r["case"]] in book["keep"]
        )
    savecsv(O / stage / "retain.csv", [dict(index=i, case=c) for i, (_, c) in enumerate(keep)])
    G = np.mean([packed["H"][ix["retain/" + t]].numpy() for t, c in keep], 0)
    prior = (np.eye(192) + 1.2 * G) / 2

    def stats(b):
        if b.startswith("mix_"):
            z = np.load(O / "matrix" / (b + ".npz"))
            H, q, c = z["H"], z["q"], float(z["c"])
        else:
            i = ix[branch_data(b, book, ts)["key"]]
            H, q, c = (packed[k][i].numpy() for k in ("H", "q", "d"))
        H = H + prior
        g = q @ np.linalg.solve(H, q)
        return H, q, float(c), g, g <= tol * max(1, c)

    return stats, G


def joint(a, b):
    return np.linalg.solve(a[0] + b[0], a[1] + b[1])


def loss(m, w):
    H, q, c, g, weak = m
    z = w @ H @ w - 2 * q @ w
    return z + c, (z + c) / max(c, 1e-8) if weak else (z + g) / g


def value(a, b, x, tail):
    fa, da = loss(a, x)
    fb, db = loss(b, x)
    return fa + fb, da, db, max(da, db) + 0.05 * (da + db) if tail else fa + fb


def solve(a, b, G, limit, radius, tail):
    I = np.eye(G.shape[0])
    if not tail:
        w = joint(a, b)
        if w @ G @ w <= limit + tol and w @ w <= radius + tol:
            return w, "linear", "ok"

    def scaled(m):
        H, q, c, g, weak = m
        den = max(c, tol) if weak else g
        return H / den, q / den, (c if weak else g) / den

    A, B = scaled(a), scaled(b)

    def dv(m, x):
        return x @ m[0] @ x - 2 * m[1] @ x + m[2]

    def grad(m, x):
        return 2 * (m[0] @ x - m[1])

    def fun(z):
        if not tail:
            return value(a, b, z, False)[0], grad(a, z) + grad(b, z)
        x = z[:-1]
        return (z[-1] + 0.05 * (dv(A, x) + dv(B, x)), np.r_[0.05 * (grad(A, x) + grad(B, x)), 1.0])

    def budgets(z):
        x = z[: len(G)]
        v = [limit - x @ G @ x, radius - x @ x]
        return np.array(v + ([z[-1] - dv(A, x), z[-1] - dv(B, x)] if tail else []))

    def jac(z):
        x = z[: len(G)]
        top = np.stack([-2 * (G @ x), -2 * x])
        if not tail:
            return top
        return np.vstack(
            [np.c_[top, np.zeros(2)], np.r_[-grad(A, x), 1.0], np.r_[-grad(B, x), 1.0]]
        )

    start = np.zeros(len(G))
    if tail:
        start = np.r_[start, max(A[2], B[2])]
    sol = minimize(
        fun,
        start,
        method="SLSQP",
        jac=True,
        constraints=dict(type="ineq", fun=budgets, jac=jac),
        tol=tol,
        options=dict(maxiter=300, ftol=tol),
    )
    if sol.success and min(budgets(sol.x)) >= -tol:
        return sol.x[: len(G)], "SLSQP", "ok"

    # The Lagrange dual has just two nonnegative multipliers and (for tail) one mixture.
    def dual(z):
        u, v = z[:2]
        p, q = (z[2] + 0.05, 1.05 - z[2]) if tail else (1.0, 1.0)
        l, r = (A, B) if tail else (a, b)
        x = np.linalg.solve(p * l[0] + q * r[0] + u * G + v * I, p * l[1] + q * r[1])
        va, vb = dv(l, x), dv(r, x)
        du, dv_ = x @ G @ x - limit, x @ x - radius
        return (
            -(p * va + q * vb + u * du + v * dv_),
            -np.array([du, dv_] + ([va - vb] if tail else [])),
            x,
        )

    d = minimize(
        lambda z: dual(z)[:2],
        [0.0, 0.0] + ([0.5] if tail else []),
        method="L-BFGS-B",
        bounds=[(0.0, None)] * 2 + ([(0.0, 1.0)] if tail else []),
        jac=True,
        tol=tol,
        options=dict(maxiter=300, ftol=1e-15, gtol=tol),
    )
    w = dual(d.x)[2]
    if d.success and w @ G @ w <= limit + tol and w @ w <= radius + tol:
        return w, "dual", "ok"
    return None, "SLSQP+dual", "solver_error"


def main():
    authorize()
    dest = O / "P8"
    if (dest / "choices.csv").exists():
        return
    stats, G = matrices("P8")
    menu = list(OLD_B) + sorted(js(O / "overlay.json"))
    mat = {b: stats(b) for b in menu}
    result = []
    choices = []
    for tag in P8_A:
        a = stats(tag)
        base = [joint(a, mat[b]) for b in OLD_B]
        costs = [value(a, mat[b], x, False)[0] for b, x in zip(OLD_B, base)]
        w0 = base[int(costs[1] < costs[0] - tol)]
        limit = w0 @ G @ w0
        radius = w0 @ w0
        solved = {}
        for method, pool, mode in METHODS:
            candidates = []
            for name in OLD_B if pool == "original" else menu:
                b = mat[name]
                key = (name, mode)
                if method == "M0":
                    x, solver, status = joint(a, b), "linear", "ok"
                else:
                    if key not in solved:
                        solved[key] = solve(a, b, G, limit, radius, mode == "tail")
                    x, solver, status = solved[key]
                r = dict(
                    a=tag,
                    method=method,
                    b=name,
                    menu=pool,
                    g_a=a[3],
                    g_b=b[3],
                    weak_a=int(a[4]),
                    weak_b=int(b[4]),
                    J=None,
                    D_a=None,
                    D_b=None,
                    objective=None,
                    retention=None,
                    norm2=None,
                    b_limit=limit,
                    r2_limit=radius,
                    solver=solver,
                    status=status,
                    chosen=0,
                    tie=0,
                )
                if x is not None:
                    r["J"], r["D_a"], r["D_b"], r["objective"] = value(a, b, x, mode == "tail")
                    r.update(retention=x @ G @ x, norm2=x @ x)
                candidates.append(r)
            if all(r["status"] == "ok" for r in candidates):
                best = min(r["objective"] for r in candidates)
                ties = [r for r in candidates if r["objective"] <= best + tol]
                for r in ties:
                    r["tie"] = int(len(ties) > 1)
                ties[0]["chosen"] = 1
                choices.append(dict(a=tag, method=method, b=ties[0]["b"]))
            result.extend(candidates)
    savecsv(dest / "selector_rows.csv", result)
    savecsv(dest / "choices.csv", choices)


if __name__ == "__main__":
    main()
