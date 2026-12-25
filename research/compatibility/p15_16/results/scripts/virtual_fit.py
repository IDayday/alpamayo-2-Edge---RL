"""Solve the seven fixed common-loss responses before any new P16 student exists."""

from cache import *
import numpy as np, importlib.util
from research.compatibility.p15_16.virtual import delta_map
from research.compatibility.p456.slots import branch_data


def main():
    authorize()
    dest = O / "P16a"
    if (dest / "solver_rows.csv").exists():
        return
    spec0 = importlib.util.spec_from_file_location(
        "quadratic_solver", R / "research/compatibility/p10_12/results/scripts/p12.py"
    )
    module = importlib.util.module_from_spec(spec0)
    spec0.loader.exec_module(module)
    packed = torch.load(Y / "study/main/Q192.pt", map_location="cpu", mmap=True, weights_only=True)
    ix = {k: i for i, k in enumerate(packed["keys"])}
    G = np.mean([packed["H"][ix["retain/" + ts[r["case"]]]].numpy() for r in rows("retain")], 0)
    budgets = {
        r["block"]: r for r in read(R / "research/compatibility/p10_12/results/P12a/budgets.csv")
    }
    coeff = {}
    records = []
    for row in rows("menu"):
        aid = row["assignment"]
        group = aid[:2]
        bb = budgets[group]
        models = []
        for i in range(1, 5):
            key = branch_data(row[f"b{i}"], book, ts)["key"]
            j = ix[key]
            models.append(
                (
                    packed["H"][j].numpy() + np.eye(192) / 4 + 0.6 * G,
                    packed["q"][j].numpy(),
                    float(packed["d"][j]),
                )
            )
        H = np.stack([r[0] for r in models])
        q = np.stack([r[1] for r in models])
        c = np.array([r[2] for r in models])
        w, solver, status = module.solve(
            H, q, c, G, float(bb["b_limit"]), float(bb["r2_limit"]), tail=False
        )
        if w is not None:
            coeff[aid] = w
        records.append(
            dict(
                assignment=aid,
                anchor=row["anchor"],
                status=status,
                solver=solver,
                b_limit=bb["b_limit"],
                r2_limit=bb["r2_limit"],
                w=None if w is None else w.tolist(),
                time=time.time(),
            )
        )
    savecsv(dest / "solver_rows.csv", [dict(r, w=json.dumps(r["w"])) for r in records])
    torch.save(coeff, dest / "coefficients.pt")
    for row in rows("menu"):
        if row["assignment"] == row["anchor"]:
            continue
        aid, anchor = row["assignment"], row["anchor"]
        if aid in coeff and anchor in coeff:
            torch.save(delta_map(packed["C"], coeff[aid], coeff[anchor]), dest / (aid + ".pt"))


if __name__ == "__main__":
    main()
