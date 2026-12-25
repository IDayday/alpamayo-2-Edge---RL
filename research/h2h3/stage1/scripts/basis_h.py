from common_h import *
import torch, numpy as np
from choose import Problem
from research.h2h3.forecast import solve

out = O / "inputs"
h = Problem(L0)
p = torch.load(L0 / "proxy.pt", weights_only=True, mmap=True, map_location="cpu")
assert p["library"] == h.digest and p["keys"] == h.keys and len(h.keys) == 783
J = p["A"].double().numpy() @ h.C
assert J.shape == (7251, 11, 192)
W = np.array([0.25] + [0.1] * 5 + [0.05] * 5)
entries = js(L0 / "tune.json")
i = 0
errors = []
records = []
grams = []
scenes = []
rows = []
for idx, (k, n) in enumerate(zip(h.keys, p["lengths"])):
    j = J[i : i + n]
    alpha = p["alpha"][i : i + n].double().numpy()
    y = p["y"][i : i + n].double().numpy()
    q = (j * alpha[:, :, None]).reshape(-1, 192).T @ y.ravel()
    a = (j * np.sqrt(alpha[:, :, None])).reshape(-1, 192)
    errors.append([np.max(np.abs(q - h.q[idx])), np.max(np.abs(a.T @ a - h.H[idx]))])
    if k.startswith("retain/"):
        t = k.split("/")[1]
        c = cs[t]
        data = book["keep"][t]
        assert n == len(data) == 4 and all(
            v["name"] == e["name"] and e["owner"] == t for v, e in zip(data, entries[i : i + n])
        )
        if cases[c]["group"] == "keep":
            g = []
            for r, U in zip(data, j):
                w = W * np.r_[1, r["ctx"][31:36], r["ctx"][31:36]]
                w /= w.sum()
                g.append(U.T @ (U * w[:, None]))
                rows.append([c, r["f"], U])
            grams.append(np.mean(g, axis=0))
            scenes.append(c)
    else:
        assert all(e["owner"] == k for e in entries[i : i + n])
    i += n
assert i == 7251 and len(scenes) == 218 and np.max(errors) < 1e-8
pairs = sorted({(c, j) for x in plans.values() for c, j in x["case_candidate"].items()})
ids = [h.idx[book["groups"][ts[c]][j]] for c, j in pairs]
assert len(ids) == 61
data = dict(
    parent_sha256=M["sha256"],
    library_sha256=h.digest,
    branch_case=[c for c, j in pairs],
    candidate=[j for c, j in pairs],
    B=h.B,
    H=h.H[ids],
    q=h.q[ids],
    gram_scene=scenes,
    control_gram=grams,
)
np.savez(out / "matrices.npz", **data)
np.savez(
    out / "linear.npz",
    scene=[c for c, f, u in rows],
    frame=[f for c, f, u in rows],
    J=np.stack([u for c, f, u in rows]),
)
w = solve(np.load(out / "matrices.npz"), {a: v["case_candidate"] for a, v in plans.items()})
check = {}
for a, v in zip(arms, w):
    energy, b, _ = h.value([h.idx[arms[a][t]] for t in h.tokens])
    check[a] = dict(energy=energy, max_w_diff=np.max(np.abs(v - b)), norm=np.linalg.norm(v))
    assert np.max(np.abs(v - b)) < 1e-9
    if a in ["G00", "G11"]:
        name = "local" if a == "G00" else "joint"
        assert abs(energy - js(L0 / f"choices/{name}.json")["energy"]) < 1.0e-8
info = dict(
    basis_sha=sha(L0 / "Q192.pt"),
    basis_retained=h.retained,
    check=check,
    errors=np.max(errors, axis=0).tolist(),
    proxy_sha=sha(L0 / "proxy.pt"),
    tune_sha=sha(L0 / "tune.json"),
    basis_shape=list(h.C.shape),
    gram_count=len(h.keys),
)
dump(out / "matrix_check.json", info)
print(info)
