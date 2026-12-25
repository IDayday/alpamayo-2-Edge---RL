"""Identical weighted response PCA and ridge, with a different rank. No endpoint queries."""

from common15 import *
import torch, numpy as np


def basis():
    start = time.time()
    d = torch.load(L0 / "proxy.pt", map_location="cpu", mmap=True, weights_only=True)
    assert d["library"] == sha(L0 / "library.json")
    a = d["A"].double()
    weight = d["alpha"].double().sqrt()
    b = d["y"].double() * weight
    u = (a * weight[..., None]).flatten(0, 1)
    val, V = torch.linalg.eigh(u.T @ u)
    for rank in (192, 384):
        c = V[:, -rank:].contiguous()
        parts = (u @ c).reshape(*weight.shape, rank).split(d["lengths"])
        targets = b.split(d["lengths"])
        gram = {}
        rhs = {}
        for name, x, y in zip(d["keys"], parts, targets):
            x = x.flatten(0, 1)
            gram[name] = x.T @ x
            rhs[name] = x.T @ y.flatten()
        keep = [k for k in gram if k.startswith("retain/")]
        prior = torch.eye(rank, dtype=torch.float64) + (0.6 * 46 / len(keep)) * sum(
            gram[k] for k in keep
        )
        w = []
        for arm in arms.values():
            keys = [arm[t] for t in sorted(arm)]
            w.append(
                torch.linalg.solve(prior + sum(gram[k] for k in keys), sum(rhs[k] for k in keys))
            )
        w = torch.stack(w)
        scene = []
        frame = []
        direction = []
        for k, z in zip(d["keys"], a.split(d["lengths"])):
            if k.startswith("retain/"):
                t = k.split("/")[1]
                name = cs[t]
                if cases[name]["group"] != "keep":
                    continue
                for r, x in zip(book["keep"][t], z):
                    scene.append(name)
                    frame.append(r["f"])
                    direction.append((x @ c @ w.T).numpy())
        ref = np.load(S / "frozen_predictions/signed_controls.npz")
        assert np.array_equal(scene, ref["scene"]) and np.array_equal(frame, ref["frame"])
        error = np.max(abs(np.array(direction) - ref["direction"]))
        if rank == 192:
            assert error < 1e-7, error
        else:
            dest = O / "B/response384.npz"
            assert not dest.exists()
            np.savez(dest, scene=scene, frame=frame, direction=direction, w=w.numpy())
            dest.chmod(0o444)
        print(rank, float(val[-rank:].sum() / val.sum()), error, time.time() - start, flush=True)


if __name__ == "__main__":
    basis()
