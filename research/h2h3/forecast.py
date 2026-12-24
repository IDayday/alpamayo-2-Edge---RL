"""Predict both unseen hybrids using one frozen bank-A response basis, before training.

Read bank identities and branch assignments only, never the historical student
outcomes. See README.md for the NPZ contract and the limits of fixed-history margins.
"""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from .design import BANK, NAMES, digest, plans, write


def checksum(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def numeric(data, name, shape):
    a = data[name]
    if a.dtype.kind not in "iuf" or a.shape != shape or not np.isfinite(a).all():
        raise ValueError(f"{name} needs finite real values {shape}")
    return a.astype(float, copy=False)


def ids(z, k):
    a = z[k]
    if a.ndim != 1 or not a.size or a.dtype.kind != "U" or any(not v or v.strip() != v for v in a):
        raise ValueError(f"invalid ID vector {k}")
    return a.tolist()


def solve(z, choices):
    """Corresponds to Problem.value in research.reference.selector."""
    for key, expected in BANK.items():
        if z[key].shape != () or z[key].item() != expected:
            raise ValueError(f"wrong {key}")
    c = ids(z, "branch_case")
    n = len(c)
    idx = z["candidate"]
    if idx.shape != (n,) or idx.dtype.kind not in "iu" or (idx < 0).any():
        raise ValueError("invalid candidate IDs")
    ix = {pair: i for i, pair in enumerate(zip(c, idx.tolist()))}
    if len(ix) != n:
        raise ValueError("duplicate candidate")
    d = len(z["B"])
    if d < 1:
        raise ValueError("empty basis")
    B = numeric(z, "B", (d, d))
    H = numeric(z, "H", (n, d, d))
    q = numeric(z, "q", (n, d))
    for x in (B, H):
        if not np.allclose(x, x.swapaxes(-1, -2), rtol=1e-7, atol=1e-9):
            raise ValueError("nonsymmetric matrix")
    np.linalg.cholesky(B)
    result = []
    for name in NAMES:
        sel = [ix[pair] for pair in choices[name].items()]
        G = B + H[sel].sum(0)
        np.linalg.cholesky(G)
        result.append(np.linalg.solve(G, q[sel].sum(0)))
    return np.stack(result)


def predict(z, w, scale):
    """Positive contrast predicts B retains better. All groups share the same probes."""
    m = ids(z, "scene")
    n, d = len(m), w.shape[1]
    base = numeric(z, "base", (n,))
    units = numeric(z, "units", (n,))
    slope = numeric(z, "slope", (n, d))
    if (units <= 0).any():
        raise ValueError("nonpositive margin units")
    cg = ids(z, "gram_scene")
    if set(cg) != set(m) or len(set(cg)) != len(cg):
        raise ValueError("one command Gram per margin scene")
    grams = numeric(z, "control_gram", (len(cg), d, d))
    if not np.allclose(grams, grams.swapaxes(-1, -2), rtol=1e-7, atol=1e-9):
        raise ValueError("nonsymmetric command Gram")
    rms2 = np.einsum("nd,cde,ne->cn", w, grams, w)
    if (rms2 < -1e-8).any():
        raise ValueError("negative predicted squared change")
    rms = scale * np.sqrt(np.maximum(0, rms2))
    rows = []
    for k, c in enumerate(cg):
        sel = np.asarray(m) == c
        ref = base[sel] / units[sel]
        dz = scale * (slope[sel] @ w.T) / units[sel, None]
        worst = (ref[:, None] + dz).min(0)
        for bg, (a, b) in enumerate(((0, 1), (2, 3))):
            left, right = rms[k, a], rms[k, b]
            # Shrink only for the direction diagnostic, never modify a deployed policy.
            size = min(left, right)
            norm = np.zeros(2)
            if size > 1e-10:
                norm = (ref[:, None] + dz[:, [a, b]] * (size / np.array([left, right]))).min(0)
            rows.append(
                dict(
                    case=c,
                    background=bg,
                    A=NAMES[a],
                    B=NAMES[b],
                    parent_margin=ref.min(),
                    A_margin=worst[a],
                    B_margin=worst[b],
                    A_rms=left,
                    B_rms=right,
                    signed=worst[b] - worst[a],
                    magnitude=left - right,
                    equal_radius=norm[1] - norm[0],
                )
            )
    if any(not np.isfinite(v) for r in rows for v in list(r.values())[4:]):
        raise ValueError("nonfinite predictions")
    return rows


def run(source, out, scale=1.0):
    if not np.isfinite(scale) or scale <= 0:
        raise ValueError("precommit a positive common scale")
    choices = plans()
    with np.load(source, allow_pickle=False) as z:
        w = solve(z, choices)
        rows = predict(z, w, scale)
    out.mkdir(exist_ok=False, parents=True)
    write(out / "forecast.csv", rows)
    np.savez(out / "response.npz", plan=NAMES, w=w, scale=scale)
    freeze = dict(
        input_sha256=checksum(source),
        scale=scale,
        **BANK,
        assignments={n: digest(m) for n, m in choices.items()},
        forecast_sha256=checksum(out / "forecast.csv"),
    )
    (out / "freeze.json").write_text(json.dumps(freeze, indent=2) + "\n", encoding="utf-8")
    print(len(rows) // 2, "scenes. Archive before training:", out / "freeze.json")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--arrays", required=True, type=Path)
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--scale", type=float, default=1.0)
    a = p.parse_args()
    run(a.arrays, a.out, a.scale)


if __name__ == "__main__":
    main()
