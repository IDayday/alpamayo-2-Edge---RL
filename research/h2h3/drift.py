"""Estimate native FM command drift on identical, fixed parent observations.

One NPZ per matched pair of trained heads. Use the same ordered histories,
controller state, conditioning tokens and FM noise draws for all three heads.
Commands are the unscaled outputs corresponding to ctrl_residual in
research/reference/supervision.py, not residuals or denoising predictions.

The archive has one shared row and noise index. This program cannot verify that
the producer really used the same observations, controller and random streams.
It measures output drift, never a policy KL, an equivalence test or task success.
"""

import argparse
import csv
import hashlib
import json
import re
from pathlib import Path

import numpy as np

UNITS = np.array([0.8] + [0.085] * 5 + [0.15] * 5)
COEFF = np.array([0.25] + [0.1] * 5 + [0.05] * 5)
METRICS = ("paired_mse", "energy_v", "energy_u")


def _read(path):
    """Reject accidental object arrays, duplicate IDs and incompatible probe layouts."""
    with np.load(path, allow_pickle=False) as z:
        commands = z["commands"]
        if commands.ndim != 4 or commands.shape[0] != 3 or commands.shape[-1] != 11:
            raise ValueError("expected commands[3,N,K,11], parent then left and right")
        _, n, k, _ = commands.shape
        if not n or k < 2 or commands.dtype.kind != "f" or not np.isfinite(commands).all():
            raise ValueError("expected finite floating commands including padding, N>0, K>=2")

        def read(key, shape, kinds):
            a = z[key]
            if a.shape != shape or a.dtype.kind not in kinds:
                raise ValueError(f"invalid shape or type for {key}: expected {shape} and {kinds}")
            if kinds == "U" and any(not s or s.strip() != s for s in a.flat):
                raise ValueError(f"empty or untrimmed {key}")
            if kinds == "iu" and (a < 0).any():
                raise ValueError(f"negative {key}")
            return a

        scene = read("scene", (n,), "U")
        frame = read("frame", (n,), "iu")
        group = read("group", (n,), "U")
        if len(set(zip(scene, frame))) != n:
            raise ValueError("duplicate (scene, frame)")
        if set(group) - {"source", "keep", "control"}:
            raise ValueError("group must be source, keep or control")
        if len(set(zip(scene, group))) != len(set(scene)):
            raise ValueError("a scene must belong to exactly one group")

        mask = read("mask", (n, 5), "biuf")
        if (
            not np.isin(mask, (0, 1)).all()
            or not mask[:, 0].all()
            or (mask[:, 1:] > mask[:, :-1]).any()
        ):
            raise ValueError("mask must be a nonempty prefix of valid ticks per row")
        seed = read("noise_seed", (k,), "iu")
        arm = read("arm", (3,), "U")
        if len(set(seed)) != k or len(set(arm)) != 3:
            raise ValueError("noise seeds and arm names must each be distinct")
        heads = read("head_sha256", (3,), "U").tolist()
        probe = read("probe_sha256", (), "U").item()
        if not all(re.fullmatch("[0-9a-fA-F]{64}", s) for s in heads + [probe]):
            raise ValueError("invalid SHA-256 identifier")

        meta = dict(
            order_seed=read("order_seed", (), "iu").item(),
            noise_seed=seed.tolist(),
            arm=arm.tolist(),
            head_sha256=heads,
            probe_sha256=probe,
            units=UNITS.tolist(),
            coefficients=COEFF.tolist(),
            rows=n,
            scenes=len(set(scene)),
            draws=k,
        )
    return commands.astype(np.float64, copy=False), scene, group, mask, meta


def estimate(parent, child, mask):
    """Return three per-history effects using the weighted command RMS distance d.

    paired_mse = mean_k d(X_k,Y_k)^2 for paired native samples.
    energy_v = 2 mean d(X_i,Y_j) - mean d(X_i,X_j) - mean d(Y_i,Y_j).
    energy_u excludes i=j in ALL terms to respect paired sampling. With independent
    noise pairs across k it is unbiased for the population energy contrast, and
    can be negative. The V version compares empirical distributions and is
    nonnegative but sensitive to the number and coupling of draws.
    """
    k = parent.shape[1]
    active = np.column_stack((np.ones(len(mask)), mask, mask))
    weight = active * COEFF
    scale = np.sqrt(weight / weight.sum(axis=1, keepdims=True)) / UNITS
    x, y = parent * scale[:, None, :], child * scale[:, None, :]
    paired = np.linalg.norm(x - y, axis=-1)
    off = np.zeros(len(mask))
    # Sum both ordered cross terms per unordered pair. No N x K x K x 11 array.
    for i in range(1, k):

        def dist(a, b):
            return np.linalg.norm(a[:, i : i + 1] - b[:, :i], axis=-1).sum(axis=1)

        off += dist(x, y) + dist(y, x) - dist(x, x) - dist(y, y)
    u = 2 * off / (k * (k - 1))
    v = (k - 1) * u / k + 2 * paired.mean(axis=1) / k
    return dict(paired_mse=(paired**2).mean(axis=1), energy_v=np.maximum(0, v), energy_u=u)


def _write(path, records):
    with path.open("x", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(records[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(records)


def run(source, out):
    """Average draws within each history, histories within scene, then scenes equally."""
    commands, scene, group, mask, meta = _read(source)
    with source.open("rb") as stream:
        meta["input_sha256"] = hashlib.file_digest(stream, "sha256").hexdigest()
    names, first, inverse = np.unique(scene, return_index=True, return_inverse=True)
    groups = group[first]
    counts = np.bincount(inverse)
    sides = meta["arm"][1:]
    seed = meta["order_seed"]
    rows, summaries, balances = [], [], []
    for arm, child in zip(sides, commands[1:]):
        with np.errstate(over="raise", invalid="raise"):
            metrics = estimate(commands[0], child, mask)
        values = {k: np.bincount(inverse, weights=v) / counts for k, v in metrics.items()}
        for i, case in enumerate(names):
            rows.append(
                dict(
                    order_seed=seed,
                    arm=arm,
                    scene=case,
                    group=groups[i],
                    histories=counts[i],
                    **{k: v[i] for k, v in values.items()},
                )
            )
        for tag in ["all", *sorted(set(groups))]:
            take = np.ones(len(names), bool) if tag == "all" else groups == tag
            summary = dict(order_seed=seed, arm=arm, group=tag, scenes=take.sum())
            for key, v in values.items():
                a = v[take]
                summary[key + "_mean"] = a.mean()
                summary[key + "_median"] = np.median(a)
                summary[key + "_p90"] = np.quantile(a, 0.90)
            summaries.append(summary)

    # Descriptive balance only. A small mean gap does not ensure small casewise gaps.
    for left, right in zip(summaries[: len(summaries) // 2], summaries[len(summaries) // 2 :]):
        for key in METRICS:
            a, b = left[key + "_mean"], right[key + "_mean"]
            gap = abs(a - b)
            relative = "" if min(a, b) < 0 else 2 * gap / (a + b) if a + b else 0.0
            ap, bp = left[key + "_p90"], right[key + "_p90"]
            balances.append(
                dict(
                    order_seed=seed,
                    group=left["group"],
                    scenes=left["scenes"],
                    metric=key,
                    left=sides[0],
                    right=sides[1],
                    left_mean=a,
                    right_mean=b,
                    abs_gap=gap,
                    relative_gap=relative,
                    left_p90=ap,
                    right_p90=bp,
                    p90_relative_gap=""
                    if min(ap, bp) < 0
                    else 2 * abs(ap - bp) / (ap + bp)
                    if ap + bp
                    else 0.0,
                )
            )
    out.mkdir(parents=True, exist_ok=False)
    _write(out / "scenes.csv", rows)
    _write(out / "groups.csv", summaries)
    _write(out / "balance.csv", balances)
    (out / "metadata.json").write_text(
        json.dumps(meta, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True, help="one matched triplet NPZ")
    parser.add_argument("--out", type=Path, required=True, help="new output directory")
    args = parser.parse_args()
    try:
        run(args.input, args.out)
    except (ValueError, KeyError, OSError, FloatingPointError) as e:
        parser.error(str(e))
    print(f"Wrote command drift summaries to {args.out}")


if __name__ == "__main__":
    main()
