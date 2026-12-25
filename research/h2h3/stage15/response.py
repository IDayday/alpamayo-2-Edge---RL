"""Stage 1.5 B. Compare predicted and endpoint B−A command vectors on fixed histories.

Inputs are normalized exactly once. Split halves share measurements and are not
independent training replications. No closed-loop labels are used. A checkpoint
comparison uses matched FM noise, so it is not a test of unseen-noise transfer.
"""

import argparse
import itertools
import json
import math
import re
from pathlib import Path

import numpy as np

from research.h2h3 import design, drift
from research.h2h3.forecast import checksum

STAGE1 = Path(__file__).resolve().parents[1] / "stage1"
AUDIT = STAGE1 / "drift/audit"
FROZEN = STAGE1 / "frozen_predictions/signed_controls.npz"


def splits(k):
    """One ordering per partition, deterministic subset for large even K."""
    if k < 4 or k % 2:
        raise ValueError("need an even number of paired noise draws >= 4")
    if math.comb(k - 1, k // 2 - 1) <= 64:
        left = [(0, *p) for p in itertools.combinations(range(1, k), k // 2 - 1)]
    else:
        rng = np.random.default_rng(241223)
        chosen = set()
        while len(chosen) < 64:
            chosen.add((0, *sorted((1 + rng.choice(k - 1, k // 2 - 1, replace=False)).tolist())))
        left = sorted(chosen)
    return [(list(a), sorted(set(range(k)) - set(a))) for a in left]


def cosine(x, y):
    den = np.linalg.norm(x, axis=-1) * np.linalg.norm(y, axis=-1)
    return np.divide(
        (x * y).sum(-1), den, out=np.full_like(den, np.nan, dtype=float), where=den > 0
    )


def split_score(values, partitions):
    scores = np.stack([cosine(values[i].mean(0), values[j].mean(0)) for i, j in partitions])
    return scores.mean(0)  # undefined if any half has zero norm


def run(out, actual=AUDIT, checkpoint=None, frozen=None):
    if checkpoint is not None and frozen is not None:
        raise ValueError("choose one prediction source")
    reference = {}
    inputs = {}

    def read_pair(folder, tag):
        effects = []
        for bg in (0, 1):
            path = folder / f"bg{bg}.npz"
            cmd, scene, group, mask, meta = drift._read(path)
            if (
                meta["arm"] != ["root", f"G{bg}0", f"G{bg}1"]
                or meta["head_sha256"][0] != design.BANK["parent_sha256"]
            ):
                raise ValueError(f"unexpected arm order or root identity: {path}")
            with np.load(path, allow_pickle=False) as z:
                text = z["text_sha256"]
                if (
                    text.shape != scene.shape
                    or text.dtype.kind != "U"
                    or any(not re.fullmatch("[0-9a-fA-F]{64}", s) for s in text)
                ):
                    raise ValueError("invalid text hashes")
                for key, value in dict(
                    scene=scene,
                    frame=z["frame"],
                    group=group,
                    mask=mask,
                    noise_seed=z["noise_seed"],
                    order_seed=z["order_seed"],
                    probe_sha256=z["probe_sha256"],
                    text_sha256=text,
                    parent=cmd[0],
                ).items():
                    if not np.array_equal(reference.setdefault(key, value), value):
                        raise ValueError(f"unaligned {key}: {path}")
            inputs[f"{tag}_bg{bg}"] = dict(sha256=checksum(path), heads=meta["head_sha256"])
            effects.append((cmd[2] - cmd[1]) / drift.UNITS)
        return effects

    observed = read_pair(actual, "actual")
    ix = np.flatnonzero(reference["group"] != "source")
    ix = ix[np.lexsort((reference["frame"][ix], reference["scene"][ix]))]
    scenes, counts = np.unique(reference["scene"][ix], return_counts=True)
    if not len(scenes) or not np.all(counts == 2):
        raise ValueError("need two histories per non-source case")
    mask = reference["mask"][ix]
    weights = drift.COEFF * np.column_stack([np.ones(len(ix)), mask, mask])
    scale = np.sqrt(weights / weights.sum(1, keepdims=True) / 2)
    k = len(reference["noise_seed"])
    partitions = splits(k)

    def scaled(v):
        return (v[ix].transpose(1, 0, 2) * scale).reshape(k, len(scenes), -1)

    m0, m1 = map(scaled, observed)
    t0, t1 = m0.mean(0), m1.mean(0)
    if checkpoint is not None:
        p0, p1 = [scaled(v).mean(0) for v in read_pair(checkpoint, "checkpoint")]
    else:
        path = frozen or FROZEN
        with np.load(path, allow_pickle=False) as z:
            keys = list(zip(z["scene"], z["frame"], strict=True))
            d = z["direction"]
            if (
                d.shape != (len(keys), 11, 4)
                or not np.isfinite(d).all()
                or len(set(keys)) != len(keys)
            ):
                raise ValueError("invalid frozen direction table")
            lookup = dict(zip(keys, d))
            # Frozen column order G00 G01 G10 G11. Already in command units.
            v = np.stack([lookup[reference["scene"][i], reference["frame"][i]] for i in ix])
        inputs["frozen"] = checksum(path)
        p0, p1 = [((v[:, :, i + 1] - v[:, :, i]) * scale).reshape(len(scenes), -1) for i in (0, 2)]
    metrics = dict(
        pred_cross=cosine(p0, p1),
        meas_cross=cosine(t0, t1),
        fit0=cosine(p0, t0),
        fit1=cosine(p1, t1),
        fit_common=cosine(p0 + p1, t0 + t1),
        fit_inter=cosine(p1 - p0, t1 - t0),
        split0=split_score(m0, partitions),
        split1=split_score(m1, partitions),
        split2=split_score(m1 - m0, partitions),
    )
    rows = [
        dict(
            case=str(c),
            **{key: float(x[i]) if np.isfinite(x[i]) else None for key, x in metrics.items()},
        )
        for i, c in enumerate(scenes)
    ]
    summary = dict(
        cases=len(scenes),
        order_seed=int(reference["order_seed"]),
        noise_seed=reference["noise_seed"].tolist(),
        partitions=len(partitions),
        inputs=inputs,
        undefined="Zero-norm comparisons omitted from means.",
        valid={key: int(np.isfinite(x).sum()) for key, x in metrics.items()},
        mean={
            key: float(x[np.isfinite(x)].mean()) if np.isfinite(x).any() else None
            for key, x in metrics.items()
        },
    )
    out.mkdir(parents=True, exist_ok=False)
    design.write(out / "per_case.csv", rows)
    (out / "summary.json").write_text(
        json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--actual", type=Path, default=AUDIT, help="directory with endpoint bg0.npz and bg1.npz"
    )
    pred = parser.add_mutually_exclusive_group()
    pred.add_argument(
        "--checkpoint", type=Path, help="directory with aligned predictor bg0.npz and bg1.npz"
    )
    pred.add_argument(
        "--frozen", type=Path, help="normalized signed_controls.npz (default Stage 1)"
    )
    parser.add_argument("--out", type=Path, required=True)
    print(json.dumps(run(**vars(parser.parse_args()))["mean"], indent=2))
