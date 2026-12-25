"""Verify all forecast columns using only published sufficient statistics."""

from pathlib import Path
import csv
import numpy as np


def verify(folder: Path):
    def rows(name):
        with (folder / name).open() as f:
            return list(csv.DictReader(f))

    w = rows("windows.csv")
    cases = np.array([r["case"] for r in w])
    base = np.array([float(r["base"]) for r in w])
    data = np.load(folder / "signed_controls.npz", allow_pickle=False)
    scene = data["scene"]
    delta = data["direction"]
    change = data["signed_change"]
    assert delta.shape == (872, 11, 4) and change.shape == (len(w), 4)
    # All 872 A-bank command windows have 5 valid ticks. The speed has weight 1/4.
    weights = np.array([0.25] + [0.1] * 5 + [0.05] * 5)
    sq = (delta**2 * weights[None, :, None]).sum(1)
    found = set()
    for r in rows("forecast.csv"):
        c = r["case"]
        b = int(r["background"])
        assert (c, b) not in found and b in (0, 1)
        assert (scene == c).sum() == 4
        found.add((c, b))
        ix = slice(2 * b, 2 * b + 2)
        rms = np.sqrt(sq[scene == c, ix].mean(0))
        m = base[cases == c, None]
        d = change[cases == c, ix]
        margin = (m + d).min(0)
        rebalanced = (m + d * rms.min() / rms).min(0) if rms.min() > 1e-10 else np.zeros(2)
        vals = dict(
            parent_margin=m.min(),
            A_margin=margin[0],
            B_margin=margin[1],
            A_rms=rms[0],
            B_rms=rms[1],
            signed=margin[1] - margin[0],
            magnitude=rms[0] - rms[1],
            equal_radius=rebalanced[1] - rebalanced[0],
        )
        np.testing.assert_allclose(
            [float(r[k]) for k in vals], list(vals.values()), rtol=1e-10, atol=1e-13
        )
    assert len(found) == 436
