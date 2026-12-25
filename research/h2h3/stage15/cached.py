"""Run B on existing paired probes, including the two synchronized calibration checkpoints."""

import argparse
import json
import tempfile
from pathlib import Path

import numpy as np

from ..design import write
from . import response
from .plan import ROOT, file_sha, verify


def calibration(folder):
    # match.npz omits source cases and uses [row, model, seed, command].
    # Compare against the control subset of each pilot run before transposing.
    base = ROOT / "drift"
    ident = json.loads((base / "pilot/identity.json").read_text(encoding="utf-8"))
    with np.load(base / "match.npz", allow_pickle=False) as f:
        x = dict(f)
    if not np.array_equal(x["noise"], ident["noise_digest"]):
        raise ValueError("Wrong FM noise")
    names = list(x["names"])
    for step in (1000, 2000, 3000):
        (folder / str(step)).mkdir()
    for bg in (0, 1):
        name = f"bg{bg}.npz"
        with np.load(base / "pilot" / name, allow_pickle=False) as f:
            z = dict(f)
        keep = z["group"] == "control"
        for key in ("scene", "frame", "mask", "text_sha256", "group"):
            z[key] = z[key][keep]
        z["commands"] = z["commands"][:, keep]
        for k, expected in dict(
            scene=z["scene"],
            frame=z["frame"],
            mask=z["mask"],
            text=z["text_sha256"],
            seed=z["noise_seed"],
        ).items():
            if not np.array_equal(x[k], expected):
                raise ValueError(f"Wrong {k} alignment")
        if x["head"][0] != z["head_sha256"][0] or not np.array_equal(
            x["cmd"][:, 0], z["commands"][0]
        ):
            raise ValueError("Mismatched parent")
        # These derived inputs refer to the aligned 64-row subset, not the 74-row pilot.
        z["probe_sha256"] = file_sha(base / "match.npz")
        np.savez(folder / "3000" / name, **z)
        for step in (1000, 2000):
            ix = [names.index("root")] + [names.index(f"{a}_{step}") for a in z["arm"][1:]]
            h = x["head"][ix]
            v = x["cmd"][:, ix].transpose(1, 0, 2, 3)
            np.savez(folder / str(step) / name, **(z | dict(head_sha256=h, commands=v)))


def run(out):
    verify()
    out.mkdir(parents=True, exist_ok=False)
    rows = []
    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)
        calibration(tmp)
        for split, actual, methods in [
            ("audit32", response.AUDIT, ["frozen"]),
            ("calibrate", tmp / "3000", ["frozen", "1000", "2000"]),
        ]:
            for method in methods:
                result = response.run(
                    out / f"{split}_{method}",
                    actual=actual,
                    checkpoint=None if method == "frozen" else tmp / method,
                )
                rows.append(
                    dict(split=split, method=method, cases=result["cases"], **result["mean"])
                )
    write(out / "baseline.csv", rows)
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    for row in run(parser.parse_args().out):
        print(
            row["split"],
            row["method"],
            "cosine L, J, interaction",
            *(round(row[k], 4) for k in ("fit0", "fit1", "fit_inter")),
        )
