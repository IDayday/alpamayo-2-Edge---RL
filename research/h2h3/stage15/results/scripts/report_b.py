"""Recompute B using sealed arrays only. Call with input and fresh output directory."""

import argparse, csv, json
from pathlib import Path
import numpy as np
from research.h2h3 import drift, outcomes
from research.h2h3.stage15 import response
from research.h2h3.forecast import checksum


def write(p, rows):
    with p.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def read(p):
    return list(csv.DictReader(p.open()))


def effects(src):
    xs = []
    for b in [0, 1]:
        z = drift._read(src / f"bg{b}.npz")
        cmd, scene, _, mask, _ = z
        weight = drift.COEFF * np.column_stack([np.ones(len(mask)), mask, mask])
        scale = np.sqrt(weight / weight.sum(1, keepdims=True) / 2)
        v = ((cmd[2] - cmd[1]) / drift.UNITS).transpose(1, 0, 2) * scale
        xs.append(v.reshape(len(v), -1, 22))
    return xs + [xs[1] - xs[0]]


def frozen(p, end):
    with np.load(end / "bg0.npz") as z:
        sel = list(zip(z["scene"], z["frame"], strict=True))
        mask = z["mask"]
    with np.load(p) as u:
        lookup = dict(zip(zip(u["scene"], u["frame"]), u["direction"]))
        d = np.stack([lookup[t] for t in sel])
    weight = drift.COEFF * np.column_stack([np.ones(len(mask)), mask, mask])
    scale = np.sqrt(weight / weight.sum(1, keepdims=True) / 2)
    xs = [((d[:, :, k + 1] - d[:, :, k]) * scale).reshape(1, -1, 22) for k in (0, 2)]
    return xs + [xs[1] - xs[0]]


def stats(rows):
    out = []
    for method in dict.fromkeys(r["predictor"] for r in rows):
        for target in ["L", "J", "J-L"]:
            tab = [r for r in rows if r["predictor"] == method and r["target"] == target]
            r0 = tab[0]
            key = {k: r0[k] for k in ("panel", "K", "predictor", "target")}
            for metric in (
                "cos",
                "half_swap",
                "noise_split",
                "pred_norm",
                "actual_norm",
                "err_norm",
                "vs192",
            ):
                v = np.array([float(r[metric]) for r in tab])
                idx = np.isfinite(v)
                key[metric] = float(v[idx].mean()) if idx.any() else None
                if metric in ("cos", "half_swap", "vs192"):
                    key[metric + "_n"] = int(idx.sum())
                    gap, _ = outcomes.intervals(v[idx], np.array([r["drive"] for r in tab])[idx])
                    key[metric + "_lo"], key[metric + "_hi"] = gap
            out.append(key)
    return out


def run(folder, dest):
    seal = json.loads((folder / "SEALED.json").read_text())
    for key, v in seal["sha256"].items():
        assert checksum(folder / key) == v
    s = json.loads((folder / "schedule.json").read_text())
    end = folder / "3000"
    panel = s["panel"]
    K = s["k"]
    dest.mkdir(exist_ok=False, parents=True)
    drives = {v["case"]: v["drive"] for v in read(response.STAGE1 / "design/cases.csv")}
    truth = effects(end)
    results = []
    baseline = {}
    for b in [0, 1]:
        drift.run(end / f"bg{b}.npz", dest / f"bg{b}")
    for name in ["192", "384"] + [x for x in s["tags"] if x != "3000"]:
        lin = name in ["192", "384"]
        if lin:
            path = response.FROZEN if name == "192" else folder.parent / "response384.npz"
            pred = frozen(path, end)
        else:
            pred = effects(folder / name)
        response.run(
            dest / name,
            actual=end,
            frozen=path if lin else None,
            checkpoint=None if lin else folder / name,
        )
        tab = read(dest / name / "per_case.csv")
        for i, (target, p, v) in enumerate(zip(["L", "J", "J-L"], pred, truth)):
            x = p.mean(0)
            y = v.mean(0)
            h = K // 2
            cross = (
                response.cosine((p if lin else p[:h]).mean(0), v[h:].mean(0))
                + response.cosine((p if lin else p[h:]).mean(0), v[:h].mean(0))
            ) / 2
            same = response.cosine(x, y)
            if name == "192":
                baseline[target] = same
            split = response.split_score(v, response.splits(K))
            for j, r in enumerate(tab):
                c = r["case"]
                got = r[["fit0", "fit1", "fit_inter"][i]]
                assert np.isclose(float(got or "nan"), same[j], equal_nan=True)
                results.append(
                    dict(
                        panel=panel,
                        K=K,
                        predictor=name,
                        target=target,
                        case=c,
                        drive=drives[c],
                        cos=same[j],
                        half_swap=cross[j],
                        noise_split=split[j],
                        pred_norm=np.linalg.norm(x[j]),
                        actual_norm=np.linalg.norm(y[j]),
                        err_norm=np.linalg.norm(x[j] - y[j]),
                        vs192=same[j] - baseline[target][j],
                    )
                )
    write(dest / "cases.csv", results)
    write(dest / "summary.csv", stats(results))


if __name__ == "__main__":
    import sys

    run(Path(sys.argv[1]), Path(sys.argv[2]))
