"""Replay the stage 1 tables from small anonymous inputs. Never submit GPU work."""

import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
from research.h2h3 import assemble, assess, design, drift, outcomes

ROOT = Path(__file__).resolve().parent
ARMS = ("root", "G00", "G01", "G10", "G11")
SEED = "1222240"


def read(p):
    with p.open(encoding="utf8") as f:
        return list(csv.DictReader(f))


def dump(p, obj):
    p.write_text(
        json.dumps(obj, indent=2, allow_nan=False, ensure_ascii=False) + "\n", encoding="utf8"
    )


def sha(p):
    with p.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def fixed_checks():
    folder = ROOT / "frozen_predictions"
    from research.h2h3.stage1.scripts.check_frozen import verify

    verify(folder)
    manifest = folder / "server_manifest.sha256"
    if sha(manifest) != "dbbcfd51091d8932bd70edef0c40380c57d84512cd5ab37fafe76ca04e7da936":
        raise ValueError("unexpected server manifest digest")
    for line in manifest.read_text().splitlines():
        digest, name = line.split("  ", 1)
        if name.startswith(("implementation/", "protocol_code/")):
            continue
        path = ROOT / name if name.startswith("design/") else folder / name
        if sha(path) != digest:
            raise ValueError(name)
    lock = json.loads((ROOT / "drift/lock.json").read_text())
    for name, digest in lock["items"].items():
        if sha(ROOT / name) != digest:
            raise ValueError(name)
    for a, z in design.plans().items():
        if z != json.loads((ROOT / "design" / f"{a}.json").read_text())["case_candidate"]:
            raise ValueError(a)


def stable(out):
    rows = []
    measures = []
    directions = []
    controls = []
    for phase in ("pilot", "audit", "diag"):
        for bg in (0, 1):
            folder = ROOT / "drift" / phase
            path = folder / f"bg{bg}.npz"
            drift.run(path, out / phase / f"bg{bg}")
            cmd, scene, group, mask, meta = drift._read(path)
            frames = np.load(path, allow_pickle=False)["frame"]
            for arm, x in zip(meta["arm"][1:], cmd[1:]):
                delta = (x - cmd[0]) / drift.UNITS
                for c, f, v in zip(scene, frames, delta.mean(1)):
                    directions.append(
                        dict(
                            phase=phase,
                            case=c,
                            frame=f,
                            arm=arm,
                            **{"delta_" + str(i): z for i, z in enumerate(v)},
                        )
                    )
            for label, ix in [
                ("full", [0, 1, 2, 3]),
                ("first", [0, 1]),
                ("last", [2, 3]),
                ("odd", [0, 2]),
                ("even", [1, 3]),
            ]:
                for arm, x in zip(meta["arm"][1:], cmd[1:]):
                    m = drift.estimate(cmd[0, :, ix, :].transpose(1, 0, 2), x[:, ix, :], mask)
                    for tag in sorted(set(group)):
                        cases = sorted(set(scene[group == tag]))
                        for k, v in m.items():
                            values = [v[scene == c].mean() for c in cases]
                            rows.append(
                                dict(
                                    phase=phase,
                                    draws=label,
                                    arm=arm,
                                    subset=tag,
                                    metric=k,
                                    n=len(cases),
                                    mean=np.mean(values),
                                    median=np.median(values),
                                    p90=np.quantile(values, 0.9),
                                )
                            )
    design.write(out / "noise_splits.csv", rows)
    design.write(out / "directions.csv", directions)
    # Use one row per original success. The targeted add-on includes two duplicates of calibration cases.
    by = {}
    for phase in ("pilot", "audit", "diag"):
        for bg in (0, 1):
            for r in read(out / phase / f"bg{bg}/scenes.csv"):
                if r["group"] != "source":
                    by.setdefault((r["arm"], r["scene"]), r)
    for arm in ARMS[1:]:
        for subset, drop in [
            ("all_observed", ()),
            ("without_c019", ("c019",)),
            ("without_four", design.SENTINELS),
        ]:
            data = [r for (a, c), r in by.items() if a == arm and c not in drop]
            for metric in drift.METRICS:
                v = np.array([float(r[metric]) for r in data])
                measures.append(
                    dict(
                        arm=arm,
                        subset=subset,
                        n=len(data),
                        metric=metric,
                        mean=v.mean(),
                        median=np.median(v),
                        p90=np.quantile(v, 0.90),
                    )
                )
    design.write(out / "observed_keep.csv", measures)
    for phase in ("pilot", "audit"):
        for bg in (0, 1):
            for r in read(out / phase / f"bg{bg}/balance.csv"):
                if r["group"] not in ("control", "keep") or r["metric"] == "energy_u":
                    continue
                g = max(float(r["relative_gap"]), float(r["p90_relative_gap"]))
                controls.append(
                    dict(
                        phase=phase,
                        background=bg,
                        **r,
                        pass5=int(g <= 0.05),
                        pass10=int(g <= 0.10),
                        pass20=int(g <= 0.2),
                    )
                )
    design.write(out / "drift_tolerance.csv", controls)


def grid(out):
    selection = {}
    grid = []
    for phase, extra in [("pilot", "match"), ("audit", "auditmatch")]:
        z = np.load(ROOT / f"drift/{extra}.npz")
        stats = {}

        def measure(a, b, mask):
            scores = drift.estimate(a, b, mask)
            return np.array(
                [
                    [v.reshape(-1, 2).mean(1).mean(), np.quantile(v.reshape(-1, 2).mean(1), 0.9)]
                    for k, v in scores.items()
                    if k != "energy_u"
                ]
            ).flatten()

        for bg in (0, 1):
            p = np.load(ROOT / f"drift/{phase}/bg{bg}.npz")
            ids = p["group"] != "source"
            for col in ("scene", "frame", "mask"):
                np.testing.assert_array_equal(p[col][ids], z[col])
            np.testing.assert_array_equal(p["text_sha256"][ids], z["text"])
            np.testing.assert_array_equal(p["noise_seed"], z["seed"])
            np.testing.assert_array_equal(p["commands"][0, ids], z["cmd"][:, 0])
            for name, x in zip(p["arm"][1:], p["commands"][1:]):
                stats[name] = measure(p["commands"][0, ids], x[ids], z["mask"])
        for i, name in enumerate(z["names"][1:], 1):
            stats[name] = measure(z["cmd"][:, 0], z["cmd"][:, i], z["mask"])
        for bg, (a, b) in enumerate((("G00", "G01"), ("G10", "G11"))):
            pairs = (
                [(x, y) for x in stats if x.startswith(a) for y in stats if y.startswith(b)]
                if phase == "pilot"
                else [selection[bg]]
            )
            candidates = []
            for x, y in pairs:
                u, v = stats[x], stats[y]
                g = 2 * abs(u - v) / np.maximum(1e-30, u + v)
                entry = dict(
                    phase=phase,
                    bg=bg,
                    A=x,
                    B=y,
                    smaller=min(u[0], v[0]),
                    max_gap=g.max(),
                    mse_mean=g[0],
                    mse_p90=g[1],
                    v_mean=g[2],
                    v_p90=g[3],
                    passed=int(g.max() <= 0.1),
                )
                candidates.append(entry)
                grid.append(entry)
            ok = [r for r in candidates if r["passed"]]
            best = min(
                ok or candidates,
                key=lambda r: (-r["smaller"] if ok else r["max_gap"], r["A"], r["B"]),
            )
            selection[bg] = best["A"], best["B"]
            recorded = json.loads((ROOT / f"drift/{phase}/matched.json").read_text())[str(bg)]
            assert selection[bg] == (recorded["A"], recorded["B"])
            np.testing.assert_allclose(recorded["max_gap"], best["max_gap"])
    design.write(out / "checkpoint_grid.csv", grid)


def pair_data(out):
    fresh = ROOT / "scores/fresh.csv"
    reps = read(ROOT / "scores/repeats.csv")
    assemble.assemble(out / "panels", fresh, [int(SEED)])
    for i in (0, 1):
        outcomes.run(out / f"panels/bg{i}.csv", out / f"endpoint{i}")
    assess.run(
        ROOT / "frozen_predictions", out / "panels/bg0.csv", out / "panels/bg1.csv", out / "h3"
    )
    src = read(ROOT / "design/cases.csv")
    labels = {r["case"]: r for r in src}
    base = read(ROOT.parent.parent / "results/navsafe.csv")
    historical = {(r["run"], r["case"]): r for r in base}
    data = {
        (a, c): historical[b, c]
        for a, b in [("root", "root"), ("G00", "local"), ("G11", "joint")]
        for c in labels
    }
    data.update({(r["plan"], r["case"]): r for r in read(fresh)})
    repeated = {(r["plan"], r["case"]): r for r in reps}
    repeat = json.loads((ROOT / "frozen_predictions/schedule.json").read_text())["repeat"]
    assert len(repeated) == len(reps) == 205 and len(data) == 1400
    weights = {r["plan"]: r["head_sha256"] for r in read(ROOT / "training/training.csv")}
    weights["root"] = design.BANK["parent_sha256"]
    for r in reps + read(fresh):
        assert weights[r["plan"]] == r["head_sha256"]
    ret = []
    wide = []
    for c, s in sorted(labels.items()):
        r = {k: s[k] for k in ["case", "drive", "group", "sentinel"]}
        for a in ARMS:
            v = data[a, c]
            r.update({a + "_" + k: v[k] for k in ["ds", "success", "termination", "contacts"]})
            r[a + "_strict"] = int(design.strict(v))
        wide.append(r)
    design.write(out / "paired.csv", wide)
    design.write(out / "sources.csv", [r for r in wide if r["group"] == "source"])
    design.write(
        out / "cases_of_interest.csv",
        [r for r in wide if r["case"] in (*design.SENTINELS, "c019", "c028", "c146", "c253")],
    )
    groups = {
        "all": list(labels),
        "source": [r["case"] for r in src if r["group"] == "source"],
        "keep": [r["case"] for r in src if r["group"] == "keep"],
    }
    groups["without_four"] = [c for c in groups["keep"] if c not in design.SENTINELS]
    groups["repeat_keep"] = [c for c in groups["keep"] if c in repeat]
    for a in ARMS:
        for tag, ids in groups.items():
            x = [data[a, c] for c in ids]
            ret.append(
                dict(
                    plan=a,
                    scope=tag,
                    n=len(ids),
                    ds=np.mean([float(r["ds"]) for r in x]),
                    success=sum(int(r["success"]) for r in x),
                    strict=sum(map(design.strict, x)),
                    contacts=sum(int(r["contacts"]) for r in x),
                    lost=sum(
                        design.strict(data["root", c]) and not design.strict(data[a, c])
                        for c in ids
                    ),
                    gained=sum(
                        not design.strict(data["root", c]) and design.strict(data[a, c])
                        for c in ids
                    ),
                )
            )
    design.write(out / "totals.csv", ret)
    variation = []
    list_flips = []

    def add(name, left, right, ids, scope):
        u = np.array([design.strict(r) for r in left])
        v = np.array([design.strict(r) for r in right])
        x = np.array([float(r["ds"]) for r in left])
        y = np.array([float(r["ds"]) for r in right])
        variation.append(
            dict(
                contrast=name,
                scope=scope,
                n=len(ids),
                discordant=int((u != v).sum()),
                A_only=int((u & ~v).sum()),
                B_only=int((~u & v).sum()),
                mean_abs_ds=np.mean(abs(y - x)),
                official_flips=sum(a["success"] != b["success"] for a, b in zip(left, right)),
            )
        )
        for c, j, k in zip(ids, u, v):
            if j != k:
                list_flips.append(dict(contrast=name, scope=scope, case=c, A=int(j), B=int(k)))

    for a in ARMS:
        for name, ids in [("repeat41", repeat), ("repeat_keep", groups["repeat_keep"])]:
            add(a + " rerun", [data[a, c] for c in ids], [repeated[a, c] for c in ids], ids, name)
    for name, ids in groups.items():
        add(
            "root to rootR",
            [historical["root", c] for c in ids],
            [historical["rootR", c] for c in ids],
            ids,
            name,
        )
        for b in ("local", "joint"):
            for i, j in [("", "2"), ("", "3"), ("2", "3")]:
                add(
                    b + i + " to " + b + j,
                    [historical[b + i, c] for c in ids],
                    [historical[b + j, c] for c in ids],
                    ids,
                    name,
                )
        for a, b in [("G00", "G01"), ("G10", "G11")]:
            add(a + " to " + b, [data[a, c] for c in ids], [data[b, c] for c in ids], ids, name)
    design.write(out / "variation.csv", variation)
    design.write(out / "flips.csv", list_flips)
    for i, pair in enumerate([("G00", "G01"), ("G10", "G11")]):
        rows = [r for r in read(out / f"panels/bg{i}.csv") if r["case"] in repeat]
        for c in repeat:
            for a, n in zip(("parent", "A", "B"), ("root", *pair)):
                q = repeated[n, c]
                rows.append(
                    dict(
                        case=c,
                        drive=labels[c]["drive"],
                        group=labels[c]["group"],
                        arm=a,
                        eval_repeat=1,
                        **{
                            k: q[k]
                            for k in ("train_seed", "success", "termination", "contacts", "ds")
                        },
                    )
                )
        design.write(out / f"repeat_panel{i}.csv", rows)
        outcomes.run(out / f"repeat_panel{i}.csv", out / f"repeat{i}")
    effects = []
    risk = []
    accept = []
    for bg, (a, b) in enumerate([("G00", "G01"), ("G10", "G11")]):
        o = json.loads((out / f"endpoint{bg}/summary.json").read_text())
        for pp in [2.5, 5, 10]:
            for ds in [1, 2, 3]:
                s = o["groups"]["source"]
                ok = o["source_screen"]["both_reach_floor"]
                passed = ok and all(
                    max(map(abs, s[k]["ci90_drive"])) < v for k, v in [("strict", pp), ("ds", ds)]
                )
                accept.append(dict(bg=bg, pp=pp, ds=ds, rate=0.8, passed=int(passed)))
        for name in ("keep", "without_four", "repeat_keep"):
            ids = groups[name]
            u = np.array([design.strict(data[a, c]) for c in ids])
            v = np.array([design.strict(data[b, c]) for c in ids])
            d = 100 * (u.astype(int) - v.astype(int))
            lohi = outcomes.intervals(d, [labels[c]["drive"] for c in ids])[0]
            effects.append(
                dict(
                    bg=bg,
                    subset=name,
                    n=len(ids),
                    A_lost=int((~u).sum()),
                    B_lost=int((~v).sum()),
                    different=int((u != v).sum()),
                    delta_pp=d.mean(),
                    lower=lohi[0],
                    upper=lohi[1],
                )
            )
        for r in read(ROOT / "frozen_predictions/forecast.csv"):
            if int(r["background"]) != bg:
                continue
            c = r["case"]
            u, v = [design.strict(data[x, c]) for x in (a, b)]
            risk.append(
                dict(
                    **r,
                    drive=labels[c]["drive"],
                    A_lost=int(not u),
                    B_lost=int(not v),
                    observed=int(v) - int(u),
                )
            )
    design.write(out / "effects.csv", effects)
    design.write(out / "source_sensitivity.csv", accept)
    design.write(out / "forecast_truth.csv", risk)
    diagnosis = []
    for r in read(ROOT / "diagnostics/mechanism.csv"):
        c = r["case"]
        bg = r["background"]
        y = next(int(v["observed"]) for v in risk if v["case"] == c and v["background"] == bg)
        diagnosis.append(dict(**r, observed=y))
    design.write(out / "action_vs_outcome.csv", diagnosis)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--drift-only", action="store_true")
    args = parser.parse_args()
    fixed_checks()
    args.out.mkdir(parents=True, exist_ok=False)
    stable(args.out)
    grid(args.out)
    from research.h2h3.stage1.scripts.tables_h import describe_drift, closed

    describe_drift(args.out)
    if not args.drift_only:
        pair_data(args.out)
        closed(args.out)


if __name__ == "__main__":
    main()
