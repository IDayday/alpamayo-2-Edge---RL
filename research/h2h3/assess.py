"""H3: compare a frozen forecast with BOTH complete paired panels on fixed keep cases."""

import argparse
import json
from pathlib import Path

import numpy as np

from .design import SENTINELS, digest, plans, probe_split, read, write
from .forecast import checksum
from .outcomes import intervals, panel


def ap(score, events):
    """Threshold AP with tied scores grouped. Return null for an absent class."""
    y = events.ravel()
    z = np.broadcast_to(score[:, None, None], events.shape).ravel()
    if not y.any() or y.all():
        return None
    _, idx = np.unique(-z, return_inverse=True)
    positives = np.bincount(idx, weights=y)
    precision = positives.cumsum() / np.bincount(idx).cumsum()
    return float(positives @ precision / positives.sum())


def skill(score, truth):
    # Each cell is case x paired order x repeat. Zero predictions get half credit.
    active = truth != 0
    sign = np.sign(score)[:, None, None]
    hit = (1 + sign * np.sign(truth)) / 2
    by_side = [float(hit[truth * s > 0].mean()) if (truth * s > 0).any() else None for s in (-1, 1)]
    return dict(
        conditional_accuracy=float(hit[active].mean()) if active.any() else None,
        balanced_accuracy=None if None in by_side else sum(by_side) / 2,
        accuracy_on_A_only=by_side[0],
        accuracy_on_B_only=by_side[1],
        per_100=float(100 * (hit * active).mean()),
    )


def report(left, right, parent, rows, drives):
    # Outcomes in panel() are 0/100. Compare retention only where parent passed.
    y = (right[..., 1] - left[..., 1]) / 100 * (parent[..., 1] / 100)
    acts = y != 0
    sign = {
        k: np.asarray([float(row[k]) for row in rows])
        for k in ("signed", "magnitude", "equal_radius")
    }
    if not all(np.isfinite(v).all() for v in sign.values()):
        raise ValueError("nonfinite forecast")
    sign.update(always_B=np.ones(len(y)), always_A=-np.ones(len(y)))
    regress = {}
    fragility = -np.asarray([float(r["parent_margin"]) for r in rows])
    for label, arm in (("A", left), ("B", right)):
        events = (arm[..., 1] == 0) & (parent[..., 1] > 0)
        regress[label] = dict(
            prevalence=float(events.mean()),
            AP=dict(
                signed_margin=ap(-np.asarray([float(r[label + "_margin"]) for r in rows]), events),
                magnitude=ap(np.asarray([float(r[label + "_rms"]) for r in rows]), events),
                parent_fragility=ap(fragility, events),
            ),
        )
    gain = 50 * (np.sign(sign["signed"]) - np.sign(sign["magnitude"])) * y.mean(axis=(1, 2))
    lohi, _ = intervals(gain, drives)
    n_drive = len(set(np.asarray(drives)[acts.any(axis=(1, 2))]))
    nA = int((y < 0).any(axis=(1, 2)).sum())
    nB = int((y > 0).any(axis=(1, 2)).sum())
    # One global assignment, not a different policy per evaluation case. Ties keep A.
    selected = "B" if sign["signed"].mean() > 0 else "A"
    return dict(
        cases=len(y),
        global_choice=selected,
        selected_regression=regress[selected]["prevalence"],
        A_only_cases=nA,
        B_only_cases=nB,
        direction_event_screen=n_drive >= 10 and min(nA, nB) >= 5,
        both_kept=int(((parent[..., 1] > 0) & (left[..., 1] > 0) & (right[..., 1] > 0)).sum()),
        both_lost=int(((parent[..., 1] > 0) & (left[..., 1] == 0) & (right[..., 1] == 0)).sum()),
        regression=regress,
        A_only=int((y < 0).sum()),
        B_only=int((y > 0).sum()),
        discordant_cases=int(acts.any(axis=(1, 2)).sum()),
        discordant_drives=n_drive,
        skill={k: skill(v, y) for k, v in sign.items()},
        signed_minus_magnitude_per_100=float(gain.mean()),
        ci95_drive=lohi,
        disagreement_prevalence=float(acts.mean()),
        disagreement_AP=dict(
            signed=ap(abs(sign["signed"]), acts),
            magnitude=ap(abs(sign["magnitude"]), acts),
            parent_fragility=ap(-np.asarray([float(r["parent_margin"]) for r in rows]), acts),
        ),
    )


def run(pred, bg0, bg1, out):
    lock = json.loads((pred / "freeze.json").read_text())
    if checksum(pred / "forecast.csv") != lock["forecast_sha256"] or lock["assignments"] != {
        k: digest(v) for k, v in plans().items()
    }:
        raise ValueError("forecast or assignments changed")
    scores = read(pred / "forecast.csv")
    idx = {(r["case"], r["background"]): r for r in scores}
    if len(idx) != len(scores):
        raise ValueError("duplicate forecast")
    first, second = panel(bg0), panel(bg1)
    if first[:4] != second[:4] or not np.array_equal(first[4], second[4]):
        raise ValueError("parent, roster, orders or repeats differ")
    cases, labels, orders, repeats = first[:4]
    keep = [i for i, c in enumerate(cases) if labels[c][1] == "keep"]
    views = [("all_keep", keep), ("without_four", [i for i in keep if cases[i] not in SENTINELS])]
    if len(cases) == 280 and len(keep) == 218:
        split = probe_split([dict(case=c, drive=labels[c][0], group=labels[c][1]) for c in cases])
        audit = {r["case"] for r in split if r["split"].startswith("audit")}
        views.append(("outside_calibration_drives", [i for i in keep if cases[i] in audit]))
    result = dict(
        orders=orders,
        repeats=repeats,
        forecast_sha256=lock["forecast_sha256"],
        bg0_sha256=checksum(bg0),
        bg1_sha256=checksum(bg1),
    )
    contrasts = []
    for bg, data in enumerate([first, second]):
        p, a, b = data[4:]
        current = {}
        for name, ix in views:
            if not ix:
                continue
            rows = [idx[cases[i], str(bg)] for i in ix]
            current[name] = report(a[ix], b[ix], p[ix], rows, [labels[cases[i]][0] for i in ix])
        result["bg" + str(bg)] = current
        contrasts.append(
            ((b[keep, ..., 1] - a[keep, ..., 1]) * (p[keep, ..., 1] / 100)).mean((1, 2))
        )
    per_case = []
    for j, i in enumerate(keep):
        x, y = [float(idx[cases[i], str(bg)]["signed"]) for bg in (0, 1)]
        u, v = contrasts[0][j], contrasts[1][j]
        per_case.append(
            dict(
                case=cases[i],
                drive=labels[cases[i]][0],
                predicted_bg0=x,
                predicted_bg1=y,
                observed_pp_bg0=u,
                observed_pp_bg1=v,
                predicted_interaction=y - x,
                observed_interaction_pp=v - u,
            )
        )
    # A predicted change of direction and a measured change of direction are distinct.
    # This is a group-level interaction, not a causal attribution to an individual branch.
    true_effect = np.array([r["observed_interaction_pp"] for r in per_case])
    expected = np.array([r["predicted_interaction"] for r in per_case])
    result["interaction"] = dict(
        avg_pp=float(true_effect.mean()),
        ci95_drive=intervals(true_effect, [labels[cases[i]][0] for i in keep])[0],
        nonzero_cases=int(np.count_nonzero(true_effect)),
        sign_accuracy=(
            float((1 + np.sign(true_effect) * np.sign(expected))[true_effect != 0].mean() / 2)
            if true_effect.any()
            else None
        ),
        observed_strict_reversals=int((contrasts[0] * contrasts[1] < 0).sum()),
    )
    out.mkdir(parents=True, exist_ok=False)
    write(out / "interactions.csv", per_case)
    (out / "scores.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print("See", out / "scores.json", "and", out / "interactions.csv")
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("pred", "bg0", "bg1", "out"):
        p.add_argument("--" + name, type=Path, required=True)
    a = p.parse_args()
    run(a.pred, a.bg0, a.bg1, a.out)


if __name__ == "__main__":
    main()
