"""Check 112 new native evaluations. Keep the known selection run out of the repeat rate."""

import argparse
import csv
import math
import re
from pathlib import Path

from ..design import NAMES, SOURCE, strict, write
from .plan import EVENTS, PAIRS, RESULTS, dump, file_sha, inputs


def analyze(source, out):
    jobs, panel = inputs()
    expected = {r["job"]: r for r in jobs}
    keys = list(jobs[0]) + list(RESULTS)
    seen = set()
    obs = {}
    with source.open(encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        header = reader.fieldnames or []
        if len(set(header)) != len(header) or set(keys) - set(header):
            raise ValueError("Expected unique headers including those of a_template.csv")
        for r in reader:
            if None in r or any(not r[k] or r[k].strip() != r[k] for k in keys):
                raise ValueError(f"Malformed record at line {reader.line_num}")
            job = r["job"]
            if job not in expected or any(r[k] != v for k, v in expected[job].items()):
                raise ValueError(f"Unknown or mismatched job {job}")
            if r["run_id"] in seen or job in obs:
                raise ValueError(f"Duplicate execution or job {job}")
            if (
                r["fallback"] != "0"
                or r["success"] not in ("0", "1")
                or int(r["contacts"]) < 0
                or not 0 <= float(r["ds"]) <= 100
                or not math.isfinite(float(r["ds"]))
                or any(
                    not re.fullmatch("[0-9a-f]{64}", r[k])
                    for k in ("episode_sha", "trajectory_sha")
                )
            ):
                raise ValueError(f"Invalid metrics, fallback or missing digests {job}")
            seen.add(r["run_id"])
            obs[job] = int(strict(r))
    if set(obs) != set(expected):
        raise ValueError(f"Need all {len(jobs)} jobs, missing {len(expected) - len(obs)}")
    by_head = []
    contrasts = []
    for c in sorted(set(SOURCE) | set(EVENTS)):
        orig = panel[c]
        y = {
            a: [int(orig[a + "_strict"]), obs["r1-" + c + "-" + a], obs["r2-" + c + "-" + a]]
            for a in NAMES
        }
        for arm, vals in y.items():
            first, r1, r2 = vals
            by_head.append(
                dict(
                    case=c,
                    group=orig["group"],
                    drive=orig["drive"],
                    plan=arm,
                    initial=first,
                    rep1=r1,
                    rep2=r2,
                    repeat_disagreement=int(r1 != r2),
                    new_passes=r1 + r2,
                )
            )
        for bg, (a, b) in enumerate(PAIRS):
            base, first, second = [v - u for u, v in zip(y[a], y[b])]
            contrasts.append(
                dict(
                    case=c,
                    group=orig["group"],
                    drive=orig["drive"],
                    background=bg,
                    initial=base,
                    rep1=first,
                    rep2=second,
                    retained_direction=int(base == first == second) if base else "",
                )
            )
    summary = dict(
        input_sha256=file_sha(source),
        n=len(obs),
        sign="strict B minus A",
        scope="Exploratory, two new runs only. The initial run selected the cases.",
        groups={},
    )
    for g in ("source", "keep"):
        sub = [r for r in by_head if r["group"] == g]
        summary["groups"][g] = dict(
            head_case_pairs=len(sub),
            repeat_disagreements=sum(r["repeat_disagreement"] for r in sub),
            passes={a: sum(r["new_passes"] for r in sub if r["plan"] == a) for a in NAMES},
            per_plan_denominator=len(sub) * 2 // len(NAMES),
        )
    for bg in (0, 1):
        s = [
            r for r in contrasts if r["background"] == bg and r["group"] == "keep" and r["initial"]
        ]
        summary[f"bg{bg}"] = dict(
            initial_discordant=len(s),
            both_new_same_as_initial=sum(r["retained_direction"] for r in s),
        )
    summary["c239_reversal_in_original_direction_both_times"] = all(
        r["retained_direction"] == 1 for r in contrasts if r["case"] == "c239"
    )
    out.mkdir(exist_ok=False, parents=True)
    write(out / "by_head.csv", by_head)
    write(out / "contrasts.csv", contrasts)
    dump(out / "summary.json", summary)
    return summary


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--input", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    print(analyze(args.input, args.out))
