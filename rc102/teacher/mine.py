"""Turn a native Edge evaluation into a training-only replay bank.

Each case records a frozen student prefix and a verified CPU rollout. Nothing from
this bank is consulted by evaluate.py. Rendering and encoding are separate steps.
"""

import argparse
import os
import re
import subprocess
from pathlib import Path

from common import P, js, put, sha

from ..schedule import EXPERT, REPLAY
from .branches import quality


def simulator_env():
    root = Path(os.environ["DRIVERL_HOME"]).resolve()
    env = dict(
        os.environ,
        OMP_NUM_THREADS="1",
        MKL_NUM_THREADS="1",
        OPENBLAS_NUM_THREADS="1",
        NUMEXPR_NUM_THREADS="1",
        PY123D_RECENTER="1",
        NUPLAN_MAP_VERSION="nuplan-maps-v1.0",
    )
    env["PYTHONPATH"] = os.pathsep.join(
        [
            str(root / "src"),
            str(P),
            str(Path(os.environ["NAVSAFE_ROOT"]).resolve()),
            os.environ.get("RC102_SIM_PATH", ""),
        ]
    )
    return env


def request(folder, source, schedule, frames):
    plans = Path(source["src"]) / "plan_records.json"
    if sha(plans) != source["plans_sha"]:
        raise ValueError("Student prefix changed")
    record = dict(
        source,
        frames=frames,
        plans=str(plans),
        K=8,
        update=2400,
        second=str(folder / "second.json"),
        schedule=schedule,
    )
    put(folder / "second.json", dict(record, update=3800))
    put(folder / "request.json", record)


def starts(end):
    return list(dict.fromkeys([max(8, 8 + 5 * ((end - 38) // 5)), 8]))


def hints(prior):
    if not prior:
        return []
    if (
        prior[0][0] != 0
        or any(
            type(i) is not int or i < 0 or i % 5 or c not in ("P", "D", "S", "Y", "R")
            for i, c in prior
        )
        or [i for i, _ in prior] != sorted(set(i for i, _ in prior))
    ):
        raise ValueError("Use increasing relative offsets on the 5-frame grid")
    return prior


def keep_frames(z, options):
    valid = [
        r["frame"]
        for r in z["predictions"]
        if not r["is_warmup"] and 8 <= r["frame"] <= len(z["executed"]) - 40
    ]
    if not valid:
        return []
    if "frames" in options:
        frames = options["frames"]
        if frames != sorted(set(frames)) or not set(frames) <= set(valid):
            raise ValueError("Replay decisions must exist and have at least 40 future ticks")
        return frames
    # New pools can provide the original risk-specific decisions via --selection.
    return sorted({valid[0], valid[len(valid) // 2], valid[-1]})


def mine(evaluation, root, t, digest, options):
    if not re.fullmatch("[0-9a-f]{16}", t):
        raise ValueError("Expected a NavSafe scene token")
    src = evaluation / "episodes" / t / "results/scenarios" / t
    m = js(src / "navsafe_metrics.json")
    z = js(src / "plan_records.json")
    if (
        m["status"] != "scored"
        or m["scenario"]["token"] != t
        or z["sim_dt"] != 0.1
        or z["replan_rate"] != 5
        or z["model"] != "Edge"
    ):
        raise ValueError(f"Expected an unmodified seed-0 native Edge record for {t}")
    case = root / t
    case.mkdir(parents=True, exist_ok=True)
    source = dict(
        token=t,
        src=str(src),
        plans_sha=sha(src / "plan_records.json"),
        score_sha=sha(src / "navsafe_metrics.json"),
        student=digest,
    )
    source.update(pdm_only=bool(options.get("pdm_only")), before=m["metrics"]["driving_score"])
    fingerprint = dict(source, options=options)
    if (case / "input.json").exists() and js(case / "input.json") != fingerprint:
        raise ValueError("Use a fresh output when the student, plans or options change")
    put(case / "input.json", fingerprint)

    def finish(**result):
        put(case / "selection.json", dict(source, **result))
        return result.get("group", result.get("skip"))

    if m["metrics"]["success"]:
        if m["termination"]["collision_count"]:
            return finish(skip="contact")
        group = options.get("group", "keep")
        if group not in REPLAY:
            raise ValueError(f"Use a replay group for {t}")
        frames = keep_frames(z, options)
        if not frames:
            return finish(skip="short")
        # No teacher ever gets to this switch. Re-execute the successful native plans.
        return finish(
            group=group,
            frames=frames,
            switch=len(z["executed"]) + 1,
            schedule=[],
            reference=str(src),
            expected=source["plans_sha"],
        )
    if "goal_reached" in (m.get("scenario_rules") or {}).get("disabled_terminations", []):
        return finish(skip="hold_task")
    valid = {r["frame"] for r in z["predictions"] if not r["is_warmup"]}
    for f in options.get("starts", starts(m["termination"]["frame"])):
        if f not in valid or f < 8 or (f - 8) % 5:
            raise ValueError(f"Unavailable student decision at frame {f}")
        d = case / f"fork_{f}"
        if (d / "done.json").exists():
            done = js(d / "done.json")
        else:
            d.mkdir()
            row = dict(source, switch=f, prior=hints(options.get("prior")))
            put(d / "source.json", row)
            request(d, row, [[f, "D"], [f + 15, "P"]], [])
            env = simulator_env()
            env["CUDA_VISIBLE_DEVICES"] = ""
            with (d / "search.log").open("w") as log:
                subprocess.run(
                    [env["NAVSAFE_PYTHON"], "-m", "rc102.teacher.rollout", str(d)],
                    cwd=P,
                    env=env,
                    stdout=log,
                    stderr=subprocess.STDOUT,
                    check=True,
                )
            done = js(d / "done.json")
        if done["student"] != digest or done["source_sha"] != source["plans_sha"]:
            raise ValueError("Unexpected student in search record")
        if not done["winner"]:
            continue
        winner = d / done["winner"]
        r = js(winner / "leaf.json")
        reference = winner / t
        if not quality(r, f, source) or sha(reference / "plan_records.json") != r["plans_sha"]:
            raise ValueError("Unverified winning trajectory")
        n = len(js(reference / "plan_records.json")["executed"])
        available = list(range(f, n - 39, 5))
        frames = options.get("frames", available)
        if frames and (
            frames[0] != f or frames != sorted(set(frames)) or not set(frames) <= set(available)
        ):
            raise ValueError("Requested training frames unavailable after replay")
        if not frames:
            raise ValueError("Too short for inverse dynamics")
        group = options.get("group", "pdm" if r["schedule"] == [[f, "P"]] else "tree")
        if group not in EXPERT:
            raise ValueError(f"Use an expert group for {t}")
        return finish(
            group=group,
            frames=frames,
            switch=f,
            schedule=r["schedule"],
            reference=str(reference),
            expected=r["plans_sha"],
        )
    return finish(skip="no_qualified_teacher")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("evaluation", type=Path, help="Output of evaluate.py --head ...")
    parser.add_argument("bank", type=Path)
    parser.add_argument(
        "--selection", type=Path, help="Optional JSON mapping tokens to training options"
    )
    args = parser.parse_args()
    root = args.evaluation.resolve()
    meta = js(root / "policy.json")
    digest = meta["head_sha256"]
    if meta["seed"] != 0 or not digest:
        raise ValueError("Evaluate a fixed seed-0 head first")
    selection = js(args.selection) if args.selection else {t: {} for t in meta["tokens"]}
    if not selection or not set(selection) <= set(meta["tokens"]):
        raise ValueError("Invalid roster")
    for t, options in selection.items():
        print(t, mine(root, args.bank.resolve(), t, digest, options), flush=True)


if __name__ == "__main__":
    main()
