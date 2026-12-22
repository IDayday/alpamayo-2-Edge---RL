"""Bounded CPU tree search. Only simulator state is shared at branch points."""

import os
import signal
import sys
import time
import traceback

from common import js, put, sha


def quality(r, f, source=None):
    if source and source.get("pdm_only"):
        # The earlier Fast360 pool used an improving PDM completion. RC101 later
        # required a comfort floor and a goal-reaching expert.
        return (
            r["success"]
            and not r["contacts"]
            and not r["fallbacks"]
            and r["ds"] > source["before"]
            and r["steps"] >= f + 40
            and r["schedule"] == [[f, "P"]]
        )
    return (
        r["success"]
        and not r["contacts"]
        and r["ds"] >= 80
        and r["reason"] == "goal_reached"
        and r["steps"] >= f + 40
        and not r["fallbacks"]
        and (r.get("comfort") or 0.0) >= 0.8
    )


def branches(f, first):
    """Candidate order depends only on the PDM outcome at this fork."""

    def belated(code, lead, duration):
        j = max(f, f + 5 * ((first["end"] - lead - f) // 5))
        return ([(f, "P")] if j > f else []) + [(j, code), (j + duration, "P")]

    choices = {
        "D": [(f, "D"), (f + 25, "P")],
        "S": [(f, "S"), (f + 80, "P")],
        "long": [(f, "S")],
        "R": belated("R", 60, 40),
        "delay": belated("S", 95, 40),
        "Y": [(f, "Y"), (f + 40, "P")],
    }
    if first["reason"] == "deadlock":
        order = ["S", "long", "delay"]
    elif first["reason"] == "goal_reached":
        order = ["Y", "D", "S"]
    elif first["contacts"] and first["end"] - f <= 15:
        order = ["R", "D", "S"]
    else:
        order = ["D", "S", "R"]
    return choices, order


def same_actions(events, sch):
    return bool(events) and all(
        next(c for tick, c in reversed(sch) if tick <= i) == old for i, old in events
    )


def forked(fn):
    """Run only with CPU policies, single-threaded math libraries and no CUDA context."""
    sys.stdout.flush()
    sys.stderr.flush()
    pid = os.fork()
    if pid == 0:
        import ctypes

        ctypes.CDLL(None).prctl(1, signal.SIGTERM)
        try:
            fn()
        except BaseException:
            traceback.print_exc()
            sys.stderr.flush()
            os._exit(1)
        sys.stdout.flush()
        sys.stderr.flush()
        os._exit(0)
    _, status = os.waitpid(pid, 0)
    if status:
        raise RuntimeError(("branch failed", pid, status))


def score(ev, location, result, base):
    from navsafe.benchmark.scoring.from_run import scenario_meta_for, score_run
    from navsafe.benchmark.trace import from_eval

    assert not ev._step_crash
    cfg = ev.config
    live = str(
        (result.get("termination") or {}).get("reason")
        or result.get("metrics", {}).get("termination_reason")
        or ""
    )
    trace = from_eval.load_with_scenario(
        location, ev.env.current_scenario, warmup_frames=cfg.ego_replay_frames, dt=0.1
    )
    metrics = score_run(
        trace,
        name=location.name,
        warmup_frames=cfg.ego_replay_frames,
        dt=0.1,
        source=str(location),
        t_max=cfg.route_time_limit_s or float("inf"),
        scenario_meta=scenario_meta_for(str(base)),
        live_termination=live,
    )
    assert metrics["status"] == "scored" and metrics["scenario"]["token"] == location.name
    put(location / "navsafe_metrics.json", metrics)
    return metrics


def leaf(ev, d, t, key, schedule, base, original, edge_start, spent):
    start = time.perf_counter()
    out = d / key / t
    out.mkdir(parents=True, exist_ok=True)
    ev.config.output_dir = out
    ev.adapter.schedule = schedule
    if ev._done:
        from datetime import datetime

        ev.end_time = datetime.now()
        result = ev.finalize()
    else:
        result = original(ev)
    m = score(ev, out, result, base)
    q = m["termination"]
    p = m["metrics"]
    item = dict(
        key=key,
        token=t,
        schedule=schedule,
        events=ev.adapter.events,
        fallbacks=ev.adapter.fallbacks,
        ds=p["driving_score"],
        success=p["success"],
        contacts=q["collision_count"],
        comfort=p["comfort"],
        reason=q["reason"],
        end=q["frame"],
        steps=ev.frame,
        edge_start=edge_start,
        elapsed=time.perf_counter() - start,
        shared_time=spent,
        plans_sha=sha(out / "plan_records.json"),
    )
    put(d / key / "leaf.json", item)
    print("LEAF", key, ev.frame, item["ds"], item["reason"], flush=True)


def step_to(ev, target):
    while ev.frame < target and not ev._done:
        ev._step()
        if ev._step_crash:
            raise ValueError(ev._step_crash)
    return ev.frame


def run(ev, d, token, base, original):
    """Freeze student history once, share an additional 8 s prefix on deadlock."""
    started = time.perf_counter()
    source = js(d / "source.json")
    f = ev.adapter.fork
    if source["switch"] != f or step_to(ev, f) != f or ev._done:
        raise ValueError("Failed to reach the requested fork")
    history = []
    trunk = 0

    def attempt(key, sch):
        for r in history:
            if same_actions(r["events"], sch):
                return r
        forked(lambda: leaf(ev, d, token, key, sch, base, original, ev.frame, 0.0))
        r = js(d / key / "leaf.json")
        history.append(r)
        return r

    def finish(winner=None):
        if len(history) > 4:
            raise RuntimeError("Search budget exceeded")
        put(
            d / "done.json",
            dict(
                token=token,
                source_sha=source["plans_sha"],
                student=source["student"],
                winner=winner["key"] if winner else None,
                order=[a["key"] for a in history],
                frames=f + trunk + sum(a["steps"] - a["edge_start"] for a in history),
                duration=time.perf_counter() - started,
                verified_rgb=False,
            ),
        )

    if source.get("pdm_only"):
        r = attempt("pdm", [(f, "P")])
        return finish(r if quality(r, f, source) else None)
    if source.get("prior"):
        r = attempt("hint", [(f + i, c) for i, c in source["prior"]])
        if quality(r, f):
            return finish(r)
    first = attempt("pdm", [(f, "P")])
    if quality(first, f):
        return finish(first)
    choices, order = branches(f, first)
    if (
        order[0] == "S"
        and len(history) <= 2
        and not any(r["events"] and r["events"][0][1] == "S" for r in history)
    ):

        def shared():
            ev.adapter.schedule = choices["S"]
            step_to(ev, f + 80)
            r = attempt("S", choices["S"])
            if not ev._done and not quality(r, f) and len(history) < 4:
                attempt("long", choices["long"])

        forked(shared)
        for key in ("S", "long"):
            if (d / key / "leaf.json").is_file():
                r = js(d / key / "leaf.json")
                trunk = r["edge_start"] - f
                history.append(r)
                if quality(r, f):
                    return finish(r)
        order = ["delay"]
    for key in order:
        if len(history) >= 4:
            break
        r = attempt(key, choices[key])
        if quality(r, f):
            return finish(r)
    finish()
