"""Replay sensitivity and accounting without exporting log identifiers or native trajectories."""

from common_h import *
import numpy as np
from research.h2h3.design import strict
from collections import defaultdict


def data(a, c, second):
    t = ts[c]
    if second:
        d = O / f"eval/repeat/{a}"
    elif a in ["G01", "G10"]:
        d = O / f"eval/full/{a}"
    else:
        b = {"root": "root", "G00": "local", "G11": "joint"}[a]
        d = Y / "eval" / b / js(Y / f"reports/{b}/rows.json")[t]["host"]
    u = js(d / "done" / t)
    p = d / "episodes" / t / "results/scenarios" / t
    state = js(p / "plan_records.json")
    metric = js(p / "navsafe_metrics.json")
    return state, metric, u["sha256"]


def repeat_checks():
    rows = []
    for a in ["root", *arms]:
        for c in js(O / "frozen_predictions/schedule.json")["repeat"]:
            v, m, h = data(a, c, False)
            w, n, g = data(a, c, True)
            assert h == g

            def first(x, y, f):
                for i, j in zip(x, y):
                    if f(i) != f(j):
                        return min(i["frame"], j["frame"])
                if len(x) != len(y):
                    return (x if len(x) > len(y) else y)[min(len(x), len(y))]["frame"]
                return ""

            args = [r["predictions"] for r in (v, w)]
            first_plan = first(*args, lambda p: p["selected_ego"])
            first_xy = first(v["executed"], w["executed"], lambda p: p["position"][:2])
            delta = [
                float(np.linalg.norm(np.subtract(x["position"][:2], y["position"][:2])))
                for x, y in zip(v["executed"], w["executed"])
            ]

            def flag(m):
                return int(
                    m["metrics"]["success"]
                    and m["termination"]["reason"] == "goal_reached"
                    and m["termination"]["collision_count"] == 0
                )

            rows.append(
                dict(
                    plan=a,
                    case=c,
                    first_plan_delta_frame=first_plan,
                    first_position_delta_frame=first_xy,
                    common_ticks=len(delta),
                    max_xy_delta_m=max(delta),
                    first_ok=int(m["metrics"]["success"]),
                    repeat_ok=int(n["metrics"]["success"]),
                    first_strict=flag(m),
                    repeat_strict=flag(n),
                    strict_flip=int(flag(m) != flag(n)),
                    first_end=m["termination"]["reason"],
                    repeat_end=n["termination"]["reason"],
                    ds_delta=n["metrics"]["driving_score"] - m["metrics"]["driving_score"],
                )
            )
    writecsv(O / "analysis/replay_delta.csv", rows)


def account():
    # Union of active service lifetimes per device. Billed job duration is not measured.
    segments = defaultdict(list)
    runs = []
    service = []
    for d in sorted((O / "eval").glob("*/*")):
        for r in d.glob("rank*"):
            if not (r / "gpu.csv").exists():
                continue
            times = [float(x["utc_seconds"]) for x in csvs(r / "gpu.csv") if x.get("utc_seconds")]
            if not times:
                continue
            logs = [js(f) for f in r.glob("lanes/*/progress.json")]
            host = r.name.split("_")[0]
            for i in set(z["gpu"] for z in logs):
                segments[host, i].append((min(times), max(times) + 5))
            service.append((min(times), max(times) + 5))
            runs.append(
                dict(
                    scope=d.parent.name,
                    plan=d.name,
                    lanes=len(logs),
                    wall_s=max(times) - min(times) + 5,
                    successful=sum(x.get("count", 0) for x in logs),
                    faults=sum(x["state"] == "error" for x in logs),
                )
            )

    def union(seg):
        n = 0
        last = 0
        for x, y in sorted(seg):
            n += max(0, y - max(x, last))
            last = max(y, last)
        return n

    values = dict(
        navsafe_observed_gpu_h=sum(union(x) for x in segments.values()) / 3600,
        navsafe_wall_h=union(service) / 3600,
    )
    for group, glob in [("fm", "fm.*.csv"), ("fit", "fit.*.csv")]:
        windows = defaultdict(list)
        for f in (O / "logs").glob(glob):
            data = csvs(f)
            if data:
                for k in set(v["gpu"] for v in data):
                    windows[k].append((float(data[0]["epoch"]), float(data[-1]["epoch"]) + 5))
        values[group + "_observed_gpu_h"] = sum(union(x) for x in windows.values()) / 3600
    values["cpu_replays"] = len(list((O / "geometry").glob("*/raw.json")))
    values["stage_duration_h"] = (
        max(t for s, t in service) - time.mktime(time.strptime(O.name[-15:], "%Y%m%d-%H%M%S"))
    ) / 3600
    dump(O / "analysis/cost.json", values)
    writecsv(O / "analysis/service.csv", runs)


def trace():
    rows = []
    for c, entry in sorted(cases.items()):
        if entry["group"] != "source" and c not in [
            "c084",
            "c138",
            "c157",
            "c236",
            "c028",
            "c146",
            "c253",
            "c019",
        ]:
            continue
        for a in ["root", *arms]:
            for second in (False, True):
                if second and c not in js(O / "frozen_predictions/schedule.json")["repeat"]:
                    continue
                state, met, h = data(a, c, second)
                t = met["termination"]
                d = met["driving_score_breakdown"]
                m = met["metrics"]
                pos = np.asarray([k["position"][:2] for k in state["executed"]], float)
                rows.append(
                    dict(
                        case=c,
                        plan=a,
                        repeat=int(second),
                        ds=m["driving_score"],
                        end=t["reason"],
                        terminal_frame=t["frame"],
                        terminal_time_s=state["executed"][-1]["t_s"],
                        route_pct=d["route_completion_pct"],
                        distance_m=float(np.linalg.norm(np.diff(pos, axis=0), axis=1).sum()),
                        contacts=t["collision_count"],
                        comfort=m.get("comfort"),
                        efficiency_pct=m.get("efficiency_pct"),
                        outside_route_factor=next(
                            (
                                k["factor"]
                                for k in d["channels"]
                                if k["channel"] == "outside_route_lanes"
                            ),
                            None,
                        ),
                    )
                )
    writecsv(O / "analysis/case_detail.csv", rows)


if __name__ == "__main__":
    repeat_checks()
    account()
    trace()
