"""C5 signed footprint traces for recorded native outcomes. No policy calls."""

from geometry15 import *
from history15 import path, todo
import gzip
from functools import lru_cache


def unzip(p):
    return json.loads(gzip.decompress(p.read_bytes()))


@lru_cache(4)
def road(c):
    p = H / "geometry" / c / "raw.json"
    q = js(p) if p.exists() else unzip(O / "C/states" / c / "root/lane.gz")
    geom = sh.from_wkb(q["road"])
    return geom, sh.boundary(geom)


def footprint(c, pos, ticks):
    geom, line = road(c)
    z = np.asarray(pos).reshape(-1, 3)
    ego = boxes(np.column_stack([z, np.tile([EGO_LENGTH_M, EGO_WIDTH_M], (len(z), 1))]))
    x0, y0 = z[:, :2].min(0) - 40
    x1, y1 = z[:, :2].max(0) + 40
    shape = sh.clip_by_rect(geom, x0, y0, x1, y1)
    if not shape.is_valid:
        shape = sh.make_valid(shape)
    if shape.is_empty:
        shape = geom
    bound = sh.clip_by_rect(line, x0, y0, x1, y1)
    if bound.is_empty:
        bound = line
    sh.prepare(shape)
    m = sh.distance(ego, bound)
    for i in np.flatnonzero(~sh.covers(shape, ego)):
        outside = ego[i].difference(shape)
        points = sh.points(sh.get_coordinates(sh.segmentize(outside, 0.05)))
        m[i] = -max(
            float(sh.distance(shape, points).max(initial=0)),
            shape.distance(outside.representative_point()),
        )
    n = len(ticks)
    assert len(z) % n == 0
    e = ego.reshape(-1, n)
    g = z.reshape(-1, n, 3)
    am = np.full(e.shape, 100.0)
    for j, actors in enumerate(ticks):
        if not actors:
            continue
        data = np.array([x[1:6] for x in actors], float)
        assert (data[:, 3:] > 0).all()
        dz = np.linalg.norm(data[None, :, :2] - g[:, j, None, :2], axis=2)
        rad = np.hypot(data[:, 3], data[:, 4]) * 0.5
        idx = np.where((dz - rad <= dz.min(1, keepdims=True) + 6).any(0))[0]
        other = boxes(data[idx])
        dist = sh.distance(e[:, j, None], other[None, :])
        for i, k in zip(*np.where(dist == 0.0)):
            dist[i, k] = penetration(e[i, j], other[k])
        am[:, j] = dist.min(1)
    return m.reshape(e.shape), am


def trace(c, a, rep):
    d = O / "C/states" / c / a
    if rep:
        job = f"r{rep}-{c}-{a}"
        if not (O / "A/done" / job).exists():
            return
        u = O / "A/runs" / job / js(O / "A/done" / job)["run_id"]
        p = u / "results/scenarios" / ts[c] / "plan_records.json"
        ticks = [
            json.loads(x)["entities"] for x in (u / "ticks.jsonl").read_text().splitlines()[8:]
        ]
        delta = 0
        method = "live"
    else:
        if not (d / "actors.gz").exists():
            return
        p = path(c, a)
        g = unzip(d / "actors.gz")
        ticks = [g["ticks"][str(f)] for f in range(8, 8 + len(g["ticks"]))]
        delta = g["max_pos_diff"]
        method = "logged_pose" if (d / "error").exists() else "logged_plan"
    q = js(p)
    ex = q["executed"]
    assert len(ex) == 8 + len(ticks)
    if a == "root":
        why = root[ts[c]]["reason"]
        due = None
        pct = None
        contact = root[ts[c]]["contacts"]
        end = len(ex) - 1
    else:
        m = js(p.with_name("navsafe_metrics.json"))
        term = m["termination"]
        why = term["reason"]
        due = int(term["policy_attributed"])
        pct = m["driving_score_breakdown"]["route_completion_pct"]
        contact = term["collision_count"]
        end = term["frame"]
    g = np.array([x["position"][:2] + [x["heading"]] for x in ex[8:]])
    lane, actor = [v[0] for v in footprint(c, g, ticks)]
    ref = js(path(c, "root"))
    ex0 = ref["executed"]
    pts = np.array([x["position"][:2] for x in ex0])
    route = np.r_[0, np.linalg.norm(np.diff(pts, axis=0), axis=1).cumsum()]
    nearest = np.linalg.norm(pts[None] - g[:, None, :2], axis=-1).argmin(1)
    pref = {p["frame"]: p for p in ref["predictions"]}
    first = next(
        (
            p["frame"]
            for p in q["predictions"]
            if p["frame"] >= 8
            and p["frame"] in pref
            and p["selected_ego"] != pref[p["frame"]]["selected_ego"]
        ),
        None,
    )
    k = next(
        (
            i
            for i, z in enumerate(ex)
            if i >= 8 and i < len(ex0) and z["position"] != ex0[i]["position"]
        ),
        None,
    )

    def onset(b):
        return next((j + 8 for j, v in enumerate(b) if v), None)

    f0 = onset(lane < 0)
    f1 = onset(actor <= 0)
    firsthit = next((x["frame"] for x in ex if x["collision"]), None)
    event = end - 4 if why == "off_drivable" else (firsthit or end)
    safe = [
        p["frame"]
        for p in q["predictions"]
        if 8 <= p["frame"] <= event
        and (p["frame"] == 8 or min(lane[p["frame"] - 9], actor[p["frame"] - 9]) > 0)
    ]
    row = dict(
        case=c,
        plan=a,
        rep=rep,
        traffic=method,
        max_err=delta,
        first_plan_vs_root=first,
        first_xy_vs_root=k,
        first_out=f0,
        first_overlap=f1,
        first_collision=firsthit,
        official_start=event if why == "off_drivable" else firsthit,
        last_clear_start=max(safe, default=None),
        last_query=q["predictions"][-1]["frame"],
        end=end,
        reason=why,
        contacts=contact,
        attributed=due,
        route_pct=pct,
        root_m=route[nearest[-1]],
        root_frame=int(nearest[-1]),
        min_lane=lane.min(),
        lane_frame=int(lane.argmin() + 8),
        min_actor=actor.min(),
        actor_frame=int(actor.argmin() + 8),
        margin=min(lane.min(), actor.min()),
    )
    series = [
        dict(
            case=c,
            plan=a,
            rep=rep,
            frame=i + 8,
            ref_frame=int(j),
            ref_m=round(route[j], 4),
            lane=round(lane[i], 6),
            actor=round(actor[i], 6),
            speed=ex[i + 8]["speed_mps"],
            distance_m=round(np.linalg.norm(pts[j] - g[i, :2]), 4),
        )
        for i, j in enumerate(nearest)
    ]
    return row, series


def process(key):
    c, a, r = key
    guard(O / "C")
    p = O / "C/events" / f"{c}-{a}-{r}.json"
    if p.exists():
        return
    v = trace(c, a, r)
    if v:
        atomic(p, v)


if __name__ == "__main__":
    d = O / "C/events"
    d.mkdir(exist_ok=True)
    keys = [(c, a, 0) for c, a in todo()] + [
        (r["case"], r["plan"], int(r["rep"])) for r in csvs(O / "plan/a_jobs.csv")
    ]
    with ProcessPoolExecutor(5) as pool:
        list(pool.map(process, keys, chunksize=3))
    print(len(list(d.glob("*.json"))), len(keys))
