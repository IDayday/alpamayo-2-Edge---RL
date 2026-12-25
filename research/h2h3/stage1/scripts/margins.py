"""Short horizon signed geometry. Uses only parent replay and fixed actors."""

from common_h import *
import numpy as np, shapely as sh
from navsafe.core.ego_dynamics import EgoDynamics, EgoDynamicsCfg
from navsafe.core.ego_dims import EGO_LENGTH_M, EGO_WIDTH_M
from concurrent.futures import ProcessPoolExecutor


def boxes(z):
    x, y, h, l, w = z.T
    dx = l[:, None] * np.array([-0.5, 0.5, 0.5, -0.5])
    dy = w[:, None] * np.array([-0.5, -0.5, 0.5, 0.5])
    co = np.cos(h[:, None])
    si = np.sin(h[:, None])
    return sh.polygons(
        np.stack([x[:, None] + dx * co - dy * si, y[:, None] + dx * si + dy * co], axis=-1)
    )


def penetration(p, q):
    # Separating-axis translation for two intersecting rectangles
    a, b = [np.array(v.exterior.coords)[:4] for v in (p, q)]
    axes = np.concatenate([np.diff(r[:3], axis=0) for r in (a, b)])
    axes /= np.linalg.norm(axes, axis=1, keepdims=True)
    u = a @ axes.T
    v = b @ axes.T
    return -max(0.0, min((u.max(0) - v.min(0)).min(), (v.max(0) - u.min(0)).min()))


def window(raw, ex, f, v):
    road = raw["shape"]
    st = ex[f - 1]
    x, y = st["position"][:2]
    n = sum(v["mask"])
    road = sh.clip_by_rect(road, x - 40, y - 40, x + 40, y + 40)
    if not road.is_valid:
        road = sh.make_valid(road)
    assert not road.is_empty
    # Use the original boundary for metric distance; clipping only accelerates the containment test.
    boundary = sh.clip_by_rect(raw["edge"], x - 40, y - 40, x + 40, y + 40)
    if boundary.is_empty:
        boundary = raw["edge"]
    sh.prepare(road)
    u = np.array(v["cmd"])[:n]
    pert = np.vstack([np.zeros(10), np.eye(10), -np.eye(10), np.eye(10) / 2, -np.eye(10) / 2])
    commands = u[None] + 0.05 * np.stack([pert[:, :n] * 0.085, pert[:, 5 : 5 + n] * 0.15], 2)
    state = []
    limit = raw["speed_limit"]
    for row in commands:
        dyn = EgoDynamics(EgoDynamicsCfg(max_speed=limit))
        dyn.reset(x, y, st["heading"], st["speed_mps"])
        state.append([])
        for a, b in row:
            z = dyn.step(a, b)
            state[-1].append([z["x"], z["y"], z["heading"], EGO_LENGTH_M, EGO_WIDTH_M])
    z = np.array(state)
    err = np.linalg.norm(
        z[0, :, :2] - np.array([p["position"][:2] for p in ex[f : f + n]]), axis=-1
    ).max()
    ego = boxes(z.reshape(-1, 5))
    m = sh.distance(ego, boundary)
    for i in np.flatnonzero(~sh.covers(road, ego)):
        # Exterior penetration approximated by maximum outside depth on the footprint and cut polygon
        outside = ego[i].difference(road)
        points = sh.points(sh.get_coordinates(sh.segmentize(outside, 0.05)))
        m[i] = -max(
            float(sh.distance(road, points).max(initial=0)),
            road.distance(outside.representative_point()),
        )
    m = m.reshape(len(z), n)
    outputs = [("road", m.min(1), m.argmin(1))]
    ego = ego.reshape(len(z), n)
    mins = []
    ids = []
    for j in range(n):
        actors = raw["ticks"][str(f + j)]
        if not actors:
            continue
        data = np.array([r[1:6] for r in actors])
        assert (data[:, 3:] > 0).all()
        dist = np.linalg.norm(data[:, :2] - z[0, j, :2], axis=1)
        # conservative pruning by circumradius and maximum perturbed displacement
        dmax = np.linalg.norm(z[:, j, :2] - z[0, j, :2], axis=-1).max()
        idx = np.where(dist - np.hypot(data[:, 3], data[:, 4]) * 0.5 <= dist.min() + 6 + 2 * dmax)[
            0
        ]
        other = boxes(data[idx])
        d = sh.distance(ego[:, j, None], other[None, :])
        for i, k in zip(*np.where(d == 0.0)):
            d[i, k] = penetration(ego[i, j], other[k])
        mins.append(d.min(1))
        ids.append(np.array([str(j) + "/" + actors[k][0] for k in idx[d.argmin(1)]]))
    if mins:
        a = np.stack(mins)
        outputs.append(("actor", a.min(0), np.stack(ids)[a.argmin(0), np.arange(len(z))]))
    rows = []
    for kind, b, r in outputs:
        g = (b[1:11] - b[11:21]) / 0.1
        half = (b[21:31] - b[31:41]) / 0.05
        assert np.isfinite(b).all()
        rows.append(
            dict(
                f=f,
                kind=kind,
                base=float(b[0]),
                slope=np.r_[0, g].tolist(),
                half=np.r_[0, half].tolist(),
                switch=int((r[1:11] != r[11:21]).sum()),
                sign=int((np.sign(b[1:11]) != np.sign(b[11:21])).sum()),
                sat=int((np.abs(commands[1:21]) > 1).any((1, 2)).sum()),
                n=n,
                position_error=float(err),
            )
        )
    return rows


def run(c):
    d = O / "geometry" / c
    out = d / "margins.json"
    if out.exists() or not (d / "raw.json").exists():
        return
    t = ts[c]
    raw = js(d / "raw.json")
    raw["shape"] = sh.from_wkb(raw.pop("road"))
    raw["edge"] = sh.boundary(raw["shape"])
    ex = js(Y / f"bank/root/orig/{t}/plan_records.json")["executed"]
    ctx = js(Y / f"study/controller/root/{t}.json")["obs"]
    rows = [r for a in book["keep"][t] for r in window(raw, ex, a["f"], ctx[str(a["f"])])]
    dump(out, dict(rows=rows, replay_diff=raw["max_pos_diff"], raw_sha=sha(d / "raw.json")))
    print(c, len(rows), max(r["position_error"] for r in rows), flush=True)


if __name__ == "__main__":
    with ProcessPoolExecutor(6) as pool:
        list(pool.map(run, [c for c, v in cases.items() if v["group"] == "keep"]))
