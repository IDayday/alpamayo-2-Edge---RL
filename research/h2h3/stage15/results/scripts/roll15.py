"""C2/3/4. Precompute native LQR dynamical branches, linear predictions and geometry."""

from events15 import *
from navsafe.core.controllers import create_tracker
from navsafe.core.plan_execution import plan_pacing
from research.h2h3.drift import UNITS, COEFF
from collections import defaultdict

C = O / "C"
windows = defaultdict(list)
for v, j in zip(
    csvs(S / "frozen_predictions/windows.csv"),
    np.load(H / "inputs/physics.npz")["jac"],
    strict=True,
):
    windows[v["case"], int(v["frame"])].append(dict(base=float(v["base"]), kind=v["kind"], slope=j))
rows = {}
for src, dst in [(H / "inputs/rows.jsonl", O / "B/samples"), (C / "extra.jsonl", C / "samples")]:
    for line in src.open():
        r = json.loads(line)
        c = r["scene"]
        f = r["frame"]
        if cases[c]["group"] != "keep":
            continue
        assert (c, f) not in rows
        rows[c, f] = (r, dst / f"{c}_{f}.npz")


@lru_cache(2)
def parent(c):
    raw = unzip(C / "states" / c / "root/actors.gz")
    raw["shape"], raw["edge"] = road(c)
    return raw, js(path(c, "root"))["executed"]


def ctx(v):
    return dict(mask=v[31:36], cmd=np.reshape(v[21:31], (5, 2)))


def branch(plan, st, limit, k, n):
    delta, xy, h, s = k, st["position"][:2], st["heading"], st["speed_mps"]
    co, si = np.cos(h), np.sin(h)
    rotation = np.array([[co, si], [-si, co]])
    line = np.vstack([np.zeros((1, 2)), plan])
    target = plan_pacing(line, 0.1)[1]
    dyn = EgoDynamics(EgoDynamicsCfg(max_speed=limit))
    dyn.reset(0.0, 0.0, 0.0, s)
    tracker = create_tracker("lqr", sim_dt=0.1)
    tracker._steering_angle = delta
    z = dict(position=np.zeros(2), heading=0.0, speed=s)
    states = []
    u = []
    for j in range(n):
        a, b = tracker.compute(z, line, target)
        t = dyn.step(a, b)
        z = dict(position=np.array([t["x"], t["y"]]), heading=t["heading"], speed=t["speed"])
        u.append([a, b])
        states.append([*(z["position"] @ rotation + xy), h + z["heading"], z["speed"]])
    return states, u


def step(key):
    c, f = key
    r, p = rows[key]
    target = C / "roll" / p.name
    if target.exists() or not p.exists() or not (C / "states" / c / "root/actors.gz").exists():
        return
    try:
        l = lockfile(C / "roll_lease" / p.name)
    except BlockingIOError:
        return
    with l:
        if target.exists():
            return
        guard(C)
        raw, ex = parent(c)
        k = r["ctx"]
        with np.load(p) as z:
            assert (
                str(z["row"]) == signature(r)
                and list(z["names"][:5]) == ["root"] + [a + "_3000" for a in arms]
                and min(z["counts"]) >= 4
            )
            cmd = z["cmd"][:5, :4]
            xy = z["xy"][:5, :4].astype(float)
        if key in windows:
            maps = windows[key]
        else:
            maps = window(raw, ex, f, ctx(k))
        diff = (cmd[1:] - cmd[0]).mean(1) / UNITS
        w = COEFF * np.r_[1.0, k[31:36], k[31:36]]
        rms = (diff**2 @ w) / sum(w)
        base = np.array([v["base"] for v in maps])
        slopes = np.stack([v["slope"] for v in maps])
        linear = base + np.vstack([np.zeros(11), diff]) @ slopes.T
        n = min(20, len(ex) - f)
        state, control = map(
            np.array,
            zip(
                *(
                    branch(plan, ex[f - 1], raw["speed_limit"], k[0], n)
                    for plan in xy.reshape(-1, 64, 2)
                )
            ),
        )
        first_err = np.abs(control[:, 0].reshape(5, 4, 2) - cmd[:, :, [1, 6]]).max()
        lane, actor = footprint(c, state[:, :, :3], [raw["ticks"][str(j)] for j in range(f, f + n)])
        with target.with_suffix(".part").open("wb") as fp:
            np.savez_compressed(
                fp,
                scene=c,
                frame=f,
                near=key in windows,
                n=n,
                state=state,
                control=control,
                err=first_err,
                lane=lane,
                actor=actor,
                linear=linear,
                kind=[m["kind"] for m in maps],
                rms=rms,
                hash=sha(p),
            )
        target.with_suffix(".part").replace(target)


if __name__ == "__main__":
    for x in ["roll", "roll_lease"]:
        (C / x).mkdir(exist_ok=True)
    wanted = js(O / "plan/limits.json")["events"]
    tasks = sorted(rows, key=lambda v: (v[0] not in wanted, v))
    with ProcessPoolExecutor(int(sys.argv[1])) as pool:
        for _ in range(int(sys.argv[2])):
            done = {p.name for p in (C / "roll").glob("*.npz")}
            if len(done) == len(tasks):
                break
            ready = {p.name for d in [O / "B/samples", C / "samples"] for p in d.glob("*.npz")}
            todo_ = [v for v in tasks if rows[v][1].name in ready - done]
            list(pool.map(step, todo_, chunksize=3))
            print(time.time(), len(done), len(todo_), len(tasks), flush=True)
            if int(sys.argv[2]) > 1:
                time.sleep(45)
