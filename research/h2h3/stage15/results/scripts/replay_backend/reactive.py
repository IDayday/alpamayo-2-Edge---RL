"""Clone traffic and dynamic state at a parent tick. No renderer, scoring loop, or new model observations."""

from geo_capture import *
import copy, time, shapely as sh
import types

copy._deepcopy_dispatch[types.ModuleType] = lambda module, memo: module
from navsafe.core.ego_dims import EGO_LENGTH_M, EGO_WIDTH_M
from rectangles import boxes, penetration


def advance(base, branch):
    env = copy.copy(base)
    env._spawned_agents = set(base._spawned_agents)
    env._spawn_held_logged = set(getattr(base, "_spawn_held_logged", set()))
    assert env._spawned_agents is not base._spawned_agents
    env._ego = copy.copy(base._ego)
    env.agent_manager = copy.copy(base.agent_manager)
    env._traffic_manager = copy.deepcopy(
        base._traffic_manager,
        {id(mod): mod for mod in tuple(sys.modules.values()) if mod is not None},
    )
    env.clear_ego_override()
    out = []
    for x, y, h, s in branch:
        env._ego.x = x
        env._ego.y = y
        env._ego.heading = h
        env._ego.speed = s
        env._ego.frame += 1
        env._episode_step += 1
        env._common_step_counter += 1
        env._scenario_timestep += 1
        env._update_agents()
        env._step_replay_traffic()
        env._agent_states = env._collect_agent_states_for_renderer()
        rows = [
            [
                float(r["position"][0]),
                float(r["position"][1]),
                float(r["heading"]),
                float(r["length"]),
                float(r["width"]),
            ]
            for r in env.agent_states
            if not r.get("is_ego")
            and is_collidable_actor_type(r["type"])
            and math.hypot(x - r["position"][0], y - r["position"][1]) < 85 + float(r["length"])
        ]
        out.append(rows)
    return out


def gaps(state, batch):
    ego = boxes(
        np.column_stack(
            [
                state.reshape(-1, 4)[:, :3],
                np.tile([EGO_LENGTH_M, EGO_WIDTH_M], (state.size // 4, 1)),
            ]
        )
    )
    index = []
    others = []
    for i, b in enumerate(batch):
        for j, r in enumerate(b):
            if not r:
                continue
            data = np.asarray(r)
            dist = np.linalg.norm(data[:, :2] - state[i, j, :2], axis=1)
            pts = data[dist - np.hypot(data[:, 3], data[:, 4]) * 0.5 <= dist.min() + 6]
            index.extend([i * state.shape[1] + j] * len(pts))
            others.extend(pts)
    out = np.full(len(ego), 100.0)
    if index:
        actors = boxes(np.array(others))
        delta = sh.distance(ego[index], actors)
        for i in np.flatnonzero(delta == 0):
            delta[i] = penetration(ego[index[i]], actors[i])
        np.minimum.at(out, index, delta)
    return out.reshape(state.shape[:2])


def branch_run(ev):
    tic = time.time()
    diff = 0.0
    while ev.frame <= max(wanted):
        j = ev.frame
        if j in wanted:
            assert not any((home / k).exists() for k in ("STOP", "PAUSE", "FAILED"))
            inp = home / "C/roll" / f"{case}_{j}.npz"
            with np.load(inp) as data:
                state = data["state"]
            batch = [advance(ev.env, branch) for branch in state]
            result = gaps(state, batch)
            with (dst / f"{j}.tmp").open("wb") as fp:
                np.save(fp, result)
            (dst / f"{j}.tmp").replace(dst / f"{j}.npy")
            print("branch", case, j, time.time() - tic, flush=True)
        if j == max(wanted):
            break
        assert not ev._done
        ev._step()
        assert not ev._step_crash
        z = ev.env.get_ego_state()
        diff = max(
            diff,
            float(
                np.linalg.norm(np.array(z["position"][:2]) - orig["executed"][j]["position"][:2])
            ),
        )
    assert diff < 0.05, diff
    (dst / "ok.json").write_text(
        json.dumps(dict(max_err=diff, seconds=time.time() - tic, count=len(wanted)))
    )
    raise SystemExit(0)


if __name__ == "__main__":
    case, t, tag, infile = sys.argv[1:]
    home = Path(os.environ["O"])
    dst = home / "C" / tag / case
    d = dst
    orig = json.loads(Path(infile).read_text())
    frames = {x["frame"]: x for x in orig["predictions"]}
    wanted = set(json.loads((dst / "target.json").read_text()))
    NavSafeEnv._setup_renderer_for_scenario = lambda *a, **kw: False
    Evaluator._capture_observer_images = lambda self, cams: {}
    Evaluator.run = branch_run
    base = Path(os.environ["NAVSAFE_DATA_ROOT"]) / "full_test" / t / "arrow"
    recipes = Path(os.environ["NAVSAFE_ROOT"]) / "navsafe/benchmark/recipes/benchmark"
    sys.argv = [
        "history",
        "--scenario-source",
        "py123d",
        "--py123d-data-root",
        str(base),
        "--py123d-scene-index",
        "0",
        "--render-backend",
        "nurec_grpc",
        "--model-type",
        "h2history",
        "--checkpoint",
        "none",
        "--eval-frames",
        "1200",
        "--traffic-mode",
        "semi_reactive",
        "--route-time-limit-s",
        "120",
        "--ego-replay-frames",
        "8",
        "--terminate-on-collision",
        "--controller",
        "lqr",
        "--execution-mode",
        "controller",
        "--replan-rate",
        "5",
        "--camera-resolution-scale",
        "1.0",
        "--output-dir",
        str(d / t),
        "--eval-seed",
        "0",
        "--recipe-dir",
        str(recipes),
        "--navsafe-prune-artifacts",
    ]
    runpy.run_module("navsafe.cli.eval_entry", run_name="__main__")
