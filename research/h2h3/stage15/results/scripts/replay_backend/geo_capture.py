"""Replay parent plans in the native semi-reactive environment without rendering or learning."""

import gzip, sys, os, json, runpy, math
from pathlib import Path
import numpy as np
from navsafe.policy.state_policy import StatePolicy
from navsafe.core.collision_actor_types import is_collidable_actor_type
from navsafe.evaluation.utils.lane_proxy import build_lanes_from_scenario, DrivableAreaProxy
from navsafe.env.navsafe_env import NavSafeEnv
from navsafe.evaluation.evaluator import Evaluator


class Replay(StatePolicy):
    def load_model(self):
        pass

    def get_camera_configs(self):
        return {}

    def get_waypoint_dt(self):
        return 0.1

    def get_trajectory_time_horizon(self):
        return 6.4

    def preserves_trajectory_timing(self):
        return False

    def supports_warmup_inference(self):
        return True

    def perceive(self, env, frame_id):
        pass

    def prepare_input(self, images, ego_state, scenario_data, frame_id):
        return sys.modules["__main__"].frames[frame_id]

    def run_inference(self, model_input):
        return dict(trajectory=np.asarray(model_input["selected_ego"], np.float32))

    def parse_output(self, model_output, ego_state):
        return model_output


def run(ev):
    lane = build_lanes_from_scenario(ev.env.current_scenario)
    geom = DrivableAreaProxy.from_lane_polygons(p for _, p in lane).geometry
    out = dict(speed_limit=ev.env._ego.cfg.max_speed, ticks={}, lanes=len(lane))
    differences = []
    while ev.frame <= max(wanted) and not ev._done:
        j = ev.frame
        ev._step()
        assert not ev._step_crash, ev._step_crash
        z = ev.env.get_ego_state()
        e = orig["executed"][j]
        differences.append(float(np.linalg.norm(np.array(z["position"][:2]) - e["position"][:2])))
        if j in wanted:
            out["ticks"][j] = [
                [
                    str(r["id"]),
                    *map(float, (*r["position"][:2], r["heading"], r["length"], r["width"])),
                    str(r["type"]),
                ]
                for r in ev.env.agent_states
                if not r.get("is_ego")
                and is_collidable_actor_type(r["type"])
                and math.hypot(
                    r["position"][0] - e["position"][0], r["position"][1] - e["position"][1]
                )
                < 85 + float(r["length"])
            ]
    out.update(max_pos_diff=max(differences), tick_count=len(wanted))
    assert set(out["ticks"]) == wanted and max(differences) < 0.05, (
        j,
        max(wanted),
        max(differences),
    )
    print("PARENT-VERIFIED", case, len(lane), len(wanted), max(differences), flush=True)
    tmp = dst.with_suffix(".tmp")
    tmp.write_bytes(gzip.compress(json.dumps(out).encode(), compresslevel=1))
    tmp.replace(dst)
    raise SystemExit(0)


if __name__ == "__main__":
    case, t, head, infile = sys.argv[1:]
    Y = Path(os.environ["Y"])
    d = Path(os.environ["O"]) / "C" / "states" / case / head
    d.mkdir(exist_ok=True, parents=True)
    dst = d / "actors.gz"
    if dst.exists():
        raise SystemExit(0)
    orig = json.loads(Path(infile).read_text())
    frames = {x["frame"]: x for x in orig["predictions"]}
    wanted = set(range(8, len(orig["executed"])))
    NavSafeEnv._setup_renderer_for_scenario = lambda *a, **kw: False
    Evaluator._capture_observer_images = lambda self, cams: {}
    Evaluator.run = run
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
