"""DriveRL frozen weights as a state-only NavSafe recovery policy."""

import copy
import json
import os
from pathlib import Path
from types import SimpleNamespace as NS

import numpy as np
import torch
from driverl.nuplan.agent_loader import load_driverl_agent_for_nuplan
from driverl.nuplan.feature_builder import DriveRLNuPlanFeatureBuilder
from driverl.nuplan.tensor_rollout import TensorRolloutState, advance_tensor_rollout_state
from driverl.nuplan.tts import NuPlanTTSSelector, derive_tts_sample_seed
from driverl_runtime_map_features import _empty_map_arrays, _fit_route_polyline
from navsafe.core.ego_dims import EGO_LENGTH_M, EGO_WIDTH_M
from navsafe.policy.state.pdm_closed_planner.route import extract_route_centerline
from navsafe.policy.state_policy import StatePolicy

REAR = 1.40
STEPS = 20


def unit(h):
    return np.array([np.cos(h), np.sin(h)])


def xy(a):
    return NS(x=float(a[0]), y=float(a[1]))


def map_input(sc, ego, f, cfg):
    pos = np.asarray(ego["position"][:2])
    h = float(ego["heading"])
    rear = pos - REAR * unit(h)
    rot = np.stack((unit(h), unit(h + np.pi / 2)), axis=1)
    # Give route extraction the map and route metadata, never the future tracks.
    road = {k: sc[k] for k in ("metadata", "map_features") if k in sc}
    route = extract_route_centerline(
        road, pos, h, f, ego_speed=ego["speed"], route_source="lane_graph_route"
    )
    if route is None or len(route) < 2:
        raise ValueError("no lane graph route")
    route = _fit_route_polyline((np.asarray(route)[:, :2] - rear) @ rot, cfg.max_route_points)
    arrays = _empty_map_arrays(
        1, max_lanes_centers=cfg.max_lanes_centers, max_lanes_other=cfg.max_lanes_other
    )
    segs = {"lanes_centers": [], "other_lanes": []}
    groups = {str(k): i for i, k in enumerate(road["map_features"])}
    links = {}
    for k, v in road["map_features"].items():
        typ = str(v.get("type", "")).upper()
        code = (
            1
            if typ.startswith("LANE_")
            else 5
            if typ.startswith("ROAD_EDGE")
            else 11
            if "CROSSWALK" in typ
            else 6
            if "STOP_LINE" in typ
            else None
        )
        if code is None:
            continue
        line = v.get("polyline")
        if line is None:
            line = v.get("polygon")
        if line is None or len(line) < 2:
            continue
        line = (np.asarray(line)[:, :2] - rear) @ rot
        if (line.min(0) > 55).any() or (line.max(0) < -55).any():
            continue
        g = groups[str(k)]
        links[g] = [groups[str(x)] for x in v.get("exit_lanes", ()) if str(x) in groups][:4]
        lights = (
            sc.get("dynamic_map_states", {})
            .get(str(k), {})
            .get("state", {})
            .get("object_state", [])
        )
        tl = {"LANE_STATE_STOP": 1, "LANE_STATE_CAUTION": 2, "LANE_STATE_GO": 3}.get(
            lights[f] if f < len(lights) else "", 0
        )
        bucket = segs["lanes_centers" if code == 1 else "other_lanes"]
        ds = np.linalg.norm(line, axis=1)
        for i in np.flatnonzero(
            (np.minimum(ds[1:], ds[:-1]) < 50)
            & (np.linalg.norm(np.diff(line, axis=0), axis=1) > 1e-4)
        ):
            bucket.append(
                (
                    min(ds[i], ds[i + 1]),
                    g,
                    i,
                    line[i : i + 2],
                    code,
                    v.get("speed_limit_mps") or 11.11,
                    tl,
                )
            )
    for key, entries in segs.items():
        nearest = sorted(entries, key=lambda z: z[0])[: len(arrays[key + "_masks"])]
        for j, (_, g, i, pts, code, speed, tl) in enumerate(sorted(nearest, key=lambda z: z[1:3])):
            arrays[key + "_points"][j] = pts
            arrays[key + "_attributes"][j] = code, speed, 0
            arrays[key + "_groups"][j] = arrays[key + "_ids"][j] = g
            arrays[key + "_next_groups"][j, : len(links[g])] = links[g]
            arrays[key + "_masks"][j] = True
            arrays[key + "_tl_states"][j, 0] = np.eye(4)[tl]
            arrays[key + "_tl_masks"][j, 0] = bool(tl)
    if not arrays["lanes_centers_masks"].any():
        raise ValueError("no lane centers")
    return arrays, route


def actor(a, i):
    typ = str(a.get("type", a.get("object_type", "VEHICLE"))).upper()
    typ = {"CYCLIST": "BICYCLE", "BIKE": "BICYCLE", "CAR": "VEHICLE"}.get(typ, typ)
    return NS(
        track_token=str(a.get("id", i)),
        tracked_object_type=NS(name=typ),
        center=NS(x=a["position"][0], y=a["position"][1], heading=a["heading"]),
        velocity=xy(a.get("velocity", [0, 0])),
        box=NS(length=a["length"], width=a["width"]),
    )


class DriveRL(StatePolicy):
    def load_model(self):
        torch.set_num_threads(1)
        torch.manual_seed(0)
        self.req = json.loads(Path(os.environ["DRIVERL_REQUEST"]).read_text())
        self.fork = self.req["switch"]
        self.frames = {
            x["frame"]: x
            for x in json.loads(Path(self.req["plans"]).read_text())["predictions"]
            if x["frame"] <= self.fork
        }
        self.active = False
        self.history = []
        self.last = None
        n = self.req["update"]
        tag = {2400: "teacher", 3800: "selfplay"}[n]
        root = Path(os.environ["DRIVERL_HOME"]) / "release"
        a = load_driverl_agent_for_nuplan(
            config_path=str(root / f"configs/driverl_{tag}.yaml"),
            checkpoint_path=str(root / f"checkpoints/checkpoint_{n}.pt"),
            device="cpu",
        )
        assert a.checkpoint_update == n and a.frame_time_interval == 0.2
        self.model = a.agent
        a.engine_config.nuplan_bicycle_wheelbase = 2 * REAR
        a.engine_config.nuplan_bicycle_rear_axle_to_center = REAR
        a.engine_config.nuplan_bicycle_max_steering_angle = 0.6
        self.builder = DriveRLNuPlanFeatureBuilder(
            history_steps=a.agent_config.history_steps,
            history_sample_interval=0.2,
            num_goal_positions=a.env_config.num_goal_positions,
            enable_occupancy_grid=a.env_config.enable_occupancy_grid,
            domain_randomization=a.engine_config.domain_randomization,
        )
        self.search = NuPlanTTSSelector(
            agent=a.agent,
            env_config=a.env_config,
            engine_config=a.engine_config,
            frame_time_interval=0.2,
            max_agents=self.builder.config.max_agents,
            device=torch.device("cpu"),
            num_candidates=self.req["K"],
            gamma=a.tts_gamma,
        )
        self.single = copy.copy(self.search)
        self.single.num_candidates = 1
        self.single.num_random_samples = 0
        print("DRIVERL_READY", n, self.req["K"], flush=True)

    def get_camera_configs(self):
        return {}

    def get_waypoint_dt(self):
        return 0.2 if self.active else 0.1

    def get_trajectory_time_horizon(self):
        return STEPS * 0.2 if self.active else 6.4

    def preserves_trajectory_timing(self):
        return self.active

    def supports_warmup_inference(self):
        return True

    def perceive(self, env, frame_id):
        e = env.get_ego_state()
        h = e["heading"]
        rear = e["position"][:2] - REAR * unit(h)
        v = e["speed"]
        w = acc = 0.0
        if self.last is not None:
            u, t = self.last
            w = np.angle(np.exp(1j * (h - t))) * 10
            acc = (v - u) * 10
        self.last = v, h
        dyn = NS(
            angular_velocity=w,
            rear_axle_velocity_2d=xy([v, 0]),
            rear_axle_acceleration_2d=xy([acc, 0]),
        )
        state = NS(
            time_us=frame_id * 100000,
            rear_axle=NS(x=rear[0], y=rear[1], heading=h),
            tire_steering_angle=np.arctan2(2 * REAR * w, max(v, 0.5)),
            dynamic_car_state=dyn,
            car_footprint=NS(vehicle_parameters=NS(length=EGO_LENGTH_M, width=EGO_WIDTH_M)),
        )
        obs = NS(
            tracked_objects=[
                actor(x, i) for i, x in enumerate(env.agent_states) if not x.get("is_ego")
            ]
        )
        self.history = (self.history + [(state, obs)])[-10:]

    def prepare_input(self, images, ego_state, scenario_data, frame_id):
        self.active = frame_id >= self.fork
        if frame_id <= self.fork:
            old = self.frames[frame_id]
            diff = np.linalg.norm(np.asarray(ego_state["position"][:2]) - old["ego_position"][:2])
            yaw = abs(np.angle(np.exp(1j * (ego_state["heading"] - old["ego_heading"]))))
            print("PREFIX", frame_id, diff, yaw, flush=True)
            assert diff <= 0.05 and yaw <= 0.01, "prefix divergence"
        if not self.active:
            return old
        states, obs = zip(*self.history)
        assert states[-1].time_us == frame_id * 100000
        if "_execution_steering_angle_rad" in ego_state:
            states[-1].tire_steering_angle = ego_state["_execution_steering_angle_rad"]
        features = map_input(scenario_data, ego_state, frame_id, self.builder.config)
        history = NS(ego_states=states, observations=obs)
        sc = self.builder.build(NS(history=history, navsafe_map=features))
        return sc, frame_id

    @torch.no_grad()
    def run_inference(self, model_input):
        if not self.active:
            return dict(trajectory=np.asarray(model_input["selected_ego"], np.float32))
        sc, f = model_input
        s = self.single
        idx = 0
        if self.req["K"] > 1:
            seed = derive_tts_sample_seed(0, self.req["token"], f * 100000)
            best = self.search.select_action(sc, sample_seed=seed)
            idx = int(best.selected_candidate)
            action = best.selected_action
        else:
            action = s.propose_candidate_actions(sc)[0]
        print(
            "DRIVERL_DECISION",
            f,
            idx,
            *action.flatten().tolist(),
            int(sc.npc_mask_all[0, :, -1].sum()),
            flush=True,
        )
        bg = s._state_from_scenario(sc)
        ego = TensorRolloutState(**{k: getattr(bg, k)[:, :1] for k in bg.__dataclass_fields__})
        for j in range(STEPS):
            if j:
                action = s.propose_candidate_actions(sc)[0]
            ego = advance_tensor_rollout_state(
                ego,
                action.reshape(1, 1, 2),
                s.dynamics_model,
                agent_mask_next=ego.agent_masks[:, :, -1:],
                frame_drop_next=torch.ones_like(ego.frame_drop_mask[:, :, -1:]),
            )
            bg = s._advance_background_ctra(bg)
            s._update_scenario_from_state(sc, s._combine_ego_and_background(ego, bg))
        yaw = ego.orientations[0, 0, -STEPS:].numpy()
        center = ego.positions[0, 0, -STEPS:].numpy() + REAR * (unit(yaw).T - [1.0, 0.0])
        speeds = ego.velocities[0, 0, -STEPS:].norm(dim=-1).numpy()
        assert np.isfinite(center).all() and np.isfinite(speeds).all()
        return dict(trajectory=center[:, [1, 0]], trajectory_speeds_mps=speeds)

    def parse_output(self, model_output, ego_state):
        return model_output
