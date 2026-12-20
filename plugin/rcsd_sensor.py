"""Capture privileged geometry for target generation only, after scenario edits."""

import os
from pathlib import Path

import numpy as np
from edge_adapter import Edge
from navsafe.core.collision_actor_types import is_collidable_actor_type
from navsafe.evaluation.utils.lane_proxy import (
    DrivableAreaProxy,
    build_lanes_from_scenario,
)


def dump(scene, path):
    lanes = build_lanes_from_scenario(scene)
    area = DrivableAreaProxy.from_lane_polygons(p for _, p in lanes)
    if area is None:
        raise ValueError("no drivable surface")
    tracks = scene["tracks"]
    ego = str(scene["metadata"]["sdc_id"])
    ref = tracks[ego]["state"]
    pos = np.asarray(ref["position"])[:, :2]
    actors = []
    for key, v in tracks.items():
        if str(key) == ego or not is_collidable_actor_type(v.get("type", "VEHICLE")):
            continue
        s = v["state"]
        xy = np.asarray(s["position"])[:, :2]
        a = np.ones((len(xy), 5), float)
        a[:, :2] = xy
        for j, n in enumerate(["heading", "length", "width"], 2):
            a[:, j] = np.asarray(s[n]).reshape(-1)
        valid = np.asarray(s.get("valid", np.ones(len(xy)))).reshape(-1).astype(bool)
        a[~valid] = np.nan
        actors.append(a)
    valid = np.asarray(ref.get("valid", np.ones(len(pos)))).reshape(-1).astype(bool)
    print("RCSD_GEOMETRY", len(lanes), len(actors), len(pos), valid.sum(), flush=True)
    np.savez(
        path,
        ref=pos,
        valid=valid,
        road=np.frombuffer(area.geometry.wkb, np.uint8),
        actors=np.stack(actors, axis=1) if actors else np.zeros((len(pos), 0, 5)),
    )


class Capture(Edge):
    def perceive(self, env, frame_id):
        super().perceive(env, frame_id)
        self.tick = int(env.scenario_timestep)
        if frame_id == 0:
            self.folder = Path(os.environ["RCSD_WORK"])
            dump(env.scenario_data, self.folder / "map.npz")
        # Actual positions supersede log-replay in semi-reactive and edited traffic.
        if self.tick >= 8:
            live = [
                [
                    float(a["position"][0]),
                    float(a["position"][1]),
                    float(a["heading"]),
                    float(a["length"]),
                    float(a["width"]),
                ]
                for a in env.agent_states
                if not a.get("is_ego") and is_collidable_actor_type(a.get("type"))
            ]
            np.save(
                self.folder / f"live_{self.tick}.npy", np.array(live, dtype=float).reshape(-1, 5)
            )

    def prepare_input(self, *args, **kwargs):
        data = super().prepare_input(*args, **kwargs)
        data["tick"] = self.tick
        return data
