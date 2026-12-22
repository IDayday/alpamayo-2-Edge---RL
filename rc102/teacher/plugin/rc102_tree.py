"""One stateful adapter for snapshot search and unmodified NavSafe re-evaluation."""

import os

import numpy as np
import rc102_drive
from navsafe.policy.state.pdm_closed import PDMClosedAdapter
from navsafe.policy.state.pdm_closed_planner.route import (
    _polyline_from_nearest_lane,
    build_lanes_from_scenario,
    extract_route_centerline,
)
from rc102_cooperation import Team, combine, crossing_risk
from rc102_drive import DriveRL

_map = None
_lanes = None
fallbacks = []


def route(road, pos, heading, frame, **kwargs):
    global _map, _lanes
    if _map is not road["map_features"]:
        _map = road["map_features"]
        _lanes = [lane for lane, _ in build_lanes_from_scenario(road)]
    result = extract_route_centerline(road, pos, heading, frame, lanes=_lanes, **kwargs)
    if result is not None and len(result) >= 2:
        return result
    xy = np.array(pos[:2])
    local = _polyline_from_nearest_lane(_lanes, ego_pos=xy, ego_heading=heading)
    if local is not None and len(local) >= 2:
        name = "short_lane"
    else:
        name = "heading"
        local = xy + np.arange(81)[:, None] * [np.cos(heading), np.sin(heading)]
    fallbacks.append((frame, name))
    print("ROUTE_FALLBACK", frame, name, flush=True)
    return local


class Tree(Team):
    def load_model(self):
        super().load_model()
        fallbacks.clear()
        self.fallbacks = fallbacks
        rc102_drive.extract_route_centerline = route
        self.schedule = self.req["schedule"]
        self.pair = {2400: (self.model, self.builder, self.search, self.single)}
        self.events = []
        self.last_code = None

    def prepare_input(self, images, ego_state, scenario_data, frame_id):
        if frame_id < self.fork:
            return DriveRL.prepare_input(self, images, ego_state, scenario_data, frame_id)
        if frame_id == self.fork:
            old = self.frames[frame_id]
            assert (
                np.linalg.norm(ego_state["position"][:2] - np.array(old["ego_position"][:2]))
                <= 0.05
            )
            assert abs(np.angle(np.exp(1j * (ego_state["heading"] - old["ego_heading"])))) <= 0.01
        self.active = True
        code = next(c for frame, c in reversed(self.schedule) if frame <= frame_id)
        if code != self.last_code:
            self.pdm = PDMClosedAdapter("none")
            if code in ("L", "R"):
                # Directional proposals keep the centerline, the native scorer and emergency braking.
                from dataclasses import replace

                from navsafe.policy.state.pdm_closed import PDMPlanner

                sign = 1 if code == "L" else -1
                cfg = self.pdm._cfg
                self.pdm._cfg = replace(
                    cfg,
                    lateral_offsets=(0.0, sign * 1.8, sign * 3.3),
                    idm_policies=cfg.idm_policies[::2],
                )
                self.pdm._planner = PDMPlanner(self.pdm._cfg)
            self.pdm.load_model()
            self.last_code = code
        self.code = code
        self.mode = "drive" if code in ("D", "S") else "pdm"
        self.events.append([frame_id, code])
        print("NODE", frame_id, code, flush=True)
        di = pi = None
        if code in ("D", "S", "M", "Y"):
            n = 3800 if code == "S" else 2400
            if n not in self.pair:
                other = DriveRL("none")
                current = os.environ["DRIVERL_REQUEST"]
                try:
                    os.environ["DRIVERL_REQUEST"] = self.req["second"]
                    other.load_model()
                    assert other.req["update"] == 3800
                finally:
                    os.environ["DRIVERL_REQUEST"] = current
                self.pair[n] = (other.model, other.builder, other.search, other.single)
            self.model, self.builder, self.search, self.single = self.pair[n]
            di = DriveRL.prepare_input(self, images, ego_state, scenario_data, frame_id)
        if self.mode == "pdm":
            pi = self.pdm.prepare_input(images, ego_state, scenario_data, frame_id)
        return di, pi, ego_state

    def run_inference(self, model_input):
        if not self.active:
            return DriveRL.run_inference(self, model_input)
        di, pi, e = model_input
        drive = DriveRL.run_inference(self, di) if di is not None else None
        if self.mode == "drive":
            return drive
        plan = self.pdm.parse_output(self.pdm.run_inference(pi), e)
        if self.code in ("P", "L", "R") or plan["emergency_brake_triggered"]:
            return plan
        dt = self.pdm.get_waypoint_dt()
        assert self.code in ("M", "Y")
        risk = self.code == "Y" and crossing_risk(
            e, e["_execution_agent_states"], plan["trajectory"], dt
        )
        return combine(plan, drive, dt, e["speed"], risk)
