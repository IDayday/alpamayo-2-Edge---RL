"""Segment search over real closed-loop policy handovers. Each branch owns its own environment."""

import numpy as np
from navsafe.policy.state.pdm_closed import PDMClosedAdapter
from rc102_drive import DriveRL, unit


def crossing_risk(ego, actors, path, dt):
    """Constant-velocity screen for a crossing at the current PDM reference speed."""
    h = ego["heading"]
    ts = np.arange(1, len(path) + 1) * dt
    world = (
        np.asarray(ego["position"][:2])
        + path[:, 0, None] * unit(h + np.pi / 2)
        + path[:, 1, None] * unit(h)
    )
    for actor in actors:
        if actor.get("is_ego"):
            continue
        v = np.array(actor.get("velocity", [0, 0])[:2])
        if np.linalg.norm(v) < 0.25:
            continue
        pos = np.array(actor["position"][:2]) + ts[:, None] * v
        if (np.linalg.norm(pos - world, axis=1)[ts <= 2.5] < 3.2).any():
            return True
    return False


def combine(plan, drive, dt, current, yielding):
    """Parameterize PDM geometry by a constrained speed profile without extrapolating beyond the path."""
    xy = np.vstack(([0.0, 0.0], plan["trajectory"]))
    arc = np.r_[0, np.cumsum(np.linalg.norm(np.diff(xy, axis=0), axis=1))]
    distinct = np.r_[True, np.diff(arc) > 1e-6]
    t = np.arange(1, len(arc)) * dt
    v0 = np.asarray(plan["trajectory_speeds_mps"])
    v1 = np.interp(t, np.arange(1, 21) * 0.2, drive["trajectory_speeds_mps"])
    v = np.minimum(v0, v1).clip(min=0)
    if yielding:
        v = np.minimum(v, np.maximum(0.0, current - t * 3.8))
    s = np.cumsum(0.5 * dt * (v + np.r_[current, v[:-1]]))
    p = np.stack([np.interp(s, arc[distinct], a[distinct]) for a in xy.T], axis=-1)
    v[s > arc[-1] + 1e-4] = 0.0
    assert np.isfinite(p).all() and np.isfinite(v).all()
    return dict(trajectory=p, trajectory_speeds_mps=v)


class Team(DriveRL):
    def load_model(self):
        super().load_model()
        self.pdm = PDMClosedAdapter("none")
        self.pdm.load_model()
        self.mode = "prefix"

    def get_waypoint_dt(self):
        return (
            self.pdm.get_waypoint_dt()
            if getattr(self, "mode", "") in ("dual", "pdm")
            else super().get_waypoint_dt()
        )

    def get_trajectory_time_horizon(self):
        return (
            self.pdm.get_trajectory_time_horizon()
            if getattr(self, "mode", "") in ("dual", "pdm")
            else super().get_trajectory_time_horizon()
        )
