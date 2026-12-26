"""Keep native perception, log controller and ego state around each step."""

import json
import os
from pathlib import Path

# Exclude the diagnostic checksum print from the original socket client.
base = Path(os.environ["A_PLUGIN"]) / "edge_adapter.py"
exec(
    compile(
        "\n".join(s for s in base.read_text().splitlines() if "hashlib" not in s), str(base), "exec"
    ),
    globals(),
)
from navsafe.evaluation.evaluator import Evaluator
from navsafe.core import controllers
import sys

dest = Path(os.environ["A_DEST"])
step = Evaluator._step
steer = controllers._lqr_steer
lateral = None


def record_steer(*args, **kwargs):
    # Read the native local on return, including the early-exit case.
    global lateral
    prior = sys.getprofile()

    def capture(frame, event, arg):
        global lateral
        if frame.f_code is steer.__code__ and event == "return":
            lateral = frame.f_locals.get("lateral_error")

    sys.setprofile(capture)
    try:
        return steer(*args, **kwargs)
    finally:
        sys.setprofile(prior)


controllers._lqr_steer = record_steer


def state(ev):
    z = ev.env.get_ego_state()
    return {
        k: np.asarray(z[k]).tolist()
        for k in (
            "position",
            "heading",
            "speed",
            "speed_mps",
            "velocity",
            "acceleration",
            "angular_velocity",
            "steering_angle",
        )
        if k in z
    }


def capture_step(ev):
    global lateral
    lateral = None
    f = ev.frame
    n = len(ev._history["actions"])
    pre = state(ev)
    angle = getattr(ev.controller, "_steering_angle", None)
    traffic = None
    if 8 <= f <= 43:
        request = json.loads(Path(os.environ["CURRENT"]).read_text())
        if request["stage"] in ("P17a",) and request["case"] == "c215":
            from shapely.geometry import Polygon

            def box(x, y, h, length, width):
                v = np.array(
                    [
                        [length / 2, width / 2],
                        [length / 2, -width / 2],
                        [-length / 2, -width / 2],
                        [-length / 2, width / 2],
                    ]
                )
                c, ss = np.cos(h), np.sin(h)
                return v @ np.array([[c, ss], [-ss, c]]) + [x, y]

            ego = ev.env.get_ego_state()
            h = float(ego["heading"])
            xy = np.asarray(ego["position"])[:2]
            cfg = ev.env._ego.cfg
            corners = box(*xy, h, cfg.ego_length, cfg.ego_width)
            polygon = Polygon(corners)
            traffic = dict(ego_polygon=corners.tolist(), actors=[], nearest_polygon_distance=None)
            for other in ev.env.agent_states:
                pos = np.asarray(other.get("position", []))[:2]
                if len(pos) != 2:
                    continue
                z = dict(
                    id=str(other.get("id", "")),
                    relative_position=(pos - xy).tolist(),
                    heading=other.get("heading"),
                    velocity=np.asarray(other.get("velocity", [])).tolist(),
                    length=other.get("length"),
                    width=other.get("width"),
                )
                if z["heading"] is not None and z["length"] and z["width"]:
                    rectangle = box(
                        *pos, float(z["heading"]), float(z["length"]), float(z["width"])
                    )
                    z["polygon"] = rectangle.tolist()
                    z["polygon_distance"] = float(polygon.distance(Polygon(rectangle)))
                    prior = traffic["nearest_polygon_distance"]
                    traffic["nearest_polygon_distance"] = (
                        z["polygon_distance"]
                        if prior is None
                        else min(prior, z["polygon_distance"])
                    )
                traffic["actors"].append(z)
    result = step(ev)
    if len(ev._history["actions"]) > n:
        metrics = ev._history["metrics"][-1]
        row = dict(
            frame=f,
            traffic=traffic,
            pre=pre,
            controller_pre=angle,
            controller_post=getattr(ev.controller, "_steering_angle", None),
            action=np.asarray(ev._history["actions"][-1]).tolist(),
            control=ev._reactivity_control_context,
            post=state(ev),
            speed=metrics.get("velocity"),
            collision=metrics.get("collision"),
            collision_at_fault=metrics.get("collision_at_fault"),
            contact_detail=metrics.get("contact_detail"),
            lateral_error=lateral,
            boundary_margin=metrics.get("boundary_margin"),
            ego_dev_m=metrics.get("ego_dev_m"),
        )
        with (dest / "ticks.jsonl").open("a") as log:
            print(json.dumps(row, default=float), file=log)
    return result


Evaluator._step = capture_step

