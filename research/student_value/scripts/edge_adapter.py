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
    # Observer only. Never pass these training-side reference labels to the policy.
    if f==8:
        j=json.loads(Path(os.environ['CURRENT']).read_text())
        if j['mode']=='cal' and int(j['action_offset'])==0:
            sd=ev.env._scenario_data
            track=str(sd['metadata'].get('sdc_id','ego'))
            truth=sd['tracks'][track]['state']
            with (dest/'logged_reference.json').open('w') as fp:
                json.dump({k:np.asarray(truth[k])[8:73].tolist() for k in ('position','heading','valid') if k in truth},fp)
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
