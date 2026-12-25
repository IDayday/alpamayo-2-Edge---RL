"""Instrumentation on the original evaluator. Observations are logged after each step."""

import os, sys, json
from pathlib import Path

base = Path(os.environ["A_PLUGIN"]) / "edge_adapter.py"
exec(compile(base.read_text(), str(base), "exec"), globals())
from navsafe.evaluation.evaluator import Evaluator
from navsafe.core.collision_actor_types import is_collidable_actor_type

old_step = Evaluator._step


def instrument(ev, *args, **kw):
    j = ev.frame
    value = old_step(ev, *args, **kw)
    state = ev.env.get_ego_state()
    entities = [
        [
            str(r["id"]),
            *map(float, (*r["position"][:2], r["heading"], r["length"], r["width"])),
            str(r["type"]),
        ]
        for r in ev.env.agent_states
        if not r.get("is_ego") and is_collidable_actor_type(r["type"])
    ]
    with (Path(os.environ["A_DEST"]) / "ticks.jsonl").open("a") as fp:
        fp.write(
            json.dumps(
                dict(
                    f=j,
                    ego=list(state["position"][:2]),
                    entities=entities,
                    control=getattr(ev, "_reactivity_control_context", None),
                ),
                default=float,
            )
            + "\n"
        )
    return value


Evaluator._step = instrument
