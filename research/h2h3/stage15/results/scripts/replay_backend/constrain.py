"""Replay logged rounded positions at every tick for failed rounded-plan checks."""

import os, sys, runpy, numpy as np
from pathlib import Path
from navsafe.env.navsafe_env import NavSafeEnv

old = NavSafeEnv.step


def step(env, action):
    import __main__

    if hasattr(__main__, "orig"):
        i = step.i
        step.i += 1
        if i >= 8:
            e = __main__.orig["executed"][i]
            h = e["heading"]
            env.set_ego_override(
                e["position"], h, e["speed_mps"] * np.array([np.cos(h), np.sin(h)])
            )
    return old(env, action)


step.i = 0
NavSafeEnv.step = step
exec(compile(Path(__file__).with_name("geo_capture.py").read_text(), "geo_capture.py", "exec"))
