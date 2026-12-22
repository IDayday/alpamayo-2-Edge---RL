"""Run one CPU-only NavSafe search in its own simulator process."""

import argparse
import os
import runpy
import sys
from collections import OrderedDict
from pathlib import Path

from common import js

from .branches import run


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    args = parser.parse_args()
    d = args.folder.resolve()
    t = js(d / "source.json")["token"]
    os.environ["DRIVERL_REQUEST"] = str(d / "request.json")
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    from navsafe.env.navsafe_env import NavSafeEnv
    from navsafe.evaluation.evaluator import Evaluator
    from navsafe.policy.state.pdm_closed_planner.forward_sim import _active_vehicle_polygon_cache

    _active_vehicle_polygon_cache.set(OrderedDict())
    # These overrides live only in this CPU search process. Native evaluation never imports them.
    NavSafeEnv._setup_renderer_for_scenario = lambda *a, **kw: False

    def observe(self, cams):
        if cams:
            raise RuntimeError("Unexpected camera request in state search")
        return {}

    Evaluator._capture_observer_images = observe
    base = Path(os.environ["NAVSAFE_DATA_ROOT"]) / "full_test" / t / "arrow"
    recipes = Path(os.environ["NAVSAFE_ROOT"]) / "navsafe/benchmark/recipes/benchmark"
    sys.argv = [
        "rc102_tree",
        "--scenario-source",
        "py123d",
        "--py123d-data-root",
        str(base),
        "--py123d-scene-index",
        "0",
        "--render-backend",
        "nurec_grpc",
        "--model-type",
        "rc102_tree",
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
    original = Evaluator.run

    def search(self):
        run(self, d, t, base, original)
        raise SystemExit(0)

    Evaluator.run = search
    runpy.run_module("navsafe.cli.eval_entry", run_name="__main__")


if __name__ == "__main__":
    main()
