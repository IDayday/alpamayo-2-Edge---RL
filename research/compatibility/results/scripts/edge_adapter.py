"""Only log input and rollout state. All execution remains in the native evaluator."""

import os, runpy, json
from pathlib import Path

globals().update(
    {
        k: v
        for k, v in runpy.run_path(str(Path(os.environ["V"]) / "scripts/edge_adapter.py")).items()
        if not k.startswith("__")
    }
)
from navsafe.evaluation.evaluator import Evaluator

original = Evaluator._enrich_ego_state


def capture(self, ego):
    z = original(self, ego)
    if self.frame in (0, 5, 8):
        import numpy as np

        fields = {
            k: np.asarray(z[k]).tolist()
            for k in [
                "position",
                "heading",
                "speed_mps",
                "velocity",
                "acceleration",
                "angular_velocity",
            ]
            if k in z
        }
        with (Path(os.environ["A_DEST"]) / "pre.jsonl").open("a") as f:
            f.write(json.dumps(dict(frame=self.frame, state=fields), default=float) + "\n")
    return z


Evaluator._enrich_ego_state = capture
