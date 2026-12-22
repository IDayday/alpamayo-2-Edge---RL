"""The control policy and the student image history observe the same simulation."""

import json
import os
import shutil
from pathlib import Path

from edge_adapter import CAMS, NAVSIM_CAM_CONFIGS
from rc102_tree import Tree
from rcsd_sensor import Capture


class TreeSensor(Tree):
    def load_model(self):
        super().load_model()
        self.camera = Capture("none")
        self.out = Path(os.environ["RCSD_WORK"])
        self.selected = set(self.req["frames"])
        self.render = {max(0, t + delta) for t in self.selected for delta in (-20, -10, -5, -1, 0)}

    def get_camera_configs(self):
        if not hasattr(self, "camera") or self.camera.frame < 0 or self.camera.frame in self.render:
            return {k: NAVSIM_CAM_CONFIGS[k] for k in CAMS}
        return {}

    def perceive(self, env, frame_id):
        super().perceive(env, frame_id)
        self.camera.perceive(env, frame_id)
        with (self.out / "poses.jsonl").open("a") as fp:
            print(json.dumps([frame_id, *self.camera.poses[frame_id]]), file=fp)

    def prepare_input(self, images, ego_state, scenario_data, frame_id):
        if frame_id in self.selected:
            z = self.camera.prepare_input(images, ego_state, scenario_data, frame_id)
            dest = self.out / f"{frame_id}.npy"
            shutil.copyfile(z["rgb"], dest)
            z["rgb"] = str(dest)
            (self.out / f"{frame_id}.json").write_text(json.dumps(z))
        return super().prepare_input(images, ego_state, scenario_data, frame_id)
