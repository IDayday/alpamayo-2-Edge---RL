"""Native Edge camera and pose history for the NavSafe SensorPolicy contract."""

import os
import tempfile
from pathlib import Path

import cv2
import numpy as np
from navsafe.policy.sensor.utils.frames import (
    crop_to_navsim_aspect,
    renderer_bgr_to_rgb,
)
from navsafe.policy.sensor.vla_client import navsim_command_one_hot
from navsafe.policy.sensor_policy import SensorPolicy
from navsafe.utils.camera_utils import NAVSIM_CAM_CONFIGS

CAMS = ("CAM_L0", "CAM_F0", "CAM_R0", "CAM_L2", "CAM_R2")


class Resident:
    def __init__(self, path):
        import socket

        self.sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        self.sock.settimeout(300)
        self.sock.connect(path)
        self.f = self.sock.makefile("rb")

    def request(self, payload):
        import json

        self.sock.sendall((json.dumps(payload, allow_nan=False) + "\n").encode())
        r = json.loads(self.f.readline())
        if "error" in r:
            raise RuntimeError(r["error"])
        a = np.asarray(r["plan"], dtype="float32")
        print(
            "EDGE_FRAME",
            payload["frame"],
            payload["nav"],
            __import__("hashlib").sha256(a.tobytes()).hexdigest()[:16],
            flush=True,
        )
        return r

    def close(self):
        self.f.close()
        self.sock.close()


class Edge(SensorPolicy):
    def __init__(self, checkpoint_path, config_path=None, **kw):
        super().__init__(checkpoint_path, config_path=config_path, **kw)
        self.tmp = tempfile.TemporaryDirectory(dir="/dev/shm")
        self.frame = -1
        self.poses = {}
        self.images = {}
        cv2.setNumThreads(1)

    def load_model(self):
        self.model = self.client = Resident(os.environ["EDGE_SOCKET"])

    def perceive(self, env, frame_id):
        if frame_id == 0:
            self.poses.clear()
            self.images.clear()
            capture = env.get_camera_images

            def cache(config):
                images = capture(config)
                if images:
                    packed = []
                    for cam in CAMS:
                        rgb = renderer_bgr_to_rgb(crop_to_navsim_aspect(images[cam]))
                        if cam == "CAM_F0":
                            h, w = rgb.shape[:2]
                            cy, cx = h // 2, w // 2
                            dx = round(w * 1545 / 1920 * np.tan(np.deg2rad(15)))
                            dy = round(dx * 9 / 16)
                            tele = rgb[cy - dy : cy + dy, cx - dx : cx + dx]
                        packed.append(cv2.resize(rgb, (768, 432), interpolation=cv2.INTER_AREA))
                    packed.append(cv2.resize(tele, (768, 432), interpolation=cv2.INTER_AREA))
                    self.images[self.frame] = np.stack(packed)
                return images

            env.get_camera_images = cache
        self.frame = frame_id
        ego = env.get_ego_state()
        self.poses[frame_id] = [float(x) for x in ego["position"][:2]] + [float(ego["heading"])]
        self.poses.pop(frame_id - 21, None)
        self.images.pop(frame_id - 21, None)

    def get_camera_configs(self):
        # 8 replay frames, then a policy query every 5 simulation ticks.
        if self.frame >= 0 and self.frame not in (0, 4, 5) and self.frame % 5 not in (2, 3):
            return {}
        return {k: NAVSIM_CAM_CONFIGS[k] for k in CAMS}

    def prepare_input(self, images, ego_state, scenario_data, frame_id):
        assert self.frame == frame_id and self.frame in self.images
        assert frame_id in (0, 5) or (frame_id >= 8 and (frame_id - 8) % 5 == 0)
        frames = []
        ids = []
        stamps = []
        for j, cam in enumerate([0, 1, 2, 3, 5, 6]):
            for dt in (-20, -10, -5, -1, 0) if cam in (1, 6) else (-10, -1, 0):
                frames.append(self.images[max(0, frame_id + dt)][j])
                ids.append(cam)
                stamps.append(100000 * (20 + dt))
        p = np.array([self.poses[t] for t in range(max(0, frame_id - 19), frame_id + 1)])
        p[:, 2] = np.unwrap(p[:, 2])
        if len(p) < 20:
            v = p[1] - p[0] if len(p) > 1 else np.zeros(3)
            p = np.vstack([p[0] + np.arange(len(p) - 20, 0)[:, None] * v, p])
        x = Path(self.tmp.name) / "images.npy"
        np.save(x, np.stack(frames), allow_pickle=False)
        nav = ["turn left", "go straight", "turn right", "go straight"][
            int(np.argmax(navsim_command_one_hot(ego_state)))
        ]
        return dict(rgb=str(x), ids=ids, ts=stamps, hist=p.tolist(), nav=nav, frame=frame_id)

    def run_inference(self, model_input):
        return self.client.request(model_input)

    def parse_output(self, model_output, ego_state):
        a = np.asarray(model_output["plan"], dtype=np.float32)
        assert a.shape == (64, 3) and np.isfinite(a).all()
        return {"trajectory": a[:, [1, 0]], "heading": a[:, 2]}

    def get_waypoint_dt(self):
        return 0.1

    def get_trajectory_time_horizon(self):
        return 6.4
