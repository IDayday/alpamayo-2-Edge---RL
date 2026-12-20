import hashlib
import os
import sys

import alpamayo2_edge.helper as hp
import numpy as np
import torch
from alpamayo2_edge.checkpoint import load_model

torch.set_num_threads(1)


def rot(t):
    c, s = np.cos(t), np.sin(t)
    return np.array([[c, -s], [s, c]])


def pack(d):
    p = np.asarray(d["hist"])
    xyz = np.zeros((20, 3), np.float32)
    xyz[:, :2] = (p[:, :2] - p[-1, :2]) @ rot(p[-1, 2])
    rr = np.zeros((20, 3, 3), np.float32)
    rr[:, 2, 2] = 1
    rr[:, :2, :2] = [rot(a - p[-1, 2]) for a in p[:, 2]]
    return dict(
        image_frames=torch.from_numpy(np.load(d["rgb"], allow_pickle=False))
        .permute(0, 3, 1, 2)
        .unsqueeze(1)
        .contiguous(),
        camera_indices=torch.tensor(d["ids"]),
        absolute_timestamps=torch.tensor(d["ts"]),
        ego_history_xyz=torch.from_numpy(xyz)[None],
        ego_history_rot=torch.from_numpy(rr)[None],
        nav_text=[d["nav"]],
    )


def load(path):
    model, _ = load_model(
        path, device="cuda", dtype="bfloat16", attn_implementation="sdpa", local_files_only=True
    )
    model.eval().requires_grad_(False)
    proc = hp.get_processor(model.tokenizer, model.config)
    hp.get_processor = lambda tokenizer, model_config: proc
    return model


@torch.inference_mode()
def predict(model, d):
    x = pack(d)
    seed = int(os.environ["NAVSAFE_EVAL_SEED"]) + d["frame"]
    torch.manual_seed(seed)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        inputs = hp.to_device(hp.prepare_model_inputs(x, model.config, model.tokenizer), "cuda")
        xyz, rr, _, extra = model.sample_trajectories_from_data(
            inputs,
            top_p=0.98,
            temperature=0.6,
            num_traj_samples=1,
            num_traj_sets=1,
            max_generation_length=256,
            diffusion_kwargs={
                "inference_step": 10,
                "generator": torch.Generator(device="cuda").manual_seed(seed),
            },
            return_extra=True,
        )
    pose = xyz[0, 0, 0].float().cpu().numpy()
    r = rr[0, 0, 0].float().cpu().numpy()
    a = np.column_stack([pose[:, :2], np.arctan2(r[:, 1, 0], r[:, 0, 0])])
    print(
        "EDGE_QUERY",
        d["frame"],
        d["nav"],
        extra["generated_ids"].numel(),
        hashlib.sha256(a.tobytes()).hexdigest()[:16],
        file=sys.stderr,
        flush=True,
    )
    return {"plan": a.tolist()}
