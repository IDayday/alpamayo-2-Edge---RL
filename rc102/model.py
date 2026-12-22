"""Load a native head strictly, reset AdamW, and preserve the parent sampler."""

from pathlib import Path

import torch

from common import js, sha
from edge_model import build, fingerprint


def build_policy(path, digest, settings):
    path = Path(path)
    if sha(path) != digest:
        raise ValueError("Input head digest changed")
    record = path.with_suffix(".json")
    if record.exists() and js(record)["sha256"] != digest:
        raise ValueError("Head does not match adjacent JSON")
    p = build()
    state = torch.load(path, weights_only=True, map_location="cpu", mmap=True)
    p.m.load_state_dict(state, strict=True)
    with torch.no_grad():
        p.master.copy_(p.snapshot().float())
        p.publish(p.snapshot())
    p.opt.state.clear()
    p.opt.param_groups[0]["weight_decay"] = settings["weight_decay"]
    if fingerprint(p.actor.m) != fingerprint(p.m) or any(
        x.requires_grad for x in p.actor.model.parameters()
    ):
        raise ValueError("Expected frozen Edge encoder and identical starting heads")
    return p


def step(p, g, lr, clip):
    p.master.grad = g
    norm = torch.nn.utils.clip_grad_norm_([p.master], clip, error_if_nonfinite=True)
    p.opt.param_groups[0]["lr"] = lr
    p.opt.step()
    p.opt.zero_grad(set_to_none=True)
    p.copy_master()
    return float(norm)
