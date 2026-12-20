"""Frozen native Edge sampler, shared VLM cache and a full, FP32-master action head."""

import copy
import hashlib
import os

import numpy as np
import torch
from alpamayo2_edge import helper as hp
from alpamayo2_edge.checkpoint import load_model
from torch import nn
from torch.nn.utils import parameters_to_vector as flat

from common import CFG


def unpack(xyz, rr):
    r = rr.float().cpu().numpy()
    return np.concatenate(
        (xyz[..., :2].float().cpu().numpy(), np.arctan2(r[..., 1, 0], r[..., 0, 0])[..., None]), -1
    ).astype(float)


class Flow:
    def __init__(self):
        self.model, _ = load_model(
            os.environ["WE_MODEL"],
            device="cuda",
            dtype="bfloat16",
            attn_implementation="sdpa",
            local_files_only=True,
        )
        self.model.eval().requires_grad_(False)
        proc = hp.get_processor(self.model.tokenizer, self.model.config)
        hp.get_processor = lambda *a, **k: proc
        self.m = self.model.expert
        self.ref = copy.deepcopy(self.m)
        raw = self.model._sample_actions
        self.d = None

        def sample(cache, n, pos, mask, *a, **kw):
            if self.d is not None:
                c = copy.copy(cache)
                c.layers = [copy.copy(layer) for layer in cache.layers]
                with torch.inference_mode(False), torch.no_grad():
                    for layer in c.layers:
                        layer.keys = layer.keys.clone()
                        layer.values = layer.values.clone()
                    self.d.update(cache=c, n=n, pos=pos.clone(), mask=mask.clone())
            act = raw(cache, n, pos, mask, *a, **kw)
            if self.d is not None:
                self.d["act"] = act
            return act

        self.model._sample_actions = sample

    def batch_velocity(self, m, d, x, t):
        k = len(t)
        c = copy.copy(d["cache"])
        c.layers = [copy.copy(layer) for layer in c.layers]
        for layer in c.layers:
            layer.keys = layer.keys.expand(k, -1, -1, -1)
            layer.values = layer.values.expand(k, -1, -1, -1)
        emb = m.action_in_proj(x, t).reshape(k, 64, -1)
        pos = d["pos"].expand(-1, k, -1)
        mask = d["mask"].expand(k, -1, -1, -1)
        h = m.expert(
            inputs_embeds=emb,
            position_ids=pos,
            past_key_values=c,
            attention_mask=mask,
            use_cache=True,
            is_causal=False,
        ).last_hidden_state
        return m.action_out_proj(h).float().reshape(k, 64, 2)


def fingerprint(m):
    h = hashlib.sha256()
    for x in m.state_dict().values():
        h.update(x.cpu().contiguous().view(torch.uint8).numpy().tobytes())
    return h.hexdigest()


class Policy:
    def __init__(self):
        self.actor = Flow()
        self.m = copy.deepcopy(self.actor.ref).requires_grad_(True)
        torch.manual_seed(4712)
        self.ps = list(self.m.parameters())
        self.shapes = [p.numel() for p in self.ps]
        self.master = nn.Parameter(flat(self.ps).detach().float().clone())
        self.opt = torch.optim.AdamW(
            [self.master], lr=CFG["peak_lr"], weight_decay=CFG["weight_decay"], fused=True
        )
        self.template = list(self.actor.m.named_parameters())
        assert self.master.numel() == 198769666
        assert not any(p.requires_grad for p in self.actor.model.parameters())

    @torch.no_grad()
    def snapshot(self):
        return flat(self.ps)

    @torch.no_grad()
    def publish(self, snapshot):
        for (_, p), v in zip(
            self.template, snapshot.split([p.numel() for _, p in self.template]), strict=True
        ):
            p.copy_(v.view_as(p))

    @torch.no_grad()
    def copy_master(self):
        for p, s in zip(self.ps, self.master.split(self.shapes), strict=True):
            p.copy_(s.view_as(p))

    @torch.no_grad()
    def export(self, snapshot):
        state = self.actor.ref.state_dict()
        for (k, p), b in zip(
            self.template, snapshot.split([p.numel() for _, p in self.template]), strict=True
        ):
            state[k] = b.view_as(p).cpu()
        return state


def build():
    return Policy()


def gradient(pol):
    assert all(p.grad is not None for p in pol.ps)
    return torch.cat([p.grad.detach().flatten() for p in pol.ps]).float()


def step(pol, g, lr):
    pol.master.grad = g
    norm = torch.nn.utils.clip_grad_norm_([pol.master], CFG["clip_grad"], error_if_nonfinite=True)
    pol.opt.param_groups[0]["lr"] = lr
    pol.opt.step()
    pol.opt.zero_grad(set_to_none=True)
    pol.copy_master()
    return float(norm)
