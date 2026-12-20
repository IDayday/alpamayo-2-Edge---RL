"""Sample-level Eq. 8 targets, Eq. 9 group weighting, and streaming FM updates."""

import random
from collections import Counter

import torch
from transformers.cache_utils import DynamicCache

from common import CFG, save
from rcsd_rules import Rules, Scene, check_targets


def assign(bad, repaired, plans, rng):
    """Choose the repair first, then self, then a uniform positive on the same tick."""
    good = ~bad
    pos = torch.where(good | repaired)[0].tolist()
    if not bad.any() or not pos:
        return None
    idx = [i if not bad[i] or repaired[i] else rng.choice(pos) for i in range(len(bad))]
    return dict(
        target=plans[idx].clone(),
        bad=bad.clone(),
        fresh=good & ~repaired,
        repaired=repaired.clone(),
        dest=idx,
    )


def difficulty(m, f):
    return 1 + 9 * (m + 0.5 * f)


def load(path):
    return torch.load(path, map_location="cpu", mmap=True, weights_only=True)


def prepare(work, space, tag, seed):
    scene = Scene(work / "map.npz", "cuda")
    paths = sorted(work.glob("[0-9]*.pt"), key=lambda x: int(x.stem))
    counts = Counter(
        captured=len(paths),
        eligible=0,
        mixed=0,
        bad=0,
        repair=0,
        retarget=0,
        no_positive=0,
        all_good=0,
        learnable_bad=0,
    )
    examples = []
    rng = random.Random(seed)
    for i in range(0, len(paths), 8):
        rows = []
        for p in paths[i : i + 8]:
            row = load(p)
            if scene.horizon(row["tick"]) >= 40:
                rows.append(row)
            else:
                counts["short_invalid"] += 1
        if not rows:
            continue
        rules = Rules(scene, space, rows)
        bad, rep, outputs = [x.detach().cpu() for x in check_targets(rules)]
        for row, b, r, y in zip(rows, bad, rep, outputs, strict=True):
            counts["eligible"] += 1
            counts["bad"] += int(b.sum())
            chosen = assign(b, r, y, rng)
            if chosen is None:
                counts["no_positive" if b.any() else "all_good"] += 1
                continue
            assert torch.isfinite(chosen["target"]).all()
            counts["mixed"] += 1
            counts["learnable_bad"] += int(b.sum())
            counts["repair"] += int(r.sum())
            counts["retarget"] += int((b & ~r).sum())
            p = work / f"teach_{row['frame']}.pt"
            save(
                p,
                dict(
                    **{k: row[k] for k in ("pos", "mask", "kv", "n", "source", "frame", "index")},
                    tag=tag,
                    horizon=scene.horizon(row["tick"]),
                    **chosen,
                ),
            )
            examples.append(p.name)
        del rows, rules
    total = max(1, counts["eligible"])
    return dict(
        counts=dict(counts),
        files=examples,
        m=counts["learnable_bad"] / (total * 8),
        f=counts["no_positive"] / total,
    )


def fm_inputs(row, device, g):
    y = row["target"].to(device)
    source = row["source"].to(device)
    fresh = row["fresh"].to(device)
    z = torch.where(fresh[:, None, None], torch.randn(y.shape, device=device, generator=g), source)
    t = torch.rand((len(y), 1, 1), device=device, generator=g)
    return (1 - t) * z + t * y, t, y - z


def group_loss(pred, target, bad, horizon):
    assert 40 <= horizon <= 64 and len(bad) == 8
    loss = (pred[:, :horizon] - target[:, :horizon]).square().mean((1, 2))
    good = ~bad
    return (loss * bad).sum() / bad.sum().clamp_min(1) + CFG["good_weight"] * (
        loss * good
    ).sum() / good.sum().clamp_min(1)


def loss(pol, row, g):
    d = {k: row[k].cuda(non_blocking=True) for k in ("pos", "mask")}
    c = d["cache"] = DynamicCache()
    for j, (k, v) in enumerate(row["kv"]):
        c.update(k.cuda(non_blocking=True), v.cuda(non_blocking=True), j)
    assert c.get_seq_length() == row["n"]
    x, t, target = fm_inputs(row, "cuda", g)
    with torch.autocast("cuda", dtype=torch.bfloat16, cache_enabled=False):
        v = pol.actor.batch_velocity(pol.m, d, x, t)
    return group_loss(v, target, row["bad"].cuda(), row["horizon"])


def passes(items, seed, batch=16, repeats=10):
    rng = random.Random(seed)
    data = list(items)
    for epoch in range(repeats):
        rng.shuffle(data)
        for i in range(0, len(data), batch):
            yield epoch, data[i : i + batch]
