"""Optional historical 128-update adaptive exploration step after R-CSD batch 60.

Collect raw observations once with the v60 policy. Reuse its KV states for all
proposal groups. Train with the original eight-way R-CSD objective.
"""

import argparse
import json
import os
import random
import time
from pathlib import Path

import torch

from common import js, put, save, sha
from edge_model import gradient
from rcsd_actor import boot, check, episode, terminate
from rcsd_fit import assign, load, loss
from rcsd_online import online
from rcsd_rules import Rules, Scene, check_targets

from .encode import capture
from .loss import context
from .model import build_policy, step
from .schedule import DEFAULTS, settings

SEED = 122060


def select(rows):
    rng = random.Random(SEED)
    strata = {}
    for name, n in [
        ("off_drivable", 7),
        ("contact_at_fault", 7),
        ("contact_not_at_fault", 2),
        ("success", 8),
    ]:
        ids = sorted(
            t
            for t, x in rows.items()
            if ("success" if x["metrics"]["success"] else x["termination"]["reason"]) == name
        )
        strata[name] = rng.sample(ids, n)
    hard = [t for name, ts in strata.items() if name != "success" for t in ts]
    hard.sort(key=lambda t: rows[t]["frames"]["scored"])
    return hard[:8] + strata["success"] + hard[8:][::-1]


def budget(bad):
    return 8 if bad < 4 else 16 if bad < 6 else 32 if bad < 8 else 64


def proposal_noise(seed, level, device):
    g = torch.Generator(device=device).manual_seed(seed + level * 101)
    z = torch.randn((8, 64, 2), device=device, generator=g)
    if not level:
        return 1.3 * z
    # Keep two unbiased samples. The other six probe braking, acceleration, passing on either side and yielding.
    scale = (0.85, 1.15, 1.5)[(level - 1) % 3]
    offset = z.new_tensor(
        [[0, 0], [0, 0], [-1, 0], [0.7, 0], [0, 0.65], [0, -0.65], [-0.6, 0.55], [-0.6, -0.55]]
    )
    decay = torch.linspace(1, 0, 64, device=device)[None, :, None]
    return z * scale + offset[:, None, :] * decay


@torch.no_grad()
def generate(p, d, z):
    grid = torch.linspace(0, 1, 11, device=z.device).view(11, 1, 1)
    x = z.clone()
    with torch.autocast("cuda", dtype=torch.bfloat16):
        for i in range(10):
            x = x + (grid[i + 1] - grid[i]) * p.actor.batch_velocity(
                p.m, d, x, grid[i : i + 1].expand(len(z), -1, -1)
            )
    assert x.isfinite().all()
    return x


def augment(base, bad, rep, y, extra, seed):
    # New positives may replace a fallback, never the verified direct repair of a bad source.
    mask = bad & ~rep
    if not extra or not mask.any():
        return base
    if base is None:
        assert bad.all() and not rep.any()
        result = dict(
            target=y.clone(), bad=bad.clone(), fresh=~bad, repaired=rep.clone(), dest=[-1] * 8
        )
    else:
        result = {k: (v.clone() if torch.is_tensor(v) else list(v)) for k, v in base.items()}
    rng = random.Random(seed)
    for i in mask.nonzero().flatten().tolist():
        result["target"][i] = rng.choice(extra)
        result["dest"][i] = -1
    return result


def explore(p, row, scene, seed, adaptive=True):
    d = context(row, p.master.device)
    z = proposal_noise(seed, 0, "cuda")
    u = generate(p, d, z)
    r = Rules(scene, p.m.action_space, [dict(row, actions=u)])
    b, rep, y = [v[0].detach().cpu() for v in check_targets(r)]
    base = assign(b, rep, y, random.Random(seed))
    k = budget(int(b.sum())) if adaptive else 8
    extra = []
    used = 8
    if (b & ~rep).any():
        for level in range(1, k // 8):
            u2 = generate(p, d, proposal_noise(seed, level, "cuda"))
            r2 = Rules(scene, p.m.action_space, [dict(row, actions=u2)])
            b2, _, _ = check_targets(r2, steps=0)
            ok = ~b2[0]
            with torch.no_grad():
                _, _, v, *_ = r2.evaluate(u2)
                ok &= ((v >= 0) | ~r2.live).all(1)
            extra.extend(u2[ok].cpu().unbind(0))
            used += 8
            if len(extra) >= 2:
                break
    expanded = augment(base, b, rep, y, extra, seed)
    return dict(
        source=z.cpu(),
        base=base,
        expanded=expanded,
        stats=dict(
            groups=1,
            plans=used,
            expanded=int(used > 8),
            bad=int(b.sum()),
            mixed=int(base is not None),
            no_positive=int(b.all() and not rep.any()),
            rescued=int(base is None and expanded is not None),
            new_positive=int(bool(extra)),
            reassigned=int((b & ~rep).sum()) if extra else 0,
        ),
    )


def predict(flow, z, work, rng, length):
    raw, plan = capture(flow, z, return_plan=True)
    if z["frame"] >= 8 and z["tick"] + 40 < length:
        save(work / f"{z['frame']}.pt", raw)
    return plan


def targets(p, work, slot):
    scene = Scene(work / "map.npz", "cuda")
    files = []
    for path in sorted(work.glob("[0-9]*.pt"), key=lambda x: int(x.stem)):
        row = load(path)
        f = row["frame"]
        h = min(64, scene.horizon(row["tick"]))
        if h < 40:
            continue
        seed = SEED + slot * 100000 + f
        proposal = explore(p, row, scene, seed)
        if proposal["expanded"] is None:
            continue
        group = dict(
            {k: row[k] for k in ("pos", "mask", "n", "kv")},
            **proposal["expanded"],
            source=proposal["source"],
            horizon=h,
        )
        dest = work / f"target_{f}.pt"
        save(dest, group)
        files.append(dest.name)
    return files


def collect(p, root, plan, gpu, port):
    if online(port):
        raise RuntimeError("Renderer port already in use")
    renderer = boot(root, gpu, port)
    try:
        for _ in range(420):
            check(root)
            if renderer.poll() is not None:
                raise RuntimeError("NuRec exited")
            if online(port):
                break
            time.sleep(1)
        else:
            raise TimeoutError(port)
        for slot, t in enumerate(plan["tokens"]):
            check(root)
            d = root / "cases" / t
            work = root / "cache" / t
            done = d / "labeled.json"
            if done.exists():
                if js(done)["source"] != plan["source"]:
                    raise ValueError("Wrong bootstrap head")
                continue
            episode(p.actor, d, work, gpu, port, t, SEED + slot, root, predictor=predict)
            files = targets(p, work, slot)
            put(done, dict(source=plan["source"], files=files))
            print("LABELS", t, len(files), flush=True)
    finally:
        terminate(renderer)


def batches(stream, seed):
    if not stream:
        raise ValueError("No eligible candidate groups")
    rng = random.Random(seed)

    def cycle():
        while True:
            block = stream.copy()
            rng.shuffle(block)
            yield from block

    visits = cycle()
    for _ in range(64):
        yield [next(visits) for j in range(12)]


def fit(p, root, plan, cfg):
    for phase in range(2):
        files = []
        for t in plan["tokens"][phase::2]:
            files.extend(
                root / "cache" / t / x for x in js(root / "cases" / t / "labeled.json")["files"]
            )
        seed = SEED + phase * 1000000
        for i, group in enumerate(batches(files, seed)):
            check(root)
            n = phase * 64 + i + 1
            p.m.zero_grad(set_to_none=True)
            values = []
            for j, file in enumerate(group):
                g = torch.Generator(device="cuda").manual_seed(seed + 100 * n + j)
                value = loss(p, load(file), g)
                (value / len(group)).backward()
                values.append(value.detach())
            lr = 3e-6 * min(1.0, n / 10)
            norm = step(p, gradient(p), lr, cfg["clip_grad"])
            print(
                json.dumps(
                    dict(k=n, grad=norm, lr=lr, loss=float(torch.stack(values).mean())),
                    allow_nan=False,
                ),
                flush=True,
            )
    path = root / "head.pt"
    save(path, p.export(p.snapshot()))
    put(
        path.with_suffix(".json"),
        dict(sha256=sha(path), source=plan["source"], phase="explore", updates=128),
    )


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("evaluation", type=Path)
    ap.add_argument("output", type=Path)
    ap.add_argument("--head", type=Path, required=True)
    ap.add_argument("--gpu", type=int, default=0)
    ap.add_argument("--port", type=int, default=52600)
    args = ap.parse_args()
    cfg = settings(DEFAULTS)
    torch.set_num_threads(1)
    torch.cuda.set_device(args.gpu)
    os.environ["NAVSAFE_EVAL_SEED"] = "0"
    meta = js(args.evaluation / "policy.json")
    digest = sha(args.head)
    if meta["head_sha256"] != digest or meta["seed"] != 0 or len(set(meta["tokens"])) != 280:
        raise ValueError("Expected this v60 head on 280 native seed-0 episodes")
    rows = {
        t: js(args.evaluation / "episodes" / t / "results/scenarios" / t / "navsafe_metrics.json")
        for t in meta["tokens"]
    }
    if not all(m["status"] == "scored" and m["scenario"]["token"] == t for t, m in rows.items()):
        raise ValueError("Incomplete or mismatched evaluation")
    plan = dict(source=digest, tokens=select(rows))
    root = args.output.resolve()
    root.mkdir(parents=True, exist_ok=True)
    if (root / "plan.json").exists() and js(root / "plan.json") != plan:
        raise ValueError("Different bootstrap inputs")
    if (root / "head.json").exists():
        raise FileExistsError("Already finished")
    put(root / "plan.json", plan)
    p = build_policy(args.head, digest, cfg)
    collect(p, root, plan, args.gpu, args.port)
    fit(p, root, plan, cfg)


if __name__ == "__main__":
    main()
