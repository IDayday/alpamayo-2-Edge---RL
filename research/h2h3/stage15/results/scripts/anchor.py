"""Independent ten-step Euler sampling per head with the same frame prefix and same initial noise."""

import os, sys, copy

sys.path[:0] = [os.environ["Y"], os.environ["R"]]
from common15 import *

sys.path.insert(0, str(P.parent / "plugin"))
import edge_server as es
from research.reference.supervision import lqr
import torch, numpy as np

B = O / "B"


def checksum(t):
    return hashlib.sha256(t.detach().cpu().contiguous().numpy().tobytes()).hexdigest()


def roster():
    rows = [json.loads(x) for x in (H / "inputs/rows.jsonl").open()]
    assert sha(H / "inputs/rows.jsonl") == js(O / "lock.json")["anchors"]
    return sorted(
        [r for r in rows if cases[r["scene"]]["group"] == "keep"],
        key=lambda r: (
            not (r["pilot"] and r["split"] == "audit32"),
            not (r["pilot"] and r["split"] == "audit_rest"),
            r["scene"],
            r["frame"],
        ),
    )


def spec(r):
    full = r["split"] in ("audit32", "audit_rest") and r["pilot"]
    names = ["root"] + [f"{a}_3000" for a in arms]
    if full:
        names += [f"{a}_{k}" for k in (10, 50, 100, 300, 500) for a in arms]
    if full and r["split"] == "audit32":
        names += [
            f"{a}_{k}_{part}" for k in (500, 3000) for part in ("out", "blocks") for a in arms
        ]
    return names, [
        16 if full and (x == "root" or x.endswith(("_500", "_3000"))) else 4 for x in names
    ]


def schedule(r):
    return list(range(61001, 61005)) if r["split"] == "calibrate" else list(range(62001, 62017))


def previous(r):
    for tag in ("pilot", "audit", "diag"):
        p = H / "fm" / tag / (r["scene"] + "_" + str(r["frame"]) + ".npz")
        if p.is_file():
            v = dict(np.load(p, allow_pickle=False))
            if list(v["seed"]) == schedule(r)[:4]:
                assert str(v["row_hash"]) == signature(r)
                return v


def main():
    guard(B)
    torch.cuda.set_device(0)
    torch.set_num_threads(1)
    target = B / "samples"
    target.mkdir(exist_ok=True)
    tmp = B / "leases"
    tmp.mkdir(exist_ok=True)
    roster0 = [r for r in roster() if not (r["pilot"] and r["split"] in ("audit32", "audit_rest"))]
    roster0.sort(
        key=lambda r: (
            r["scene"] not in js(O / "plan/limits.json")["events"],
            r["scene"],
            r["frame"],
        )
    )
    heads = js(B / "heads.json")
    m = es.load(os.environ["WE_MODEL"])
    experts = {}

    def get(a):
        if a in experts:
            return experts[a]
        v = heads["_".join(a.split("_")[:2])]
        path = Path(v["path"])
        assert sha(path) == v["sha"]
        state = torch.load(path, map_location="cpu", mmap=True, weights_only=True)
        layer = a.split("_")[2:]
        x = copy.deepcopy(experts.get("root", m.expert))
        if layer:
            sub = {
                k: t
                for k, t in state.items()
                if (
                    k.startswith("action_out_proj.")
                    if layer[0] == "out"
                    else k.startswith(
                        ("expert.norm.", *["expert.layers." + str(i) + "." for i in range(23, 28)])
                    )
                )
            }
            assert len(sub) == (2 if layer[0] == "out" else 41), len(sub)
            state = dict(x.state_dict(), **sub)
        assert all(t.dtype == state[k].dtype for k, t in x.state_dict().items())
        x.load_state_dict(state, strict=True)
        if not layer or a == "root":
            # Deepcopy of the root carries its pre-hook. Register once.
            pass
        experts[a] = x
        return x

    m.expert = get("root")
    orig = m._sample_actions
    save_args = []
    noisy = []

    def memo(*args, **kwargs):
        assert not kwargs
        save_args.append(args[:6])
        return orig(*args)

    m._sample_actions = memo

    def hook(mod, args):
        if not noisy:
            noisy.append(args[0].detach().clone())

    m.expert.action_in_proj.register_forward_pre_hook(hook)

    @torch.inference_mode()
    def run(r, out, test=False):
        start = time.time()
        f = r["frame"]
        c = r["scene"]
        names, counts = spec(r)
        seeds = schedule(r)[: max(counts)]
        assert sha(Path(r["rgb"])) == r["expected"]
        x = es.pack({k: r[k] for k in ("frame", "hist", "rgb", "ids", "ts", "nav")})
        ctx = torch.tensor(r["ctx"], device="cuda", dtype=torch.float64)[None]

        def generate(k):
            m.expert = experts["root"]
            noisy.clear()
            save_args.clear()
            torch.manual_seed(f)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                inp = es.hp.to_device(es.hp.prepare_model_inputs(x, m.config, m.tokenizer), "cuda")
                xyz, _, _, extra = m.sample_trajectories_from_data(
                    inp,
                    top_p=0.98,
                    temperature=0.6,
                    num_traj_samples=1,
                    num_traj_sets=1,
                    max_generation_length=256,
                    diffusion_kwargs=dict(
                        inference_step=10, generator=torch.Generator(device="cuda").manual_seed(k)
                    ),
                    return_extra=True,
                )
            assert len(save_args) == len(noisy) == 1
            return (
                xyz[0, 0, 0, :, :2],
                checksum(extra["generated_ids"]),
                checksum(noisy[0]),
                [inp[k][:, -1] for k in ("ego_history_xyz", "ego_history_rot")],
            )

        xy, text, first, hist = generate(seeds[0])
        args = save_args[0]
        cache = previous(r)
        if cache is not None:
            assert list(cache["head"]) == [heads[a]["sha"] for a in names[:5]]
            assert str(cache["text"]) == text and cache["noise"][0] == first
            assert np.array_equal(cache["xy"][0, 0], xy.float().cpu().numpy())
        cmd = np.zeros((len(names), len(seeds), 11), np.float64)
        poses = np.zeros((len(names), len(seeds), 64, 2), np.float32)
        noise = {}
        calls = 0
        used = 0
        for i, (name, n) in enumerate(zip(names, counts)):
            m.expert = get(name)
            for j, seed in enumerate(seeds[:n]):
                if cache is not None and i < 5 and j < 4 and not test:
                    cmd[i, j] = cache["cmd"][i, j]
                    poses[i, j] = cache["xy"][i, j]
                    noise[j] = cache["noise"][j]
                    used += 1
                    continue
                noisy.clear()
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    acts = orig(
                        *args,
                        dict(
                            inference_step=10,
                            generator=torch.Generator(device="cuda").manual_seed(seed),
                        ),
                    )
                    pose, _ = m.expert.action_space.action_to_traj(acts, *hist)
                v = pose[0, :, :2]
                calls += 1
                assert len(noisy) == 1 and torch.isfinite(v).all()
                h = checksum(noisy[0])
                assert noise.setdefault(j, h) == h
                z, pace = lqr(v.double().reshape(1, 64, 2), ctx)
                cmd[i, j] = torch.cat((pace, z[:, :, 0], z[:, :, 1]), 1)[0].cpu().numpy()
                poses[i, j] = v.float().cpu().numpy()
        assert (
            len(set(noise.values())) == len(seeds)
            and noise[0] == first
            and np.array_equal(poses[0, 0], xy.float().cpu().numpy())
            and np.isfinite(cmd).all()
        )
        if test:
            assert cache is not None
            np.testing.assert_allclose(cmd[:5, :4], cache["cmd"], rtol=0, atol=1e-9)
            assert np.array_equal(poses[:5, :4], cache["xy"])
        tmpout = out.with_suffix(".tmp")
        with tmpout.open("wb") as fp:
            np.savez_compressed(
                fp,
                scene=c,
                frame=f,
                names=names,
                counts=counts,
                seeds=seeds,
                cmd=cmd,
                xy=poses,
                noise=[noise[j] for j in range(len(seeds))],
                text=text,
                mask=r["ctx"][31:36],
                row=signature(r),
                elapsed=time.time() - start,
                calls=calls,
                used=used,
            )
        tmpout.replace(out)
        print(c, f, calls, used, round(time.time() - start, 2), flush=True)

    if sys.argv[1] == "smoke":
        run(
            roster0[0],
            target / (roster0[0]["scene"] + "_" + str(roster0[0]["frame"]) + ".npz"),
            True,
        )
        (B / "smoke.ok").write_text(str(time.time()))
        return
    assert (B / "smoke.ok").exists()
    for r in roster0:
        guard(B)
        key = r["scene"] + "_" + str(r["frame"])
        out = target / (key + ".npz")
        if out.exists():
            continue
        try:
            lease = lockfile(tmp / key)
        except BlockingIOError:
            continue
        with lease:
            if out.exists():
                continue
            run(r, out)


if __name__ == "__main__":
    main()
