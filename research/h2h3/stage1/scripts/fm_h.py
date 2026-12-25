"""Same native model path as the original resident. Reuse only a frame's unmodified prefix, not a denoising path."""

import sys, os, copy

sys.path[:0] = [os.environ["Y"], os.environ["R"]]
from common_h import *

sys.path.insert(0, str(P.parent / "plugin"))
import edge_server as es
from research.reference.supervision import lqr
import torch, numpy as np
from evaluation_h import policy


def head(a):
    if "_" not in a:
        return policy(a)
    g, k = a.split("_")
    d = (
        Y / "training" / dict(G00="local", G11="joint")[g]
        if g in ["G00", "G11"]
        else O / "training" / g
    )
    v = js(d / f"u{int(k):05}/policy.json")
    assert v["source"] == M["sha256"] and v["updates"] == int(k)
    return v


def rows_for(phase):
    p = O / "inputs/rows.jsonl"
    assert sha(p) == js(O / "frozen_predictions/input_check.json")["rows_sha256"]
    rows = [json.loads(l) for l in p.open()]
    if phase in ("pilot", "match"):
        return [
            r
            for r in rows
            if r["pilot"]
            and (r["split"] == "calibrate" or phase == "pilot" and r["split"] == "source")
        ]
    if phase in ("audit", "auditmatch"):
        return [r for r in rows if r["split"] == "audit32" and r["pilot"]]
    if phase == "diag":
        return [
            r
            for r in rows
            if r["scene"] in ["c019", "c028", "c084", "c138", "c146", "c157", "c236", "c253"]
            and r["pilot"]
        ]
    if phase == "smoke":
        return rows[:1]
    raise ValueError(phase)


def checksum(t):
    return hashlib.sha256(t.detach().cpu().contiguous().numpy().tobytes()).hexdigest()


def sample(phase, rank, world, names):
    assert (O / "FREEZE_LOCK").exists()
    torch.cuda.set_device(0)
    torch.set_num_threads(1)
    target = O / "fm" / phase
    target.mkdir(exist_ok=True, parents=True)
    rows = rows_for(phase)[rank::world]
    seeds = js(O / "frozen_predictions/schedule.json")[
        "audit32" if phase in ("audit", "auditmatch", "diag") else "calibrate"
    ]
    m = es.load(os.environ["WE_MODEL"])
    experts = {}
    digest = []
    for a in names:
        v = head(a)
        p = Path(v["snapshot"])
        assert sha(p) == v["sha256"]
        x = copy.deepcopy(m.expert)
        state = torch.load(p, map_location="cpu", mmap=True, weights_only=True)
        assert all(t.dtype == state[k].dtype for k, t in x.state_dict().items())
        x.load_state_dict(state, strict=True)
        experts[a] = x
        digest.append(v["sha256"])
    assert names[0] == "root"
    m.expert = experts["root"]
    orig = m._sample_actions
    save_args = []

    def memo(*args, **kwargs):
        assert not kwargs
        save_args.append(args[:6])
        return orig(*args)

    m._sample_actions = memo
    noisy = []

    def hook(mod, args):
        if not noisy:
            noisy.append(args[0].detach().clone())

    for x in experts.values():
        x.action_in_proj.register_forward_pre_hook(hook)

    @torch.inference_mode()
    def run(r, idx):
        f = r["frame"]
        c = r["scene"]
        key = f"{c}_{f}"
        out = target / f"{key}.npz"
        if out.exists():
            old = np.load(out)
            assert old["head"].tolist() == digest and old["seed"].tolist() == seeds
            return
        assert not (O / "STOP").exists() and sha(Path(r["rgb"])) == r["expected"]
        payload = {k: r[k] for k in ("frame", "hist", "rgb", "ids", "ts", "nav")}
        x = es.pack(payload)
        ctx = torch.tensor(r["ctx"], device="cuda", dtype=torch.float64)[None]

        def vector(xy):
            z, pace = lqr(xy.double().reshape(1, 64, 2), ctx)
            return torch.cat((pace, z[:, :, 0], z[:, :, 1]), 1)[0]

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
            assert len(save_args) == 1 and len(noisy) == 1
            return (
                xyz[0, 0, 0, :, :2],
                checksum(extra["generated_ids"]),
                checksum(noisy[0]),
                [inp[k][:, -1] for k in ("ego_history_xyz", "ego_history_rot")],
            )

        if phase == "smoke":
            xy, text0, _, _ = generate(f)
            archived = js(Y / f"sensors/root/{ts[c]}/{f}.json")["prediction"]
            err = float(abs(np.array(archived)[:, :2] - xy.float().cpu().numpy()).max())
            print("archive check", err, flush=True)
            assert err < 1e-5
        xy, text, first, hist = generate(seeds[0])
        repeat = 0.0
        if idx == 0:
            xy2, text2, noise2, _ = generate(seeds[0])
            assert first == noise2 and text == text2
            repeat = (xy2 - xy).abs().max().item()
            assert repeat < 1e-5
            if phase == "smoke":
                assert text == text0
        ctx_args = save_args[0]
        commands = []
        plans_xy = []
        checks = []
        for a in names:
            m.expert = experts[a]
            for seed in seeds:
                noisy.clear()
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    actions = orig(
                        *ctx_args,
                        dict(
                            inference_step=10,
                            generator=torch.Generator(device="cuda").manual_seed(seed),
                        ),
                    )
                    pose, _ = m.expert.action_space.action_to_traj(actions, *hist)
                v = pose[0, :, :2]
                assert torch.isfinite(v).all() and len(noisy) == 1
                plans_xy.append(v.float())
                commands.append(vector(v))
                checks.append(noisy[0])
        diff = (plans_xy[0] - xy).abs().max().item()
        assert diff < 1e-5, (diff, xy.shape)
        noise = [checksum(t) for t in checks[: len(seeds)]]
        assert len(set(noise)) == len(seeds) and noise[0] == first
        assert all(torch.equal(t, checks[j % len(seeds)]) for j, t in enumerate(checks))
        cmds = torch.stack(commands).cpu().numpy().reshape(len(names), len(seeds), 11)
        assert np.isfinite(cmds).all()
        tmp = out.with_suffix(".partial")
        with tmp.open("wb") as fp:
            np.savez(
                fp,
                head=digest,
                names=names,
                seed=seeds,
                scene=c,
                frame=f,
                group=r["group"],
                cmd=cmds,
                xy=torch.stack(plans_xy).cpu().numpy().reshape(len(names), len(seeds), 64, 2),
                mask=r["ctx"][31:36],
                text=text,
                noise=noise,
                row_hash=signature(r),
                cache_error=diff,
                repeat=repeat,
            )
        tmp.replace(out)
        print(phase, key, "diff", diff, "repeat", repeat, "time", time.time(), flush=True)

    for idx, row in enumerate(rows):
        run(row, idx)


if __name__ == "__main__":
    sample(sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), sys.argv[4:])
