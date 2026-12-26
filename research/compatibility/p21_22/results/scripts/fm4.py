"""Pair only action noise across experts. Reuse the native prefix inside each frame."""

from cache import *
import copy, numpy as np
from research.reference.supervision import lqr


def options(k):
    return dict(inference_step=10, generator=torch.Generator(device="cuda").manual_seed(k))


@torch.inference_mode()
def main(stage, step, rank, total):
    authorize()
    inputs = {
        (r["scene"], r["frame"]): r for r in lines(Path(os.environ["H"]) / "inputs/rows.jsonl")
    }
    names = [j["head"] for j in rows("fm4") if j["stage"] == stage and int(j["step"])==step and not blocked(j["head"]) and not alias(spec(j["head"])["run"])]
    if not names:
        for row in rows('keep')[rank::total]:
            d=O/'fm4'/stage/str(step)/row['row']
            with claim(d):
                write(d/'samples.json',[])
                mark(d,dict(stage=stage,head='joint',job=row['row']),'fm4','referenced',0,0)
        return
    model = edge_server.load(os.environ["WE_MODEL"])
    orig = model._sample_actions
    experts = {}
    saved = []

    def select(h):
        if h not in experts:
            while source(h) == "new" and not checkpoint(h).exists():
                guard()
                time.sleep(2)
            net = copy.deepcopy(model.expert)
            net.load_state_dict(state(h))
            experts[h] = net
            while len(experts) > 4:
                victim = next(k for k in experts if k != h)
                del experts[victim]
        model.expert = experts[h]

    def memo(*args, **kwargs):
        saved.append(args[:6])
        return orig(*args, **kwargs)

    model._sample_actions = memo
    for row in rows("keep")[rank::total]:
        guard()
        c, f = row["row"].split("@")
        f = int(f)
        d = O / "fm4" / stage / str(step) / row["row"]
        job = dict(stage=stage, head="joint", job=row["row"])
        with claim(d):
            if complete(d):
                continue
            mark(d, job, "fm4", "running", 0, 1)
            r = inputs[c, f]
            ctx = torch.tensor(r["ctx"], device="cuda", dtype=torch.float64)[None]
            tasks = names.copy()
            data = []

            def add(h, k, v, cmd, src):
                data.append(
                    dict(
                        head=h,
                        run=spec(h)["run"],step=step,
                        case=c,
                        frame=f,
                        seed=k,
                        cmd=np.stack([cmd[1:6], cmd[6:]], axis=-1).tolist(),
                        speed=float(cmd[0]),
                        xy=v.tolist(),
                        valid=r["ctx"][31:36],
                        source=src,
                    )
                )

            if False:
                p = Path(os.environ["H15"]) / "B/samples" / f"{c}_{f}.npz"
                old = np.load(p, allow_pickle=False) if p.exists() else None
                if old is not None and int(old["seeds"][0]) == 62001:
                    for j in range(4):
                        add("root", 62001 + j, old["xy"][0, j], old["cmd"][0, j], "Stage1.5")
                else:
                    tasks.append("root")
            x = edge_server.pack({k: r[k] for k in ("frame", "hist", "rgb", "ids", "ts", "nav")})
            saved.clear()
            select(tasks[0])
            torch.manual_seed(f)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                hp = edge_server.hp
                inp = hp.to_device(
                    hp.prepare_model_inputs(x, model.config, model.tokenizer), "cuda"
                )
                xyz, *_ = model.sample_trajectories_from_data(
                    inp,
                    top_p=0.98,
                    temperature=0.6,
                    num_traj_samples=1,
                    num_traj_sets=1,
                    max_generation_length=256,
                    diffusion_kwargs=options(62001),
                    return_extra=True,
                )
            hist = [inp[k][:, -1] for k in ("ego_history_xyz", "ego_history_rot")]
            for h in tasks:
                select(h)
                for k in range(62001, 62005):
                    if k == 62001 and h == tasks[0]:
                        v = xyz[0, 0, 0, :, :2]
                    else:
                        with torch.autocast("cuda", dtype=torch.bfloat16):
                            acts = orig(*saved[0], options(k))
                            pose, _ = model.expert.action_space.action_to_traj(acts, *hist)
                            v = pose[0, :, :2]
                    z, pace = lqr(v.double()[None], ctx)
                    cmd = torch.cat((pace, z[:, :, 0], z[:, :, 1]), 1)[0].cpu().numpy()
                    add(h, k, v.float().cpu().numpy(), cmd, stage.upper())
            write(d / "samples.json", data)
            mark(d, job, "fm4", "done", len(data), 1)
            print(row["row"], flush=True)


if __name__ == "__main__":
    main(sys.argv[1], *map(int, sys.argv[2:]))
