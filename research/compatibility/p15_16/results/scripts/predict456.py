"""One model socket per lane. No changes to NavSafe's clock or replay boundary."""

from jobs import *
import runpy
import torch, numpy as np
import edge_server as es
from edge_server import hp, pack
from research.compatibility.p456.runtime import load_before_query

f_current = [0]


@torch.inference_mode()
def native_predict(model, d):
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
    return {"plan": a.tolist()}


def predict(m, d):
    global episode, current, out
    f = d["frame"]
    if f == 0 or (f == 148 and os.environ.get("PROPOSER") == "1"):
        episode = js(Path(os.environ["CURRENT"]))
        out = Path(episode["out"])
    head = load_before_query(episode, f)
    model = m
    if f == 0:
        if hasattr(m, "virtual_raw"):
            m._sample_actions = m.virtual_raw
            m.virtual_hook.remove()
            del m.virtual_raw
        if episode["mode"] == "virtual":
            from research.compatibility.p15_16.virtual import virtual_endpoint

            delta = torch.load(
                O / "P16a" / (spec(episode["head"])["assignment"] + ".pt"),
                weights_only=True,
                map_location="cpu",
            )
            capture = []

            def hook(mod, args):
                capture.append(args[0].detach().reshape(-1, args[0].shape[-1])[-64:].clone())

            m.virtual_hook = m.expert.action_out_proj.register_forward_pre_hook(hook)
            m.virtual_raw = m._sample_actions

            def virtual_sample(*args, **kwargs):
                capture.clear()
                native = m.virtual_raw(*args, **kwargs)
                corrected = virtual_endpoint(native, capture, delta)
                with (out / "virtual.jsonl").open("a") as log:
                    print(
                        json.dumps(
                            dict(
                                frame=f_current[0],
                                head=episode["head"],
                                native=native.float().cpu().reshape(64, 2).tolist(),
                                increment=(corrected.float() - native.float())
                                .cpu()
                                .reshape(64, 2)
                                .tolist(),
                                corrected=corrected.float().cpu().reshape(64, 2).tolist(),
                                steps=len(capture),
                            )
                        ),
                        file=log,
                    )
                return corrected

            m._sample_actions = virtual_sample
    f_current[0] = f
    if head is not None:
        m.expert.load_state_dict(
            torch.load(checkpoint(head), weights_only=True, map_location="cpu", mmap=True)
        )
        current = head
        with (out / "events.jsonl").open("a") as log:
            print(
                json.dumps(
                    dict(
                        event="swap" if f == int(episode["swap_before_query"] or -1) else "initial",
                        frame=f,
                        head=current,
                    )
                ),
                file=log,
            )
    res = native_predict(m, d)
    frames = [
        max(0, f + dt)
        for cam in (0, 1, 2, 3, 5, 6)
        for dt in ((-20, -10, -5, -1, 0) if cam in (1, 6) else (-10, -1, 0))
    ]
    record = dict(
        frame=f,
        head=current,
        seed=f,
        history=d["hist"],
        frames=frames,
        ids=d["ids"],
        timestamps=d["ts"],
        nav=d["nav"],
        source="native",
        plan=res["plan"],
    )
    with (out / "queries.jsonl").open("a") as log:
        print(json.dumps(record), file=log)
    return res


if __name__ == "__main__":
    es.predict = predict
    runpy.run_path(str(P.parent / "plugin/resident.py"), run_name="__main__")
