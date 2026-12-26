"""One model socket per lane. No changes to NavSafe's clock or replay boundary."""

from jobs import *
import runpy
import torch, numpy as np
import edge_server as es
from edge_server import hp, pack
from research.compatibility.p456.runtime import load_before_query
def sampling_seeds(episode,frame):return int(frame),int(frame)

f_current = [0]


@torch.inference_mode()
def native_predict(model, d, episode):
    x = pack(d)
    general_seed, action_seed = sampling_seeds(episode,d["frame"])
    torch.manual_seed(general_seed)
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
                "generator": torch.Generator(device="cuda").manual_seed(action_seed),
            },
            return_extra=True,
        )
    pose = xyz[0, 0, 0].float().cpu().numpy()
    r = rr[0, 0, 0].float().cpu().numpy()
    a = np.column_stack([pose[:, :2], np.arctan2(r[:, 1, 0], r[:, 0, 0])])
    return {"plan": a.tolist()}


def predict(m, d):
    global episode, current, out, suffix_started
    f = d["frame"]
    if f == 0 or (f == 148 and os.environ.get("PROPOSER") == "1"):
        episode = js(Path(os.environ["CURRENT"]))
        out = Path(episode["out"])
        suffix_started=False
    head = episode["head"] if f==0 else None
    model = m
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
        effective_head=next((h["head"] for h in rows("heads") if h["run"]==resolve_run(spec(current)["run"]) and h["step"]==spec(current)["step"]),current),
        source_run=resolve_run(spec(current)["run"]),
                    )
                ),
                file=log,
            )
    switch=episode.get('switch_frame')
    actual_offset=sampling_seeds(episode,f)[1]-f
    if switch not in ('',None) and f>=int(switch) and not suffix_started:
        with (out/'events.jsonl').open('a') as log:
            print(json.dumps(dict(event='suffix_noise_started',frame=f,assignment=episode['assignment'],actual_offset=actual_offset,head=current)),file=log)
        suffix_started=True
    res = native_predict(m, d, episode)
    frames = [
        max(0, f + dt)
        for cam in (0, 1, 2, 3, 5, 6)
        for dt in ((-20, -10, -5, -1, 0) if cam in (1, 6) else (-10, -1, 0))
    ]
    record = dict(
        frame=f,
        head=current,
        effective_head=next((h["head"] for h in rows("heads") if h["run"]==resolve_run(spec(current)["run"]) and h["step"]==spec(current)["step"]),current),
        source_run=resolve_run(spec(current)["run"]),
        seed=sampling_seeds(episode,f)[0],
        general_seed=sampling_seeds(episode,f)[0],
        action_seed=sampling_seeds(episode,f)[1],
        action_offset=int(actual_offset),
        prefix_offset=int(episode["action_offset"]),suffix_offset=int(episode["suffix_offset"]),assignment=episode["assignment"],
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
