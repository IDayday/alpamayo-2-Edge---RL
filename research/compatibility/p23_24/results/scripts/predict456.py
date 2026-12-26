"""One model socket per lane. No changes to NavSafe's clock or replay boundary."""

from jobs import *
import runpy
import torch, numpy as np
import edge_server as es
from edge_server import hp, pack
from research.compatibility.p456.runtime import load_before_query
from research.compatibility.p23_24.slots import sampling_seeds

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


def enable_capture(m):
    if hasattr(m,'capture_raw'):return
    m.capture_raw=m._sample_actions
    def collect(cache,n,pos,mask,*args,**kw):
        enabled=getattr(m,'capture_active',False)
        if enabled:m.capture_data=dict(blocks=[],out=[],vs=[],n=n,pos=pos)
        result=m.capture_raw(cache,n,pos,mask,*args,**kw)
        if enabled:
            data=m.capture_data
            data['native']=result.detach().clone()
            data['kv']=torch.stack([torch.stack([layer.keys[0,:,:n],layer.values[0,:,:n]]) for layer in cache.layers[-5:]])
        return result
    m._sample_actions=collect
    def before(mod,args):
        if getattr(m,'capture_active',False):m.capture_data['blocks'].append(args[0].detach().clone())
    def after(mod,args,out):
        if getattr(m,'capture_active',False):
            m.capture_data['out'].append(args[0].detach().clone())
            m.capture_data['vs'].append(out.detach().clone().reshape(1,64,2))
    m.expert.expert.layers[-5].register_forward_pre_hook(before)
    m.expert.action_out_proj.register_forward_hook(after)


def persist_capture(m,d):
    data=m.capture_data
    for key in ('blocks','out','vs'):data[key]=torch.cat(data[key],0)
    x=pack(d)
    hist=[x[k].cuda() for k in ('ego_history_xyz','ego_history_rot')]
    state=m.expert.action_space.estimate_t0_states(*hist)
    item={k:data[k].detach().cpu().contiguous() for k in ('kv','blocks','vs','pos')}
    item['kv']=item['kv'].bfloat16()
    item.update(n=int(data['n']),frame=int(d['frame']),native=data['native'].reshape(1,64,2).float().cpu(),
                feat=data['out'].float().mean(0).cpu(),t0={k:v.cpu() for k,v in state.items()},
                source_job=episode['job'],source_head=current,capture_id=episode['capture_id'])
    directory=out/'encoded';directory.mkdir(exist_ok=True)
    path=directory/(str(d['frame'])+'.pt');tmp=path.with_suffix('.part')
    torch.save(item,tmp);tmp.replace(path)
    del m.capture_data


def predict(m, d):
    global episode, current, out
    f = d["frame"]
    if f == 0 or (f == 148 and os.environ.get("PROPOSER") == "1"):
        episode = js(Path(os.environ["CURRENT"]))
        out = Path(episode["out"])
    head = load_before_query(episode, f)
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
    m.capture_active=episode['mode']=='capture'
    if m.capture_active:enable_capture(m)
    res = native_predict(m, d, episode)
    if m.capture_active:persist_capture(m,d)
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
        action_offset=int(episode["action_offset"]),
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
