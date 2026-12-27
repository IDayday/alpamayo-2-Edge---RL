"""Replay *features only* on captured CAL histories after a derivative-side failure."""
from resident import Tape,es
from behavior import Observer
from jobs import *
import torch,numpy as np,tempfile
def replay(job):
    d=O/'native'/job
    with claim(d):
        g=js(d/'result.json');out=d/g['attempt']
        prev=out/'tangents.json'
        first=out/'first_window.json'
        if prev.exists():
            if js(prev)['n']!=1 or not (out/'tangent_error.log').exists():return
            if not first.exists():prev.rename(first)
        prefix=js(first) if first.exists() else None
        if g['status']!='done' or g['fallback']:raise RuntimeError('ineligible calibration')
        records=list(lines(out/'queries.jsonl'))
        if not records:raise RuntimeError('no captured inputs')
        if (out/'decisions.jsonl').exists():
            (out/'decisions.jsonl').rename(out/('interrupted_'+str(time.time_ns())+'.jsonl'))
        if prefix:
            first_row=next(lines(min(out.glob('interrupted_*.jsonl'),key=lambda x:x.stat().st_mtime)))
            append(out/'decisions.jsonl',first_row)
        images=np.memmap(out/'inputs.bin',mode='r',dtype=np.uint8).reshape(-1,*records[0]['shape'])
        index={}
        model=es.load(os.environ['WE_MODEL']);model.expert.load_state_dict(torch.load(checkpoint(g['parent']),map_location='cpu',weights_only=True,mmap=True))
        tape=Tape(model);tape.cal=True;tape.offset=int(g['action_offset'])
        obs=Observer(model.expert,out)
        with tempfile.TemporaryDirectory() as folder:
            path=Path(folder)/'images.npy'
            for q in records:
                guard()
                ids=[]
                for key in zip(q['ids'],q['frames']):ids.append(index.setdefault(key,len(index)))
                f=tape.frame=q['frame']
                if f<8 or (prefix and f==8):continue
                np.save(path,np.asarray(images[ids]),allow_pickle=False)
                x=es.pack(dict(hist=q['history'],ids=q['ids'],ts=q['timestamps'],rgb=path,nav=q['nav']))
                with torch.inference_mode(),torch.autocast('cuda',dtype=torch.bfloat16):
                    torch.manual_seed(q['general_seed'])
                    inp=es.hp.to_device(es.hp.prepare_model_inputs(x,model.config,model.tokenizer),'cuda')
                    model.sample_trajectories_from_data(inp,top_p=.98,temperature=.6,num_traj_samples=1,num_traj_sets=1,
                        max_generation_length=256,diffusion_kwargs=dict(inference_step=10,
                        generator=torch.Generator(device='cuda').manual_seed(q['action_seed'])),return_extra=True)
                rec=tape.record;rec['plan']=q['plan']
                rec['t0']=model.expert.action_space.estimate_t0_states(x['ego_history_xyz'].cuda(),x['ego_history_rot'].cuda())
                obs.step(rec)
                if f==8 or f%100==8:print(job,f,flush=True)
        if obs.n==0 and prefix:
            write(prev,prefix)
        else:
            obs.finish(prior=prefix)
        append(O/'recovered.jsonl',dict(job=job,at=time.time(),mode='stored input tangents only'))
if __name__=='__main__':
    authorize()
    replay(sys.argv[1])
