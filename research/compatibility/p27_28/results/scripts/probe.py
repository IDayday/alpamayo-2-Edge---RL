"""Fixed native two-noise probes; no optimization and no changes to training targets."""
from frozen import *
branch=sys.argv[1];authorize()
tasks=[(i,j) for i,j in enumerate(rows('probe')) if j['branch']==branch]
model=None;condition=None;target=None
while tasks:
    progress=False
    for i,j in tasks[:]:
        if not ready(j['head']):continue
        d=O/'probe/rows'/str(i)
        with claim(d):
            if (d/'result.json').exists():tasks.remove((i,j));progress=True;continue
            meta=js(condition_path(branch).with_suffix('.json'))
            if meta['state']=='blocked' or blocked(j['head']):
                write(d/'result.json',dict(j,state='blocked',reason=meta.get('reason','blocked training head')))
                mark(d,j,'probe','blocked',0,0);tasks.remove((i,j));progress=True;continue
            if model is None:
                model=Frozen();condition=torch.load(condition_path(branch),map_location='cpu',weights_only=True,mmap=True)
                target=sample(meta['row'])
            model.model.expert.load_state_dict(state(j['head']))
            start=time.time();action_seed=int(condition['frame'])+int(j['action_offset'])
            native,_=model.action(condition,action_seed)
            with (O/'probe'/('forward_'+branch+'.jsonl')).open('a') as f:
                print(json.dumps(dict(task=i,head=j['head'],frame=condition['frame'],action_seed=action_seed,native=native.float().cpu().tolist(),time=time.time())),file=f)
            with torch.inference_mode():
                hist=[condition[k].cuda() for k in ('history_xyz','history_rot')]
                xyz,_=model.model.expert.action_space.action_to_traj(native,*hist)
                xy=xyz[:,:,:2].double();ctx=torch.tensor([target['ctx']],device='cuda',dtype=torch.float64)
                alpha=torch.tensor([target['alpha']],device='cuda',dtype=torch.float64)
                residual=tracker.ctrl_residual(xy,ctx)
                C=(alpha*learn.F.smooth_l1_loss(residual,torch.zeros_like(residual),beta=1.,reduction='none')).sum(-1)
                cmd,speed=tracker.lqr(xy,ctx)
            write(d/'result.json',dict(j,state='done',row=meta['row'],frame=condition['frame'],general_seed=condition['frame'],action_seed=action_seed,native=native.float().cpu().tolist(),xy=xy.cpu().tolist(),cmd=cmd.cpu().tolist(),speed=speed.cpu().tolist(),
                target=target['ctx'][21:31],valid=target['ctx'][31:36],target_speed=target['ctx'][36:41],alpha=target['alpha'],C=float(C[0]),elapsed=time.time()-start,source='shared original training input full VLM condition'))
            mark(d,j,'probe','done',1,1);tasks.remove((i,j));progress=True
    if not progress:guard();time.sleep(2)
