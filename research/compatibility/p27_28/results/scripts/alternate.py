"""One additional frozen training path per unique input, shared by seeds and all arms."""
from frozen import *
branch=sys.argv[1];authorize();model=None
for item in js(O/'cache_inputs'/(branch+'.json')):
    path=alternate_path(item['name']);path.parent.mkdir(parents=True,exist_ok=True)
    with claim(path.parent):
        if path.with_suffix('.json').exists():continue
        start=time.time()
        try:
            if model is None:model=Frozen()
            condition=model.condition(item)
            if item['first_probe']:
                cp=condition_path(branch);save_tensor(cp,condition)
                write(cp.with_suffix('.json'),dict(branch=branch,row=item['row'],state='done',n=condition['n'],frame=item['frame'],parent='RC102',source='original A input, full 28-layer VLM condition',time=time.time()))
            if item['train_required']:
                _,data=model.action(condition,item['frame']+460003,collect=True)
                save_tensor(path,data)
            write(path.with_suffix('.json'),dict(item,state='done',n=condition['n'],action_seed=item['frame']+460003,source='original A history and frozen RC102 full condition',additional_native_action_forwards=int(item['train_required']),elapsed=time.time()-start))
            print('alternate_done',item['row'],flush=True)
        except Exception as exc:
            reason=type(exc).__name__+': '+str(exc)
            write(path.with_suffix('.json'),dict(item,state='blocked',reason=reason,elapsed=time.time()-start))
            if item['first_probe']:
                cp=condition_path(branch);cp.parent.mkdir(exist_ok=True)
                write(cp.with_suffix('.json'),dict(branch=branch,row=item['row'],state='blocked',reason=reason))
            print('alternate_blocked',item['row'],reason,flush=True)
