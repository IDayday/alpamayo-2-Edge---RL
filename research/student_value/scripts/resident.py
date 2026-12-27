"""Persistent single-policy native Edge service. Auxiliary tapes never affect simulator actions."""
from jobs import *
import numpy as np, torch, traceback
import edge_server as es
from tangents import mix_noise,field

class Tape:
    def __init__(self,m):
        self.raw=m._sample_actions
        self.h=m.expert
        self.capture=None
        def before(_,args):
            if self.capture is not None:self.capture['blocks'].append(args[0])
        def after(_,args,value):
            if self.capture is not None:
                self.capture['feat'].append(args[0])
                self.capture['vs'].append(value.view(1,64,2))
        self.h.expert.expert.layers[-5].register_forward_pre_hook(before)
        self.h.action_out_proj.register_forward_hook(after)
        m._sample_actions=self.sample
    def begin(self):
        self.capture=dict(blocks=[],feat=[],vs=[])
    def end(self,value):
        t={k:torch.cat(v).detach() for k,v in self.capture.items()}
        self.capture=None
        t['feat']=t['feat'].float().mean(0)
        t['native']=value.reshape(1,64,2).float()
        return t
    def sample(self,cache,n,pos,mask,batch,device,kw):
        f=self.frame
        if not self.cal or f<8:return self.raw(cache,n,pos,mask,batch,device,kw)
        if f==8 and self.offset==0:self.begin()
        value=self.raw(cache,n,pos,mask,batch,device,kw)
        exact=self.end(value) if self.capture is not None else None
        with torch.random.fork_rng(devices=[torch.cuda.current_device()]):
            self.begin()
            probe=self.end(self.raw(cache,n,pos,mask,batch,device,dict(kw,
                  generator=torch.Generator(device=device).manual_seed(715355+f))))
            noised=mix_noise(self.h,value,715356+f)
            self.begin()
            field(self.h,cache,n,pos,mask,noised['noisy_x'],noised['timesteps'])
            cupid=self.end(value)
        self.record=dict(n=int(n),pos=pos,kv=torch.stack([torch.stack([l.keys[0,:,:n],l.values[0,:,:n]])
                for l in cache.layers[-5:]]).bfloat16(),probe=probe,actual=exact,cupid=cupid,
                action=value.float(),frame=f)
        return value

def save_input(d,frames):
    arr=np.load(d['rgb'],mmap_mode='r',allow_pickle=False)
    with (out/'inputs.bin').open('ab') as fp:
        for i,key in enumerate(zip(map(int,d['ids']),frames)):
            if key not in seen:
                fp.write(arr[i].tobytes())
                seen.add(key)
    return list(arr.shape[1:])

def advance():
    global pending,observer
    if pending is None:return
    rec=pending;pending=None
    try:
        if observer is None:
            from behavior import Observer
            observer=Observer(model.expert,out)
        observer.step(rec)
    except Exception:
        with (out/'tangent_error.log').open('a') as f:traceback.print_exc(file=f)
        observer=False

def predict(d):
    global job,out,current,seen,pending,observer
    f=d['frame']
    if f==0:
        job=js(Path(os.environ['CURRENT']))
        out=Path(job['out']);seen=set();pending=observer=None
        if current!=job['head']:
            model.expert.load_state_dict(torch.load(checkpoint(job['head']),weights_only=True,map_location='cpu',mmap=True))
            current=job['head']
        append(out/'events.jsonl',dict(event='reset',head=current,frame=f))
    tape.cal=job['mode']=='cal';tape.offset=int(job['action_offset']);tape.frame=f
    if tape.cal and observer is not False:advance()
    x=es.pack(d)
    with torch.inference_mode(),torch.autocast('cuda',dtype=torch.bfloat16):
        torch.manual_seed(f)
        inp=es.hp.to_device(es.hp.prepare_model_inputs(x,model.config,model.tokenizer),'cuda')
        xyz,rr,_,extra=model.sample_trajectories_from_data(inp,top_p=.98,temperature=.6,num_traj_samples=1,
            num_traj_sets=1,max_generation_length=256,diffusion_kwargs=dict(inference_step=10,
                generator=torch.Generator(device='cuda').manual_seed(f+tape.offset)),return_extra=True)
    pose=xyz[0,0,0].float().cpu().numpy();r=rr[0,0,0].float().cpu().numpy()
    plan=np.column_stack([pose[:,:2],np.arctan2(r[:,1,0],r[:,0,0])]).tolist()
    frames=[max(0,f+dt) for cam in (0,1,2,3,5,6) for dt in
            ((-20,-10,-5,-1,0) if cam in (1,6) else (-10,-1,0))]
    log=dict(frame=f,head=current,general_seed=f,action_seed=f+tape.offset,action_offset=tape.offset,
             history=d['hist'],frames=frames,ids=d['ids'],timestamps=d['ts'],nav=d['nav'],source='native',plan=plan)
    if tape.cal:
        log['shape']=save_input(d,frames)
        if f>=8:
            rec=tape.record
            rec['plan']=plan
            rec['t0']=model.expert.action_space.estimate_t0_states(x['ego_history_xyz'].cuda(),x['ego_history_rot'].cuda())
            log.update(action=rec['action'].reshape(64,2).tolist(),probe_seed=715355+f,
                probe=rec['probe']['native'].reshape(64,2).tolist(),cup_seed=715356+f)
            pending=rec;tape.record=None
    append(out/'queries.jsonl',log)
    return dict(plan=plan)

def finish():
    global observer,pending
    if observer is not False:advance()
    if observer:observer.finish()
    observer=pending=None
    return dict(ok=True)

if __name__=='__main__':
    authorize()
    model=es.load(os.environ['WE_MODEL'])
    tape=Tape(model)
    current=pending=observer=None
    sock=socket.socket(socket.AF_UNIX,socket.SOCK_STREAM)
    sock.bind(os.environ['EDGE_SOCKET']);sock.listen(2)
    print('ready',flush=True)
    while True:
        with sock.accept()[0] as conn,conn.makefile('rb') as rx:
            for line in rx:
                try:
                    data=json.loads(line)
                    if data.get('request')=='finish':result=finish()
                    elif Path(data['rgb']).resolve().parent.parent==Path('/dev/shm'):result=predict(data)
                    else:raise PermissionError('invalid input root')
                except Exception:
                    traceback.print_exc();result={'error':traceback.format_exc()}
                try:conn.sendall((json.dumps(result,allow_nan=False)+'\n').encode())
                except BrokenPipeError:break
