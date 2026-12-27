"""One pass per observation, condition shared by all teacher variants. No reference to arm outcomes."""
from cache import *
from tangents import *
from transformers.cache_utils import DynamicCache
import collections
from contextlib import contextmanager

class Student:
    def __init__(self,parent):
        self.parent=parent
        self.model=edge_server.load(os.environ['WE_MODEL']);self.h=self.model.expert
        self.h.load_state_dict(state(parent));self.ps=params(self.h)
        self.raw=self.model._sample_actions
        self.capture=None;self.full={};self.memo={}
        def before(_,args):
            if self.capture is not None:self.capture['blocks'].append(args[0].detach())
        def after(_,args,x):
            if self.capture is not None:
                self.capture['out'].append(args[0].detach())
                self.capture['vs'].append(x.reshape(1,64,2).detach())
        self.h.expert.layers[-5].register_forward_pre_hook(before)
        self.h.action_out_proj.register_forward_hook(after)
        self.conditions={}
        old=Path(os.environ['OLD2728'])/'conditions'
        for p in old.glob('*/condition.json'):
            j=js(p);c,i=j['branch'].split('-')
            if j['parent']=='RC102':
                key=book['groups'][ts[c]][int(i)]
                row=next(v for v in book['samples'][key]['decisions'] if v['f']==j['frame'])
                self.conditions[row['name']]=p.parent/'condition.pt'
    @torch.no_grad()
    def condition(self,r,o):
        name=r['name'];f=r['f']
        if name in self.conditions:
            saved=torch.load(self.conditions[name],weights_only=False,mmap=True,map_location='cpu')
            cache=DynamicCache()
            for i,(k,v) in enumerate(saved['kv']):cache.update(k.cuda(),v.cuda(),i)
            return cache,saved['n'],saved['pos'].cuda(),saved['mask'].cuda() if saved['mask'] is not None else None
        msg=js(Path(js(Y/'features'/(name+'.json'))['p']))
        x=edge_server.pack(msg)
        slot=[]
        def capture(cache,n,pos,mask,*args,**kwargs):
            slot.append((cache,n,pos,mask))
            return o['native'].cuda()
        self.model._sample_actions=capture
        try:
            torch.manual_seed(f)
            hp=edge_server.hp
            with torch.autocast('cuda',dtype=torch.bfloat16):
                inp=hp.to_device(hp.prepare_model_inputs(x,self.model.config,self.model.tokenizer),'cuda')
                self.model.sample_trajectories_from_data(inp,top_p=.98,temperature=.6,num_traj_samples=1,
                   num_traj_sets=1,max_generation_length=256,diffusion_kwargs=dict(inference_step=10,
                   generator=torch.Generator(device='cuda').manual_seed(f)),return_extra=True)
        finally:self.model._sample_actions=self.raw
        return slot[0]
    @torch.no_grad()
    def student_observation(self,r,o,cond):
        cache,n,pos,mask=cond;f=int(r['f'])
        self.capture=dict(blocks=[],vs=[],out=[])
        with torch.autocast('cuda',dtype=torch.bfloat16):
            x=self.raw(cache,n,pos,mask,1,torch.device('cuda'),dict(inference_step=10,generator=torch.Generator(device='cuda').manual_seed(f)))
        t=self.capture;self.capture=None
        item=dict(blocks=torch.cat(t['blocks']).cpu(),vs=torch.cat(t['vs']).cpu(),
            native=x.float().reshape(1,64,2).cpu(),feat=torch.cat(t['out']).float().mean(0).cpu(),
            n=n,pos=pos.cpu(),t0=o['t0'],frame=f,nav=o['nav'])
        # The frozen VLM does not depend on the action head.
        dest=O/'B'/(r['name']+'.pt');dest.parent.mkdir(parents=True,exist_ok=True)
        tmp=dest.with_suffix('.part');torch.save(item,tmp);tmp.replace(dest)
        return dict(item,kv=o['kv'])
    @torch.no_grad()
    def label(self,key,r,o):
        if r['role']!='repair':return o['native'].cuda()
        if len(r['xy'])!=64:return None
        t,f,program=key.split('-')
        if key not in self.full:
            plan=js(Y/'bank/root/grid'/t/f/program/t/'plan_records.json')
            self.full[key]=[a['heading'] for a in plan['executed']]
        j=r['f'];angles=self.full[key]
        theta=torch.tensor([x-angles[j-1] for x in angles[j:j+64]],device='cuda')
        rot=torch.eye(3,device='cuda').repeat(64,1,1)
        rot[:,0,0]=rot[:,1,1]=theta.cos()
        rot[:,0,1]=-theta.sin();rot[:,1,0]=theta.sin()
        xyz=F.pad(torch.tensor(r['xy'],device='cuda',dtype=torch.float32),(0,1))
        return self.h.action_space.traj_to_action(*(x.cuda() for x in o['hist']),xyz[None],rot[None],
                         t0_states={k:v.cuda() for k,v in o['t0'].items()}).float()
    def velocity_scores(self,o,cond,x,seed,fm,cup):
        if x is None:return None,None
        cache,n,pos,mask=cond
        if fm:
            z=mix_noise(self.h,x,seed,32)
            with torch.no_grad(),torch.autocast('cuda',dtype=torch.bfloat16):
                pred=torch.cat([field(self.h,cache,n,pos,mask,xt,tm)
                    for xt,tm in zip(z['noisy_x'].split(4),z['timesteps'].split(4))])
            mse=(pred-(x-z['noise'])).square().mean((1,2)).tolist()
        else:mse=None
        if not cup:return mse,None
        z=mix_noise(self.h,x,715356+int(o['frame']))
        with torch.autocast('cuda',dtype=torch.bfloat16,cache_enabled=False):
            pred=field(self.h,cache,n,pos,mask,z['noisy_x'],z['timesteps'])
        return mse,vector(pred.square().mean(),self.ps)

def midpoints(sequence):
    n=len(sequence)
    return [sequence[int((i+.5)*n/min(n,4))]['f'] for i in range(min(n,4))]
def run_case(student,c):
    token=ts[c];parent=student.parent
    tag=O/'features_out'/parent/c
    start=time.time()
    if (tag/'complete.json').exists():return
    keep=token in book['keep']
    orders={}
    if keep:
        seq=book['keep'][token];orders['K']=[(v,1/len(seq)) for v in seq]
    else:
        for i,key in enumerate(book['groups'][token]):orders[str(i)]=learn.entries(book['samples'][key])
    cal={r['case'] for r in read(OUT/'S1/split/development.csv') if r['cal_position']}
    parent_ref=next(r for r in read(OUT/f'S1/bank/parent_{parent}.csv') if r['case']==c)
    guard_case=keep and c in cal and parent_ref['success'] in ('True','1')
    # Compute all variants of a shared sensor history together.
    table=collections.defaultdict(list)
    needed={}
    for i,seq in orders.items():
        if (tag/(i+'.json')).exists():continue
        repair=[r for r,p in seq if r['role']=='repair']
        selected=midpoints(repair)
        full=all(len(r['xy'])==64 for r in repair)
        for idx,(r,p) in enumerate(seq):
            at=selected.index(r['f']) if r['f'] in selected else -1
            table[r['name']].append((i,idx,r,p,at,full))
            needed[i]=len(seq)
    student.full.clear()
    for name,variants in table.items():
        guard()
        if all((tag/'rows'/f'{i}_{j}.json').exists() for i,j,*_ in variants):continue
        sample=variants[0][2]
        old=feature(name,'A')
        bpath=O/'B'/(name+'.pt')
        need_b=parent=='B' and not bpath.exists()
        need_full=need_b or any(cup or (at>=0 and len(r.get('xy',[]))==64)
                               for i,j,r,p,at,cup in variants)
        cond=None
        source='A retained VLM condition' if name in student.conditions else 'frozen VLM'
        if need_full:
            try:cond=student.condition(sample,old)
            except FileNotFoundError:
                if need_b:raise
                source='raw observation missing'
        if parent=='A':o=old
        elif need_b:o=student.student_observation(sample,old,cond)
        else:o=feature(name,'B')
        ob={k:t.cuda(non_blocking=True) for k,t in material(o).items()}
        b=learn.assemble([ob])
        tensors=[];entries=[]
        for i,j,r,p,at,cup in variants:
            path=tag/'rows'/f'{i}_{j}.json'
            if path.exists():continue
            repair=torch.tensor([r['role']=='repair'],device='cuda')
            ctx=torch.tensor([r['ctx']],device='cuda',dtype=torch.float32)
            if parent=='A':
                t=tune[r['owner'],name];alpha=torch.tensor([t['alpha']],device='cuda');base=torch.tensor([t['base']],device='cuda')
            else:
                alpha,base=weights([{k:(v.cuda() if torch.is_tensor(v) else
                    {a:a0.cuda() for a,a0 in v.items()} if k=='t0' else v)
                    for k,v in o.items() if k in ('native','t0','feat')}],ctx,repair)
            loss,C,z=ctrl(student.h,dict(b,alpha=alpha,ctx=ctx,repair=repair))
            out=dict(case=c,candidate=i,idx=j,frame=r['f'],role=r['role'],prob=p,
                alpha=alpha[0].tolist(),base=base[0].tolist(),ctrl=float(C.detach()),loss=float(loss.detach()),
                distance=float((p*alpha.double()*base.double().square()).sum()) if repair.item() else 0.,
                n_actions=len(r.get('xy',[])),mid=at,source=source if need_full else 'original action cache')
            index=len(tensors);tensors.append(vector(loss.sum(),student.ps,guard_case))
            if guard_case:
                for a,term in enumerate(z[0]):tensors.append(vector(term,student.ps,a!=10))
            fm=cupid=None
            if cond is not None and (at>=0 or cup):
                x=student.label(r['owner'],r,old) if repair.item() else o['native'].cuda()
                fm,cupid=student.velocity_scores(o,cond,x,716000+int(c[1:])*4+at,at>=0,cup)
            out['fm']=fm
            if cupid is not None:tensors.append(cupid)
            entries.append((path,out,index,cupid is not None))
            if len(tensors)>=12:
                flush(tensors,entries,guard_case)
        flush(tensors,entries,guard_case)
        del b,ob,o,old,cond
    for i,n in needed.items():
        rows0=[js(tag/'rows'/f'{i}_{k}.json') for k in range(n)]
        repair=[r for r in rows0 if r['role']=='repair']
        fm=[r['fm'] for r in repair if r['mid']>=0]
        ctrl_score=sum(r['ctrl']*r['prob'] for r in repair)/max(1.e-15,sum(r['prob'] for r in repair))
        write(tag/(i+'.json'),dict(case=c,candidate=i,distance=sum(r['distance'] for r in rows0),ctrl=ctrl_score,
            actions=len(repair),fm=np.mean(fm,axis=0).tolist() if fm and all(fm) else None,
            gradient=np.sum([np.array(r['g'])*r['prob'] for r in rows0],axis=0).tolist(),
            cupid=np.sum([np.array(r['cup'])*r['prob'] for r in rows0],axis=0).tolist() if all('cup' in r for r in rows0) else None))
    write(tag/'complete.json',dict(elapsed=time.time()-start,case=c,n=len(orders),parent=parent,guard=guard_case))
    print(parent,c,len(orders),time.time()-start,flush=True)

def flush(tensors,entries,guard_case):
    if not tensors:return
    pr=project(torch.stack(tensors)).tolist()
    for path,out,i,cup in entries:
        out['g']=pr[i]
        if guard_case:out['R']=pr[i+1:i+12]
        if cup:out['cup']=pr[i+1+11*int(guard_case)]
        write(path,out)
    tensors.clear();entries.clear()

if __name__=='__main__':
    authorize()
    student=Student(sys.argv[1])
    for c in sys.argv[2:]:
        with claim(O/'features_out'/student.parent/c):run_case(student,c)
