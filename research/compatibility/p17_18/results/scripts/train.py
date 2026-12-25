"""Native paired supervision and independent, fully restored ten-step branches."""
from cache import *
import random, numpy as np, copy, gzip
import torch.distributed as dist
from contextlib import contextmanager


def save(path,value):
    temp=path.with_suffix('.part')
    torch.save(value,temp)
    temp.replace(path)

def cpu(value):
    if torch.is_tensor(value):return value.detach().cpu().clone()
    if isinstance(value,dict):return {k:cpu(v) for k,v in value.items()}
    if isinstance(value,list):return [cpu(v) for v in value]
    if isinstance(value,tuple):return tuple(cpu(v) for v in value)
    return copy.deepcopy(value)

def rng():
    return dict(python=random.getstate(),numpy=np.random.get_state(),cpu=torch.get_rng_state(),cuda=torch.cuda.get_rng_state())

def set_rng(value):
    random.setstate(value['python']);np.random.set_state(value['numpy'])
    torch.set_rng_state(value['cpu']);torch.cuda.set_rng_state(value['cuda'])

@contextmanager
def isolated(seed=None):
    saved=rng()
    if seed is not None:
        random.seed(seed);np.random.seed(seed%(2**32));torch.manual_seed(seed)
    try:yield
    finally:set_rng(saved)

def snapshot(step):
    return dict(master=cpu(m.master),opt=cpu(m.opt.state_dict()),rng=rng(),step=step,
                train=h.training,ids=learn.denoising_ids(4,step).cpu(),clock=step,
                published='FP32 master published into native BF16 parameters')

def restore(saved):
    m.master.data.copy_(saved['master']);m.publish()
    m.opt.load_state_dict(copy.deepcopy(saved['opt']))
    m.opt.zero_grad(set_to_none=True)
    for p in m.ps:p.grad=None
    h.train(saved['train']);set_rng(saved['rng'])

def batch(keys,storage=data if 'data' in globals() else None):
    storage=data if storage is None else storage
    ix=torch.tensor([addr[k] for k in keys],device='cuda')
    return {name:t.index_select(0,ix) for name,t in storage.items()}

def step(job,slots,trial,k,block):
    seq=slots[(k-1)*8+rank*4:(k-1)*8+rank*4+4]
    seed=int(job['seed'])+k*1009+rank*1000003
    random.seed(seed);np.random.seed(seed%(2**32));torch.manual_seed(seed)
    ww=[weights(s,trial) for s in seq]
    primary=[s['row_alt'] if trial=='B' and s['is_donor'] else s['row'] for s in seq]
    b=batch(primary)
    ids=learn.denoising_ids(4,k)
    old=m.master.detach().clone()
    loss,terms,_=splitloss(h,b,ids)
    scale=torch.tensor([wa+wb if trial=='B' else wa for wa,wb in ww],device='cuda')
    (loss*scale).sum().div(4).backward()
    raw=[]
    for i,s in enumerate(seq):
        alt=trial=='B' and bool(s['is_donor'])
        raw.append(dict(rank=rank,slot=i,row=s['row'],row_alt=s['row_alt'],
                        primary_row=primary[i],w_A=ww[i][0],w_B=ww[i][1],
                        loss_A=None if alt else loss[i].item(),loss_B=loss[i].item() if alt else None,
                        terms_A=None if alt else terms[i].tolist(),terms_B=terms[i].tolist() if alt else None))
    extra=[i for i,s in enumerate(seq) if trial=='U' and s['is_donor']]
    if extra:
        with isolated(seed+7919):
            bb=batch([seq[i]['row_alt'] for i in extra])
            ll,tt,_=splitloss(h,bb,ids)
            (ll*.5).sum().div(4).backward()
            for j,i in enumerate(extra):raw[i].update(loss_B=ll[j].item(),terms_B=tt[j].tolist())
    g=torch.cat([p.grad.detach().flatten() for p in m.ps]).float()
    for p in m.ps:p.grad=None
    dist.all_reduce(g);m.master.grad=g.mul_(.5)
    norm=torch.nn.utils.clip_grad_norm_([m.master],1.,error_if_nonfinite=True)
    rate=learn.rate(k,cfg);m.opt.param_groups[0]['lr']=rate
    m.opt.step();m.opt.zero_grad(set_to_none=True);m.publish()
    gathered=[None,None];dist.all_gather_object(gathered,raw)
    return dict(run=job['head'],head=job['head'],block=block,trial=trial,step=k,rate=rate,
                ids=ids.tolist(),gnorm=norm.item(),clip=min(1.,1./(norm.item()+1e-6)),
                update=(m.master-old).norm().item(),denom=8,slots=[v for rr in gathered for v in rr],
                extra_forward_rows=len(extra),time=time.time(),
                memory_allocated=torch.cuda.memory_allocated(),memory_reserved=torch.cuda.memory_reserved())


def probe_setup(job):
    own,peers=probes(job)
    j=dict(job,branches=' '.join(own+peers),keep_panel='0')
    pairs=sorted(((meta,r) for meta,r in panel(j,[],book,ts,tune) if meta['role']=='repair'),
                 key=lambda x:((own+peers).index(x[0]['branch']),int(x[0]['frame'])))
    probe_data=bank([r for _,r in pairs],probe_padding)
    prob={b:[float(meta['prob']) for meta,r in pairs if meta['branch']==b] for b in own+peers}
    return pairs,probe_data,prob

@torch.no_grad()
def measure(job,block,trial,pairs,probe_data,root=False):
    values={};records=[]
    with isolated():
        was_training=h.training;h.eval()
        for phase in phases(block):
            phase_values=[]
            for offset in range(0,len(pairs),4):
                bb={name:t[offset:offset+4] for name,t in probe_data.items()}
                metas=[meta for meta,r in pairs[offset:offset+4]]
                missing=any((meta['branch'],int(meta['frame']),phase) not in root_costs for meta in metas)
                if not root or missing:
                    _,terms,_=splitloss(h,bb,learn.denoising_ids(4,phase))
                    cc=terms[:,0].tolist()
                else:cc=[root_costs[meta['branch'],int(meta['frame']),phase] for meta in metas]
                for meta,c in zip(metas,cc):
                    key=meta['branch'],int(meta['frame']),phase
                    c=root_costs.get(key,c) if root else c
                    phase_values.append(c)
                    records.append(dict(head=job['head'],block=block,trial=trial,phase=phase,
                                        branch=meta['branch'],frame=int(meta['frame']),prob=float(meta['prob']),C=float(c),
                                        source='historical root dense' if root and key in root_costs else 'native splitloss C',time=time.time()))
            values[phase]=phase_values
        h.train(was_training)
    costs={}
    p0,p1=phases(block)
    for i,(meta,r) in enumerate(pairs):costs.setdefault(meta['branch'],[]).append((values[p0][i]+values[p1][i])*.5)
    return costs,records


def append(path,records):
    with path.open('a',buffering=1) as f:
        for r in records:print(json.dumps(r,allow_nan=False),file=f)


def checkpoint_committed(job,d,k,log,updates):
    save(d/f'resume_{k}_rank{rank}.pt',snapshot(k))
    dist.barrier()
    if rank==0:
        write(d/f'log-{k}.json',log)
        write(d/'log.json',log)
        write(d/'progress.json',dict(step=k,optimizer_updates=updates,committed_updates=k))
        if k in (50,100):save(d/f'{k}.pt',{name:p.detach().cpu() for name,p in h.state_dict().items()})
        write(d/'committed.json',dict(step=k,optimizer_updates=updates,log=f'log-{k}.json'))
        mark(d,job,'train','done' if k==100 else 'running',k,2)
        print(job['head'],k,'updates',updates,flush=True)
    dist.barrier()
    if rank==0:
        for path in d.glob('resume_*_rank*.pt'):
            if not path.name.startswith(f'resume_{k}_'):path.unlink()
    dist.barrier()



def train(job):
    global m
    d=O/'train'/job['head'];d.mkdir(parents=True,exist_ok=True)
    random.seed(int(job['seed']));np.random.seed(int(job['seed']));torch.manual_seed(int(job['seed']))
    h.load_state_dict(root);m=learn.Master(h,5);h.train()
    slots=paired_slots(job,rows('order'))
    start=0;log=[];updates=0
    if (d/'committed.json').exists():
        committed=js(d/'committed.json')
        saved=torch.load(d/f"resume_{committed['step']}_rank{rank}.pt",map_location='cpu',weights_only=False)
        restore(saved);start=committed['step']
        if rank==0:log=js(d/committed['log']);updates=committed['optimizer_updates']
    elif (d/f'resume_rank{rank}.pt').exists():
        saved=torch.load(d/f'resume_rank{rank}.pt',map_location='cpu',weights_only=False)
        restore(saved);start=saved['step']
        if rank==0:log=js(d/'log.json');updates=js(d/'progress.json')['optimizer_updates']
    if rank==0:
        savecsv(d/'slots.csv',slots);mark(d,job,'train','running',start,2)
    if job['arm'] not in ('L','G'):
        attempt=d/('steps-'+str(time.time_ns())+'.jsonl')
        for k in range(start+1,101):
            guard(d);record=step(job,slots,job['arm'],k,(k-1)//10+1)
            if rank==0:log.append(record);append(attempt,[dict(record,committed=True)])
            updates+=1
            if k%10==0:checkpoint_committed(job,d,k,log,updates)
        return
    if rank==0:
        pairs,probe_data,prob=probe_setup(job)
        with isolated():
            current=snapshot(start);h.load_state_dict(root)
            root_per_block={};root_rows=[]
            for block in range(start//10+1,11):
                root_per_block[block],rr=measure(job,block,'root',pairs,probe_data,root=True);root_rows+=rr
            restore(current)
        append(d/'probe_rows.jsonl',root_rows)
    for block in range(start//10+1,11):
        initial=snapshot((block-1)*10)
        costs={};traces={}
        if rank==0:costs['root']=root_per_block[block]
        for trial in ('Z','A','U','B'):
            restore(initial)
            td=d/'trials'/str(block)/trial;td.mkdir(parents=True,exist_ok=True)
            if (td/'done.json').exists():
                restore(torch.load(td/f'rank{rank}.pt',map_location='cpu',weights_only=False))
                if rank==0:
                    costs[trial]=js(td/'costs.json');traces[trial]=js(td/'steps.json')
                continue
            trial_log=[]
            for k in range(block*10-9,block*10+1):
                guard(d);record=step(job,slots,trial,k,block)
                if rank==0:trial_log.append(record);append(td/'raw_steps.jsonl',[record])
            save(td/f'rank{rank}.pt',snapshot(block*10))
            dist.barrier()
            if rank==0:
                costs[trial],rr=measure(job,block,trial,pairs,probe_data)
                append(d/'probe_rows.jsonl',rr)
                write(td/'costs.json',costs[trial]);write(td/'steps.json',trial_log)
                write(td/'done.json',dict(block=block,trial=trial,updates=10,time=time.time()))
                traces[trial]=trial_log
            dist.barrier()
        selection=[None]
        if rank==0:
            pick,scores=choose(job,costs,prob)
            selection[0]=pick
            append(d/'decisions.jsonl',[dict(head=job['head'],block=block,pick=pick,
                     phases=list(phases(block)),**scores,time=time.time())])
        dist.broadcast_object_list(selection,src=0);pick=selection[0]
        selected=torch.load(d/'trials'/str(block)/pick/f'rank{rank}.pt',map_location='cpu',weights_only=False)
        restore(selected)
        if rank==0:
            log.extend(traces[pick])
            append(d/'block_trials.jsonl',[dict(head=job['head'],block=block,trial=t,
                   selected=t==pick,updates=10,time=time.time()) for t in ('Z','A','U','B')])
        updates+=40
        checkpoint_committed(job,d,block*10,log,updates)
        if rank==0:
            for path in (d/'trials'/str(block)).glob('*/rank*.pt'):path.unlink()
        dist.barrier()

if __name__=='__main__':
    authorize();rank=int(os.environ['LOCAL_RANK']);torch.cuda.set_device(rank)
    dist.init_process_group('nccl',device_id=torch.device('cuda',rank))
    job=next(j for j in rows('train') if j['head']==sys.argv[1])
    d=O/'train'/job['head']
    with claim(d) if rank==0 else __import__('contextlib').nullcontext():
        dist.barrier()
        if not complete(d):
            slots=paired_slots(job,rows('order'))
            local=[s for s in slots if s['rank']==rank]
            keys=sorted({k for s in local for k in (s['row'],s['row_alt'])})
            padding=max(int(s['pad_length']) for s in local)
            pp=[None,None];dist.all_gather_object(pp,padding);probe_padding=max(pp)
            addr={key:i for i,key in enumerate(keys)}
            data=bank([sample(key) for key in keys],padding)
            h=expert();root=state('root');root_costs={}
            if rank==0 and job['arm'] in ('L','G'):
                for r in js(O/'root_probes.json'):
                    root_costs[r['branch'],int(r['frame']),int(r['phase'])]=float(r['C'])
            train(job)
    dist.destroy_process_group()
