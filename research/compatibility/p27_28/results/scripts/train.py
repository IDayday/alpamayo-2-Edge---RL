"""One continuous native training path per CSV run, with immutable snapshots."""
from cache import *
import copy,random,numpy as np
import torch.distributed as dist
from contextlib import nullcontext


def save(path,value):
    tmp=path.with_suffix('.part');torch.save(value,tmp);tmp.replace(path)

def cpu(value):
    if torch.is_tensor(value):return value.detach().cpu().clone()
    if isinstance(value,dict):return {k:cpu(v) for k,v in value.items()}
    if isinstance(value,list):return [cpu(v) for v in value]
    if isinstance(value,tuple):return tuple(cpu(v) for v in value)
    return copy.deepcopy(value)

def snapshot(k):
    return dict(step=k,clock=k,ids=learn.denoising_ids(4,k).cpu(),master=cpu(m.master),
                published=[cpu(p) for p in m.ps],opt=cpu(m.opt.state_dict()),train=h.training,
                python=random.getstate(),numpy=np.random.get_state(),cpu=torch.get_rng_state(),cuda=torch.cuda.get_rng_state())

def restore(value):
    m.master.data.copy_(value['master']);m.publish();m.opt.load_state_dict(value['opt'])
    for p,v in zip(m.ps,value['published']):p.data.copy_(v)
    h.train(value['train']);random.setstate(value['python']);np.random.set_state(value['numpy'])
    torch.set_rng_state(value['cpu']);torch.cuda.set_rng_state(value['cuda'])
    m.opt.zero_grad(set_to_none=True)
    for p in m.ps:p.grad=None


def batch(keys):
    ix=torch.tensor([addr[key] for key in keys],device='cuda')
    return {name:t.index_select(0,ix) for name,t in data.items()}


def checkpoint_run(job,d,k):
    save(d/f'state_{k}_rank{rank}.pt',snapshot(k))
    dist.barrier()
    if rank==0:
        if k in (100,260):
            save(d/f'{k}.pt',{name:p.detach().cpu() for name,p in h.state_dict().items()})
            write(d/f'snapshot_{k}.json',dict(run=job['run'],step=k,state='ready',rank_states=[f'state_{k}_rank{r}.pt' for r in (0,1)],time=time.time()))
        write(d/'committed.json',dict(step=k,time=time.time()))
        mark(d,job,'train','done' if k==int(job['steps']) else 'running',k,2)
        print(job['run'],k,flush=True)
    dist.barrier()
    if rank==0:
        for path in d.glob('state_*_rank*.pt'):
            old=int(path.name.split('_')[1])
            if old not in (100,260,k):path.unlink()
    dist.barrier()


def fit(job,seq,d):
    global m
    seed=int(job['seed']);random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
    h.load_state_dict(initial_head);m=learn.Master(h,5);h.train();start=int(job['init_step'])
    if initial_state is not None:restore(initial_state)
    if (d/'committed.json').exists():
        start=int(js(d/'committed.json')['step'])
        restore(torch.load(d/f'state_{start}_rank{rank}.pt',map_location='cpu',weights_only=False))
    if rank==0:
        savecsv(d/'slots.csv',seq);write(d/'initialization.json',dict(run=job['run'],init_run=job['init_run'],init_step=int(job['init_step']),first_update=int(job['init_step'])+1,resume_step=start,optimizer='restored AdamW state' if initial_state is not None else 'fresh empty AdamW',time=time.time()));mark(d,job,'train','running',start,2)
    journal=d/(f'steps_rank{rank}_'+str(time.time_ns())+'.jsonl')
    with journal.open('a',buffering=1) as f:
        for k in range(start+1,int(job['steps'])+1):
            guard(d)
            stream=seed+1009*k+1000003*rank
            random.seed(stream);np.random.seed(stream%(2**32));torch.manual_seed(stream)
            ss=seq[(k-int(job['init_step'])-1)*8+rank*4:(k-int(job['init_step'])-1)*8+rank*4+4]
            b=batch([s['row'] for s in ss]);ids=learn.denoising_ids(4,k)
            active=torch.tensor([int(s['active']) for s in ss],device='cuda',dtype=torch.float32)
            timer0=torch.cuda.Event(enable_timing=True);timer1=torch.cuda.Event(enable_timing=True);timer0.record()
            old=m.master.detach().clone();loss,terms,_=splitloss_parts(h,b,ids)
            paired_ids=[i for i,r in enumerate(ss) if int(r['pair'])]
            paired_logs={}
            if paired_ids:
                index=torch.tensor(paired_ids,device='cuda')
                b1=batch(['alt:'+ss[i]['row'] for i in paired_ids])
                with torch.random.fork_rng(devices=[rank]):
                    _,terms1,_=splitloss_parts(h,b1,ids)
                c0=terms.index_select(0,index)[:,0];c1=terms1[:,0]
                g0=.065*(terms.index_select(0,index)[:,1]+terms.index_select(0,index)[:,2])+.15*terms.index_select(0,index)[:,3]
                g1=.065*(terms1[:,1]+terms1[:,2])+.15*terms1[:,3]
                coin=torch.tensor([int(ss[i]['coin']) for i in paired_ids],device='cuda')
                if job['arm']=='Mean':
                    control=.5*(c0+c1);w0=torch.full_like(c0,.5)
                elif job['arm']=='Coin':
                    w0=.25+.5*coin.float();control=w0*c0+(1-w0)*c1
                elif job['arm']=='Tail':
                    control=.5*(c0+c1)+.25*(c0-c1).abs()
                    w0=torch.where(c0>c1,.75,torch.where(c0<c1,.25,.5))
                else:raise ValueError(job['arm'])
                loss=loss.index_copy(0,index,control+.5*(g0+g1))
                for q,i in enumerate(paired_ids):
                    paired_logs[i]=dict(C0=float(c0[q].detach()),C1=float(c1[q].detach()),G0=float(g0[q].detach()),G1=float(g1[q].detach()),
                        control=float(control[q].detach()),regularizer=float((.5*(g0+g1))[q].detach()),weight0=float(w0[q]),weight1=float(1-w0[q]),
                        alt_seed=int(ss[i]['alt_seed']),n1=int(b1['n'][q]),path1='shared frozen RC102 input/'+ss[i]['row'])
            (loss*active).sum().div(4).backward()
            grad=torch.cat([p.grad.detach().flatten() for p in m.ps]).float()
            for p in m.ps:p.grad=None
            dist.all_reduce(grad);m.master.grad=grad.mul_(.5)
            norm=torch.nn.utils.clip_grad_norm_([m.master],1.,error_if_nonfinite=True)
            rate=learn.rate(k,cfg)*float(job['lr_scale']);m.opt.param_groups[0]['lr']=rate
            m.opt.step();m.opt.zero_grad(set_to_none=True);m.publish();timer1.record();timer1.synchronize()
            raw=[]
            for i,s in enumerate(ss):
                cc,dd,vv,ii,pp=terms[i].detach().tolist()
                raw.append(dict(rank=rank,slot=int(s['slot']),row=s['row'],sample=s['sample_name'],
                                position=int(s['position']),active=int(s['active']),n=int(b['n'][i]),
                                loss=float(loss[i].detach()),C=cc,D=dd,V=vv,I=ii,P=pp,pair=int(s["pair"]),coin=int(s["coin"]),**paired_logs.get(i,{})))
            record=dict(run=job['run'],stage=job['stage'],k=k,rank=rank,slots=raw,
                        ids=ids.tolist(),seed=stream,rate=rate,gnorm=norm.item(),
                        clip=min(1.,1./(norm.item()+1e-6)),update=(m.master-old).norm().item(),
                        denom_global=8,denom_rank=4,time=time.time(),additional_forwards=len(paired_ids),optimizer_step=float(m.opt.state[m.master]["step"]),device_update_ms=timer0.elapsed_time(timer1),
                        memory_allocated=torch.cuda.memory_allocated(),memory_reserved=torch.cuda.memory_reserved())
            print(json.dumps(record,allow_nan=False),file=f)
            if k%10==0 or k==int(job['steps']):checkpoint_run(job,d,k)

if __name__=='__main__':
    authorize();rank=int(os.environ['LOCAL_RANK']);torch.cuda.set_device(rank)
    dist.init_process_group('nccl',device_id=torch.device('cuda',rank))
    job=next(j for j in rows('train') if j['run']==sys.argv[1]);d=O/'train'/job['run']
    with claim(d) if rank==0 else nullcontext():
        dist.barrier()
        if not complete(d) and not blocked(job['run']):
            seq=read(O/'schedules'/job['run']/'slots.csv')
            keys=sorted({s['row'] for s in seq if int(s['rank'])==rank} | {'alt:'+s['row'] for s in seq if int(s['rank'])==rank and int(s['pair'])})
            padding=js(O/'schedules'/job['run']/'schedule.json')['padding'][rank]
            records=[sample(key) for key in keys]
            error=None
            try:
                if job['init_source']=='RC102':
                    initial_head=state('root');initial_state=None
                else:
                    initial_root={'new':O}[job['init_source']]
                    initial_head=torch.load(initial_root/'train'/job['init_run']/'100.pt',map_location='cpu',weights_only=True,mmap=True)
                    initial_state=torch.load(initial_root/'train'/job['init_run']/f'state_100_rank{rank}.pt',map_location='cpu',weights_only=False)
            except (FileNotFoundError,RuntimeError,KeyError,ValueError) as exc:error=type(exc).__name__+': '+str(exc)
            errors=[None,None];dist.all_gather_object(errors,error)
            if any(errors):
                if rank==0:
                    write(d/'blocked.json',dict(run=job['run'],reason='Missing original step100 model/optimizer: '+str(errors),time=time.time()))
                    mark(d,job,'train','blocked',0,0)
                dist.barrier();dist.destroy_process_group();raise SystemExit(0)
            h=expert();addr={key:i for i,key in enumerate(keys)}
            data=bank(records,padding)
            fit(job,seq,d)
    dist.destroy_process_group()
