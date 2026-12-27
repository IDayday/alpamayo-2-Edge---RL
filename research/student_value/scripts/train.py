"""Original A learn.train body, isolated output and full 500-step resume states."""
from cache import *
import copy,random,numpy as np
import torch.distributed as dist
from contextlib import nullcontext


def save(path,value):
    tmp=path.with_suffix('.part');torch.save(value,tmp);tmp.replace(path)
def cpu(v):
    if torch.is_tensor(v):return v.detach().cpu().clone()
    if isinstance(v,dict):return {k:cpu(x) for k,x in v.items()}
    if isinstance(v,list):return [cpu(x) for x in v]
    if isinstance(v,tuple):return tuple(cpu(x) for x in v)
    return copy.deepcopy(v)
def snapshot(k,h,m):
    return dict(step=k,cursor=k,master=cpu(m.master),published=[cpu(p) for p in m.ps],opt=cpu(m.opt.state_dict()),train=h.training,python=random.getstate(),numpy=np.random.get_state(),cpu=torch.get_rng_state(),cuda=torch.cuda.get_rng_state())
def restore(v,h,m):
    m.master.data.copy_(v['master']);m.publish();m.opt.load_state_dict(v['opt'])
    for p,x in zip(m.ps,v['published']):p.data.copy_(x)
    h.train(v['train']);random.setstate(v['python']);np.random.set_state(v['numpy']);torch.set_rng_state(v['cpu']);torch.cuda.set_rng_state(v['cuda'])
    m.opt.zero_grad(set_to_none=True)
    for p in m.ps:p.grad=None

def publish(k,h,m,d,j):
    save(d/f'state_{k}_rank{rank}.pt',snapshot(k,h,m));dist.barrier()
    if rank==0:
        if k in map(int,j['save_for_eval'].split()):
            save(d/f'{k}.pt',{name:p.detach().cpu() for name,p in h.state_dict().items()})
            write(d/f'snapshot_{k}.json',dict(run=j['run'],step=k,state='ready',time=time.time(),source=j['parent'],seed=int(j['seed'])))
        write(d/'committed.json',dict(step=k,cursor=k,time=time.time()))
        with (d/'checkpoints.jsonl').open('a') as f:print(json.dumps(dict(step=k,cursor=k,published=k in map(int,j['save_for_eval'].split()),state_files=[f'state_{k}_rank{r}.pt' for r in (0,1)],retention='latest committed full state; evaluation weights immutable',time=time.time())),file=f)
        mark(d,dict(j,stage='Training'),'train','done' if k==3000 else 'running',k,2)
        print(j['run'],k,flush=True)
    dist.barrier()
    if rank==0:
        for p in d.glob('state_*_rank*.pt'):
            if int(p.name.split('_')[1])!=k:p.unlink()
    dist.barrier()

def train(run):
    d=O/'training'/run;cfg=js(d/'design.json');j=cfg['job'];os.environ['STUDENT']=j['parent']
    torch.set_num_threads(1);torch.cuda.set_device(rank);torch.manual_seed(cfg['seed'])
    dist.init_process_group('nccl',timeout=learn.datetime.timedelta(minutes=45))
    with claim(d) if rank==0 else nullcontext():
        dist.barrier()
        if complete(d) or ready(run):
            dist.destroy_process_group()
            return
        part=js(d/f'partition{rank}.json');pad=js(d/'prepared.json')['ranks'][rank]['padding']
        h=expert();h.load_state_dict(state(j["parent"]));m=learn.Master(h,5)
        # Preserve original A evaluation mode (Master changes trainable parameters only).
        place='cpu' if cfg['host_bank'] or 'host' in sys.argv[2:] else 'cuda'
        data=bank(part['rows'],pad,place)
        indices=torch.tensor(part['batches'],device=place,dtype=torch.long)
        start=0
        if (d/'committed.json').exists():
            start=int(js(d/'committed.json')['step']);restore(torch.load(d/f'state_{start}_rank{rank}.pt',map_location='cpu',weights_only=False),h,m)
        if rank==0:
            write(d/'initialization.json',dict(run=run,parent=j['parent'],seed=cfg['seed'],cache_device=place,optimizer='fresh fused AdamW' if start==0 else 'full committed AdamW/master/published/RNG restoration',resume_step=start,mode_training=h.training,source='original full A learn.order and learn.train recipe',time=time.time()))
            mark(d,dict(j,stage='Training'),'train','running',start,2)
        dist.barrier();started=time.time()
        with (d/(f'steps_rank{rank}_'+str(time.time_ns())+'.jsonl')).open('a',buffering=1) as log:
            for k in range(start+1,3001):
                if k%20==1:
                    pause=torch.tensor([0],device='cuda')
                    try:guard(d)
                    except InterruptedError:pause.fill_(1)
                    dist.all_reduce(pause)
                    if pause.item():
                        if k>start+1 and (k-1)%500:publish(k-1,h,m,d,j)
                        break
                begin=time.time();b={name:v.index_select(0,indices[k-1]).cuda(non_blocking=True) for name,v in data.items()}
                loss,features=learn.step_loss(h,b,learn.denoising_ids(4,k),cfg)
                local=features.tolist();loss.backward();gnorm=m.step(learn.rate(k,cfg))
                dist.all_reduce(features);features.div_(2)
                record=dict(run=run,k=k,rank=rank,loss=float(loss.detach()),local_stats=local,stats=features.tolist(),gnorm=float(gnorm),lr=learn.rate(k,cfg),cursor=k,batch=part['batches'][k-1],denoising_ids=learn.denoising_ids(4,k,device='cpu').tolist(),optimizer_step=float(m.opt.state[m.master]['step']),allocated=torch.cuda.memory_allocated(),reserved=torch.cuda.memory_reserved(),time=time.time(),step_elapsed=time.time()-begin,elapsed=time.time()-started)
                print(json.dumps(record,allow_nan=False),file=log)
                if k%500==0:publish(k,h,m,d,j)
        if rank==0 and ready(run):write(d/'result.json',dict(run=run,arm=j['arm'],seed=cfg['seed'],updates=3000,snapshot=str(d/'3000.pt'),parent=j['parent'],time=time.time()))
    dist.destroy_process_group()
    if not ready(run):raise InterruptedError('paused at committed update')

if __name__=='__main__':
    authorize();rank=int(os.environ['LOCAL_RANK'])
    # Adapt the original learner's runtime body; native order, loss, Master and clock are reused.
    learn.train=train;learn.train(sys.argv[1])
