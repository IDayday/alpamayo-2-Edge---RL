"""Original A numerical recipe on exactly remapped N slots and rank-local full states."""
from math_runtime import *
sys.path.insert(0,str(P.parent/'plugin'))
import edge_server as es
import random,copy

def save(p,x):
 p.parent.mkdir(parents=True,exist_ok=True);tmp=p.with_suffix('.part');torch.save(x,tmp);tmp.replace(p)
def cpu(x):
 if torch.is_tensor(x):return x.detach().cpu().clone()
 if isinstance(x,dict):return {k:cpu(v)for k,v in x.items()}
 if isinstance(x,(tuple,list)):return type(x)(cpu(v)for v in x)
 return copy.deepcopy(x)
def snapshot(k,h,m):return dict(step=k,cursor=k,master=cpu(m.master),published=[cpu(x)for x in m.ps],opt=cpu(m.opt.state_dict()),mode=h.training,python=random.getstate(),numpy=np.random.get_state(),cpu=torch.get_rng_state(),cuda=torch.cuda.get_rng_state())
def commit(k,h,m,d):
 save(d/f'state_{k}_rank{rank}.pt',snapshot(k,h,m));dist.barrier()
 if rank==0:
  if k==3000:save(d/'3000.pt',{n:p.detach().cpu()for n,p in h.state_dict().items()})
  put(d/'committed.json',dict(step=k,cursor=k))
  append(d/'checkpoint_index.jsonl',dict(step=k,rank_files=[f'state_{k}_rank{r}.pt'for r in(0,1)],published=k==3000))
 dist.barrier()

def bank(part,place):
 rows=part['rows'];dim=max(feature(r['name'])['n']for r in rows);out={}
 for i,r in enumerate(rows):
  o=feature(r['name']);data=dict(kv=F.pad(o['kv'],(0,0,0,dim-o['n'])),pos=o['pos'][:,0],vs=o['vs'],blocks=o['blocks'],native=o['native'][0],s=state(o),n=torch.tensor(o['n']))
  for k,t in data.items():
   if k not in out:out[k]=torch.empty((len(rows),*t.shape),dtype=t.dtype,device=place)
   out[k][i].copy_(t)
 for k in ['ctx','alpha','base']:out[k]=torch.tensor([r[k]for r in rows],device=place)
 out['repair']=torch.tensor([r['role']=='repair'for r in rows],device=place);out['xy']=torch.tensor([r.get('xy',[])[:40]+[[0,0]]*(40-min(40,len(r.get('xy',[]))))for r in rows],device=place);out['valid']=torch.tensor([[True]*min(40,len(r.get('xy',[])))+[False]*(40-min(40,len(r.get('xy',[]))))for r in rows],device=place)
 return out

def train(name):
 if not(WORK/'NS_LOCK_PUBLISHED').exists() or name not in js(WORK/'frozen/training.json')['runs'] or (not name.startswith('NS_') and not(WORK/'READY_PUBLISHED').exists()):raise PermissionError('training not frozen and published')
 d=WORK/'training'/name
 if(d/'3000.pt').exists():return
 cfg=dict(lr=8e-6,warm=80,cool=900,steps=3000,mode='tracking',preserve=1.,cap=0)
 torch.set_num_threads(1);torch.cuda.set_device(rank);torch.manual_seed(int(name.split('_')[-1]));random.seed(int(name.split('_')[-1]));np.random.seed(int(name.split('_')[-1]))
 dist.init_process_group('nccl',timeout=datetime.timedelta(minutes=45))
 model=es.load(os.environ['WE_MODEL']);h=model.expert;h.load_state_dict(torch.load(js(P/'rcsd/rc102_long_1221/train/u10000/policy.json')['snapshot'],weights_only=True,map_location='cpu',mmap=True));m=Master(h,5)
 part=js(d/f'partition{rank}.json');place='cpu';data=bank(part,place);clock=torch.tensor(part['batches'],device=place,dtype=torch.long)
 start=js(d/'committed.json')['step']if(d/'committed.json').exists()else 0
 if start:
  v=torch.load(d/f'state_{start}_rank{rank}.pt',weights_only=False,map_location='cpu');m.master.data.copy_(v['master']);m.publish();m.opt.load_state_dict(v['opt'])
  for p,z in zip(m.ps,v['published']):p.data.copy_(z)
  h.train(v['mode']);random.setstate(v['python']);np.random.set_state(v['numpy']);torch.set_rng_state(v['cpu']);torch.cuda.set_rng_state(v['cuda'])
 put(d/f'initialization_rank{rank}.json',dict(source='RC102/u10000',seed=int(name.split('_')[-1]),resume_step=start,mode=h.training,recipe=cfg))
 for k in range(start+1,3001):
  if k%20==1:
   deadline=float(os.environ.get('H_DEADLINE','0'))
   paused=any((WORK/s).exists()for s in ('STOP','PAUSE','ABORT'))
   halt=torch.tensor(int(paused or bool(deadline and time.time()>=deadline-180)),device='cuda');dist.all_reduce(halt)
   if halt.item():
    commit(k-1,h,m,d);break
  b={n:t.index_select(0,clock[k-1]).cuda(non_blocking=True)for n,t in data.items()};loss,terms=step_loss(h,b,denoising_ids(4,k),cfg);loss.backward();gn=m.step(rate(k,cfg));append(d/f'steps_rank{rank}.jsonl',dict(k=k,rank=rank,loss=float(loss.detach()),terms=terms.tolist(),gnorm=float(gn),lr=rate(k,cfg),batch=part['batches'][k-1],phase=denoising_ids(4,k,'cpu').tolist(),optimizer_step=float(m.opt.state[m.master]['step'])))
  if k%500==0:commit(k,h,m,d)
 dist.destroy_process_group()
 if not(d/'3000.pt').exists():raise InterruptedError('temporary allocation drained at full paired checkpoint')
if __name__=='__main__':
 import signal
 deadline=float(os.environ.get('H_DEADLINE','0'))
 if deadline:
  def expired(*_):raise InterruptedError('temporary resource hard boundary; last committed paired state retained')
  signal.signal(signal.SIGALRM,expired);signal.setitimer(signal.ITIMER_REAL,max(.01,deadline-time.time()-120))
 sys.path.insert(0,str(P.parent/'plugin'));rank=int(os.environ['LOCAL_RANK'])
 if rank==0:
  with lock(WORK/'training'/sys.argv[1]/'train.lock'):train(sys.argv[1])
 else:train(sys.argv[1])
