"""Frozen-parent native conditions and original command tangent weights."""
from math_runtime import *
sys.path.insert(0,str(P.parent/'plugin'))
import edge_server as es

def capture(model,d):
 x=es.pack(d);slot={};blocks=[];out=[];vs=[];raw=model._sample_actions
 hooks=[model.expert.expert.layers[-5].register_forward_pre_hook(lambda m,args:blocks.append(args[0].detach())),model.expert.action_out_proj.register_forward_hook(lambda m,args,r:(out.append(args[0].detach()),vs.append(r.reshape(1,64,2).detach()))and None)]
 def sample(cache,n,pos,mask,*a,**kw):
  ans=raw(cache,n,pos,mask,*a,**kw);slot.update(n=n,pos=pos.cpu(),native=ans.float().reshape(1,64,2).cpu(),kv=torch.stack([torch.stack([l.keys[0,:,:n],l.values[0,:,:n]])for l in cache.layers[-5:]]).bfloat16().cpu());return ans
 model._sample_actions=sample
 try:
  f=d['frame'];torch.manual_seed(f)
  with torch.inference_mode(),torch.autocast('cuda',dtype=torch.bfloat16):
   inp=es.hp.to_device(es.hp.prepare_model_inputs(x,model.config,model.tokenizer),'cuda');model.sample_trajectories_from_data(inp,top_p=.98,temperature=.6,num_traj_samples=1,num_traj_sets=1,max_generation_length=256,diffusion_kwargs=dict(inference_step=10,generator=torch.Generator(device='cuda').manual_seed(f)),return_extra=True)
   t0=model.expert.action_space.estimate_t0_states(x['ego_history_xyz'].cuda(),x['ego_history_rot'].cuda())
  slot.update(blocks=torch.cat(blocks).cpu(),vs=torch.cat(vs).cpu(),feat=torch.cat(out).float().mean(0).cpu(),t0={k:v.cpu()for k,v in t0.items()})
 finally:
  model._sample_actions=raw
  for h in hooks:h.remove()
 return slot

def context(q):
 ticks=q['ticks'];a=ticks[0];theta=a['heading'];xy=np.array([r['position'][:2]for r in ticks])-a['position'][:2];xy=xy@np.array([[math.cos(theta),-math.sin(theta)],[math.sin(theta),math.cos(theta)]])
 st=np.column_stack([xy,[math.remainder(r['heading']-theta,2*math.pi)for r in ticks],[r['speed']for r in ticks]])
 delta=a.get('controller_pre')
 if delta is None:
  previous=q['previous']
  if previous and 'commanded_steering'in previous['control']:delta=-.6*previous['control']['commanded_steering']
  elif q['frame']==8 and (previous is None or previous['control'].get('execution_mode')=='replay'):delta=0.
  else:raise ValueError('missing actual pre-controller steering state')
 commands=[[r['control']['commanded_steering'],r['control']['commanded_acceleration']]for r in ticks]
 return [delta]+st.ravel().tolist()+sum(commands,[])+[1]*5+[r['control']['target_speed_mps']for r in ticks]

def materialize(request):
 global model
 if (WORK/'labels'/request['name']).with_suffix('.json').exists():return
 if 'cached'not in request['source']and model is None:
  model=es.load(os.environ['WE_MODEL']);model.expert.load_state_dict(torch.load(js(P/'rcsd/rc102_long_1221/train/u10000/policy.json')['snapshot'],map_location='cpu',weights_only=True,mmap=True))
 o=feature(request['source']['cached'])if'cached'in request['source']else capture(model,js(request['source']['payload']))
 row=dict(name=request['name'],owner=request['owner'],role='repair',f=request['frame'],ctx=context(request),xy=[])
 _,_,alpha,base,_=jactrl([(row,1.)],[o]);row.update(alpha=alpha[0].tolist(),base=base[0].tolist())
 p=WORK/'features'/(row['name']+'.pt');p.parent.mkdir(parents=True,exist_ok=True);torch.save(o,p)
 put(WORK/'labels'/(row['name']+'.json'),row)
def run(request):
 try:
  with lock(WORK/'feature_leases'/(request['name']+'.lock')):materialize(request)
 except BlockingIOError:pass
if __name__=='__main__':
 import signal
 deadline=float(os.environ.get('H_DEADLINE','0'))
 if deadline:
  def end_grant(*_):raise InterruptedError('temporary allocation expires')
  signal.signal(signal.SIGALRM,end_grant);signal.setitimer(signal.ITIMER_REAL,max(.01,deadline-time.time()-120))
 sys.path.insert(0,str(P.parent/'plugin'))
 model=None
 for q in js(Path(sys.argv[1])):run(q)
