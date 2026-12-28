"""Required native-parent GPU forward on one original repair and one retained sample."""
from math_runtime import *
sys.path.insert(0,str(P.parent/'plugin'))
import edge_server as es
if __name__=='__main__':
 part=js(SV/'training/S2_1222251_N/partition0.json');rows=[next(r for r in part['rows']if r['role']==role)for role in('repair','retain')]
 obs=[feature(r['name'])for r in rows];dim=max(o['n']for o in obs)
 batch=assemble([dict(kv=F.pad(o['kv'],(0,0,0,dim-o['n'])),pos=o['pos'][:,0],vs=o['vs'],blocks=o['blocks'],native=o['native'][0],s=state(o),n=torch.tensor(o['n']))for o in obs])
 for k in ('ctx','alpha','base'):batch[k]=torch.tensor([r[k]for r in rows],device='cuda')
 batch['repair']=torch.tensor([True,False],device='cuda');batch['xy']=torch.tensor([r.get('xy',[])[:40]+[[0.,0.]]*(40-min(40,len(r.get('xy',[]))))for r in rows],device='cuda');batch['valid']=torch.tensor([[True]*min(40,len(r.get('xy',[])))+[False]*(40-min(40,len(r.get('xy',[]))))for r in rows],device='cuda')
 model=es.load(os.environ['WE_MODEL']);h=model.expert;h.load_state_dict(torch.load(js(P/'rcsd/rc102_long_1221/train/u10000/policy.json')['snapshot'],weights_only=True,mmap=True,map_location='cpu'))
 cfg=dict(mode='tracking',preserve=1.,cap=0)
 with torch.inference_mode():
  loss,terms=step_loss(h,batch,denoising_ids(4,1),cfg)
  if not torch.isfinite(loss):raise ValueError('native contract loss nonfinite')
 put(WORK/'contract/native_forward.json',dict(state='done',roles=['repair','retain'],loss=float(loss),terms=terms.tolist(),training_global_denominator=8,forward_examples=2,forward_mean_denominator=2,new_optimizer_updates=0,mask_dimensions=5,control_dimensions=41,allocated_bytes=torch.cuda.memory_allocated(),worker=os.uname().nodename,time=time.time()))
 print('native paired role forward completed without optimizer updates')
