"""One frozen RC102 resident, native text stream and per-frame action stream."""
from common import *
import socket,traceback
import numpy as np,torch
sys.path.insert(0,str(P.parent/'plugin'))
import edge_server as es

def predict(d):
 global current,out,spec
 f=d['frame'];request=js(Path(os.environ['CURRENT']))
 if current!=(request['id'],request['out']):
  current=(request['id'],request['out']);out=Path(request['out']);spec=request['spec']
  head=spec.get('head','A')
  if head!='A':
   arm,order=head.split('_');path=SV/'training'/f'S2_{order}_N/3000.pt'if arm=='N'else WORK/'training'/head/'3000.pt'
   model.expert.load_state_dict(torch.load(path,weights_only=True,map_location='cpu',mmap=True))
 x=es.pack(d)
 switch=spec.get('switch');offset=design.V_OFFSET if spec['flow']=='v' and (switch is None or f>=switch)else 0
 with torch.inference_mode(),torch.autocast('cuda',dtype=torch.bfloat16):
  torch.manual_seed(f)
  inp=es.hp.to_device(es.hp.prepare_model_inputs(x,model.config,model.tokenizer),'cuda')
  xyz,rr,_,extra=model.sample_trajectories_from_data(inp,top_p=.98,temperature=.6,num_traj_samples=1,num_traj_sets=1,max_generation_length=256,diffusion_kwargs=dict(inference_step=10,generator=torch.Generator(device='cuda').manual_seed(f+offset)),return_extra=True)
 pose=xyz[0,0,0].float().cpu().numpy();r=rr[0,0,0].float().cpu().numpy();plan=np.column_stack([pose[:,:2],np.arctan2(r[:,1,0],r[:,0,0])]).tolist()
 append(out/'queries.jsonl',dict(frame=f,general_seed=f,action_seed=f+offset,history=d['hist'],ids=d['ids'],timestamps=d['ts'],nav=d['nav'],plan=plan,source='native'))
 return dict(plan=plan)
if __name__=='__main__':
 model=es.load(os.environ['WE_MODEL']);snap=js(P/'rcsd/rc102_long_1221/train/u10000/policy.json')['snapshot'];model.expert.load_state_dict(torch.load(snap,weights_only=True,map_location='cpu',mmap=True));current=None
 sock=socket.socket(socket.AF_UNIX,socket.SOCK_STREAM);sock.bind(os.environ['EDGE_SOCKET']);sock.listen(2);print('ready',flush=True)
 while True:
  with sock.accept()[0]as con,con.makefile('rb')as rx:
   for line in rx:
    try:res=predict(json.loads(line))
    except Exception:traceback.print_exc();res=dict(error=traceback.format_exc())
    try:con.sendall((json.dumps(res,allow_nan=False)+'\n').encode())
    except BrokenPipeError:break
