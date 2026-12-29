"""Explicit physical-head registry; no previous arm or parent state can leak."""
from common import *
import socket,traceback,numpy as np,torch
sys.path.insert(0,str(P.parent/'plugin'))
import edge_server as es
current=None;active_head=None

def predict(d):
 global current,out,spec,active_head
 request=js(os.environ['CURRENT']);head=request['spec'].get('head','A')
 if current!=(request['id'],request['out']):
  current=(request['id'],request['out']);out=Path(request['out']);spec=request['spec']
  if active_head!=head:
   path=head_source(head)
   model.expert.load_state_dict(torch.load(path,weights_only=True,map_location='cpu',mmap=True));active_head=head
  append(out/'head_loaded.jsonl',dict(requested=head,active=active_head,reset=True))
 f=d['frame'];switch=spec.get('switch');offset=rules.VALIDATION_OFFSET if spec['flow']=='v' and (switch is None or f>=switch) else 0
 x=es.pack(d)
 with torch.inference_mode(),torch.autocast('cuda',dtype=torch.bfloat16):
  torch.manual_seed(f);inp=es.hp.to_device(es.hp.prepare_model_inputs(x,model.config,model.tokenizer),'cuda')
  xyz,rr,_,_=model.sample_trajectories_from_data(inp,top_p=.98,temperature=.6,num_traj_samples=1,num_traj_sets=1,max_generation_length=256,diffusion_kwargs=dict(inference_step=10,generator=torch.Generator(device='cuda').manual_seed(f+offset)),return_extra=True)
 pose=xyz[0,0,0].float().cpu().numpy();r=rr[0,0,0].float().cpu().numpy();plan=np.column_stack([pose[:,:2],np.arctan2(r[:,1,0],r[:,0,0])]).tolist()
 append(out/'queries.jsonl',dict(frame=f,general_seed=f,action_seed=f+offset,history=d['hist'],ids=d['ids'],timestamps=d['ts'],nav=d['nav'],plan=plan,source='native',head=active_head));return dict(plan=plan)
if __name__=='__main__':
 model=es.load(os.environ['WE_MODEL']);sock=socket.socket(socket.AF_UNIX,socket.SOCK_STREAM);sock.bind(os.environ['EDGE_SOCKET']);sock.listen(2);print('ready',flush=True)
 while True:
  with sock.accept()[0] as con,con.makefile('rb') as rx:
   for line in rx:
    try:res=predict(json.loads(line))
    except Exception:traceback.print_exc();res=dict(error=traceback.format_exc())
    try:con.sendall((json.dumps(res,allow_nan=False)+'\n').encode())
    except BrokenPipeError:break
