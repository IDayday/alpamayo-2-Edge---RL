"""Conditional locked WorldEngine panel, native 20 decisions. No NavSafe labels."""
from jobs import *
import gc,subprocess as sp,tempfile,torch,numpy as np
WE=P.parent.parent
sys.path.insert(1,str(WE));os.chdir(WE)
import loop,camera,edge_server
import alpamayo2_edge.helper as hp

class Stream(camera.Camera):
    def __init__(self,scene):
        self.tmp=tempfile.TemporaryDirectory(dir='/dev/shm')
        self.path=Path(self.tmp.name)/'six.npy'
        env=dict(os.environ,WE_SCENE=scene,WE_FULL='1',WE_CACHE=os.environ['WORLD_SCRATCH'])
        env.pop('PYTHONPATH',None)
        self.p=sp.Popen([env['RENDER'],'-u',str(CODE/'we_render.py'),str(self.path)],stdin=sp.PIPE,stdout=sp.PIPE,text=True,env=env)
        self.info=json.loads(self.p.stdout.readline())
        self.ref=np.array(self.info['ref'])
@torch.inference_mode()
def decision(m,data,seed):
    x=hp.to_device(hp.prepare_model_inputs(data,m.config,m.tokenizer),'cuda')
    torch.manual_seed(seed)
    with torch.autocast('cuda',dtype=torch.bfloat16):
        xyz,rr,_,extra=m.sample_trajectories_from_data(x,top_p=.98,temperature=.6,num_traj_samples=1,num_traj_sets=1,
            max_generation_length=256,diffusion_kwargs=dict(inference_step=10,generator=torch.Generator(device='cuda').manual_seed(seed)),return_extra=True)
    z=xyz[0,0,0].float().cpu().numpy();v=rr[0,0,0].float().cpu().numpy()
    return np.column_stack([z[:,:2],np.arctan2(v[:,1,0],v[:,0,0])]).astype(float),int(extra['generated_ids'].numel())
def drive(m,r,d):
    start=time.time();c=Stream(r['id'])
    try:
        data=c.info;write(d/'scene.json',data)
        frames=[c(i,c.ref[i]) for i in range(5)]
        x=np.asarray(data['ref'][:5],float);x[:,2]=np.unwrap(x[:,2])
        stamp=(np.array(data['times'][:5])-data['times'][4])*1.e-6
        h=[np.array([np.interp(t,stamp,x[:,j]) for j in range(3)]) for t in np.arange(-19,1)/10]
        rows=[];cut=None
        for i in range(4,24):
            p=h[-1];seed=int(r['seed'])*100+i
            plan,n=decision(m,loop.obs(frames,h,data['times'],i,data['nav']),seed)
            ex=plan[:5].copy();ex[:,:2]=ex[:,:2]@loop.rot(p[2]).T+p[:2];ex[:,2]+=p[2]
            h.extend(ex)
            rows.append(dict(i=i,pose=p.tolist(),seed=seed,plan=plan.tolist(),executed=ex.tolist(),
                reference=data['ref'][i+1],tokens=n,**loop.metric(ex[-1],c.ref[i+1],data['actors'][i+1])))
            try:frames.append(c(i+1,ex[-1]))
            except camera.InvalidView as exc:cut=json.loads(str(exc));break
        return dict(trajectory=rows,steps=len(rows),invalid=cut,seconds=time.time()-start)
    finally:c.close()
if __name__=='__main__':
    authorize()
    log=js(OUT/'ledger.json')
    if log['E6']['outcome']!='done' or log['SPLIT']['panel']!='external':raise PermissionError('test remains sealed')
    cohort=js(O/'queue/TEST'/(sys.argv[2]+'.json'))['tasks']
    mapping=js(O/'external.json');roster=js(Y/'cross/design/roster.json')['world']
    net=None;jobs=[]
    with claim(O/'blocks'/sys.argv[2]):
        for j in cohort:
            d=O/'native'/j['job']
            with claim(d):
                if (d/'result.json').exists():continue
                if not (d/'rollout.json').exists():
                    if net is None:net=edge_server.load(os.environ['WE_MODEL'])
                    net.expert.load_state_dict(torch.load(checkpoint(j['head']),map_location='cpu',weights_only=True,mmap=True))
                    write(d/'rollout.json',drive(net,roster[mapping[j['case']]['scene']],d))
                    gc.collect();torch.cuda.empty_cache()
                jobs.append(j)
        if jobs:
            env=dict(os.environ,PYTHONPATH=os.environ['WORLD_SCORE_PATH'],CUDA_VISIBLE_DEVICES='')
            sp.run([env['WORLD_SCORE_PYTHON'],str(CODE/'world_score.py'),*[j['job'] for j in jobs]],check=True,env=env)
            for j in jobs:write(O/'native'/j['job']/'result.json',dict(j,status='done',fallback=0))
