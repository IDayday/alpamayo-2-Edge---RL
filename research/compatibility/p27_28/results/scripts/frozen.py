"""Full original VLM conditions and native ten-step action sampling; private caches only."""
from cache import *
from transformers.cache_utils import DynamicCache


def save_tensor(path,value):
    path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix('.part');torch.save(value,tmp);tmp.replace(path)


class Frozen:
    def __init__(self):
        self.model=edge_server.load(os.environ['WE_MODEL'])
        self.model.expert.load_state_dict(state('root'))
        self.raw=self.model._sample_actions
        self.record=None
        def before(mod,args):
            if self.record is not None:self.record['blocks'].append(args[0].detach().clone())
        def after(mod,args,out):
            if self.record is not None:
                self.record['out'].append(args[0].detach().clone())
                self.record['vs'].append(out.detach().clone().reshape(1,64,2))
        self.model.expert.expert.layers[-5].register_forward_pre_hook(before)
        self.model.expert.action_out_proj.register_forward_hook(after)

    @torch.inference_mode()
    def condition(self,item):
        meta=js(Y/'features'/(item['name']+'.json'))
        data=js(Path(meta['p']))
        original=feature(item['name'])
        packed=edge_server.pack(data)
        saved={}
        def capture(cache,n,pos,mask,expert_batch,device,options):
            # Reconstruct the complete original condition, never fake 28 layers from five.
            saved.update(kv=[(layer.keys[:,:,:n].detach().cpu().clone(),layer.values[:,:,:n].detach().cpu().clone()) for layer in cache.layers],
                n=int(n),pos=pos.detach().cpu(),mask=mask.detach().cpu() if mask is not None else None,expert_batch=expert_batch)
            # Original path zero already exists; no duplicate action-network forward.
            return original['native'].to(device)
        self.model._sample_actions=capture
        try:
            torch.manual_seed(int(item['frame']))
            with torch.autocast('cuda',dtype=torch.bfloat16):
                hp=edge_server.hp
                inp=hp.to_device(hp.prepare_model_inputs(packed,self.model.config,self.model.tokenizer),'cuda')
                self.model.sample_trajectories_from_data(inp,top_p=.98,temperature=.6,num_traj_samples=1,num_traj_sets=1,max_generation_length=256,diffusion_kwargs=dict(inference_step=10,generator=torch.Generator(device='cuda').manual_seed(int(item['frame']))),return_extra=True)
        finally:self.model._sample_actions=self.raw
        saved.update(history_xyz=packed['ego_history_xyz'].cpu(),history_rot=packed['ego_history_rot'].cpu(),t0=original['t0'],source_input=meta['p'],frame=int(item['frame']),row=item['row'],name=item['name'],parent='RC102')
        return saved

    @torch.inference_mode()
    def action(self,condition,seed,collect=False):
        cache=DynamicCache()
        for i,(k,v) in enumerate(condition['kv']):cache.update(k.cuda(),v.cuda(),i)
        n=condition['n'];pos=condition['pos'].cuda();mask=condition['mask'].cuda() if condition['mask'] is not None else None
        self.record=dict(blocks=[],out=[],vs=[]) if collect else None
        with torch.random.fork_rng(devices=[torch.cuda.current_device()]):
            torch.manual_seed(condition['frame'])
            with torch.autocast('cuda',dtype=torch.bfloat16):
                native=self.raw(cache,n,pos,mask,condition['expert_batch'],torch.device('cuda'),dict(inference_step=10,generator=torch.Generator(device='cuda').manual_seed(int(seed))))
        feature_data=None
        if collect:
            feature_data={k:torch.cat(self.record[k],0).cpu().contiguous() for k in ('blocks','vs')}
            feature_data.update(kv=torch.stack([torch.stack([l.keys[0,:,:n],l.values[0,:,:n]]) for l in cache.layers[-5:]]).bfloat16().cpu().contiguous(),
                native=native.reshape(1,64,2).float().cpu(),feat=torch.cat(self.record['out'],0).float().mean(0).cpu(),
                pos=pos.cpu(),mask=mask.cpu() if mask is not None else None,n=n,frame=condition['frame'],t0=condition['t0'],action_seed=int(seed),parent='RC102',original_name=condition['name'])
        self.record=None
        return native,feature_data
