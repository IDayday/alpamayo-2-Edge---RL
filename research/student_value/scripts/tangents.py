"""A tracking loss, per-decision sensitivities, native velocity-field proxy."""
import torch, numpy as np
from jobs import *
import native_modules,learn,tracker
from projection import vector,project,params
import torch.nn.functional as F

def material(o):
    return dict(kv=o['kv'],pos=o['pos'][:,0],vs=o['vs'],blocks=o['blocks'],native=o['native'][0],
                s=learn.state(o),n=torch.as_tensor(o['n']))

def weights(obs,ctx,repair):
    # A commands.jactrl, without the external sample probability. Derivatives stay FP64.
    u=torch.cat([o['native'] for o in obs]).detach().double().requires_grad_(True)
    s=torch.stack([learn.state(o) for o in obs]).double()
    ctx=ctx.double()
    xy,_=learn.integrate(u,s)
    res=tracker.ctrl_residual(xy,ctx)
    y=torch.where(repair[:,None],-res.detach(),0.)
    feat=F.pad(torch.stack([o['feat'] for o in obs]).double(),(0,1),value=1.)
    jac=torch.stack([torch.autograd.grad(z.sum(),u,retain_graph=True)[0] for z in res.unbind(1)],1)
    sens=torch.einsum('bdta,btp->bdap',jac,feat).flatten(2)
    reliability=(25/sens.norm(dim=-1).clamp_min(25)).square()
    active=torch.cat([torch.ones_like(ctx[:,:1]),ctx[:,31:36],ctx[:,31:36]],-1)
    alpha=active*reliability*y.new_tensor([.25]+[.10]*5+[.05]*5)/torch.sqrt(1+(y/2.5)**2)
    return alpha.float(),res.detach().float()

def ctrl(h,b):
    # Evaluate the ten rotations of the four selected Euler phases in one graph.
    # Same parameter point, all layer outputs shared. Only phase aggregation rotates.
    ids=torch.arange(10,device='cuda')
    change=learn.velocities(h,b,ids)-b['vs'].float()
    rotation=(ids[:,None]+ids.new_tensor([0,2,5,7])[None,:])%10
    v=change[:,rotation]
    u=b['native'][:,None]+v.mean(2)
    xy,vs=learn.integrate(u.flatten(0,1),b['s'].repeat_interleave(10,dim=0))
    ref,old=learn.integrate(b['native'],b['s'])
    delta=(u-b['native'][:,None]).square().mean((2,3))
    field=v.square().mean((2,3,4))
    inv=F.relu(F.relu(-vs)-F.relu(-old).repeat_interleave(10,dim=0)).square().mean(-1).view(-1,10)
    z=tracker.ctrl_residual(xy,b['ctx'].repeat_interleave(10,dim=0)).view(-1,10,11)
    dev=z-torch.where(b['repair'][:,None],0.,tracker.ctrl_residual(ref,b['ctx']))[:,None]
    track=(b['alpha'][:,None]*F.smooth_l1_loss(dev,torch.zeros_like(dev),beta=1.,reduction='none')).sum(-1)
    prox=(xy.view(-1,10,64,2)-ref[:,None]).norm(dim=-1).mean(2)
    loss=torch.where(b['repair'][:,None],track+.065*(delta+field)+.15*inv,
                     track+.55*field+.45*delta+.05*prox)
    return loss.mean(1),track.mean(1),z.mean(1)

def mix_noise(h,action,seed,k=1):
    with torch.random.fork_rng(devices=[torch.cuda.current_device()]):
        torch.manual_seed(int(seed))
        return h.diffusion.construct_training_data(action.float().expand(k,-1,-1).contiguous())

def field(h,cache,n,pos,mask,noisy,t):
    # Native Edge noncausal attention. A sample batch shares exactly one VLM history.
    b=noisy.shape[0]
    x=h.action_in_proj(noisy,t).reshape(b,64,-1)
    class Repeat:
        def update(self,k,v,layer_idx,*args,**kwargs):
            layer=cache.layers[layer_idx]
            return tuple(torch.cat((base[:,:,:n].expand(b,-1,-1,-1),new),dim=-2)
                         for base,new in ((layer.keys,k),(layer.values,v)))
    r=h.expert.rotary_emb(x,pos)
    for layer in h.expert.layers:
        x=layer(x,attention_mask=mask,position_embeddings=r,position_ids=pos[0],
            past_key_values=Repeat(),use_cache=True,is_causal=False)
    return h.action_out_proj(h.expert.norm(x)).reshape(b,64,2).float()

def context(ticks,plan):
    from navsafe.core.plan_execution import plan_pacing
    st=[t['pre'] for t in ticks]
    xy=np.asarray([t['position'][:2] for t in st]);a=float(st[0]['heading'])
    c,s=np.cos(a),np.sin(a)
    local=np.column_stack(((xy-xy[0])@np.array([[c,-s],[s,c]]),
        [float(t['heading'])-a for t in st],[float(t.get('speed',t.get('speed_mps'))) for t in st]))
    pace=plan_pacing(np.vstack([np.zeros((1,2)),np.asarray(plan)[:,:2]]),.1)[1]
    cmd=np.asarray([x['action'][:2] for x in ticks]).reshape(len(st),2)
    def extend(v):return np.pad(v,((0,5-len(st)),(0,0)),mode='edge').reshape(-1).tolist()
    return [float(ticks[0]['controller_pre'] or 0.)]+extend(local)+extend(cmd)+[1]*len(st)+[0]*(5-len(st))+extend(np.asarray([[v['control']['target_speed_mps']] for v in ticks]))

def pad_context(gt):
    # Logged SDC, transformed to frame-8 local coordinates independently of the rollout.
    from navsafe.core.plan_execution import plan_pacing
    xy=np.asarray(gt['position'])[:,:2];a=np.asarray(gt['heading']).reshape(-1)
    if len(xy)!=65 or not np.all(gt.get('valid',True)):return None
    c,s=np.cos(a[0]),np.sin(a[0]);xy=(xy-xy[0])@np.array([[c,-s],[s,c]])
    speed=np.linalg.norm(np.diff(xy,axis=0),axis=1)/.1
    obs=np.column_stack((xy[:5],(a-a[0])[:5],speed[:5]))
    target=np.repeat(plan_pacing(xy,.1)[1],5)
    cmds,_=tracker.solve(obs,xy[:,::-1].copy(),target,0.)
    return [0.]+obs.flatten().tolist()+cmds.flatten().tolist()+[1]*5+target.tolist()
