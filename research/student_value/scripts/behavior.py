"""Accumulate detached action targets from completed simulator ticks, outside inference."""
from tangents import *
class Observer:
    def __init__(self,h,out):
        self.h=h;self.out=out;self.ps=params(h);self.n=0
        self.values={};self.start=time.time()
        self.f=(out/'ticks.jsonl').open()
    def add(self,key,value):
        if key not in self.values:self.values[key]=value
        else:self.values[key].add_(value)
    def step(self,r):
        f=r['frame'];ticks=[]
        for line in self.f:
            t=json.loads(line)
            if f<=t['frame']<f+5:ticks.append(t)
            if t['frame']>=f+4:break
        if not ticks:return
        rec=dict(n=r['n'],pos=r['pos'].clone(),kv=r['kv'].clone(),t0=r['t0'])
        def build(tag):
            return dict(rec,**{k:v.clone() for k,v in r[tag].items()})
        def track(tag,label,name):
            obs=build(tag)
            b=learn.assemble([material(obs)])
            ctx=torch.tensor([label],device='cuda',dtype=torch.float32)
            repair=torch.ones(1,device='cuda',dtype=torch.bool)
            alpha,_=weights([obs],ctx,repair)
            loss,_,_=ctrl(self.h,dict(b,ctx=ctx,alpha=alpha,repair=repair))
            self.add(name,vector(loss.sum(),self.ps))
            return float(loss.detach())
        label=context([dict(t,action=t['action'][:2]) for t in ticks],r['plan'])
        label[36:]=[t['control']['target_speed_mps'] for t in ticks]+[ticks[-1]['control']['target_speed_mps']]*(5-len(ticks))
        loss=track('probe',label,'behavior')
        pad=None
        if r['actual'] is not None:
            ctx=pad_context(js(self.out/'logged_reference.json'))
            if ctx is not None:pad=track('actual',ctx,'pad')
        b=learn.assemble([material(build('cupid'))])
        v=learn.velocities(self.h,b,torch.zeros(1,device='cuda',dtype=torch.long))
        proxy=v.square().mean()
        self.add('cupid',vector(proxy,self.ps))
        self.n+=1
        append(self.out/'decisions.jsonl',dict(frame=f,valid=len(ticks),loss=loss,reference=pad,
            field=float(proxy.detach()),context=label))
    def finish(self,prior=None):
        self.f.close()
        self.values['behavior'].div_(self.n)
        names=list(self.values)
        arr=project(torch.stack(list(self.values.values())))
        entry=dict(n=self.n,elapsed=time.time()-self.start,
            norm={k:float(v.norm()) for k,v in self.values.items()},**dict(zip(names,arr.tolist())))
        if prior:
            # Gaussian projection is linear. Reuse the valid prefix and add only unseen decisions.
            n=self.n+prior['n']
            entry['behavior']=((np.asarray(prior['behavior'])*prior['n']+np.asarray(entry['behavior'])*self.n)/n).tolist()
            entry['cupid']=(np.asarray(entry['cupid'])+np.asarray(prior['cupid'])).tolist()
            if 'pad' in prior:entry['pad']=prior['pad']
            entry['n']=n;entry['elapsed']+=prior['elapsed']
            entry['norm']={k:float(np.linalg.norm(entry[k])) for k in ('behavior','cupid','pad') if k in entry}
            entry['projection_merge']=True
        write(self.out/'tangents.json',entry)
        self.h.requires_grad_(False)
