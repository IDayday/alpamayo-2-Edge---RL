"""Training-side observables only. Prepare matched OOF inputs for mechanism selection."""
from jobs import *
import subprocess as sp,numpy as np,torch
def map_info(segments,pose):
    if not len(segments):return []
    p0=segments[:,:2];d=segments[:,2:4];L=segments[:,4]
    h=float(pose[2]);axis=np.array([np.cos(h),np.sin(h)])
    perp=np.array([-axis[1],axis[0]])
    cosine=d@axis
    out=[]
    for offset in (0.,5.,10.,20.):
        q=np.asarray(pose[:2])+offset*axis
        proj=(d*(q-p0)).sum(1).clip(0,L)
        delta=p0+d*proj[:,None]-q
        ds=(delta*delta).sum(1)
        i=np.argmin(ds+4*(1-cosine))
        out.extend([delta[i]@perp,delta[i]@axis,np.sqrt(ds[i]),cosine[i],d[i]@perp,segments[i,5]])
    return out
def extract(c):
    t=cases()[c];d=O/'mechanism'/c
    with claim(d):
        if (d/'inputs.npz').exists():return
        mf=d/'lanes.npy'
        if not mf.exists():
            tmp=d/'segments.npy'
            sp.run([os.environ['MAP_PYTHON'],str(CODE/'static_map.py'),t,str(tmp)],check=True);tmp.replace(mf)
        lanes=np.load(mf);book=js(Y/'study/main/library.json')
        tune={(r['owner'],r['name']):r for r in js(Y/'study/main/tune.json')}
        memo={};features=[];priv=[];labels=[];meta=[]
        for i,key in enumerate(book['groups'][t]):
            branch=book['samples'][key]
            for j,r in enumerate(branch['decisions']):
                name=r['name'];ctx=r['ctx']
                if name not in memo:
                    o=torch.load(Y/'features'/(name+'.short'),weights_only=True,mmap=True,map_location='cpu')
                    z=o['feat'].float().mean(0).flatten().numpy()
                    v=o['vfeat'].float().reshape(-1,3,1024)[:,0].mean(0).numpy()
                    nav=o['nav'];speed=float(o['t0']['v'].item())
                    vec=np.r_[z,v,speed,[float(nav==x) for x in ('turn left','go straight','turn right')]]
                    derived=map_info(lanes,o['pose'])
                    memo[name]=vec,derived,speed,nav
                vec,geo,speed,nav=memo[name]
                features.append(vec)
                # No dependence on the rest of the expert path.
                priv.append([ctx[0],ctx[4],*geo])
                labels.append(ctx[21:31])
                meta.append(dict(case=c,candidate=i,ds=branch['ds'],frame=r['f'],start=branch['f'],length=len(branch['decisions']),
                    index=j+1,speed=speed,nav=nav,valid=ctx[31:36],prob=tune[key,name]['prob']))
        write(d/'rows.json',meta)
        np.savez(d/'inputs.part.npz',X=np.array(features),Z=np.asarray(priv),y=np.array(labels))
        (d/'inputs.part.npz').replace(d/'inputs.npz')
if __name__=='__main__':
    authorize()
    for case in sys.argv[1:]:extract(case)
