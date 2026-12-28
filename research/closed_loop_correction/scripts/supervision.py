"""Only actual expert control cycles enter new repair supervision."""
from common import *

def prepare(targets,route):
 anchors={a['case']:a for a in js(WORK/'inventory/anchors.json')};labels={};matched=[]
 # Every new feature request is linked to the actual successful discovery branch.
 todo=[]
 for s in targets:
  c=s['case'];selected=result(s['selected']);segments=js(WORK/'tasks'/(s['selected']+'.json'))['spec']['segments'];out=Path(selected['attempt'])
  ticks={r['frame']:r for r in map(json.loads,(out/'ticks.jsonl').read_text().splitlines())};item={'first':[]}
  for part,(start,length,actor)in enumerate(segments):
   pool=[]
   for f in range(start,start+length,5):
    if not all(i in ticks and ticks[i]['actor']==actor for i in range(f,f+5)):raise ValueError('incomplete expert-only cycle')
    name='g/'+s['selected']+'/'+str(f);rootname=f"root/{anchors[c]['token']}/{f}" if part==0 and f==start else None
    payload=out/'expert_inputs'/(str(f)+'.json')
    root=Y/'features'/((rootname or '__absent__')+'.pt')
    if payload.exists():source=dict(payload=str(payload),name=name)
    elif root.exists():source=dict(cached=rootname,name=name)
    else:raise FileNotFoundError('actual expert observation unavailable; needs causal prefix rendering for '+s['selected']+' at '+str(f))
    todo.append(dict(case=c,frame=f,name=name,source=source,ticks=[ticks[i]for i in range(f,f+5)],previous=ticks.get(f-1),owner=s['selected'],role='repair'))
    pool.append(name)
   item['first'if part==0 else'second']=pool
  labels[c]=item
 put(WORK/'labels/requests.json',todo)
 # The feature worker uses frozen RC102 and the actual observations, no outcome sorting.
 from feature_dispatch import execute
 prepared=execute(todo)
 for c,v in labels.items():labels[c]={k:[prepared[n]for n in pool]for k,pool in v.items()}
 if route=='repeat':
  from ordinary import build
  ordinary=build(targets)
  for c,rows in ordinary.items():labels[c]['ordinary']=rows;matched.append(c)
 put(WORK/'labels/materialized.json',labels);return labels,matched
