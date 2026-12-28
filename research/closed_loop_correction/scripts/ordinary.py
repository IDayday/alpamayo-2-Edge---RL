"""Three independent local queries on untouched parent failure histories."""
from common import *
from learning import local_window

def build(targets):
 import dispatch
 anchors={a['case']:a for a in js(WORK/'inventory/anchors.json')};mapping={}
 for s in targets:
  a=anchors[s['case']];root=js(a['root_plans']);frames=[int(q['frame'])for q in root['predictions']if not q.get('is_warmup',False)];g=s['representative']['g'];t=s['t'];u=local_window(t,g,frames)
  if u is not None:mapping[s['case']]=[enqueue(s['case'],'d',[[v,5,s['representative']['z']]],kind='local')for v in(u,u+5,u+10)]
 put(WORK/'frozen/ordinary_queries.json',mapping)
 while not all(result(v)for seq in mapping.values()for v in seq):
  guard();dispatch.start()
  if any(js(WORK/'tasks'/(v+'.json'))['state']=='blocked'for seq in mapping.values()for v in seq):raise RuntimeError('local query technical blockage')
  time.sleep(15)
 eligible={};todo=[]
 for c,seq in mapping.items():
  rr=[result(v)for v in seq]
  if not all(r['segments'][0]['actual_ticks']==5 and not r['contacts'] and r['termination']not in ('off_drivable','off_route')for r in rr):continue
  eligible[c]=[]
  for job,r in zip(seq,rr):
   f=r['segments'][0]['start'];d=Path(r['attempt']);ticks={z['frame']:z for z in map(json.loads,(d/'ticks.jsonl').read_text().splitlines())};name='g/'+job+'/'+str(f)
   todo.append(dict(case=c,frame=f,name=name,source=dict(payload=str(d/'expert_inputs'/(str(f)+'.json')),name=name),ticks=[ticks[v]for v in range(f,f+5)],previous=ticks.get(f-1),owner=job,role='repair'));eligible[c].append(name)
 put(WORK/'labels/ordinary_requests.json',todo)
 from feature_dispatch import execute
 rows=execute(todo,ordinary=True)
 return {c:[rows[n]for n in names]for c,names in eligible.items()}
