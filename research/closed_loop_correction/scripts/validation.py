"""Freeze all representative and control tasks before requesting the new action stream."""
from common import *
def plans(states,anchors):
 aa={a['case']:a for a in anchors};plans={}
 for s in states:
  c=s['case'];group=s.get('group')
  if group not in ('S','R'):continue
  a=aa[c];selected=js(WORK/'tasks'/(s['selected']+'.json'))['spec'];compare={'selected':selected['segments']}
  if group=='S':
   t,k,_=selected['segments'][0];orig=a['grid'][0][0]
   if t!=orig:compare['original_time']=[[orig,k,a['x']]]
   if k==15:compare['short']=[[t,5,a['x']]]
  else:
   z=s['representative'];compare.update({k:js(WORK/'tasks'/(v+'.json'))['spec']['segments']for k,v in z['controls'].items()})
   compare['drop_second']=js(WORK/'tasks'/(s['parent']+'.json'))['spec']['segments']
   cell=next(x for x in s['cells']if x['g']==z['g']and x['z']==a['x']);compare['xx']=js(WORK/'tasks'/(cell['task']+'.json'))['spec']['segments']
   for x in s['cells']:
    if x['z']==z['z']and x['g']!=z['g']and outcome(result(x['task']))=='F'and all(r['actual_ticks']==r['length'] for r in result(x['task'])['segments']):compare['other_time']=js(WORK/'tasks'/(x['task']+'.json'))['spec']['segments']
  switch=min(seg[0]for v in compare.values()for seg in v)
  plans[c]=dict(group=group,drive=a['drive'],switch=switch,branches=dict(unassisted=[],**compare))
 put(WORK/'frozen/validation_plan.json',plans)
 return plans

def tasks_for(plans):
 out={}
 for c,p in plans.items():out[c]={k:enqueue(c,'v',segments,switch=p['switch'])for k,segments in p['branches'].items()}
 put(WORK/'validation/tasks.json',out);return out

def gates(plans,mapping):
 out={};confirmation={}
 for c,p in plans.items():
  rs={k:result(n)for k,n in mapping[c].items()}
  if any(r is None or outcome(r)=='invalid'for r in rs.values()):raise RuntimeError('validation endpoint incomplete')
  ok=outcome(rs['selected'])=='Q'and outcome(rs['unassisted'])=='F'
  if p['group']=='R':ok=ok and all(outcome(rs[k])=='F'for k in ('drop_first','drop_second'))
  confirmation[c]=bool(ok)
 for group in ('S','R'):
  panel={c:p['drive']for c,p in plans.items()if p['group']==group};confirmed=[c for c in panel if confirmation[c]]
  out[group]=dict(discovered=len(panel),sources=len(set(panel.values())),confirmed=len(confirmed),confirmed_sources=len({panel[c]for c in confirmed}),pass_gate=design.replicated(panel,confirmed),coverage_threshold=6,source_threshold=4,repeat_fraction=[2,3],confirmed_source_threshold=3)
 put(WORK/'validation/confirmation.json',confirmation);put(WORK/'validation/gates.json',out);return out

def run(states,nodes):
 nodes.update(G1_d='done',G2_d='done',LOCK1='published')
 anchors=js(WORK/'inventory/anchors.json');p=WORK/'frozen/validation_plan.json'
 planned=js(p)if p.exists()else plans(states,anchors)
 if not(WORK/'LOCK1_PUBLISHED').exists():raise PermissionError('discovery freeze not published')
 mapping=tasks_for(planned)
 import dispatch
 while True:
  guard();ts=tasks();done=all(result(n)for x in mapping.values()for n in x.values())
  counts={k:sum(v['state']==k for v in ts.values())for k in ['pending','running','retry','done','blocked']}
  status(dict(nodes,G1_v='running',G2_v='running'),phase='validation',tasks=counts,training_allowed=False)
  if done:break
  if counts['blocked']and not(counts['running']or counts['pending']or counts['retry']):raise RuntimeError('independent action stream technically blocked')
  dispatch.start();time.sleep(15)
 g=gates(planned,mapping)
 from reports import validation
 validation(planned,mapping,g)
 put(PLAN/'results/GATES.json',g)
 status(dict(nodes,G1_v='done',G2_v='done',GATES='computed'),phase='GATES',gates=g,training_allowed=g['R']['pass_gate']or g['S']['pass_gate'])
 publish('Publish independent action-stream gates for correction study')
 return g
