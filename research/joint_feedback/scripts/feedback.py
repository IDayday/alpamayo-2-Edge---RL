"""Fixed-window feedback discovery and frozen independent action-stream confirmation."""
from common import *
from history import difference
from contracts import actor_at
from collections import Counter
import dispatch

def spec(c,m,w,flow='d',O=False):
 return dict(case=c,flow=flow,segments=[[m['f'],5,js(WORK/'inventory/anchors.json')[next(i for i,a in enumerate(js(WORK/'inventory/anchors.json')) if a['case']==c)]['x']]] if O else w['segments'],groups=[[m['f'],5]] if O else w['groups'],switch=m['f']+5 if flow=='v' else None,kind='intervention',head='A',parent='RC102/u10000',eval_seed=0)
def reachable(r,g):
 if r['end']<=g:return False,'O_ended_before_window'
 rows=readlines(Path(r['attempt'])/'ticks.jsonl')
 if any(t['metrics'].get('collision') for t in rows if t['frame']<g):return False,'irreversible_contact_before_window'
 return True,None

def assess(a,r,w):
 if r['success'] and outcome(r)!='Q':return dict(eligible=False,reason='official_success_not_teaching_Q')
 if not r['success']:return dict(eligible=False,reason='intervention_failure')
 diffs=[]
 for f in w['L']:
  actor=actor_at(a,f);d=difference(a,r,f,actor);diffs.append(dict(frame=f,**d))
  if d['state']!='observed':return dict(eligible=False,reason='technical_missing_same_clock_label',differences=diffs,technical=True)
  if not d['same_expert']:return dict(eligible=False,reason='technical_actor_mismatch',differences=diffs,technical=True)
 primary=next(d for d in diffs if d['frame']==w['g'])
 if primary['s']<.1:return dict(eligible=False,reason='state_close',differences=diffs)
 if primary['a']<.1:return dict(eligible=False,reason='action_close',differences=diffs)
 return dict(eligible=True,reason='teaching_Q_and_new_correction',differences=diffs)

def compare_prefix(o,f,g):
 left={r['frame']:r for r in readlines(Path(o['attempt'])/'ticks.jsonl') if r['frame']<g};right={r['frame']:r for r in readlines(Path(f['attempt'])/'ticks.jsonl') if r['frame']<g}
 if left.keys()!=right.keys():raise RuntimeError('O/F prefix execution clocks differ')
 worst=0.
 for t,l in left.items():
  r=right[t];v=[abs(x-y) for k in ['position','action'] for x,y in zip(l[k],r[k])]+[abs(l[k]-r[k]) for k in ['speed','heading']];worst=max(worst,max(v))
  if l['actor']!=r['actor']:raise RuntimeError('O/F expert/student causal prefix differs')
 if worst>1e-4:raise RuntimeError('O/F prefix mismatch beyond original float precision; preserve attempts and repair')
 for filename in ['observations.jsonl','queries.jsonl']:
  l={r['frame']:r for r in readlines(Path(o['attempt'])/filename) if r['frame']<g};rr={r['frame']:r for r in readlines(Path(f['attempt'])/filename) if r['frame']<g}
  if l.keys()!=rr.keys():raise RuntimeError('O/F prefix observation or query clocks differ')
  for frame,v in l.items():
   keys=['hist','ids','ts','nav'] if filename=='observations.jsonl' else ['history','ids','timestamps','nav','general_seed','action_seed','plan']
   if any(v[k]!=rr[frame][k] for k in keys):raise RuntimeError('O/F prefix conditioning or native plan differs')
 return dict(ticks=len(left),max_abs_difference=worst,conditioning_and_native_plans_same=True)

def discover():
 menus=js(WORK/'frozen/H3_menu.json');anchors={a['case']:a for a in js(WORK/'inventory/anchors.json')};states=js(WORK/'discovery.json') if (WORK/'discovery.json').exists() else {c:dict(case=c,at=0,tasks={},state='pending') for c in menus};last=0
 while any(s['state']!='done' for s in states.values()):
  guard()
  for c,m in menus.items():
   s=states[c]
   if s['state']=='done':continue
   if s['at']>=len(m['windows']):s.update(state='done',reason=s.get('reason','no_joint_trained_clock'));continue
   w=m['windows'][s['at']];o=result(m['O']);ok,why=reachable(o,w['g'])
   if not ok:s['at']+=1;s['reason']=why;continue
   key=str(s['at'])
   if key not in s['tasks']:
    sp=spec(c,m,w);sp.update(student_prefix=str(Path(o['attempt'])/'queries.jsonl'),prefix_until=w['g']);s['tasks'][key]=enqueue(sp)
   r=result(s['tasks'][key])
   if r is None:continue
   try:pair=compare_prefix(o,r,w['g'])
   except RuntimeError:
    task=js(WORK/'tasks'/(s['tasks'][key]+'.json'))
    if task['spec'].get('student_prefix'):raise
    append(WORK/'semantic_recoveries.jsonl',dict(task=task['id'],reason='native_prefix_reinference_differs',invalid_result=r,time=time.time()))
    task['spec'].update(student_prefix=str(Path(o['attempt'])/'queries.jsonl'),prefix_until=w['g']);task.update(state='retry');task.pop('result',None)
    put(WORK/'tasks'/(task['id']+'.json'),task);continue
   assessment=assess(anchors[c],r,w);put(WORK/'comparisons'/c/(key+'.json'),dict(prefix=pair,assessment=assessment))
   if assessment.get('technical'):raise RuntimeError('Feedback labels technically blocked at '+c)
   s.update(reason=assessment['reason'],assessment=assessment)
   if assessment['eligible']:s.update(state='done',selected=s['tasks'][key],window=w)
   elif r['success']:s.update(state='done')
   else:s['at']+=1
  put(WORK/'discovery.json',states)
  if all(s['state']=='done' for s in states.values()):break
  if any(t['state']=='blocked' for t in tasks().values()):raise RuntimeError('H3 discovery branch repeatedly technically invalid')
  if time.time()-last>=600 or any(t['state']=='pending' for t in tasks().values()):dispatch.start();last=time.time()
  stage('H3_d','running',phase='H3_d',counts=dict(discovery_finished=sum(s['state']=='done' for s in states.values()),discovery_cases=len(states)))
  time.sleep(15)
 T={c:s for c,s in states.items() if s.get('selected')};panel={c:menus[c]['drive'] for c in T}
 lockdata=dict(T=T,panel=panel,states=states,coverage=rules.coverage(panel),validation_offset=rules.VALIDATION_OFFSET)
 put(WORK/'frozen/D_LOCK.json',lockdata)
 pub=dict(discovery_cases=len(states),selected=len(T),selected_sources=len(set(panel.values())),coverage_pass=rules.coverage(panel),exclusions=dict(Counter(s['reason'] for s in states.values() if not s.get('selected'))),windows=dict(Counter(str(s['window']['g']-menus[c]['f']) for c,s in T.items())),overlap_old_S=len(set(T)&set(js(WORK/'frozen/NS.json')['S'])),validation_allowed=rules.coverage(panel),validation_offset=rules.VALIDATION_OFFSET)
 put(PLAN/'results/D_LOCK.json',pub);(PLAN/'results/D_LOCK.md').write_text('# 发现冻结\n\n发现全集完成；第一官方成功立即停止搜索；未按最高分选窗。未达到覆盖门时不生成新验证数据。\n\n```json\n'+json.dumps(pub,ensure_ascii=False,indent=2)+'\n```\n')
 stage('H3_d','done');publish('Freeze H3 discovery targets, paired nominal clocks and validation assignments');put(WORK/'D_LOCK_PUBLISHED',dict(time=time.time()))
 return lockdata

def validate(d):
 if not d['coverage']:return []
 if not (WORK/'D_LOCK_PUBLISHED').exists():raise PermissionError('Discovery freeze must be published first')
 menus=js(WORK/'frozen/H3_menu.json');a={r['case']:r for r in js(WORK/'inventory/anchors.json')};mapping=js(WORK/'validation/tasks.json') if (WORK/'validation/tasks.json').exists() else {};confirmed=[]
 for c,s in d['T'].items():
  m=menus[c];w=s['window'];mapping.setdefault(c,dict(O=enqueue(spec(c,m,w,'v',True))))
 put(WORK/'validation/tasks.json',mapping)
 while True:
  guard()
  for c,p in mapping.items():
   if 'F' in p:continue
   o=result(p['O'])
   if o is None:continue
   w=d['T'][c]['window'];ok,_=reachable(o,w['g'])
   if ok and not o['success']:
    sp=spec(c,menus[c],w,'v',False);sp.update(student_prefix=str(Path(o['attempt'])/'queries.jsonl'),prefix_until=w['g']);p['F']=enqueue(sp)
   else:p['omitted_F']=True
  put(WORK/'validation/tasks.json',mapping)
  left=[n for p in mapping.values() for k,n in p.items() if k in ['O','F'] and result(n) is None]
  waiting=any('F' not in p and not p.get('omitted_F') for p in mapping.values())
  if not left and not waiting:break
  if any(tasks()[n]['state']=='blocked' for n in left):raise RuntimeError('H3 independent stream technically blocked')
  dispatch.start();stage('H3_v','running',phase='H3_v');time.sleep(15)
 rows={}
 for c,p in mapping.items():
  o=result(p['O']);f=result(p['F']) if 'F' in p else None;w=d['T'][c]['window'];ok,why=reachable(o,w['g'])
  z=dict(confirmed=False,reason=why or 'natural_baseline_success')
  if ok and not o['success']:
   prefix=compare_prefix(o,f,w['g']);v=assess(a[c],f,w)
   if v.get('technical'):raise RuntimeError('Validation control comparison missing')
   z=dict(v,confirmed=v['eligible'],prefix=prefix)
  rows[c]=z
  if z['confirmed']:confirmed.append(c)
 put(WORK/'validation/confirmation.json',rows)
 return confirmed

def run():
 d=js(WORK/'frozen/D_LOCK.json') if (WORK/'D_LOCK_PUBLISHED').exists() else discover();wins=validate(d);ns=js(WORK/'frozen/NS.json');a={r['case']:r for r in js(WORK/'inventory/anchors.json')};single=js(G/'validation/gates.json')['S']['pass_gate'];different={c:a[c]['drive'] for c in ns['delta']}
 stage('H3_v','done' if d['coverage'] else 'unmeasured');route=rules.route(d['panel'],wins,different,single)
 gate=dict(route=route,discovery=len(d['panel']),discovery_sources=len(set(d['panel'].values())),coverage=rules.coverage(d['panel']),confirmed=len(wins),confirmed_sources=len({d['panel'][c] for c in wins}),confirmation_pass=rules.confirmed(d['panel'],wins),old_single_gate=single,delta_cases=len(different),delta_sources=len(set(different.values())),delta_coverage=rules.coverage(different),budget=rules.budget(route),technical_faults=False)
 put(WORK/'frozen/H3_GATE.json',gate);put(PLAN/'results/H3_GATE.json',gate);stage('H3_GATE','computed',phase='H3_GATE',budget=gate['budget']);publish('Publish H3 fixed coverage and confirmation gates and sole permitted training route');put(WORK/'H3_GATE_PUBLISHED',dict(time=time.time()));stage('H3_GATE','published');return gate
