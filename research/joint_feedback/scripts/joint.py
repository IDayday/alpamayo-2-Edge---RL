"""Paired supervision pools and original-decision-specific fourth-exposure replacement."""
from common import *
from contracts import original,iterate,mapping
from collections import Counter,defaultdict

def features(T):
 requests=[];a={r['case']:r for r in js(WORK/'inventory/anchors.json')};label_names={}
 for c,s in T.items():
  r=result(s['selected']);out=Path(r['attempt']);ticks={t['frame']:t for t in readlines(out/'ticks.jsonl')};label_names[c]=[]
  for f in s['window']['L']:
   name='h/'+s['selected']+'/'+str(f);payload=out/'expert_inputs'/(str(f)+'.json')
   # Missing observations may only be reconstructed from this selected discovery history.
   if not payload.exists():raise RuntimeError('Selected actual feedback observation missing; exact prefix reconstruction required')
   q=dict(case=c,frame=f,name=name,source=dict(payload=str(payload),name=name),ticks=[ticks[f+j] for j in range(5)],previous=ticks.get(f-1),owner=s['selected'],role='repair');requests.append(q);label_names[c].append(name)
 put(WORK/'labels/requests.json',requests)
 from feature_dispatch import execute
 rows=execute(requests)
 return {c:[rows[n] for n in names] for c,names in label_names.items()}

def prepare(gate):
 if (WORK/'READY_PUBLISHED').exists():return js(WORK/'frozen/training.json')
 if not (WORK/'NS_TRAIN_PUBLISHED').exists() or not(WORK/'H3_GATE_PUBLISHED').exists():raise PermissionError('Joint route and both NS endpoints must be published')
 for p in (WORK/'lanes').glob('*/launch.json'):(p.parent/'DRAIN').touch()
 route=gate['route'];ns=js(WORK/'frozen/NS.json');a={r['case']:r for r in js(WORK/'inventory/anchors.json')};token={r['token']:c for c,r in a.items()};new={};T=[]
 if route=='feedback':
  selected=js(WORK/'frozen/D_LOCK.json')['T'];new=features(selected);T=sorted(selected)
 elif route=='single_diagnostic':T=ns['delta'];new={c:js(G/'labels/materialized.json')[c]['first'] for c in T}
 arms=gate['budget']['arms'];runs=['NS_'+o for o in rules.ORDERS];exposure={}
 for order in rules.ORDERS:
  parts=original(order);nominal=defaultdict(dict)
  for _,_,_,r in iterate(parts):
   c=token.get(r['token'])
   if c and r['role']=='repair':nominal[c][r['f']]=r
  if route=='compression_only':continue
  if route=='feedback':
   target=js(WORK/'frozen/D_LOCK.json')['T'];left={c:[nominal[c][f] for f in target[c]['window']['L']] for c in T}
  else:left={c:ns['pools'][order][c] for c in T}
  sequences=defaultdict(list)
  for _,_,_,r in iterate(parts):
   c=token.get(r['token'])
   if c in T and r['role']=='repair':sequences[c].append((r['owner'],r['name'],r['f']))
  slotplans={c:rules.joint_slots(sequences[c],len(new[c])) for c in T}
  if any(len(left[c])!=len(new[c]) for c in T):raise RuntimeError('Paired pool lengths differ')
  for arm,source in zip(arms[-2:],[left,new]):
   counter=Counter();replaced=Counter();kept=Counter();firstseen=set();roles=Counter();slots=[]
   def change(k,rank,pos,old):
    roles[old['role']]+=1;c=token.get(old['token'])
    if c not in T or old['role']!='repair':return old
    identity=(old['owner'],old['name'],old['f']);j=counter[c];counter[c]+=1;which=slotplans[c][j]
    if which is None:kept[c,identity]+=1;return old
    if (c,identity) not in kept:raise RuntimeError('An original decision was replaced before first retained occurrence')
    row=dict(source[c][which],token=old['token'],role=old['role']);replaced[c]+=1;slots.append(dict(step=k+1,rank=rank,slot=pos,case=c,old=old['name'],replacement=row['name'],frame=row['f']));return row
   out=mapping(parts,change);name=arm+'_'+order;runs.append(name);d=WORK/'training'/name
   for rank,p in enumerate(out):put(d/f'partition{rank}.json',p)
   put(d/'slots.json',slots)
   if any(replaced[c]>len(sequences[c])/4 for c in T):raise RuntimeError('Quarter-exposure bound exceeded')
   if any(len({i for cc,i in kept if cc==c})!=len(set(sequences[c])) for c in T):raise RuntimeError('Original supervision coverage changed')
   contract=dict(arm=arm,order=order,positions=dict(roles),target_cases=len(T),target_positions=sum(counter.values()),replaced_positions=sum(replaced.values()),target_fraction=sum(replaced.values())/max(1,sum(counter.values())),global_fraction=sum(replaced.values())/24000,all_original_decisions_retained=True,pool_decisions=sum(len(source[c]) for c in T),source='fixed matched pool, every fourth occurrence of the same original decision')
   exposure[name]=contract;put(d/'contract.json',contract)
 cfg=dict(route=route,runs=runs,arms=arms,budget=gate['budget'],target=T)
 put(WORK/'frozen/training.json',cfg);put(WORK/'labels/pools.json',dict(new=new));put(PLAN/'results/exposure.json',exposure)
 (PLAN/'results/READY.md').write_text('# 联合训练准入\n\n唯一执行路线：'+route+'。两份 NS 已形成完整 3000 步端点；未读取其自主评测成绩。所有原 N 不同监督至少保留一次，仅同一原决策的第 4、8、12…次曝光以匹配标签替换。\n\n```json\n'+json.dumps(dict(budget=gate['budget'],exposure=exposure),ensure_ascii=False,indent=2)+'\n```\n')
 stage('JOINT_READY','frozen_unpublished',phase='JOINT_READY');publish('Freeze eligible joint supervision and matched fourth-exposure slots before training');put(WORK/'READY_PUBLISHED',dict(time=time.time()));stage('JOINT_READY','published');return cfg
