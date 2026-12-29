"""Restore actual N clocks and lock all H2/H3 opportunities before new computation."""
from common import *
from collections import Counter,defaultdict
import math

def original(order):return [js(SV/'training'/f'S2_{order}_N'/f'partition{r}.json') for r in (0,1)]
def iterate(parts):
 for k in range(3000):
  for rank in (0,1):
   for pos,i in enumerate(parts[rank]['batches'][k]):yield k,rank,pos,parts[rank]['rows'][i]
def mapping(parts,change):
 out=[dict(rows=[],batches=[]) for _ in (0,1)];seen=[{} for _ in (0,1)]
 for k in range(3000):
  for rank in (0,1):
   batch=[]
   for pos,i in enumerate(parts[rank]['batches'][k]):
    old=parts[rank]['rows'][i];row=change(k,rank,pos,old)
    key=(row['owner'],row['name'],row['role'])
    if key not in seen[rank]:seen[rank][key]=len(out[rank]['rows']);out[rank]['rows'].append(row)
    batch.append(seen[rank][key])
   out[rank]['batches'].append(batch)
 return out

def actor_at(a,f):
 events=js(Path(a['plans']).parent.parent/'leaf.json')['events'];v=[(int(e[0]),e[1]) for e in events if int(e[0])<=f]
 if not v:raise RuntimeError('Missing actual nominal teacher actor')
 return max(v,key=lambda e:e[0])[1]
def full_valid(row):return len(row.get('ctx',[]))==41 and all(v==1 for v in row['ctx'][31:36])
def build():
 a={r['case']:r for r in js(G/'inventory/anchors.json')};states={s['case']:s for s in js(G/'frozen/discovery.json')};S=js(G/'frozen/learning_route.json')['cases'];labels=js(G/'labels/materialized.json');token={v['token']:c for c,v in a.items()}
 put(WORK/'inventory/anchors.json',list(a.values()))
 Nparts={o:original(o) for o in rules.ORDERS};Nrows={};contract={};differ={};delta=set(S);pool={}
 for o,parts in Nparts.items():
  rows=defaultdict(dict)
  for _,_,_,r in iterate(parts):
   c=token.get(r['token'])
   if c and r['role']=='repair':
    key=(r['owner'],r['name'],r['f']);rows[c][key]=r
  Nrows[o]={c:{r['f']:r for r in dd.values()} for c,dd in rows.items()}
  pools={}
  for c in S:
   frames=rules.short_ticks(a[c]['grid'][0][0],len(labels[c]['first']),set(Nrows[o][c]));pools[c]=[Nrows[o][c][f] for f in frames]
   if not all(full_valid(r) for r in pools[c]):raise RuntimeError('Original short N has invalid labels')
  pool[o]=pools
  counter=Counter();roles=Counter();positions=[]
  def change(k,rank,pos,old):
   roles[old['role']]+=1;c=token.get(old['token'])
   if c not in S or old['role']!='repair':return old
   j=counter[c];counter[c]+=1;row=pools[c][j%len(pools[c])];positions.append(dict(step=k+1,rank=rank,slot=pos,case=c,old=old['name'],new=row['name'],frame=row['f']));return row
  out=mapping(parts,change);d=WORK/'training'/('NS_'+o)
  for r,p in enumerate(out):put(d/f'partition{r}.json',p)
  put(d/'slots.json',positions)
  if dict(counter)!=js(G/'training'/('C_'+o)/'contract.json').get('replacement_count',{}):
   # Some historical contracts use a fuller schema; compare direct actual C positions instead.
   cp=[js(G/'training'/('C_'+o)/f'partition{r}.json') for r in (0,1)];ct=Counter(token[r['token']] for _,_,_,r in iterate(cp) if r['role']=='repair' and token.get(r['token']) in S)
   if ct!=counter:raise RuntimeError('Short N and C target slots differ')
  # Semantic difference: moved decision clock or an actual changed history/actor/control/mask, not a path rename.
  diff={};same=[]
  for c in S:
   cc=labels[c]['first'];nn=pools[c];state=states[c];spec=js(G/'tasks'/(state['selected']+'.json'))['spec'];seg=spec['segments'][0]
   why=[]
   for cr,nr in zip(cc,nn):
    if cr['f']!=nr['f']:why.append('decision_clock')
    if seg[0]!=a[c]['grid'][0][0]:why.append('causal_handover_history')
    if actor_at(a[c],nr['f'])!=seg[2]:why.append('executed_expert')
    # Context is actual execution and validity; input floats have original float32 rounding.
    if max(abs(x-y) for x,y in zip(cr['ctx'],nr['ctx']))>1e-4:why.append('state_or_control_supervision')
    if list(cr['ctx'][31:36])!=list(nr['ctx'][31:36]):why.append('valid_mask')
   if why:diff[c]=sorted(set(why))
   else:same.append(c)
  differ[o]=diff;delta&=set(diff)
  contract[o]=dict(order=o,arm='NS',steps=3000,positions=dict(roles),target_repair_positions=sum(counter.values()),unique_short_decisions=sum(len(v) for v in pools.values()),unique_original_target_decisions=sum(len(Nrows[o][c]) for c in S),per_case_positions=dict(counter),semantic_equal_to_C_cases=len(same),semantic_difference_cases=len(diff),initialization='RC102/u10000',optimizer='new FP32 fused AdamW',recipe=dict(lr=8e-6,warm=80,cool=900,mode='tracking',preserve=1,cap=0,denoising_points=4,global_slots=8,ranks=2))
  put(d/'contract.json',contract[o])
 put(WORK/'frozen/NS.json',dict(S=S,delta=sorted(delta),differences=differ,pools=pool,contracts=contract,aliases={}))
 # Original sampled nominal repair decisions, in both orders, not nominal trajectory existence alone.
 A=[c for c,s in states.items() if not js(G/'tasks'/(s['g1']['0']+'.json'))['result']['success']]
 menus={}
 for c in sorted(A):
  aa=a[c];f=aa['grid'][0][0];old=js(G/'tasks'/(states[c]['g1']['0']+'.json'))['result'];plan=js(aa['plans']);end=max(x['frame'] for x in plan['executed'])+1
  ticks=set(Nrows[rules.ORDERS[0]][c])&set(Nrows[rules.ORDERS[1]][c]);ticks={t for t in ticks if all(full_valid(Nrows[o][c][t]) for o in rules.ORDERS)}
  opportunities=[]
  for g,L in rules.clocks(f,end,ticks):
   if not L:continue
   actors=[actor_at(aa,t) for t in range(g,g+15,5)]
   opportunities.append(dict(g=g,L=list(L),actors=actors,segments=[[f,5,aa['x']]]+[[t,5,actor] for t,actor in zip(range(g,g+15,5),actors)],groups=[[f,5],[g,15]],structural_reachable=g<old['end'],nominal_end=end))
  menus[c]=dict(case=c,drive=aa['drive'],f=f,O='old:'+states[c]['g1']['0'],windows=opportunities)
 put(WORK/'frozen/H3_menu.json',menus)
 rotations={}
 for route in ['feedback','single_diagnostic','compression_only']:
  arms=list(rules.budget(route)['arms']);rotations[route]={f'c{q+1:03d}_{o}':arms[(q+s)%len(arms):]+arms[:(q+s)%len(arms)] for q in range(280) for s,o in enumerate(rules.ORDERS)}
 put(WORK/'frozen/all_evaluation_rotations.json',rotations)
 put(WORK/'frozen/heads.json',{arm+'_'+o:dict(arm=arm,order=o,source=str(SV/'training'/f'S2_{o}_N/3000.pt') if arm=='N' else str(G/'training'/f'C_{o}/3000.pt') if arm=='C' else str(WORK/'training'/(arm+'_'+o)/'3000.pt')) for arm in ['N','C','NS','P','J','PS','JS'] for o in rules.ORDERS})
 pub=dict(S_cases=len(S),S_sources=len({a[c]['drive'] for c in S}),delta_cases=len(delta),delta_sources=len({a[c]['drive'] for c in delta}),orders={o:{k:v for k,v in z.items() if k!='per_case_positions'} for o,z in contract.items()},H3_original_failures=len(A),H3_clock_counts=dict(Counter(str(w['g']-m['f']) for m in menus.values() for w in m['windows'])),H3_reachable_clock_counts=dict(Counter(str(w['g']-m['f']) for m in menus.values() for w in m['windows'] if w['structural_reachable'])),noise_validation_offset=rules.VALIDATION_OFFSET,all_route_budgets={k:rules.budget(k) for k in rotations},prediction=dict(H2='N > NS; C versus NS independently tested',H3='J > P and J > N; secondary JS versus PS only if prescribed'),aliases={},training_authorization='NS two heads now; joint heads only after route and NS endpoints published')
 put(PLAN/'results/NS_LOCK.json',pub)
 (PLAN/'results/NS_LOCK.md').write_text('# NS 与 H3 预注册运行锁\n\n逐槽恢复原 S2 分区；仅替换 S29 修正位置，不改变 prefix/retain、双 rank、训练时钟和损失。H3 机会仅由原始首次五 tick 介入官方失败、实际已训练名义时钟、原专家日程及固定两窗产生。所有潜在训练臂和评测轮换在新数据产生前锁定。\n\n```json\n'+json.dumps(pub,ensure_ascii=False,indent=2)+'\n```\n')
 stage('NS_LOCK','frozen_unpublished',phase='NS_LOCK')
 publish('Freeze N-short slot contracts and all H3 windows, actor schedules and endpoint rotations')
 put(WORK/'NS_LOCK_PUBLISHED',dict(time=time.time()));stage('NS_LOCK','published')
 return pub
