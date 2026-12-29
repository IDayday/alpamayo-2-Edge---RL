"""Read-only historical H1 workers. No simulator, model or training imports."""
from common import *
from collections import Counter,defaultdict
import math,statistics,concurrent.futures as cf,importlib.util

def data():
 a=js(G/'inventory/anchors.json');ss=js(G/'frozen/discovery.json');ts={p.stem:js(p) for p in (G/'tasks').glob('*.json')}
 panel=list(csv.DictReader((PLAN.parent/'student_value/results/S1/bank/panel.csv').open()))
 return {x['case']:x for x in a},{x['case']:x for x in ss},ts,panel

def oldresult(ts,n):
 t=ts[n]
 return oldresult(ts,t['target']) if t['state']=='alias' else t.get('result')
def public_report(letter,title,z,notes):
 dest=PLAN/'results/H1'/letter;dest.mkdir(parents=True,exist_ok=True)
 put(dest/'aggregate.json',z)
 (dest/'REPORT.md').write_text('# '+title+'\n\n仅使用既有历史；本分析未新增仿真、前向或训练。逐场身份及轨迹保留私有。\n\n'+notes+'\n\n```json\n'+json.dumps(z,ensure_ascii=False,indent=2)+'\n```\n')
 put(WORK/'H1'/letter/'done.json',dict(time=time.time(),public='H1/'+letter+'/aggregate.json'))

def summary(v):
 v=[float(x) for x in v if x is not None and math.isfinite(float(x))]
 return dict(n=len(v),mean=statistics.mean(v),median=statistics.median(v),min=min(v),max=max(v)) if v else dict(n=0)
def counts(ep):return dict(n=len(ep),ds_mean=statistics.mean(r['DS'] for r in ep),success=sum(r['success'] for r in ep),strict=sum(r['strict'] for r in ep),fault=sum(r['fault'] for r in ep),contact=sum(r['contacts']>0 for r in ep))
def coarse(r):
 if r['strict']:return 'strict_success'
 if r['fault']:return 'fault_contact'
 if r['contacts']:return 'other_contact'
 if r['success']:return 'noncontact_nonstrict_success'
 q=r['termination']
 if 'offroad' in q or 'off_road' in q or 'off_route' in q or q=='off_drivable':return 'noncontact_offroad'
 if 'timeout' in q or q in ('max_frames','frame_limit','time_limit'):return 'noncontact_timeout'
 if 'stall' in q or 'stuck' in q:return 'noncontact_stall'
 return 'other:'+q

def exposure(a,ss):
 S={c for c,s in ss.items() if s['group']=='S'};token={x['token']:c for c,x in a.items()}
 out={};raw=[]
 for order in rules.ORDERS:
  out[order]={}
  for arm,root in [('N',SV/'training'/f'S2_{order}_N'),('C',G/'training'/f'C_{order}')]:
   parts=[js(root/f'partition{r}.json') for r in (0,1)]
   hist=defaultdict(Counter);thirds=defaultdict(Counter);roles=Counter()
   for step in range(3000):
    for rank,p in enumerate(parts):
     for slot,i in enumerate(p['batches'][step]):
      row=p['rows'][i];roles[row['role']]+=1;c=token.get(row['token'])
      if c not in S or row['role']!='repair':continue
      f=row['f'];hist[c][(row['owner'],row['name'],f)]+=1
      # Span fixed from original N intervention and actual executed nominal endpoint.
      nom=js(a[c]['plans']) if c not in span_cache else None
      if nom is not None:span_cache[c]=(a[c]['grid'][0][0],max(t['frame'] for t in nom['executed'])+1)
      start,end=span_cache[c];third='outside' if not start<=f<end else ('first','middle','last')[min(2,int(3*(f-start)/(end-start)))];thirds[c][third]+=1
   unique=sum(len(v) for v in hist.values());rep=[n for v in hist.values() for n in v.values()];qs={str(q):float(__import__('numpy').quantile(rep,q)) for q in [0,.25,.5,.75,.9,1]}
   out[order][arm]=dict(roles=dict(roles),target_positions=sum(rep),unique_decisions=unique,repeat_quantiles=qs,effective_samples=sum(rep)**2/sum(n*n for n in rep),span_exposure=dict(sum(thirds.values(),Counter())))
   raw.extend(dict(order=order,arm=arm,case=c,decisions=len(v),positions=sum(v.values()),span=dict(thirds[c])) for c,v in hist.items())
 put(WORK/'H1/a/exposure_rows.json',raw)
 return out
span_cache={}

def h1a():
 a,ss,ts,panel=data();S={c for c,s in ss.items() if s['group']=='S'};M=set(a);K={p['case'] for p in panel if int(p['K'])};U={p['case'] for p in panel}-K
 groups={'S':S,'M_without_S':M-S,'U_without_M':U-M,'K':K,'U':U,'full':U|K}
 ep=js(G/'evaluation/episodes.json')
 if len(ep)!=1120:raise RuntimeError('H1 requires all historical C/N endpoints')
 def load(r):
  r=dict(r,score=r['DS'],strict=int(r['success'] and r['goal'] and not r['contacts']));q=Path(r['attempt']);m=js(q/'results/navsafe_metrics.json');ticks=readlines(q/'ticks.jsonl')
  r.update(progress=m.get('driving_score_breakdown',{}).get('route_completion_pct'),efficiency=m['metrics'].get('efficiency_pct'),coarse=coarse(r));return r,ticks
 with cf.ThreadPoolExecutor(max_workers=12) as pool:loaded=list(pool.map(load,ep))
 ep=[v[0] for v in loaded];tickmap={(r['arm'],r['order'],r['case']):t for r,t in loaded};rr={(r['arm'],r['order'],r['case']):r for r in ep}
 spec=importlib.util.spec_from_file_location('paired_h1',PLAN.parent/'student_value/paired.py');paired=importlib.util.module_from_spec(spec);spec.loader.exec_module(paired)
 z=dict(valid_pairs=560,groups={},exposure=exposure(a,ss));drive_rows=[];delta_dirs={}
 for g,cases in groups.items():
  p=[r for r in panel if r['case'] in cases];e=[r for r in ep if r['case'] in cases]
  est=paired.estimate(p,e,{'C':1.,'N':-1.},list(rules.ORDERS));[est.pop(k,None) for k in ['robust','lead','success_gain']];est['contribution_to_full_ds']=est['mean']['ds']*len(cases)/280
  zz=dict(cases=len(cases),sources=len({r['drive'] for r in p}),effect=est,orders={})
  for order in rules.ORDERS:
   pairs=[(rr['N',order,c],rr['C',order,c]) for c in sorted(cases)];flips={}
   for m in ['success','strict','fault']:
    cc=Counter(f"{l[m]}{r[m]}" for l,r in pairs);flips[m]={k:cc[k] for k in ['00','01','10','11']}
   term=Counter((l['termination'],r['termination']) for l,r in pairs);ct=Counter((l['coarse'],r['coarse']) for l,r in pairs)
   fault_out=Counter(r['coarse'] for l,r in pairs if l['fault'] and not r['fault']);fault_in=Counter(l['coarse'] for l,r in pairs if r['fault'] and not l['fault'])
   klose=Counter(r['coarse'] for l,r in pairs if g=='K' and l['strict'] and not r['strict'])
   commons=[];stalls=Counter();speedN=[];speedC=[]
   for l,r in pairs:
    nt=tickmap['N',order,l['case']];ctt=tickmap['C',order,l['case']];right=min(nt[-1]['frame'],ctt[-1]['frame'])
    nr={x['frame']:x for x in nt};cr={x['frame']:x for x in ctt};ids=sorted(nr.keys()&cr.keys());ids=[i for i in ids if 8<=i<=right]
    dif=[cr[i]['speed']-nr[i]['speed'] for i in ids];commons.append(dict(case=l['case'],n=len(ids),speed_delta=statistics.mean(dif) if dif else None))
    for arm,ticks in [('N',nt),('C',ctt)]:
     run=0;has=False;prev=None
     for t in ticks:
      run=(run+1 if prev is not None and t['frame']==prev+1 else 1) if t['speed']<.5 and t['frame']>=8 else 0
      prev=t['frame'];has|=run>=30
     stalls[arm]+=int(has and not (l if arm=='N' else r)['goal'])
    if ids:speedN.append(statistics.mean(nr[i]['speed'] for i in ids));speedC.append(statistics.mean(cr[i]['speed'] for i in ids))
   zz['orders'][order]=dict(N=counts([l for l,r in pairs]),C=counts([r for l,r in pairs]),flips=flips,termination_matrix=[dict(N=k[0],C=k[1],n=v) for k,v in sorted(term.items())],coarse_matrix=[dict(N=k[0],C=k[1],n=v) for k,v in sorted(ct.items())],fault_removed_destinations=dict(fault_out),fault_added_origins=dict(fault_in),K_strict_deterioration=dict(klose),endpoint_progress_N=summary(l['progress'] for l,r in pairs),endpoint_progress_C=summary(r['progress'] for l,r in pairs),comfort_N=summary(l['comfort'] for l,r in pairs),comfort_C=summary(r['comfort'] for l,r in pairs),end_N=summary(l['end'] for l,r in pairs),end_C=summary(r['end'] for l,r in pairs),common_valid_interval_speed_delta=summary(v['speed_delta'] for v in commons),common_valid_interval_speed_N=summary(speedN),common_valid_interval_speed_C=summary(speedC),non_goal_low_speed_30_ticks=dict(stalls),efficiency_N=summary(l['efficiency'] for l,r in pairs),efficiency_C=summary(r['efficiency'] for l,r in pairs))
   for c in sorted(cases):
    l,r=rr['N',order,c],rr['C',order,c];delta_dirs[c,order]=r['DS']-l['DS']
   for drive in sorted({r['drive'] for r in p}):
    pp=[(l,r) for l,r in pairs if next(x['drive'] for x in p if x['case']==l['case'])==drive]
    drive_rows.append(dict(comparison='C-N',panel=g,order=order,drive='source_'+drive[1:].zfill(3),n=len(pp),ds_sum=sum(r['DS']-l['DS'] for l,r in pp),success=sum(r['success']-l['success'] for l,r in pp),strict=sum(r['strict']-l['strict'] for l,r in pp),fault=sum(r['fault']-l['fault'] for l,r in pp),lost=-sum(r['success']-l['success'] for l,r in pp) if g=='K' else 0))
  zz['order_direction']=dict(positive_both=sum(delta_dirs[c,rules.ORDERS[0]]>0 and delta_dirs[c,rules.ORDERS[1]]>0 for c in cases),negative_both=sum(delta_dirs[c,rules.ORDERS[0]]<0 and delta_dirs[c,rules.ORDERS[1]]<0 for c in cases),opposite=sum(delta_dirs[c,rules.ORDERS[0]]*delta_dirs[c,rules.ORDERS[1]]<0 for c in cases))
  z['groups'][g]=zz
 # Preserve raw decomposition, no rounded subtraction.
 z['contribution_sum']=sum(z['groups'][g]['effect']['contribution_to_full_ds'] for g in ['S','M_without_S','U_without_M','K'])
 sz=z['groups']['S']['orders'];criteria=[]
 for o in rules.ORDERS:
  v=sz[o];d=v['fault_removed_destinations'];inc=sum(n for k,n in d.items() if 'timeout' in k or 'stall' in k or ('other:' in k and 'contact' not in k));succ=d.get('strict_success',0)
  criteria.append(dict(order=o,fault_decreased=v['C']['fault']<v['N']['fault'],strict_destinations=succ,incomplete_destinations=inc,progress_decreased=v['endpoint_progress_C']['mean']<v['endpoint_progress_N']['mean']))
 z['safety_passage_diagnosis']=dict(conditions=criteria,label='安全改善伴随通行不足线索' if all(x['fault_decreased'] and x['incomplete_destinations']>x['strict_destinations'] and x['progress_decreased'] for x in criteria) else '部分实际恢复' if all(x['strict_destinations']>x['incomplete_destinations'] for x in criteria) else '混合或未决')
 put(WORK/'H1/a/endpoints.json',ep);write_csv(PLAN/'results/H1/a/drive_totals.csv',drive_rows)
 public_report('a','H1a：历史行为变化、风险与曝光',z,'配对区间按 drive 整组重采样 20,000 次，种子 241223。终止类别保留原生未知项。低速代理不证明等待不合理；效率缺测不以零补齐。')
 return z

def h1b():
 a,ss,ts,panel=data();cells=Counter();reps=Counter();timing=[];duration=[];cross=Counter();sets=Counter();initial=Counter();g2=[];logical=0;physical=set();Wcases=set();Idrives=set();allW=set();allI=set()
 def oc(n):return outcome(oldresult(ts,n)) if n else 'not_dispatched'
 def full(n):
  r=oldresult(ts,n);return bool(r and all(x['actual_ticks']==x['length'] for x in r['segments']))
 for c,s in ss.items():
  g=s['g1'];initial[oc(g['0'])]+=1;vals=[oc(g.get(str(i))) for i in range(4)];cross[tuple(vals)]+=1;cells.update(vals);reps[s['group']]+=1
  if vals[0]=='F':
   tv=vals[1]=='Q';dv=vals[2]=='Q';sets['both' if tv and dv else 'time_only' if tv else 'duration_only' if dv else 'both_fail_alternate_long_Q' if vals[3]=='Q' else 'other_or_all_fail']+=1
  if 'selected' in s and s['group']=='S':
   seg=ts[s['selected']]['spec']['segments'][0];orig=a[c]['grid'][0][0]
   if seg[0]!=orig:timing.append(c)
   if seg[1]==15:duration.append(c)
  physical.update(g.values());logical+=len(g)
  if not s.get('cells'):continue
  entries=[]
  for cell in s['cells']:
   r=oldresult(ts,cell['task']);spec=ts[cell['task']]['spec'];phys=cell['task'];physical.add(phys);logical+=1
   xx=next(x for x in s['cells'] if x['g']==cell['g'] and x['z']==a[c]['x'])
   controls=cell.get('controls',{});physical.update(controls.values());logical+=len(controls)
   opportunity=cell['z']!=a[c]['x'] and oc(cell['task'])=='Q' and full(xx['task']) and 'yy' in controls and full(controls['yy'])
   w=opportunity and oc(xx['task'])=='F' and oc(controls['yy'])=='F'
   ind=oc(cell['task'])=='Q' and oc(controls.get('drop_first'))=='F' and oc(controls.get('continuous_xz'))=='F' and (cell['z']==a[c]['x'] or oc(controls.get('continuous_xx'))=='F')
   if opportunity:Wcases.add(c)
   if w:allW.add(c)
   if ind:allI.add(c)
   entries.append(dict(actor='XX' if cell['z']==a[c]['x'] else 'XY',window=cell['g']-s['t']-s['k'],outcome=oc(cell['task']),full=full(cell['task']),W_opportunity=opportunity,W=bool(w),I=bool(ind),controls={k:oc(v) for k,v in controls.items()}))
  g2.append(dict(case=c,drive=a[c]['drive'],group=s['group'],entries=entries))
 vm=js(G/'validation/tasks.json');vp=js(G/'frozen/validation_plan.json');repl=[]
 for c,m in vm.items():
  r={k:oc(n) for k,n in m.items()};sel=oldresult(ts,m['selected']);u=oldresult(ts,m['unassisted']);why='confirmed' if r['selected']=='Q' and r['unassisted']=='F' else 'natural_baseline_success' if u['success'] else 'intervention_failure' if not sel['success'] else 'success_not_teaching_Q'
  if vp[c]['group']=='R' and why=='confirmed' and any(r.get(k)!='F' for k in ['drop_first','drop_second']):why='control_success_or_incomplete'
  repl.append(dict(case=c,group=vp[c]['group'],outcomes=r,classification=why))
 put(WORK/'H1/b/cross_records.json',dict(cases=g2,validation=repl))
 z=dict(initial_5=dict(initial),G1_cells=dict(cells),G1_cross=[dict(outcomes=list(k),n=v) for k,v in sorted(cross.items())],first_failure_logical_sets=dict(sets),representatives=dict(reps),timing_representatives=len(timing),duration_representatives=len(duration),overlap=len(set(timing)&set(duration)),timing_strong_original_both_F_then_alt_Q=sum(oc(s['g1'].get('0'))=='F' and oc(s['g1'].get('2'))=='F' and any(oc(s['g1'].get(k))=='Q' for k in ['1','3']) for s in ss.values()),G2_attempted_cases=len(g2),G2_no_window=sum(s['group']=='structure' for s in ss.values()),G2_cells=[dict(actor=k[0],window=k[1],outcome=k[2],full=k[3],n=v) for k,v in Counter((x['actor'],x['window'],x['outcome'],x['full']) for c in g2 for x in c['entries']).items()],W_complete_opportunity_cases=len(Wcases),W_complete_opportunity_drives=len({a[c]['drive'] for c in Wcases}),any_cell_W=len(allW),any_cell_I=len(allI),logical_observations=logical,unique_physical_tasks=len(physical),validation= [dict(group=k[0],classification=k[1],n=v) for k,v in Counter((r['group'],r['classification']) for r in repl).items()],G_gates=js(G/'validation/gates.json'),mechanisms=js(PLAN.parent/'closed_loop_correction/results/mechanisms.json'))
 z['W_interpretation']='结构性不足，不能将零代表命中解释为普遍无互补' if len(Wcases)<3 or len({a[c]['drive'] for c in Wcases})<3 else '只约束固定日程的已执行专家组合'
 public_report('b','H1b：干预机会、交叉与有效分母',z,'不同逻辑单元可能共用同一物理分支。所有判定保留原代表，any-cell 仅描述。未派发、自然成功和技术缺失均不并入失败。')
 return z

def nominal(a,f):
 plans=js(a['plans']);pre=next((t for t in plans['executed'] if t['frame']==f-1),None)
 row=next((t for t in a['decisions'] if t['role']=='repair' and t['f']==f),None)
 if pre is None or row is None:return None
 leaf=js(Path(a['plans']).parent.parent/'leaf.json');ev=[(int(t),x) for t,x,*_ in leaf['events'] if int(t)<=f]
 actor=max(ev,key=lambda x:x[0])[1] if ev else None
 ctx=row['ctx'];return dict(position=pre['position'],heading=pre['heading'],speed=pre['speed_mps'],steer=ctx[21:31:2],acc=ctx[22:31:2],target=ctx[36:41],valid=all(x==1 for x in ctx[31:36]),actor=actor)

def difference(a,r,f,actor):
 n=nominal(a,f)
 if not n:return dict(state='unidentifiable_nominal_same_clock')
 ticks={t['frame']:t for t in readlines(Path(r['attempt'])/'ticks.jsonl')};q=[ticks.get(f+i) for i in range(5)]
 if any(t is None for t in q):return dict(state='incomplete_expert_cycle')
 if not n['valid']:return dict(state='nominal_mask_incomplete')
 if any(t['actor']!=actor for t in q):return dict(state='actor_not_matching_executed_cycle')
 fields=['commanded_steering','commanded_acceleration','target_speed_mps']
 if any(any(k not in t['control'] for k in fields) for t in q):return dict(state='native_control_fields_missing')
 d=math.dist(q[0]['position'][:2],n['position'][:2]);yaw=(q[0]['heading']-n['heading']+math.pi)%(2*math.pi)-math.pi;speed=q[0]['speed']-n['speed'];diffs=[[t['control'][k]-n[kk][j] for j,t in enumerate(q)] for k,kk in zip(fields,['steer','acc','target'])]
 s,v,hit=rules.novelty(d,yaw,speed,*diffs)
 return dict(state='observed',same_expert=n['actor']==actor,nominal_actor=n['actor'],actual_actor=actor,position=d,heading=yaw,speed=speed,s=s,a=v,new=hit,mode='controller',control_mae={k:sum(abs(x) for x in vv)/5 for k,vv in zip(['steering','acceleration','target_speed'],diffs)})

def h1c():
 a,ss,ts,panel=data();reps=[s for s in ss.values() if s['group']=='R'];vmap=js(G/'validation/tasks.json');rows=[]
 for s in reps:
  c=s['case'];d=s['representative'];g=d['g'];actor=d['z']
  for flow,n in [('d',s['selected']),('v',vmap[c]['selected'])]:
   r=oldresult(ts,n)
   for off in [0,5,10]:rows.append(dict(case=c,drive=a[c]['drive'],flow=flow,cycle=off//5,**difference(a[c],r,g+off,actor)))
 sensitivity=[]
 for s in ss.values():
  for cell in s.get('cells',[]):
   r=oldresult(ts,cell['task'])
   if outcome(r)=='Q':sensitivity.append(dict(case=s['case'],drive=a[s['case']]['drive'],**difference(a[s['case']],r,cell['g'],cell['z'])))
 put(WORK/'H1/c/novelty_rows.json',dict(representatives=rows,other_Q=sensitivity))
 z={}
 for flow in ['d','v']:
  z[flow]={}
  for cycle in [0,1,2]:
   rr=[r for r in rows if r['flow']==flow and r['cycle']==cycle];v=[r for r in rr if r['state']=='observed'];same=[r for r in v if r['same_expert']];hit=[r for r in same if r['new']]
   z[flow][str(cycle)]=dict(n=len(rr),observed=len(v),missing=dict(Counter(r['state'] for r in rr if r['state']!='observed')),same_expert=len(same),different_expert=len(v)-len(same),two_by_two=[dict(state_changed=k[0],action_changed=k[1],n=n) for k,n in Counter((r['s']>=.1,r['a']>=.1) for r in v).items()],s=summary(r['s'] for r in v),a=summary(r['a'] for r in v),position_m=summary(r['position'] for r in v),heading_rad=summary(abs(r['heading']) for r in v),speed_mps=summary(abs(r['speed']) for r in v),control_mae={k:summary(r['control_mae'][k] for r in v) for k in ['steering','acceleration','target_speed']},mode_counts=dict(Counter(r['mode'] for r in v)),same_expert_new=len(hit),same_expert_new_sources=len({r['drive'] for r in hit}),descriptive_thresholds={str(t):sum(r['s']>=t and r['a']>=t for r in same) for t in [.05,.1,.2]})
 z['other_Q_sensitivity']=dict(unique_cases=len({r['case'] for r in sensitivity}),observed=sum(r['state']=='observed' for r in sensitivity),missing=dict(Counter(r['state'] for r in sensitivity if r['state']!='observed')))
 primary=z['d']['0'];percase=defaultdict(list)
 for r in sensitivity:percase[r['case']].append(r)
 z['other_Q_sensitivity']['case_aggregates']=dict(cases=len(percase),observed_cases=sum(any(r['state']=='observed' for r in v) for v in percase.values()),same_expert_new_cases=sum(any(r['state']=='observed' and r['same_expert'] and r['new'] for r in v) for v in percase.values()),case_mean_s=summary(statistics.mean(r['s'] for r in v if r['state']=='observed') for v in percase.values() if any(r['state']=='observed' for r in v)))
 z['conclusion']='至少三个来源的同专家新修正线索' if primary['same_expert_new']>=3 and primary['same_expert_new_sources']>=3 else '仅实例或不可识别，不能替代 H3 准入'
 public_report('c','H1c：双段纠偏的同钟状态与控制差异',z,'主对齐使用名义 executed[g−1] 的实际后状态与分支 ticks[g] 的前状态；未对缺帧插值。控制来自完整五 tick 原生命令与原 N ctx，明确区分同专家、不同专家和不可观测。')
 return z

if __name__=='__main__':globals()['h1'+sys.argv[1]]()
