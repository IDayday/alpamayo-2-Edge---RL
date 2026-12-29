"""Historical comparison opportunity denominators and representative selection sensitivity."""
from history import *
def build():
 a,ss,ts,panel=data();vp=js(G/'frozen/validation_plan.json');vm=js(G/'validation/tasks.json');out={};pairrows=[];strong=[]
 def oc(n):return outcome(oldresult(ts,n)) if n else 'not_dispatched'
 def full(n):
  r=oldresult(ts,n) if n else None
  return bool(r and all(x['actual_ticks']==x['length'] for x in r['segments']))
 for c,s in ss.items():
  q=s['g1']
  for short,long in [('0','1'),('2','3')]:
   if short not in q or long not in q:continue
   p,qid=q[short],q[long];r1,r2=oldresult(ts,p),oldresult(ts,qid);f1=ts[p]['spec']['segments'][0][0];f2=ts[qid]['spec']['segments'][0][0]
   pairrows.append(dict(case=c,drive=a[c]['drive'],kind='timing',direction='advance' if f2<f1 else 'delay',left=oc(p),right=oc(qid),left_full=full(p),right_full=full(qid),logical=(short,long)))
  for short,long in [('0','2'),('1','3')]:
   if short not in q or long not in q:continue
   p,qid=q[short],q[long];pairrows.append(dict(case=c,drive=a[c]['drive'],kind='duration' if short=='0' else 'duration_alternate',direction='longer',left=oc(p),right=oc(qid),left_full=full(p),right_full=full(qid),logical=(short,long)))
  if oc(q.get('0'))=='F' and oc(q.get('2'))=='F' and any(oc(q.get(k))=='Q' for k in ['1','3']):strong.append(c)
 for kind in ['timing','duration','duration_alternate']:
  rows=[r for r in pairrows if r['kind']==kind];valid=[r for r in rows if r['left_full'] and r['right_full']]
  out[kind]=dict(logical_pairs=len(rows),unique_cases=len({r['case'] for r in rows}),drives=len({r['drive'] for r in rows}),both_fully_executed=len(valid),full_unique_cases=len({r['case'] for r in valid}),full_drives=len({r['drive'] for r in valid}),cross=[dict(left=k[0],right=k[1],direction=k[2],n=n) for k,n in Counter((r['left'],r['right'],r['direction']) for r in rows).items()],full_cross=[dict(left=k[0],right=k[1],n=n) for k,n in Counter((r['left'],r['right']) for r in valid).items()])
 out['strong_timing_only']=dict(cases=len(strong),sources=len({a[c]['drive'] for c in strong}))
 # Every XY cell lists separately whether YY/XX were actually run and fully executed.
 logical=[];physical=set();any_flags=defaultdict(set);rep_flags=Counter();other=[]
 for c,s in ss.items():
  for cell in s.get('cells',[]):
   x=a[c]['x'];XX=next(z for z in s['cells'] if z['g']==cell['g'] and z['z']==x);cc=cell.get('controls',{});XY=cell['z']!=x
   opportunity=XY and oc(cell['task'])=='Q' and full(XX['task']) and full(cc.get('yy'))
   W=opportunity and oc(XX['task'])=='F' and oc(cc.get('yy'))=='F';I=oc(cell['task'])=='Q' and oc(cc.get('drop_first'))=='F' and oc(cc.get('continuous_xz'))=='F' and (not XY or oc(cc.get('continuous_xx'))=='F');R=oc(cell['task'])=='Q' and oc(cc.get('drop_first'))=='F'
   for flag,val in [('W',W),('I',I),('WI',W and I),('R',R)]:
    if val:any_flags[flag].add(c)
    if s.get('selected')==cell['task'] and val:rep_flags[flag]+=1
   q=dict(case=c,drive=a[c]['drive'],actor_pair='XY' if XY else 'XX',outcome=oc(cell['task']),full=full(cell['task']),XX=oc(XX['task']),XX_full=full(XX['task']),YY=oc(cc.get('yy')),YY_full=full(cc.get('yy')),W_opportunity=opportunity,controls=cc)
   logical.append(q);physical.add(cell['task']);physical.update(cc.values())
  if s.get('group')=='R':
   rep=s['representative'];selected=oldresult(ts,s['selected']);same=[z for z in s['cells'] if z['z']==rep['z'] and z['g']!=rep['g']]
   for z in same:
    other.append(dict(case=c,drive=a[c]['drive'],flow='d',selected=oc(s['selected']),other=oc(z['task']),other_full=full(z['task'])))
   if c in vm and 'other_time' in vm[c]:other.append(dict(case=c,drive=a[c]['drive'],flow='v',selected=oc(vm[c]['selected']),other=oc(vm[c]['other_time']),other_full=full(vm[c]['other_time'])))
 out['G2_cell_opportunities']=[dict(pair=k[0],outcome=k[1],fully_executed=k[2],XX_fully_executed=k[3],YY_fully_executed=k[4],n=n) for k,n in Counter((r['actor_pair'],r['outcome'],r['full'],r['XX_full'],r['YY_full']) for r in logical).items()]
 out['G2_any_cell_flags']={k:dict(cases=len(v),sources=len({a[c]['drive'] for c in v}),representatives=rep_flags[k]) for k,v in any_flags.items()};out['G2_logical_cells']=len(logical);out['G2_physical_tasks_including_controls']=len(physical)
 out['other_time']=[dict(flow=k[0],selected=k[1],other=k[2],other_full=k[3],n=n) for k,n in Counter((r['flow'],r['selected'],r['other'],r['other_full']) for r in other).items()]
 out['G2_case_funnel']=dict(all_G1_F=sum(all(oc(s['g1'].get(str(i)))=='F' for i in range(4)) for s in ss.values()),no_window=sum(s.get('group')=='structure' for s in ss.values()),second_intervention_attempted=sum(bool(s.get('cells')) for s in ss.values()))
 put(WORK/'H1/b/opportunity_rows.json',dict(pairs=pairrows,cells=logical,other=other));put(PLAN/'results/H1/b/opportunities.json',out)
 return out
if __name__=='__main__':build()
