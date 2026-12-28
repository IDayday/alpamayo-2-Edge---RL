"""Prespecified discovery counts and mechanism gates, with no score-based sample filtering."""
from common import *
from collections import Counter

def actual(r):return all(s['actual_ticks']==s['length']for s in r['segments'])
def mechanisms(s,a):
 if s.get('group')=='S':
  chosen=result(s['selected']);t,k,_=js(WORK/'tasks'/(s['selected']+'.json'))['spec']['segments'][0];orig=a['grid'][0][0];ans={}
  at={tuple(js(WORK/'tasks'/(v+'.json'))['spec']['segments'][0][:2]):result(v)for v in s['g1'].values()}
  ans['timing']=t!=orig and (orig,k)in at and outcome(at[orig,k])=='F' and actual(at[orig,k])and actual(chosen)
  ans['duration']=k==15 and (t,5)in at and outcome(at[t,5])=='F'and actual(at[t,5])and actual(chosen)
  return ans
 if s.get('group')!='R':return {}
 z=s['representative'];controls={k:result(v)for k,v in z['controls'].items()};xx=next(x for x in s['cells']if x['g']==z['g']and x['z']==a['x']);rr=result(xx['task'])
 w=z['z']==a['y'] and outcome(rr)=='F'and actual(rr) and outcome(controls['yy'])=='F'and actual(controls['yy'])
 i=all(outcome(controls[k])=='F'and actual(controls[k])for k in ['continuous_xz','continuous_xx'])
 return dict(W=w,I=i,WI=w and i)

def discovery(states):
 anchors={a['case']:a for a in js(WORK/'inventory/anchors.json')};counts=Counter(s.get('group')for s in states);mech={s['case']:mechanisms(s,anchors[s['case']])for s in states};put(WORK/'frozen/mechanisms.json',mech)
 opportunities=Counter()
 for s in states:
  a=anchors[s['case']];f=a['grid'][0][0];alt=a['grid'][1][0]
  tested={tuple(js(WORK/'tasks'/(n+'.json'))['spec']['segments'][0][:2]):result(n)for n in s['g1'].values()}
  for k in (5,15):
   if (f,k)in tested and (alt,k)in tested:
    left,right=tested[f,k],tested[alt,k];opportunities['time_pairs']+=1
    if actual(left)and actual(right):
     opportunities['time_pairs_actually_intervened']+=1
     if outcome(left)=='F'and outcome(right)=='Q':opportunities['time_rescues']+=1
  if (f,5)in tested and(f,15)in tested:
   opportunities['duration_pairs']+=1
   if actual(tested[f,5])and actual(tested[f,15]):
    opportunities['duration_pairs_actually_intervened']+=1
    if outcome(tested[f,5])=='F'and outcome(tested[f,15])=='Q':opportunities['duration_rescues']+=1
 ts=tasks();terms=Counter(t['result']['termination']for t in ts.values()if t['state']=='done'and t['spec']['flow']=='d');summary=dict(cases=46,sources=23,single_coverage_of_M=counts['S']/46,single_coverage_of_U=counts['S']/59,opportunities=dict(opportunities),groups=dict(counts),observed_mechanisms={k:sum(v.get(k,False)for v in mech.values())for k in ['timing','duration','W','I','WI']},physical_tasks=len(ts),terminations=dict(terms),new_heads=0,updates=0)
 put(PLAN/'results/discovery.json',summary)
 for stage,g in [('G1','S'),('G2','R')]:
  d=PLAN/'results'/stage;d.mkdir(exist_ok=True)
  text='# '+stage+' 发现阶段\n\n固定 46 个教学场景。当前合格组 '+g+' 共 '+str(counts[g])+' 场。\n\n'+json.dumps(summary,ensure_ascii=False,indent=2)+'\n\n本阶段记录专家辅助后学生接续的结果。训练后自主学习假设尚未测。独立动作流的组门和机制门另行裁决，发现结果不用于放宽门槛。\n'
  (d/'REPORT.md').write_text(text)
 return summary

def validation(plans,mapping,gates):
 aa={a['case']:a for a in js(WORK/'inventory/anchors.json')};mech=js(WORK/'frozen/mechanisms.json');tab={}
 for kind in ['timing','duration','W','I','WI']:
  panel={c:plans[c]['drive']for c,v in mech.items()if v.get(kind)};confirmed=[]
  for c in panel:
   r={k:result(v)for k,v in mapping[c].items()};ok=outcome(r['selected'])=='Q'and outcome(r['unassisted'])=='F'
   if kind=='timing':ok=ok and 'original_time'in r and outcome(r['original_time'])=='F'and actual(r['original_time'])
   if kind=='duration':ok=ok and 'short'in r and outcome(r['short'])=='F'and actual(r['short'])
   if kind in ['W','WI']:ok=ok and all(k in r and outcome(r[k])=='F'and actual(r[k])for k in ['xx','yy'])
   if kind in ['I','WI']:ok=ok and all(k in r and outcome(r[k])=='F'and actual(r[k])for k in ['continuous_xz','continuous_xx'])
   if kind in ['W','I','WI']:ok=ok and all(outcome(r[k])=='F'for k in ['drop_first','drop_second'])
   if ok:confirmed.append(c)
  passed=len(confirmed)>=3 and len({panel[c]for c in confirmed})>=3 and len(confirmed)*3>=len(panel)*2
  tab[kind]=dict(discovered=len(panel),confirmed=len(confirmed),confirmed_sources=len({panel[c]for c in confirmed}),passed=passed)
 put(PLAN/'results/mechanisms.json',tab)
 for stage,g in [('G1','S'),('G2','R')]:
  with(PLAN/'results'/stage/'REPORT.md').open('a')as f:f.write('\n## 固定动作流复现\n\n'+json.dumps(gates[g],ensure_ascii=False,indent=2)+'\n\n'+json.dumps(tab,ensure_ascii=False,indent=2)+'\n')
 return tab
