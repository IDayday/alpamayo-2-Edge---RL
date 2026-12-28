"""Prespecified paired inference and one final route decision, after the complete endpoint batch."""
from common import *
import importlib.util
from collections import defaultdict

def application_check(full,subgroups,repairs,unresolved):
 use=full['stable']and full['mean']['ds']>=1. and repairs and full['mean']['strict']>=0 and full['mean']['fault']<=0
 veto=any(g.get('mean',{}).get('fault',0)>0 or g.get('mean',{}).get('strict',0)<0 for g in subgroups.values())or not repairs or subgroups['K']['mean']['success']<0
 return dict(use=bool(use),veto=bool(veto),unresolved_risk=bool(unresolved),local=bool(subgroups['T'].get('local',False)))

def conclude(records,nodes):
 source=PLAN.parent/'student_value/paired.py';spec=importlib.util.spec_from_file_location('g_paired',source);paired=importlib.util.module_from_spec(spec);spec.loader.exec_module(paired)
 with(PLAN.parent/'student_value/results/S1/bank/panel.csv').open()as f:panel=list(csv.DictReader(f))
 if len(records)!=js(WORK/'frozen/training.json')['budget']['episodes']:raise ValueError('whole autonomous batch incomplete')
 for r in records:r.update(score=r['DS'],strict=int(r['success']and r['goal']and r['contacts']==0))
 arms=js(WORK/'frozen/training.json')['budget']['arms'];route=js(WORK/'frozen/training.json')['route'];target=set(js(WORK/'frozen/learning_route.json')['cases']);ordinary=set(c for c,v in js(WORK/'labels/materialized.json').items()if'ordinary'in v)
 groups={'full':{r['case']for r in panel},'T':target,'M_without_T':{r['case']for r in panel if int(r['bank'])}-target,'U_without_M':{r['case']for r in panel if not int(r['K'])and not int(r['bank'])},'K':{r['case']for r in panel if int(r['K'])},'U':{r['case']for r in panel if not int(r['K'])},'R_B':ordinary}
 changes={};totals={};group_counts={};flips={}
 for arm in arms:
  for order in design.ORDERS:
   rr=[r for r in records if r['arm']==arm and r['order']==order];k=sum(not r['success']for r in rr if r['case']in groups['K']);u=sum(r['success']for r in rr if r['case']in groups['U'])
   if sum(r['success']for r in rr)!=221+u-k:raise ValueError('autonomous success decomposition mismatch')
   totals[arm+'_'+order]=dict(mean_ds=sum(r['DS']for r in rr)/len(rr),repaired=u,lost=k,success=221+u-k,strict=sum(r['strict']for r in rr),fault=sum(r['fault']for r in rr),any_contact=sum(r['contacts']>0 for r in rr))
   group_counts[arm+'_'+order]={}
   for group,cases in groups.items():
    rows=[r for r in rr if r['case']in cases]
    if not rows:continue
    group_counts[arm+'_'+order][group]=dict(cases=len(rows),mean_ds=sum(r['DS']for r in rows)/len(rows),success=sum(r['success']for r in rows),strict=sum(r['strict']for r in rows),fault=sum(r['fault']for r in rows),any_contact=sum(r['contacts']>0 for r in rows),repaired=sum(r['success']for r in rows if r['case']in groups['U']),lost=sum(not r['success']for r in rows if r['case']in groups['K']))
 def compare(x,y):
  key=x+'-'+y;changes[key]={};flips[key]={}
  for g,cases in groups.items():
   if not cases:continue
   p=[r for r in panel if r['case']in cases];r=[r for r in records if r['case']in cases and r['arm']in(x,y)]
   flips[key][g]={}
   for order in design.ORDERS:
    left={a['case']:a for a in r if a['arm']==x and a['order']==order};right={a['case']:a for a in r if a['arm']==y and a['order']==order}
    if left.keys()!=cases or right.keys()!=cases:raise ValueError('paired flip panel incomplete')
    flips[key][g][order]={}
    for metric in ['success','strict','fault','any_contact']:
     pairs=[(int(left[c]['contacts']>0),int(right[c]['contacts']>0))if metric=='any_contact'else(left[c][metric],right[c][metric])for c in sorted(cases)]
     flips[key][g][order][metric]=dict(left_only=sum(a==1 and b==0 for a,b in pairs),right_only=sum(a==0 and b==1 for a,b in pairs),both=sum(a==1 and b==1 for a,b in pairs),neither=sum(a==0 and b==0 for a,b in pairs))
   if len({a['drive']for a in p})<2:
    changes[key][g]=dict(state='descriptive_only',cases=len(p));continue
   z=paired.estimate(p,r,{x:1.,y:-1.},list(design.ORDERS))
   for legacy_flag in ['robust','lead','success_gain']:z.pop(legacy_flag,None)
   z['stable']=min(v['ds']for v in z['orders'].values())>0 and z['interval'][0]>0 and z['delete_one'][0]>0
   z['local']=z['stable']and z['mean']['success']>0 and z['mean']['strict']>=0 and z['mean']['fault']<=0
   z['contribution_to_full_ds']=z['mean']['ds']*len(p)/280
   changes[key][g]=z
  z=changes[key]['full'];ug=changes[key]['U'];kg=changes[key]['K'];tg=changes[key]['T']
  repairs=all(totals[x+'_'+o]['repaired']>=totals[y+'_'+o]['repaired']for o in design.ORDERS)
  unresolved=any(totals[x+'_'+o]['lost']>totals[y+'_'+o]['lost']for o in design.ORDERS)and kg['mean']['success']>=0
  return application_check(z,{g:changes[key][g]for g in ['full','U','K','T']},repairs,unresolved)
 checks={}
 for x in arms:
  for y in arms:
   if x!=y:checks[x+'-'+y]=compare(x,y)
 method='D'if route.startswith('repeat')else'C';main=checks[method+'-N'];h3a=changes['D-C']['T']['local']if'D'in arms else None;h3b=changes['D-B']['R_B']['local']if'B'in arms else None
 reverse=checks['N-'+method]['use']or main['veto']or('D'in arms and changes['C-D']['T']['local'])or('B'in arms and changes['B-D']['R_B']['local'])
 if reverse:decision='retain_N_risk_or_reverse';next_='定位预注册组别中的责任接触、严格成功和监督冲突。'
 elif h3a and h3b and main['use']and main['local']and not main['veto']:decision='independent_confirmation_required';next_='对新增来源和独立训练顺序确认，尚不部署。'
 elif route=='single'and main['use']and main['local']and not main['veto']:decision='prefer_simple_short_intervention';next_='独立确认单段监督，重复纠偏尚未测。'
 elif main['use']:decision='whole_method_only';next_='优先补清协议中缺少的首段或普通标注因果解释。'
 elif main['local']:decision='retain_N_local_only';next_='解释非目标组变化及全量稀释。'
 elif changes[method+'-N']['full']['interval'][1]<1.:decision='stop_expanding_similar_demonstrations';next_='研究观测可辨性与学生表达能力。'
 else:decision='retain_N_unresolved';next_='对仍允许的有用收益进行独立复核。'
 findings=dict(H3a=h3a,H3b=h3b,H3c=main,decision=decision,next_direction=next_)
 put(WORK/'effects/paired.json',changes);put(PLAN/'results/effects.json',changes);put(PLAN/'results/endpoint_counts.json',totals);put(PLAN/'results/group_counts.json',group_counts);put(PLAN/'results/paired_flips.json',flips)
 states={k:'未测'if v is None else'支持'if v else'未决（未通过预定门）'for k,v in [('H3a',h3a),('H3b',h3b)]}
 if 'D'in arms and changes['C-D']['T']['local']:states['H3a']='反向支持'
 if 'B'in arms and changes['B-D']['R_B']['local']:states['H3b']='反向支持'
 states['H3c']='支持'if main['use']else'反向支持'if checks['N-'+method]['use']else'未达预定应用量级'if changes[method+'-N']['full']['interval'][1]<1.else'未决'
 primary={group:changes[method+'-N'][group]for group in ['full','T','U','K']}
 primary['target_only_scale']=dict(target_cases=len(target),full_panel_cases=280,target_ds_needed_for_full_plus_one_if_all_other_cases_unchanged=280/len(target))
 mechanisms=js(PLAN/'results/mechanisms.json');finish=dict(state='FINAL',route=route,findings=findings,mechanisms=mechanisms,budget=js(WORK/'frozen/training.json')['budget'],hypothesis_states=states,primary_comparison=method+'-N',primary_evidence=primary,replacement_of_N=bool(main['use']and not main['veto']and not main['unresolved_risk']),deployment_authorized=False)
 put(WORK/'FINAL.json',finish);put(PLAN/'results/FINAL.json',finish)
 text='# 最终研究判定\n\n介入时机、多专家与间隔机制分别按固定动作流的复现门判定，训练后自主增益按同批全量配对判据判定。\n\n'+json.dumps(finish,ensure_ascii=False,indent=2)+'\n\n全部比较、修复与旧成功丢失、严格成功、责任接触、目标组和其他组的贡献见 effects.json。完整逐回合证据留在服务器。两个训练顺序及同库动作流均不能代表独立道路。\n\n唯一后续方向为'+next_+'本轮不自动执行新的课题。\n'
 (PLAN/'results/FINAL.md').write_text(text);g3=PLAN/'results/G3';g3.mkdir(exist_ok=True);(g3/'REPORT.md').write_text(text)
 from finalize import document
 document(finish)
 status(dict(nodes,TRAIN='done',EVAL='done',DECIDE='done',FINAL='done'),phase='FINAL',training_allowed=False)
 publish('Publish final paired correction-study findings and preregistered decision');put(WORK/'FINAL_PUBLISHED',dict(time=time.time()))
