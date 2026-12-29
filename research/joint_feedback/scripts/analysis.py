"""Prespecified paired estimates, H2-before-H3 decision and anonymous sufficient aggregates."""
from common import *
from collections import Counter
import importlib.util,statistics

def finalize(cfg,records):
 if len(records)!=cfg['budget']['episodes']:raise RuntimeError('Final decision requires complete endpoint batch')
 spec=importlib.util.spec_from_file_location('hpaired',PLAN.parent/'student_value/paired.py');paired=importlib.util.module_from_spec(spec);spec.loader.exec_module(paired)
 with (PLAN.parent/'student_value/results/S1/bank/panel.csv').open() as f:panel=list(csv.DictReader(f))
 cases={r['case']:r for r in panel};allcases=set(cases);K={r['case'] for r in panel if int(r['K'])};U=allcases-K;M={a['case'] for a in js(WORK/'inventory/anchors.json')};ns=js(WORK/'frozen/NS.json');S=set(ns['S']);delta=set(ns['delta']);T=set(cfg['target']);arms=cfg['arms']
 groups=dict(full=allcases,K=K,U=U,S=S,delta=delta,T=T,M_without_T=M-T,U_without_M=U-M,M_without_S=M-S,M_without_delta=M-delta)
 for r in records:r.update(score=r['DS'],strict=int(r['success'] and r['goal'] and not r['contacts']))
 rr={(r['arm'],str(r['order']),r['case']):r for r in records};expected={(a,o,c) for a in arms for o in rules.ORDERS for c in allcases}
 if rr.keys()!=expected:raise RuntimeError('Repeated or incomplete final keys')
 effects={};flips={};drive_rows=[];totals={};countsgroup={}
 for arm in arms:
  for o in rules.ORDERS:
   key=arm+'_'+o;totals[key]={};countsgroup[key]={}
   for g,cc in groups.items():
    if not cc:continue
    rows=[rr[arm,o,c] for c in cc];v=dict(cases=len(cc),DS=statistics.mean(r['DS'] for r in rows),success=sum(r['success'] for r in rows),strict=sum(r['strict'] for r in rows),fault=sum(r['fault'] for r in rows),contacts=sum(r['contacts']>0 for r in rows),repaired=sum(r['success'] for r in rows if r['case'] in U),lost=sum(not r['success'] for r in rows if r['case'] in K));countsgroup[key][g]=v
   totals[key]=countsgroup[key]['full']
   if totals[key]['success']!=221+totals[key]['repaired']-totals[key]['lost']:raise RuntimeError('Official success decomposition mismatch')
 def estimate(x,y,g,cc):
  pp=[r for r in panel if r['case'] in cc];ee=[r for r in records if r['case'] in cc and r['arm'] in [x,y]]
  if len({r['drive'] for r in pp})>=2:
   z=paired.estimate(pp,ee,{x:1.,y:-1.},list(rules.ORDERS));[z.pop(k,None) for k in ['robust','lead','success_gain']]
  else:
   oo={}
   for o in rules.ORDERS:
    dd=[[rr[x,o,c][k]-rr[y,o,c][k] for c in sorted(cc)] for k in ['DS','success','strict','fault']];oo[o]=dict(zip(['ds','success','strict','fault'],[statistics.mean(dd[0])]+[sum(t) for t in dd[1:]]))
   z=dict(cases=len(cc),drives=len({r['drive'] for r in pp}),orders=oo,mean={k:statistics.mean(oo[o][k] for o in rules.ORDERS) for k in ['ds','success','strict','fault']},interval=[0.,0.],delete_one=[0.,0.],interval_state='not_identifiable_single_source')
  z['stable']=rules.stable(z);z['local_coverage']=len(cc)>=6 and len({r['drive'] for r in pp})>=4;z['local']=z['local_coverage'] and rules.local(z);z['contribution_to_full_ds']=z['mean']['ds']*len(cc)/280;z['target_only_ds_for_full_plus_one']=280/len(cc)
  return z
 for x in arms:
  for y in arms:
   if x==y:continue
   key=x+'-'+y;effects[key]={};flips[key]={}
   for g,cc in groups.items():
    if not cc:continue
    effects[key][g]=estimate(x,y,g,cc);flips[key][g]={}
    for o in rules.ORDERS:
     flips[key][g][o]={}
     for metric in ['success','strict','fault','contact']:
      mat=Counter((int(rr[y,o,c]['contacts']>0),int(rr[x,o,c]['contacts']>0)) if metric=='contact' else (rr[y,o,c][metric],rr[x,o,c][metric]) for c in cc)
      flips[key][g][o][metric]={f'{l}{r}':mat[l,r] for l,r in [(0,0),(0,1),(1,0),(1,1)]}
     for drive in sorted({cases[c]['drive'] for c in cc}):
      subset=[c for c in cc if cases[c]['drive']==drive]
      drive_rows.append(dict(comparison=key,panel=g,order=o,drive='source_'+drive[1:].zfill(3),n=len(subset),ds_sum=sum(rr[x,o,c]['DS']-rr[y,o,c]['DS'] for c in subset),success=sum(rr[x,o,c]['success']-rr[y,o,c]['success'] for c in subset),strict=sum(rr[x,o,c]['strict']-rr[y,o,c]['strict'] for c in subset),fault=sum(rr[x,o,c]['fault']-rr[y,o,c]['fault'] for c in subset),lost=sum(int(not rr[x,o,c]['success'])-int(not rr[y,o,c]['success']) for c in subset if c in K)))
 def check(x,y,target):
  z=effects[x+'-'+y];g={k:z[k] for k in ['full','U','K']};g['target']=z[target]
  answer=rules.decision(g);answer['local']=bool(z[target]['local']);return answer
 def state(x,y,target):
  z=check(x,y,target);rev=check(y,x,target)
  return '支持' if z['local'] else '反向支持' if rev['local'] else '结构性不足' if not effects[x+'-'+y][target]['local_coverage'] else '未决'
 h2=dict(compression=state('N','NS','S'),entry_effect=state('C','NS','delta') if delta else '未测',checks={k:check(*k.split('-'),'S' if set(k.split('-'))=={'N','NS'} else 'delta' if 'NS' in k and 'C' in k and delta else 'S') for k in ['N-NS','NS-N','C-NS','NS-C','C-N','N-C']},decomposition=dict(C_minus_N=effects['C-N']['S']['mean']['ds'],C_minus_NS=effects['C-NS']['S']['mean']['ds'],NS_minus_N=effects['NS-N']['S']['mean']['ds']),route_not_adapted_to_H2=True)
 h2['disjoint_contributions']={key:{g:effects[key][g]['contribution_to_full_ds'] for g in gg} for key,gg in [('N-NS',['S','M_without_S','U_without_M','K']),('C-NS',['delta','M_without_delta','U_without_M','K'])] if all(g in effects[key] for g in gg)}
 def k_risk(arm):
  z=effects[arm+'-N']['K']['mean'];return z['success']<0 or z['strict']<0 or z['fault']>0
 h2['K_interpretation']='集中重复的风险线索，不能唯一归因为遗忘' if k_risk('NS') and k_risk('C') else '优先检查标签来源与优化耦合' if k_risk('C') else '无共同 K 风险线索；不能据此证明无损'
 h2dir=PLAN/'results/H2';h2dir.mkdir(exist_ok=True);put(h2dir/'decision.json',h2);(h2dir/'REPORT.md').write_text('# H2：压缩与入口效应\n\n两项独立判断，不把压缩预设为共同病因。C−N=(C−NS)+(NS−N) 只是同场代数分解，不是独立中介估计。\n\n```json\n'+json.dumps(h2,ensure_ascii=False,indent=2)+'\n```\n');stage('H2_DECIDE','done');publish('Publish H2 compression and entry-effect paired findings before H3 interpretation')
 route=cfg['route'];h3=dict(route=route,feedback_specificity='未测',application='未测');next_='保留 N，优先解决反馈准入漏斗中首个限制；不把未获准等同反馈无效。';decision='retain_N_ineligible_feedback'
 if route!='compression_only':
  x,y=('J','P') if route=='feedback' else ('JS','PS');main=check(x,'N','T');specific=check(x,y,'T');reverse=check(y,x,'T');h3.update(feedback_specificity=state(x,y,'T') if route=='feedback' else '未测（仅单段诊断）',diagnostic_specificity=state(x,y,'T'),application='支持' if main['use'] else '反向支持' if check('N',x,'T')['use'] else '上界低于应用量级' if effects[x+'-N']['full']['interval'][1]<1 else '未决',checks={x+'-N':main,x+'-'+y:specific,y+'-N':check(y,'N','T'),x+'-'+('C' if route=='single_diagnostic' else y):check(x,'C' if route=='single_diagnostic' else y,'T')})
  if route=='single_diagnostic':
   if main['use'] and not main['veto'] and not main['k_risk'] and not specific['veto'] and not specific['k_risk'] and main['local'] and specific['local']:decision='confirm_full_plus_short';next_='独立复核完整示范加短段的净价值；第二次反馈仍未测。'
  elif main['veto'] or specific['veto'] or main['k_risk'] or specific['k_risk'] or check('N',x,'T')['use'] or reverse['local']:
   decision='retain_N_risk_or_reverse';both=check(y,'N','T')['veto'] and main['veto'];next_='优先检查联合曝光的监督集中与旧能力风险。' if both else '优先检查真实偏离监督在预注册受损组的通行与安全代价。'
  elif main['local'] and specific['local'] and main['use']:decision='independent_confirmation_required';next_='用未曝光来源和独立训练顺序确认完整示范加独立反馈，暂不部署。'
  elif main['use']:decision='whole_method_net_effect_only';next_='优先复核更简单的原示范重采样。' if check(y,'N','T')['use'] and not check(y,'N','T')['veto'] and not check(y,'N','T')['k_risk'] else '优先确认整套训练的净收益及其反馈特异性。'
  elif main['local'] or specific['local']:decision='retain_N_local_only';next_='优先研究原示范时段分配。' if effects[y+'-N']['full']['stable'] and not specific['local'] else '优先解释覆盖稀释与非目标场变化。'
  elif effects[x+'-N']['full']['interval'][1]<1 and effects[x+'-'+y]['full']['interval'][1]<1:decision='stop_expanding_similar_feedback';next_='优先评估可观测性与学生表达能力。'
  else:decision='retain_N_unresolved';next_='保留 N，优先缩小目前仍允许的反馈收益范围。'
 if route!='compression_only':h3['disjoint_contributions']={key:{g:effects[key][g]['contribution_to_full_ds'] for g in ['T','M_without_T','U_without_M','K'] if g in effects[key]} for key in [x+'-'+y,x+'-N',y+'-N']}
 h3dir=PLAN/'results/H3';h3dir.mkdir(exist_ok=True);put(h3dir/'decision.json',h3);(h3dir/'REPORT.md').write_text('# H3：联合学习与反馈特异性\n\n```json\n'+json.dumps(h3,ensure_ascii=False,indent=2)+'\n```\n主路线与单段诊断分开判定。辅助成功不代表训练后自主成功。\n')
 put(PLAN/'results/effects.json',effects);put(PLAN/'results/paired_flips.json',flips);put(PLAN/'results/group_counts.json',countsgroup);put(PLAN/'results/endpoint_counts.json',totals);write_csv(PLAN/'results/drive_totals.csv',drive_rows)
 old=js(G/'evaluation/episodes.json');oldrr={(r['arm'],str(r['order']),r['case']):r for r in old};drift={arm+'_'+o:dict(DS=statistics.mean(rr[arm,o,c]['DS']-oldrr[arm,o,c]['DS'] for c in allcases),success=sum(rr[arm,o,c]['success']-oldrr[arm,o,c]['success'] for c in allcases)) for arm in ['N','C'] for o in rules.ORDERS};put(PLAN/'results/evaluation_drift.json',dict(descriptive_only=True,used_to_correct_estimates=False,endpoints=drift))
 hypotheses=dict(full_demonstration_compression=h2['compression'],short_source_vs_compressed_N=h2['entry_effect'],new_feedback_information='支持同钟新增状态与控制信息（不等于学习收益）' if js(WORK/'frozen/H3_GATE.json')['confirmation_pass'] else '结构性不足，不能判为反馈无效' if not js(WORK/'frozen/H3_GATE.json')['coverage'] else '未决：独立动作流未达复现门，不解释为无效',joint_over_equal_resampling=h3['feedback_specificity'],joint_over_full_N=h3['application'],safety='见双向风险分解；未触发否决不证明统计等效或无损')
 if route!='compression_only':
  hypotheses['safety']='风险否决或单序旧成功丢失，不支持无损' if any(h3['checks'][k]['veto'] or h3['checks'][k]['k_risk'] for k in [x+'-N',x+'-'+y]) else '本轮未触发预定风险否决，但不能证明无损'
 cost=dict(new_heads=len(cfg['runs']),effective_updates=3000*len(cfg['runs']),formal_episodes=len(records),new_discovery_episodes=sum(t['state']=='done' and t['spec']['kind']=='intervention' and t['spec']['flow']=='d' for t in tasks().values()),new_validation_episodes=sum(t['state']=='done' and t['spec']['kind']=='intervention' and t['spec']['flow']=='v' for t in tasks().values()),technical_episode_retries=sum(max(0,t['attempts']-1) for t in tasks().values()),reused_endpoints=4,failed_lane_startups=sum(js(p).get('rc',0)!=0 for p in (WORK/'lanes').glob('*/exit.json')),training_launch_attempts=len(list((WORK/'training_jobs').glob('*/*/launch.json'))),feedback_features=len(js(WORK/'labels/requests.json')) if(WORK/'labels/requests.json').exists() else 0)
 if (WORK/'migrations/summary.json').exists():
  migration=js(WORK/'migrations/summary.json');cost['user_migration_reconstructed_blocks']=migration['partial_blocks_reconstructed'];cost['completed_arm_attempts_excluded_for_user_migration']=migration['completed_arm_attempts_archived'];cost['old_unfinished_arms_moved']=migration['unfinished_old_arms']
  # Administrative whole-block reconstruction is separate from technical retry.
  migration_restarts=sum(sum(bool(h.get('attempts',0)) for h in t.get('migration_history',[])) for t in tasks().values())
  cost['repeated_episode_attempts_all_causes']=cost['technical_episode_retries']
  cost['user_migration_episode_restarts']=migration_restarts
  cost['technical_episode_retries']-=migration_restarts
 pause_restarts=sum(sum(bool(h.get('attempts',0)) for h in t.get('pause_history',[])) for t in tasks().values())
 if pause_restarts:
  cost.setdefault('repeated_episode_attempts_all_causes',cost['technical_episode_retries'])
  cost['user_pause_episode_restarts']=pause_restarts
  cost['technical_episode_retries']-=pause_restarts
 final=dict(state='FINAL',route=route,H2=h2,H3=h3,hypotheses=hypotheses,decision=decision,unique_next_priority=next_,cost=cost,unspent=dict(update_ceiling=18000-cost['effective_updates'],formal_ceiling=2800-cost['formal_episodes']),limits=['同一开发来源，43 个 drive；两个训练顺序不穷尽种子不确定性。','验证动作流只提供同域动作扰动证据。','置信区间反映来源组成敏感性，不证明独立道路泛化。'],deployment_authorized=False,technical_blockers=[])
 put(WORK/'FINAL.json',final);put(PLAN/'results/FINAL.json',final)
 put(PLAN/'results/reuse.json',dict(parent='RC102/u10000',old_N_endpoints=2,old_C_endpoints=2,original_N_partitions_reused=4,G_labels_used_for_new_training=route=='single_diagnostic',old_first_segment_baselines_reused=33,new_feedback_label_decisions=cost['feedback_features'],original_features_reused=True,new_candidate_search=False,old_queues_restarted=False))
 (PLAN/'results/FINAL.md').write_text('# 完整示范与闭环反馈联合学习：最终研究判定\n\n完整性与入口效应见 H2；反馈新增信息、联合学习相对重采样与完整 N 的自主效果、安全风险分别判定，不能以局部拟合或辅助驾驶代替。\n\n```json\n'+json.dumps(final,ensure_ascii=False,indent=2)+'\n```\n\n逐组绝对计数、双向翻转、曝光与 paired effects 以及匿名 drive_totals.csv 支持独立复算。未获准的路线均未测；本轮不启动后续研究。\n')
 stage('H3_DECIDE','done');stage('FINAL','completed_unpublished',phase='FINAL',budget=cost);publish('Publish final H2-H3 paired analyses, risk decomposition and sole research recommendation');put(WORK/'FINAL_PUBLISHED',dict(time=time.time()));stage('FINAL','published');stage('CONTROLLER','completed');publish('Publish completed H study status and released runtime');put(WORK/'FINAL_STATUS_PUBLISHED',dict(time=time.time()))
