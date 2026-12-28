"""Complete the seven registered questions on every scientific stop path."""
from common import *
from collections import Counter

def ended(path,fallback):return js(path).get('time',Path(path).stat().st_mtime)if Path(path).exists()else fallback

def document(final):
 mechanisms=js(PLAN/'results/mechanisms.json')if(PLAN/'results/mechanisms.json').exists()else{}
 gates=js(PLAN/'results/GATES.json')if(PLAN/'results/GATES.json').exists()else{}
 def evidence(name):
  if name not in mechanisms:return '未测或尚无可复现的代表。'
  z=mechanisms[name]
  return ('支持本轮限定对照中的独立增量。'if z['passed']else'未达到事前机制复现门，不能推广。')+f" 发现 {z['discovered']} 场，复现 {z['confirmed']} 场、{z['confirmed_sources']} 条来源。"
 findings=final.get('findings',{});h3a=findings.get('H3a');h3b=findings.get('H3b');application=findings.get('H3c')
 answers=[
  ('不同时刻介入的独立修复价值','介入时刻：'+evidence('timing')+' 介入时长：'+evidence('duration')),
  ('不同专家协同的独立增量',evidence('W')+' 结论只涉及事前指定的异族专家对。'),
  ('交还学生后再次纠偏的必要性',evidence('I')+' 连续对照同时改变第二次介入时刻，不能只归因于学生动作本身。'),
  ('反馈监督是否优于完整示范 N','未测，未产生获准自主学习端点。'if application is None else ('目标域局部门通过。'if application['local']else'目标域局部门未通过。')+('达到预定全量应用门。'if application['use']else'未达到预定全量应用门。')+' 风险否决及目标域效应见配对判定。'),
  ('是否优于普通学生状态专家标注','未测，普通标注组未获准或本轮未进入自主训练。'if h3b is None else'支持目标域局部优势。'if h3b else'未支持预定目标域优势。'),
  ('哪些假设得到支持或需要放弃',json.dumps(dict(hypotheses=final.get('hypothesis_states',dict(H3a='未测',H3b='未测',H3c='未测')),gates=gates),ensure_ascii=False)+' 不以证据未决冒充反证，也不追加试验获得正结果。'),
  ('保留组件与唯一后续方向',('仅进入独立确认，未经确认不部署。'if final.get('replacement_of_N')else'保留 N。')+findings.get('next_direction','保留有实际复现证据的简单日程。自主学习未测，不据此推荐更换学生策略。'))]
 ts=tasks();cost=dict(physical_completed=sum(t['state']=='done'for t in ts.values()),technical_attempts=sum(max(0,t.get('attempts',0)-1)for t in ts.values()),flows=dict(Counter(t['spec']['flow']for t in ts.values()if t['state']=='done')),new_heads=final.get('budget',{}).get('new_heads',0),updates=final.get('budget',{}).get('updates',0),autonomous_episodes=final.get('budget',{}).get('episodes',0))
 intervals={}
 for p in(WORK/'lanes').glob('*/launch.json'):
  a=js(p);end=ended(p.parent/'exit.json',time.time());intervals.setdefault((a['host'],a['gpu']),[]).append((a['time'],end))
 def union_seconds(items):
  total=0
  for spans in items.values():
   left=right=None
   for a,b in sorted(spans):
    if left is None:left,right=a,b
    elif a<=right:right=max(right,b)
    else:total+=right-left;left,right=a,b
   if left is not None:total+=right-left
  return total
 cost['resident_reserved_gpu_hours_union']=union_seconds(intervals)/3600
 for p in(WORK/'labels/jobs').glob('*/launch.json'):
  a=js(p);requests=js(p.parent/'requests.json')
  if not any('cached'not in q['source']for q in requests):continue
  end=ended(p.parent/'exit.json',time.time());intervals.setdefault((a['host'],a['gpu']),[]).append((a['time'],end))
 for p in(WORK/'training').glob('*/attempts/*/launch.json'):
  a=js(p);d=p.parents[2]
  end=ended(p.parent/'exit.json',(d/'committed.json').stat().st_mtime if(d/'committed.json').exists()else time.time())
  for gpu in a['gpus']:intervals.setdefault((a['host'],gpu),[]).append((a['time'],end))
 cost['allocated_gpu_hours_union']=union_seconds(intervals)/3600
 cost['effective_optimizer_updates']=sum(js(p)['step']for p in(WORK/'training').glob('*/committed.json'))
 cost['optimizer_update_records']=sum(sum(bool(line.strip())for line in p.open())for p in(WORK/'training').glob('*/steps_rank0.jsonl'))
 if(WORK/'labels/requests.json').exists():
  requests=js(WORK/'labels/requests.json');cost['new_control_labels']=len(requests);cost['existing_observation_features_reused']=sum('cached'in q['source']for q in requests);cost['actual_observations_requiring_native_capture']=sum('payload'in q['source']for q in requests)
 old_features={r['name']for p in(WORK/'training').glob('*/partition*.json')for r in js(p)['rows']if not r['name'].startswith('g/')}
 cost['unchanged_training_feature_references']=len(old_features)
 cost['reused_parent_heads']=1;cost['reused_N_endpoints']=2 if cost['autonomous_episodes']else 0
 cost['resource_scope']='per-device union of resident, model-feature and training allocation windows, including initialization and waiting; not measured compute utilization. The separate original two-example native forward has no precise allocation duration.'
 if(WORK/'control/runtime_fixes.jsonl').exists():cost['runtime_fixes']=[json.loads(l)for l in(WORK/'control/runtime_fixes.jsonl').read_text().splitlines()]
 final.update(answers=[dict(question=q,answer=a)for q,a in answers],cost=cost)
 put(WORK/'FINAL.json',final);put(PLAN/'results/FINAL.json',final)
 duration=mechanisms.get('duration',{}).get('passed',False)
 text='# 最终研究判定\n\n'+('延长短时介入在固定时长对照中获得复现支持。'if duration else'短时介入长度的独立增量未达到预定复现门。')+' 改变介入时刻：'+evidence('timing')+' 换专家协同：'+evidence('W')+' 训练后自主收益：'+('未测。'if application is None else'达到预定应用门；仍须结合风险判定。'if application['use']else'未达到预定应用门。')+'\n\n'
 for i,(q,a)in enumerate(answers,1):text+=f'{i}. **{q}**　{a}\n\n'
 if final.get('primary_evidence'):
  text+='固定主要对照 '+final['primary_comparison']+' 的配对数值如下；判定使用原始精度，不根据显示舍入修改阈值。修复与丢失分解、双向翻转及其他场景贡献见同目录的聚合表。\n\n```json\n'+json.dumps(final['primary_evidence'],ensure_ascii=False,indent=2)+'\n```\n\n'
 text+='实际新增计算与恢复尝试记录如下。\n\n```json\n'+json.dumps(cost,ensure_ascii=False,indent=2)+'\n```\n\n完整逐帧、逐回合和训练记录留在私有工作区。C/N 对照同时改变干预位置、可见状态和独特标签覆盖，估计整套监督替换的效果，不能唯一归因为示范更短。普通标注 B 未测时，不主张超过该替代。结论仅针对本轮 NavSafe 开发道路、RC102 学生、固定专家对及固定缓存下末五层的 3,000 步配方，不外推独立道路、其他学生或全网络训练。达到预定停止条件后不启动新路线。\n'
 (PLAN/'results/FINAL.md').write_text(text)
