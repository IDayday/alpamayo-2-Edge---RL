"""Complete the seven registered questions on every scientific stop path."""
from common import *
from collections import Counter

def document(final):
 mechanisms=js(PLAN/'results/mechanisms.json')if(PLAN/'results/mechanisms.json').exists()else{}
 gates=js(PLAN/'results/GATES.json')if(PLAN/'results/GATES.json').exists()else{}
 def evidence(name):
  if name not in mechanisms:return '未测或尚无可复现的代表。'
  z=mechanisms[name]
  return ('支持本轮限定对照中的独立增量。'if z['passed']else'未达到事前机制复现门，不能推广。')+f" 发现 {z['discovered']} 场，复现 {z['confirmed']} 场、{z['confirmed_sources']} 条来源。"
 findings=final.get('findings',{});h3a=findings.get('H3a');h3b=findings.get('H3b');application=findings.get('H3c')
 answers=[
  ('不同时刻介入的独立修复价值',evidence('timing')),
  ('不同专家协同的独立增量',evidence('W')+' 结论只涉及事前指定的异族专家对。'),
  ('交还学生后再次纠偏的必要性',evidence('I')+' 连续对照同时改变第二次介入时刻，不能只归因于学生动作本身。'),
  ('反馈监督是否优于完整示范 N','未测，未产生获准自主学习端点。'if application is None else ('达到预定应用门。'if application['use']else'未达到预定应用门。')+' 风险否决及目标域效应见配对判定。'),
  ('是否优于普通学生状态专家标注','未测，普通标注组未获准或本轮未进入自主训练。'if h3b is None else'支持目标域局部优势。'if h3b else'未支持预定目标域优势。'),
  ('哪些假设得到支持或需要放弃',json.dumps(dict(H3a='未测'if h3a is None else'支持'if h3a else'未支持',H3b='未测'if h3b is None else'支持'if h3b else'未支持',gates=gates),ensure_ascii=False)+' 不以证据未决冒充反证，也不追加试验获得正结果。'),
  ('保留组件与唯一后续方向',findings.get('next_direction','保留 N 与有实际复现证据的简单日程。自主学习未测，不据此推荐更换学生策略。'))]
 ts=tasks();cost=dict(physical_completed=sum(t['state']=='done'for t in ts.values()),technical_attempts=sum(max(0,t.get('attempts',0)-1)for t in ts.values()),flows=dict(Counter(t['spec']['flow']for t in ts.values()if t['state']=='done')),new_heads=final.get('budget',{}).get('new_heads',0),updates=final.get('budget',{}).get('updates',0),autonomous_episodes=final.get('budget',{}).get('episodes',0))
 intervals={}
 for p in(WORK/'lanes').glob('*/launch.json'):
  a=js(p);end=js(p.parent/'exit.json')['time']if(p.parent/'exit.json').exists()else time.time();intervals.setdefault((a['host'],a['gpu']),[]).append((a['time'],end))
 seconds=0
 for spans in intervals.values():
  left=right=None
  for a,b in sorted(spans):
   if left is None:left,right=a,b
   elif a<=right:right=max(right,b)
   else:seconds+=right-left;left,right=a,b
  if left is not None:seconds+=right-left
 cost['resident_reserved_gpu_hours_union']=seconds/3600
 cost['resource_scope']='union of per-device resident allocation windows, including initialization and waiting; not measured compute utilization'
 if(WORK/'control/runtime_fixes.jsonl').exists():cost['runtime_fixes']=[json.loads(l)for l in(WORK/'control/runtime_fixes.jsonl').read_text().splitlines()]
 final.update(answers=[dict(question=q,answer=a)for q,a in answers],cost=cost)
 put(WORK/'FINAL.json',final);put(PLAN/'results/FINAL.json',final)
 text='# 最终研究判定\n\n本轮分别考察介入时机、专家协作及交还后的纠偏，并按固定准入门决定自主学习实验。详细判定与技术边界如下。\n\n'
 for i,(q,a)in enumerate(answers,1):text+=f'{i}. **{q}**　{a}\n\n'
 text+='实际新增计算与恢复尝试记录如下。\n\n```json\n'+json.dumps(cost,ensure_ascii=False,indent=2)+'\n```\n\n完整逐帧、逐回合和训练记录留在私有工作区。结论仅针对本轮 NavSafe 开发道路、RC102 学生与固定专家对，不外推独立道路。达到预定停止条件后不启动新路线。\n'
 (PLAN/'results/FINAL.md').write_text(text)
