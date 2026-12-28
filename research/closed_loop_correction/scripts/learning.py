"""Gate-qualified training preparation from immutable original N slots."""
from common import *
from contract import materialize

def local_window(t,g,frames):
 frames=set(frames)
 candidates=[u for u in sorted(frames)if u>=t+5 and abs(u-g)<=15 and all(u+i in frames for i in (0,5,10))]
 return min(candidates,key=lambda u:(abs(u-g),u))if candidates else None

def run(states,gates,nodes):
 # Dataset eligibility is established before allocating any optimizer updates.
 route='repeat'if gates['R']['pass_gate']else'single';kind='R'if route=='repeat'else'S'
 targets=[s for s in states if s.get('group')==kind]
 put(WORK/'frozen/learning_route.json',dict(route=route,cases=[s['case']for s in targets],orders=design.ORDERS))
 from supervision import prepare
 labels,matched=prepare(targets,route)
 panel={s['case']:next(a['drive']for a in js(WORK/'inventory/anchors.json')if a['case']==s['case'])for s in targets}
 b_ok=route=='repeat'and design.b_covered(panel,matched)
 route=design.route(gates['R']['pass_gate'],gates['S']['pass_gate'],b_ok)
 budget=design.train_budget(route);runs=[]
 token={a['case']:a['token']for a in js(WORK/'inventory/anchors.json')};mapping={token[c]:c for c in panel}
 for order in design.ORDERS:
  for arm in budget['arms']:
   if arm=='N':continue
   parts,summary=materialize(order,arm,mapping,labels)
   name=f'{arm}_{order}';d=WORK/'training'/name
   for rank,part in enumerate(parts):put(d/f'partition{rank}.json',part)
   put(d/'contract.json',summary);runs.append(name)
 put(WORK/'frozen/training.json',dict(route=route,budget=budget,runs=runs))
 (PLAN/'results/READY.md').write_text('# 训练前冻结\n\n'+json.dumps(dict(route=route,budget=budget,target_count=len(panel),b_count=len(matched)),ensure_ascii=False,indent=2)+'\n\n原 N 双 rank 槽流仅映射目标场 repair。终点评测前所有获准端点必须完成。\n')
 publish('Freeze correction supervision and original N paired training contracts')
 put(WORK/'READY_PUBLISHED',dict(time=time.time()))
 from train_dispatch import execute
 execute(runs,budget,nodes)
