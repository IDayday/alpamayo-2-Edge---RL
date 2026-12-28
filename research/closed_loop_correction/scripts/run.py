"""Single-controller research entry. Resumes only this study's durable nodes."""
from common import *
import argparse,traceback
from index import build
from protocol import schedule
import dispatch

def run():
 with lock(WORK/'controller.lock'):
  guard()
  if (WORK/'controller_error.txt').exists():
   archive=WORK/'control/controller_errors'/str(time.time_ns());archive.parent.mkdir(parents=True,exist_ok=True);(WORK/'controller_error.txt').replace(archive.with_suffix('.txt'))
  if (WORK/'FINAL.json').exists():
   if not(WORK/'FINAL_PUBLISHED').exists():
    final=js(WORK/'FINAL.json')
    if not final.get('answers'):
     from finalize import document
     document(final)
    status(dict(js(WORK/'status.json')['nodes'],FINAL='done'),phase='FINAL',training_allowed=False)
    publish('Complete pending final correction-study publication');put(WORK/'FINAL_PUBLISHED',dict(time=time.time()))
   return
  if (WORK/'TRAIN_PUBLISHED').exists()and(WORK/'frozen/training.json').exists():
   from evaluate import run as evaluate
   evaluate(js(WORK/'frozen/training.json')['budget'],js(WORK/'status.json')['nodes']);return
  if not(WORK/'inventory/anchors.json').exists():anchors,meta=build()
  else:anchors=js(WORK/'inventory/anchors.json');meta=js(WORK/'inventory/summary.json')
  nodes=js(WORK/'status.json')['nodes']if(WORK/'status.json').exists()else{}
  nodes['INDEX']='done';nodes.setdefault('SIM','implemented');nodes['LEARN']='original paired slots and native loss semantics ready'if(WORK/'contract/native_forward.json').exists()else'contract adaptation running'
  if not(WORK/'LOCK0_PUBLISHED').exists():
   text='# 发现前冻结\n\n固定 RC102/u10000，46 场、23 条来源。X 来自旧 N 首程序，Y 为预定异族对照。入口、长度、条件派发顺位采用 design.first_menu。\n\n发现流 action_offset=0。验证流仅在冻结后切换动作 generator。保持原生文本随机流、真实相机、交通、控制器和历史。完整 N 和无帮助参照复用历史，仅在必要时重建前缀。\n\n每场按顺位确认 S 或 G2 父轨迹，预定反事实独立执行。训练预算仅为上限，未过准入不得训练。\n'
   (PLAN/'results/LOCK0.md').write_text(text);status(nodes,phase='LOCK0',training_allowed=False)
   publish('Freeze closed-loop correction discovery design and independent runtime');put(WORK/'LOCK0_PUBLISHED',dict(time=time.time()))
  while True:
   guard();states=[schedule(a)for a in anchors];ts=tasks();counts={k:sum(t['state']==k for t in ts.values())for k in ['pending','retry','running','done','blocked']}
   nodes.update(G1_d='running',G2_d='conditional pipeline')
   status(nodes,phase='discovery',tasks=counts,training_allowed=False)
   blocked=[t for t in ts.values()if t['state']=='blocked']
   dispatch.start()
   # Finished discovery is deliberately evaluated only once every required case is valid.
   if all(s['phase']=='finished'for s in states):
    put(WORK/'DISCOVERY_COMPLETE',dict(time=time.time()));return freeze_discovery(states,nodes)
   if blocked and counts['pending']+counts['retry']+counts['running']==0:
    nodes['G1_d']='technical blockage';status(nodes,phase='BLOCKED',tasks=counts,training_allowed=False)
    report='# 技术阻塞\n\n实际回合未能产生有效且无回退的原生结果。已保留三次技术尝试。未按科学失败填充，未放宽后续准入。\n\n具体异常与恢复入口保留在服务器。修复对应接口后运行 `python scripts/run.py --resume`。\n'
    (PLAN/'results/BLOCKED.md').write_text(report);publish('Record native intervention runtime blockage and recovery state');return
   time.sleep(15)

def freeze_discovery(states,nodes):
 if (WORK/'LOCK1_PUBLISHED').exists():
  states=js(WORK/'frozen/discovery.json')
 else:
  from reports import discovery
  discovery(states)
 groups={g:[s['case']for s in states if s.get('group')==g]for g in ['S','R','other','structure','no_repeat']}
 if not(WORK/'LOCK1_PUBLISHED').exists():
  put(WORK/'frozen/discovery.json',states)
  (PLAN/'results/LOCK1.md').write_text('# 发现阶段冻结\n\n'+json.dumps({k:len(v)for k,v in groups.items()},ensure_ascii=False)+'\n')
  status(dict(nodes,G1_d='done',G2_d='done',LOCK1='computed'),phase='LOCK1',training_allowed=False)
  from validation import plans
  anchors=js(WORK/'inventory/anchors.json');plans(states,anchors)
  publish('Freeze G1 and G2 discovery membership before independent action stream')
  put(WORK/'LOCK1_PUBLISHED',dict(time=time.time()))
 if not groups['S'] and not groups['R']:
  finish=dict(state='FINAL',route='stop',reason='No qualifying handback demonstrations',new_heads=0,updates=0,autonomous_episodes=0)
  put(WORK/'FINAL.json',finish);put(PLAN/'results/FINAL.json',finish)
  (PLAN/'results/FINAL.md').write_text('# 最终判定\n\n在预定单段和双段干预中未获得合格的学生接续示范。时机、多专家互补和反复交还的独有修复价值未获本轮支持。G3 未测，保留 N。\n\n严格遵守两段边界，不追加窗口、种子或训练。完整轨迹和漏斗分母保留在服务器。\n')
  from finalize import document
  document(finish)
  status(dict(nodes,FINAL='done'),phase='FINAL',training_allowed=False);publish('Conclude preregistered correction study without training eligibility');put(WORK/'FINAL_PUBLISHED',dict(time=time.time()))
 else:
  from validation import run as validate
  gates=validate(states,nodes)
  if not gates['S']['pass_gate'] and not gates['R']['pass_gate']:
   finish=dict(state='FINAL',route='stop',reason='Prerequisite replication gates not met',gates=gates,new_heads=0,updates=0,autonomous_episodes=0)
   put(WORK/'FINAL.json',finish);put(PLAN/'results/FINAL.json',finish)
   (PLAN/'results/FINAL.md').write_text('# 最终判定\n\n发现干预及独立动作流已按固定分母运行。单段与双段组均未通过预定覆盖与复现门，不获得自主学习训练资格。各机制与训练后优势分别列为未决或未测，保留原 N。\n')
   from finalize import document
   document(finish)
   status(dict(nodes,FINAL='done'),phase='FINAL',training_allowed=False);publish('Conclude correction study at preregistered replication stop');put(WORK/'FINAL_PUBLISHED',dict(time=time.time()))
  else:
   from learning import run as learn
   learn(states,gates,nodes)
if __name__=='__main__':
 parser=argparse.ArgumentParser();parser.add_argument('--resume',action='store_true');args=parser.parse_args()
 try:run()
 except BlockingIOError:print('This study already has an active controller.',flush=True)
 except Exception:
  (WORK/'controller_error.txt').write_text(traceback.format_exc());raise
