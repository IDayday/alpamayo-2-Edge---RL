"""Read-only readiness; never start historical queues."""
import sys,json
sys.path.insert(0,__file__.rsplit('/',1)[0]+'/scripts')
from common import *
def next_tasks():
 s=js(WORK/'status.json') if (WORK/'status.json').exists() else {'nodes':{}}
 n=s['nodes'];ready=[]
 if not (WORK/'H1_PUBLISHED').exists():
  ready=[k for k in ['H1a','H1b','H1c'] if not (WORK/'H1'/k[-1]/'done.json').exists()]
  if not ready:ready=['H1_DONE_PUBLISH']
 elif not (WORK/'NS_LOCK_PUBLISHED').exists():ready=['NS_LOCK']
 elif not (WORK/'H3_GATE_PUBLISHED').exists():ready=([] if (WORK/'NS_TRAIN_PUBLISHED').exists() else ['NS_TRAIN'])+['H3_d' if not (WORK/'D_LOCK_PUBLISHED').exists() else 'H3_v']
 elif not (WORK/'TRAIN_PUBLISHED').exists():ready=['JOINT_TRAIN' if (WORK/'READY_PUBLISHED').exists() else 'JOINT_READY']
 elif not (WORK/'EVAL_DONE').exists():ready=['EVAL']
 elif not (WORK/'FINAL_PUBLISHED').exists():ready=['H2_DECIDE','H3_DECIDE','FINAL_PUBLISH']
 paused=pause_requested()
 return dict(ready=[] if paused else ready,suspended_ready=ready if paused else [],nodes=n,active=[dict(id=k,state=t['state']) for k,t in tasks().items() if t['state']=='running'],paused=paused)
if __name__=='__main__':print(json.dumps(next_tasks(),ensure_ascii=False,indent=2))
