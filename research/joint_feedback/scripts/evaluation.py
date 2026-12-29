"""All endpoint readiness, one new batch, fixed paired rotations and idempotent continuation."""
from common import *

def run(cfg):
 if not (WORK/'TRAIN_PUBLISHED').exists():raise PermissionError('All endpoints must be published')
 if (WORK/'FINAL_PUBLISHED').exists():return
 registry=js(WORK/'frozen/heads.json')
 for arm in cfg['arms']:
  for o in rules.ORDERS:
   # A real attempted load occurs in the resident. Do not substitute a nearby checkpoint.
   if not Path(registry[arm+'_'+o]['source']).exists():raise RuntimeError('Required endpoint missing; refuse partial-arm evaluation')
 rotations=js(WORK/'frozen/all_evaluation_rotations.json')[cfg['route']]
 table={key:[dict(case=key.split('_')[0],arm=arm,head=arm+'_'+key.split('_')[1]) for arm in seq] for key,seq in rotations.items()}
 put(WORK/'frozen/evaluation_blocks.json',table)
 if not(WORK/'EVAL_DONE').exists():
  import dispatch,importlib
  importlib.reload(dispatch)
  from eval_dispatch import blocks
  blocks(table)
  records=[]
  for key,seq in table.items():
   ids=js(WORK/'evaluation'/key/'tasks.json')
   for j,n in zip(seq,ids):
    r=result(n)
    if not r or outcome(r)=='invalid':raise RuntimeError('Incomplete autonomous endpoint; no complete-case dropping')
    records.append(dict(j,order=key.split('_')[1],**r))
  if len(records)!=cfg['budget']['episodes']:raise RuntimeError('Incomplete formal endpoint batch')
  put(WORK/'evaluation/episodes.json',records);put(WORK/'EVAL_DONE',dict(episodes=len(records),time=time.time()))
 from analysis import finalize
 finalize(cfg,js(WORK/'evaluation/episodes.json'))
