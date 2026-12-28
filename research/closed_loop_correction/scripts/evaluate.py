"""Fixed rotation within each case/order block; no analysis until the whole batch is valid."""
from common import *
import dispatch

def run(budget,nodes):
 # Refresh the scheduler at the completed-training boundary without restarting jobs.
 import importlib,common as runtime_common
 importlib.reload(runtime_common);importlib.reload(dispatch)
 # This entry is called only after train_dispatch successfully publishes TRAIN.
 if not(WORK/'TRAIN_PUBLISHED').exists():put(WORK/'TRAIN_PUBLISHED',dict(time=time.time()))
 arms=list(budget['arms']);table={}
 for q in range(280):
  c=f'c{q+1:03d}'
  for s,order in enumerate(design.ORDERS):
   r=(q+s)%len(arms);rotation=arms[r:]+arms[:r];table[c+'_'+order]=[dict(case=c,arm=a,head=a+'_'+order)for a in rotation]
 put(WORK/'frozen/evaluation_blocks.json',table)
 # A dedicated block worker claims the entire rotation, preserving worker and lane.
 from eval_dispatch import blocks
 blocks(table)
 records=[]
 for k,seq in table.items():
  ids=js(WORK/'evaluation'/k/'tasks.json')
  for j,n in zip(seq,ids):
   r=result(n)
   if not r or outcome(r)=='invalid':raise RuntimeError('missing valid autonomous endpoint')
   records.append(dict(j,order=k.split('_')[-1],**r))
 put(WORK/'evaluation/episodes.json',records)
 from effects import conclude
 conclude(records,nodes)
