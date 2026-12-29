"""Use the same persistent native renderer and model through each paired rotation."""
from common import *
import worker
TABLE=js(WORK/'frozen/evaluation_blocks.json');original=worker.claim_task
current=None;ids=[]
def next_task():
 global current,ids
 if current is not None:
  if any(js(WORK/'tasks'/(n+'.json'))['state']=='blocked'for n in ids):raise RuntimeError('paired endpoint invalid')
  todo=[n for n in ids if result(n)is None]
  if todo:
   with lock(WORK/'queue.lock',True):
    t=js(WORK/'tasks'/(todo[0]+'.json'));t.update(state='running',worker=os.uname().nodename,pid=os.getpid(),attempts=t['attempts']+1);put(WORK/'tasks'/(t['id']+'.json'),t);return t
  put(WORK/'evaluation'/current/'complete.json',dict(port=port,worker=os.uname().nodename));current=None
 if (WORK/'authorization/no_new_blocks.json').exists() and os.uname().nodename in js(WORK/'authorization/no_new_blocks.json'):raise StopIteration('new block dispatch withdrawn for this worker')
 for key,seq in TABLE.items():
  d=WORK/'evaluation'/key
  if(d/'complete.json').exists():continue
  if(d/'assignment.json').exists():
   assignment=js(d/'assignment.json')
   if assignment['port'] not in (port,'eligible_pool'):continue
   if assignment.get('allowed_workers') and os.uname().nodename not in assignment['allowed_workers']:continue
  try:
   lease=lock(d/'lease');lease.__enter__()
  except BlockingIOError:continue
  retained.append(lease);put(d/'assignment.json',dict(port=port,worker=os.uname().nodename,gpu=os.environ['CUDA_VISIBLE_DEVICES']));current=key;ids=[enqueue(dict(case=j['case'],flow='d',segments=[],groups=[],switch=None,kind='autonomous',head=j['head'],eval_seed=0,parent='RC102/u10000'))for j in seq];put(d/'tasks.json',ids);return next_task()
 raise StopIteration('all remaining blocks already claimed')
if __name__=='__main__':
 port=int(sys.argv[1]);retained=[];worker.claim_task=next_task
 # The native lane exits after exhausting its full-block queue.
 try:
  with lock(WORK/'leases'/('lane-'+str(port))):worker.run(port)
 except StopIteration:pass
