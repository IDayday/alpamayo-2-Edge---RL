"""600-second resource snapshots for an already-running training batch."""
from common import *
import dispatch,calendar
if __name__=='__main__':
 with lock(WORK/'training_resource_watch.lock'):
  last=js(WORK/'status.json').get('updated','')
  due=calendar.timegm(time.strptime(last,'%Y-%m-%dT%H:%M:%SZ'))+600 if last else time.time()
  while True:
   if (WORK/'FINAL.json').exists()or any((WORK/s).exists()for s in ('STOP','PAUSE','ABORT')):break
   frozen=js(WORK/'frozen/training.json');pending=[n for n in frozen['runs']if not(WORK/'training'/n/'3000.pt').exists()]
   if not pending:break
   time.sleep(max(0,due-time.time()));due=time.time()+600
   state=js(WORK/'status.json')
   if state['phase']!='TRAIN':break
   hosts=set()
   for n in pending:
    pp=sorted((WORK/'training'/n/'attempts').glob('*/launch.json'))
    if pp:hosts.add(js(pp[-1])['host'])
   for host in sorted(hosts):
    try:
     meter=dispatch.sample(host);append(WORK/'resources.jsonl',dict(time=time.time(),host=host,event='training_600s_existing_batch_sample',gpu=meter['gpu']))
    except Exception as e:append(WORK/'resources.jsonl',dict(time=time.time(),event='training_resource_unavailable',error=type(e).__name__))
   progress={}
   for n in frozen['runs']:
    d=WORK/'training'/n;progress[n]=dict(saved_step=js(d/'committed.json')['step']if(d/'committed.json').exists()else 0)
    p=d/'steps_rank0.jsonl'
    if p.exists():
     with p.open('rb')as f:
      f.seek(max(0,p.stat().st_size-4096));lines=f.read().splitlines()
     try:progress[n]['last_logged_step']=json.loads(lines[-1])['k']
     except (ValueError,IndexError):pass
   put(WORK/'training/progress.json',dict(time=time.time(),runs=progress))
   if js(WORK/'status.json')['phase']=='TRAIN':status(state['nodes'],phase='TRAIN',training_progress=progress,training_allowed=True)
