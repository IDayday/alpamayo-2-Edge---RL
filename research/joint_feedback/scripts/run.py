"""Single persistent H controller, dependency gates and resumable stages."""
from common import *
import argparse,traceback,concurrent.futures as cf

def run():
 if (WORK/'FINAL_STATUS_PUBLISHED').exists():return
 if (WORK/'FINAL.json').exists():
  from pipeline import proceed
  return proceed()
 guard();stage('CONTROLLER','running',blockers=[]);stage('INVENTORY','running',phase='H1')
 # Read exact old inputs only. The three analysis workers are independent CPU tasks.
 from history import h1a,h1b,h1c
 for p in [G/'inventory/anchors.json',G/'frozen/discovery.json',G/'evaluation/episodes.json']:
  js(p)
 stage('INVENTORY','done')
 if not (WORK/'H1_PUBLISHED').exists():
  functions={'a':h1a,'b':h1b,'c':h1c}
  with cf.ThreadPoolExecutor(max_workers=3) as pool:
   jobs={pool.submit(fn):k for k,fn in functions.items() if not (WORK/'H1'/k/'done.json').exists()}
   for f in cf.as_completed(jobs):
    k=jobs[f]
    try:f.result();stage('H1'+k,'done')
    except Exception:
     append(WORK/'errors.jsonl',dict(stage='H1'+k,error=traceback.format_exc()));stage('H1'+k,'blocked');raise
  stage('H1_DONE','completed_unpublished')
  publish('Publish H1 historical behavior, intervention opportunities and aligned novelty analyses')
  put(WORK/'H1_PUBLISHED',dict(time=time.time()));stage('H1_DONE','published')
 from pipeline import proceed
 proceed()

if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--resume',action='store_true');p.add_argument('--pause',action='store_true');a=p.parse_args()
 if a.pause:(WORK/'PAUSE').touch()
 else:
  with lock(WORK/'controller.lock'):
   put(WORK/'controller.json',dict(pid=os.getpid(),host=os.uname().nodename,started=time.time()))
   try:run()
   except BaseException:
    if pause_requested():stage('CONTROLLER','paused_by_user',blockers=[])
    else:
     error=traceback.format_exc();append(WORK/'errors.jsonl',dict(time=time.time(),error=error));(WORK/'controller_error.txt').write_text(error);stage('CONTROLLER','blocked',blockers=['技术异常，详见私有运行日志；其他独立结果已保留。']);raise
