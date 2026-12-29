"""Dependency-preserving continuation from H1 to the final scientific decision."""
from common import *
import concurrent.futures as cf

def proceed():
 if (WORK/'FINAL.json').exists():
  if not(WORK/'FINAL_STATUS_PUBLISHED').exists():
   stage('FINAL','published',phase='FINAL');stage('CONTROLLER','completed');publish('Publish final H execution status');put(WORK/'FINAL_PUBLISHED',dict(time=time.time()));put(WORK/'FINAL_STATUS_PUBLISHED',dict(time=time.time()))
  return
 from contracts import build
 if not(WORK/'NS_LOCK_PUBLISHED').exists():build()
 nsruns=['NS_'+o for o in rules.ORDERS]
 cfg=js(WORK/'frozen/training.json') if (WORK/'frozen/training.json').exists() else dict(runs=nsruns)
 put(WORK/'frozen/training.json',cfg)
 from training import execute
 from feedback import run as feedback_run
 if not(WORK/'H3_GATE_PUBLISHED').exists():
  with cf.ThreadPoolExecutor(max_workers=2) as pool:
   ns=pool.submit(execute,nsruns);fg=pool.submit(feedback_run)
   def failed(f):
    if f.exception():append(WORK/'errors.jsonl',dict(time=time.time(),error=repr(f.exception()),event='parallel_stage_failure'));stage('PARALLEL_STAGE','technical_blocked',blockers=['独立阶段技术异常已记录；其余已启动任务继续。'])
   ns.add_done_callback(failed);fg.add_done_callback(failed)
   gate=fg.result();ns.result()
 else:gate=js(WORK/'frozen/H3_GATE.json');execute(nsruns)
 # All joint training gates depend on both true NS endpoints, never on their scores.
 if not(WORK/'NS_TRAIN_PUBLISHED').exists():
  from training import export_training
  export_training(nsruns)
  stage('NS_TRAIN','completed_unpublished');publish('Publish both N-short 3000-step endpoints and checkpoint summaries');put(WORK/'NS_TRAIN_PUBLISHED',dict(time=time.time()))
 from joint import prepare
 cfg=prepare(gate)
 execute(cfg['runs'])
 if not(WORK/'TRAIN_PUBLISHED').exists():
  from training import export_training
  export_training(cfg['runs'])
  stage('TRAIN_DONE','completed_unpublished');publish('Publish every authorized H endpoint before combined autonomous evaluation');put(WORK/'TRAIN_PUBLISHED',dict(time=time.time()));stage('TRAIN_DONE','published')
 from evaluation import run
 run(cfg)
