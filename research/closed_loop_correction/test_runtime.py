"""Protocol boundaries on fixed inputs, without GPU or simulation."""
import unittest,sys,os,tempfile
from pathlib import Path
sys.path.insert(0,str(Path(__file__).parent/'scripts'))
os.environ.setdefault('G_WORK',tempfile.gettempdir()+'/clc-test-state')
os.environ.setdefault('Y',tempfile.gettempdir());os.environ.setdefault('P',tempfile.gettempdir());os.environ.setdefault('SV_OLD_O',tempfile.gettempdir())
from common import outcome
class Endpoints(unittest.TestCase):
 def base(self):return dict(status='done',scored=1,fallback=0,success=1,goal=1,contacts=0,DS=80,comfort=.8,segments=[dict(actual_ticks=5,length=5,student_cycles_after=1)],middle_student=True)
 def test_boundary(self):self.assertEqual(outcome(self.base()),'Q')
 def test_missing(self):self.assertEqual(outcome(None),'invalid')
 def test_failure(self):
  r=self.base();r['success']=0;self.assertEqual(outcome(r),'F')
 def test_short_execution(self):
  r=self.base();r['segments'][0]['actual_ticks']=4;self.assertEqual(outcome(r),'other')
 def test_no_student_interval(self):
  r=self.base();r['middle_student']=False;self.assertEqual(outcome(r),'other')
 def test_fallback(self):
  r=self.base();r['fallback']=1;self.assertEqual(outcome(r),'invalid')
 def test_comfort(self):
  r=self.base();r['comfort']=.799;self.assertEqual(outcome(r),'other')

class QueueSemantics(unittest.TestCase):
 def test_same_physical_task_alias(self):
  import common
  old=common.WORK
  with tempfile.TemporaryDirectory()as root:
   common.WORK=Path(root)
   try:
    a=common.enqueue('c001','d',[[8,5,'P']]);b=common.enqueue('c001','d',[[8,5,'P']]);v=common.enqueue('c001','v',[[8,5,'P']],switch=8)
    self.assertEqual(a,b);self.assertNotEqual(a,v);self.assertEqual(len(common.tasks()),2)
   finally:common.WORK=old
 def test_second_interval_and_deletion(self):
  from learning import local_window
  self.assertEqual(local_window(8,28,[13,18,23,28,33,38]),28)
  self.assertIsNone(local_window(28,28,[13,18,23,28,33,38]))
 def test_independent_stream_before_switch(self):
  from design import V_OFFSET
  for frame in (0,5,8,13,18):
   self.assertEqual(frame+(V_OFFSET if frame>=13 else 0),frame if frame<13 else frame+20261228)

class AllocationClock(unittest.TestCase):
 def test_latent_peak_reservation(self):
  from common import available_mib
  self.assertEqual(available_mib(80000,0,0),80000)
  self.assertEqual(available_mib(40000,1,15000),23000)
  self.assertEqual(available_mib(65000,1,15000),48000)
  self.assertEqual(available_mib(20000,2,60000),16000)
  self.assertEqual(available_mib(80000,2,0),16000)
 def test_unlimited_worker_keeps_accepting_after_startup(self):
  from worker import accepts_task
  self.assertTrue(accepts_task(0,1798471200))
 def test_temporary_worker_drains_before_expiry(self):
  from worker import accepts_task
  expiry=1798502422
  self.assertTrue(accepts_task(expiry,expiry-1801))
  self.assertFalse(accepts_task(expiry,expiry-1800))
  self.assertFalse(accepts_task(expiry,expiry+1))

class ScientificDecision(unittest.TestCase):
 def fixture(self):
  import copy
  row=dict(stable=True,mean=dict(ds=1.,strict=0.,fault=0.,success=0.),local=True)
  return {k:copy.deepcopy(row)for k in ['full','U','K','T']}
 def test_application_threshold_and_reverse(self):
  from effects import application_check
  g=self.fixture();self.assertTrue(application_check(g['full'],g,True,False)['use'])
  g['full']['mean']['ds']=.999999;self.assertFalse(application_check(g['full'],g,True,False)['use'])
  g['full']['mean']['ds']=-1.;g['full']['stable']=False;self.assertFalse(application_check(g['full'],g,True,False)['use'])
 def test_group_safety_veto(self):
  from effects import application_check
  g=self.fixture();g['T']['mean']['fault']=.5
  r=application_check(g['full'],g,True,False);self.assertTrue(r['use']);self.assertTrue(r['veto'])
 def test_order_loss_risk_is_not_erased_by_mean(self):
  from effects import application_check
  g=self.fixture();r=application_check(g['full'],g,True,True)
  self.assertTrue(r['unresolved_risk']);self.assertFalse(r['veto'])
 def test_incomplete_pair_refused(self):
  import importlib.util
  source=Path(__file__).parent.parent/'student_value/paired.py'
  spec=importlib.util.spec_from_file_location('required_paired',source);m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
  panel=[dict(case='a',drive='d1'),dict(case='b',drive='d2')]
  with self.assertRaises(ValueError):m.estimate(panel,[],dict(C=1.,N=-1.),['1','2'])

class RecoveryLedger(unittest.TestCase):
 def test_final_cost_uses_committed_training_end(self):
  import finalize,json
  old_work,old_plan,old_tasks=finalize.WORK,finalize.PLAN,finalize.tasks
  with tempfile.TemporaryDirectory()as root:
   work=Path(root)/'private';plan=Path(root)/'public';(plan/'results').mkdir(parents=True)
   d=work/'training/C_1';a=d/'attempts/1';a.mkdir(parents=True)
   (a/'launch.json').write_text(json.dumps(dict(host='test',gpus=[0,1],time=1.)))
   (d/'committed.json').write_text(json.dumps(dict(step=3000)));os.utime(d/'committed.json',(10.,10.))
   finalize.WORK,finalize.PLAN,finalize.tasks=work,plan,lambda:{}
   try:
    finalize.document(dict(state='FINAL',route='single',budget=dict(new_heads=1,updates=3000,episodes=0)))
    out=json.loads((work/'FINAL.json').read_text())
    self.assertEqual(out['cost']['effective_optimizer_updates'],3000)
    self.assertAlmostEqual(out['cost']['allocated_gpu_hours_union'],18./3600)
    self.assertEqual(len(out['answers']),7)
   finally:finalize.WORK,finalize.PLAN,finalize.tasks=old_work,old_plan,old_tasks
