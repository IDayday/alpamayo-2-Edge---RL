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
 def test_unlimited_worker_keeps_accepting_after_startup(self):
  from worker import accepts_task
  self.assertTrue(accepts_task(0,1798471200))
 def test_temporary_worker_drains_before_expiry(self):
  from worker import accepts_task
  expiry=1798502422
  self.assertTrue(accepts_task(expiry,expiry-1801))
  self.assertFalse(accepts_task(expiry,expiry-1800))
  self.assertFalse(accepts_task(expiry,expiry+1))
