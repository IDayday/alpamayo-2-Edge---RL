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
