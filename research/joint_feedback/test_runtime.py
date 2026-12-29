"""Requested synthetic semantic cases, no real scene/model execution."""
import sys,tempfile,unittest,json
from pathlib import Path
from unittest.mock import patch
from _test_environment import activate
activate()
sys.path.insert(0,str(Path(__file__).parent/'scripts'))
import common,worker,contracts,feedback
from common import rules
class RuntimeTest(unittest.TestCase):
 def test_teacher_internal_switch_counts_one_help(self):
  ticks=[dict(frame=i,actor=('R' if i<5 else 'student' if i<10 else 'R' if i<15 else 'S' if i<20 else 'R' if i<25 else 'student')) for i in range(30)]
  with tempfile.TemporaryDirectory() as t:
   d=Path(t);(d/'results').mkdir();common.put(d/'results/navsafe_metrics.json',dict(metrics=dict(success=True,comfort=1,driving_score=99),termination=dict(reason='goal_reached',collision_count=0),status='scored'));(d/'ticks.jsonl').write_text('\n'.join(json.dumps(x)for x in ticks));(d/'eval.log').write_text('')
   z=worker.finalize(dict(spec=dict(segments=[[0,5,'R'],[10,5,'R'],[15,5,'S'],[20,5,'R']],groups=[[0,5],[10,15]])),d)
   self.assertEqual(len(z['segments']),2);self.assertEqual(z['segments'][1]['actual_ticks'],15);self.assertTrue(z['middle_student']);self.assertEqual(common.outcome(z),'Q')
 def test_early_stop_is_not_complete_teaching(self):
  r=dict(status='done',fallback=0,scored=1,success=1,goal=True,contacts=0,DS=99,comfort=1,segments=[dict(actual_ticks=3,length=5,student_cycles_after=0)])
  self.assertEqual(common.outcome(r),'other')
 def test_first_success_stops_search_even_not_Q(self):
  a={};r=dict(success=1,status='done',fallback=0,scored=1,goal=False,contacts=0,DS=99,comfort=1,segments=[])
  self.assertEqual(feedback.assess(a,r,dict(L=[]))['reason'],'official_success_not_teaching_Q')
 def test_same_absolute_action_stream_switch(self):
  switch=18
  for frame in [0,8,13,18,23,28]:
   offset=common.action_offset(dict(flow='v',switch=switch),frame)
   self.assertEqual(frame+offset,frame if frame<switch else frame+20261229)
 def test_slot_mapping_retains_roles_and_clock(self):
  p=[dict(rows=[dict(name=str(i),owner='x',role='repair' if i<2 else 'retain')for i in range(4)],batches=[[0,1,2,3]for _ in range(3000)])for r in (0,1)]
  q=contracts.mapping(p,lambda k,r,s,row:dict(row,name='z')if row['name']=='0'else row)
  self.assertEqual([len(x['batches'])for x in q],[3000,3000]);self.assertEqual(sum(len(b)for x in q for b in x['batches']),24000)
  for rank in (0,1):self.assertEqual([q[rank]['rows'][i]['role']for i in q[rank]['batches'][0]],['repair','repair','retain','retain'])
 def test_resume_de_duplicates_semantic_job(self):
  with tempfile.TemporaryDirectory() as d,patch.object(common,'WORK',Path(d)):
   s=dict(case='x',flow='d',segments=[[8,5,'R']],switch=None);self.assertEqual(common.enqueue(s),common.enqueue(s));self.assertEqual(len(common.tasks()),1)
 def test_missing_head_rejected_and_parent_registry(self):
  with tempfile.TemporaryDirectory() as d,patch.object(common,'WORK',Path(d)),patch.object(common,'P',Path(d)):
   common.put(Path(d)/'frozen/heads.json',{'NS_1222251':{'source':'ns1'}});common.put(Path(d)/'rcsd/rc102_long_1221/train/u10000/policy.json',dict(snapshot='parent'))
   self.assertEqual(common.head_source('NS_1222251'),'ns1');self.assertEqual(common.head_source('A'),'parent')
   with self.assertRaises(KeyError):common.head_source('NS_1222252')
 def test_risk_reverse_and_partial_endpoint(self):
  from test_rules import effect
  z={k:effect()for k in ['full','U','K','target']};z['K']['orders'][rules.ORDERS[1]]['success']=-1;self.assertTrue(rules.decision(z)['k_risk'])
  del z['full']['orders'][rules.ORDERS[1]]
  with self.assertRaises(KeyError):rules.decision(z)
 def test_camera_and_pose_history_update_through_expert_switch(self):
  import ast
  source=(Path(__file__).parent/'scripts/edge_adapter.py').read_text();tree=ast.parse(source);tree.body=[n for n in tree.body if isinstance(n,ast.ClassDef) and n.name=='Edge']
  class Native:
   def perceive(self,env,frame):self.poses[frame]=env['position']
  class Teacher:
   def perceive(self,env,frame):self.frames.append(frame)
  ns=dict(NativeEdge=Native);exec(compile(tree,'adapted_history','exec'),ns);edge=ns['Edge'].__new__(ns['Edge']);edge.poses={};edge.teacher=Teacher();edge.teacher.frames=[]
  for frame in range(30):edge.actor='R' if frame<15 else 'S' if frame<25 else 'student';edge.perceive(dict(position=[frame,0]),frame)
  self.assertEqual(edge.teacher.frames,list(range(30)));self.assertEqual(edge.poses[29],[29,0]);self.assertEqual(len(edge.poses),30)
 def test_missing_endpoint_refuses_batch(self):
  import evaluation
  with tempfile.TemporaryDirectory() as d,patch.object(evaluation,'WORK',Path(d)):
   common.put(Path(d)/'TRAIN_PUBLISHED',{});common.put(Path(d)/'frozen/heads.json',{'N_'+o:{'source':str(Path(d)/'missing.pt')} for o in rules.ORDERS})
   with self.assertRaisesRegex(RuntimeError,'Required endpoint missing'):evaluation.run(dict(arms=['N']))
 def test_pause_preserved(self):
  with tempfile.TemporaryDirectory() as d,patch.object(common,'WORK',Path(d)):
   (Path(d)/'PAUSE').touch()
   with self.assertRaises(InterruptedError):common.guard()
if __name__=='__main__':unittest.main()
