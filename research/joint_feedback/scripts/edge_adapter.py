"""Native camera history throughout expert control, followed by live student handback."""
import os,json,sys
from pathlib import Path
base=Path(os.environ['A_PLUGIN'])/'edge_adapter.py'
exec(compile('\n'.join(s for s in base.read_text().splitlines()if 'hashlib'not in s),str(base),'exec'),globals())
NativeEdge=Edge
sys.path.insert(0,os.environ['G_TEACHER'])
from rc102_tree import Tree
from rc102_drive import DriveRL
spec=json.loads(Path(os.environ['G_SPEC']).read_text());segments=spec['segments']
student_prefix={r['frame']:r for r in map(json.loads,Path(spec['student_prefix']).read_text().splitlines())} if spec.get('student_prefix') else {}
records=json.loads(Path(os.environ['G_ROOT_PLANS']).read_text())['predictions'] if spec['kind']!='autonomous'else [];prefix={r['frame']:r for r in records}
first=0 if spec['kind']=='autonomous' else min([s[0]for s in segments]+[spec.get('switch') if spec.get('switch')is not None else 1201])
class Edge(NativeEdge):
 def load_model(self):
  super().load_model()
  self.actor='student';self.teacher=None
  if spec['kind']!='autonomous':self.teacher=Tree('none');self.teacher.load_model();self.teacher.fork=-1
 def perceive(self,env,frame_id):
  super().perceive(env,frame_id)
  if self.teacher is not None:self.teacher.perceive(env,frame_id)
 def get_camera_configs(self):
  if self.frame<max(0,first-20):return {}
  return NativeEdge.get_camera_configs(self)
 def prepare_input(self,images,ego_state,scenario_data,frame_id):
  frame=frame_id;self.actor='student'
  if frame<first:
   if frame not in prefix:raise RuntimeError('missing nominal prefix decision')
   self.actor='prefix';return ('prefix',prefix[frame])
  if frame==first and frame in prefix:
   old=prefix[frame];delta=np.linalg.norm(np.asarray(ego_state['position'][:2])-np.asarray(old['ego_position'][:2]));yaw=abs(np.angle(np.exp(1j*(ego_state['heading']-old['ego_heading']))))
   if delta>.05 or yaw>.01:raise RuntimeError('nominal prefix state mismatch')
  native=super().prepare_input(images,ego_state,scenario_data,frame_id)
  # Every decision preserves its actual camera and ego history, including expert decisions.
  with (Path(os.environ['A_DEST'])/'observations.jsonl').open('a')as f:
   f.write(json.dumps(dict(frame=frame,hist=native['hist'],ids=native['ids'],ts=native['ts'],nav=native['nav']))+'\n')
  if frame<first:
   if frame not in prefix:raise RuntimeError('missing nominal prefix decision')
   self.actor='prefix';return ('prefix',prefix[frame])
  actors=[c for t,k,c in segments if t<=frame<t+k]
  if len(actors)>1:raise RuntimeError('overlapping expert segments')
  if actors:
   folder=Path(os.environ['A_DEST'])/'expert_inputs';folder.mkdir(exist_ok=True)
   saved=folder/(str(frame)+'.npy')
   import shutil
   shutil.copyfile(native['rgb'],saved)
   payload=dict(native,rgb=str(saved));(folder/(str(frame)+'.json')).write_text(json.dumps(payload))
   self.actor=actors[0];self.teacher.schedule=[[0,self.actor]]
   return ('expert',self.teacher.prepare_input(images,ego_state,scenario_data,frame))
  if frame<spec.get('prefix_until',0):
   if frame not in student_prefix:raise RuntimeError('missing actual native student prefix plan')
   record=dict(student_prefix[frame],history=native['hist'],ids=native['ids'],timestamps=native['ts'],source='reused_native_prefix')
   with (Path(os.environ['A_DEST'])/'queries.jsonl').open('a') as f:f.write(json.dumps(record)+'\n')
   return ('student_cached',dict(plan=student_prefix[frame]['plan']))
  return ('student',native)
 def run_inference(self,x):
  mode,data=x
  if mode=='student_cached':return data
  if mode=='prefix':return dict(trajectory=np.asarray(data['selected_ego'],np.float32))
  if mode=='expert':return self.teacher.run_inference(data)
  return NativeEdge.run_inference(self,data)
 def parse_output(self,out,ego):
  if self.actor=='student':return NativeEdge.parse_output(self,out,ego)
  if self.actor=='prefix':return out
  return self.teacher.parse_output(out,ego)
 def get_waypoint_dt(self):return self.teacher.get_waypoint_dt()if self.actor not in ('student','prefix')else .1
 def get_trajectory_time_horizon(self):return self.teacher.get_trajectory_time_horizon()if self.actor not in ('student','prefix')else 6.4
 def preserves_trajectory_timing(self):return self.teacher.preserves_trajectory_timing()if self.actor not in ('student','prefix')else False
from navsafe.evaluation.evaluator import Evaluator
step=Evaluator._step

def record(ev):
 frame=ev.frame;n=len(ev._history['actions']);pre=ev.env.get_ego_state();angle=float(ev.controller._steering_angle);pos=np.asarray(pre['position']).tolist()
 ret=step(ev)
 if ev._step_crash:raise RuntimeError(str(ev._step_crash))
 if len(ev._history['actions'])>n:
  row=dict(controller_pre=angle,frame=frame,actor=getattr(ev.adapter,'actor','warmup'),action=np.asarray(ev._history['actions'][-1]).tolist(),position=pos,heading=float(pre['heading']),speed=float(pre['speed']),control=ev._reactivity_control_context,metrics=ev._history['metrics'][-1])
  with(Path(os.environ['A_DEST'])/'ticks.jsonl').open('a')as f:f.write(json.dumps(row,default=lambda v:np.asarray(v).tolist())+'\n')
 return ret
Evaluator._step=record
