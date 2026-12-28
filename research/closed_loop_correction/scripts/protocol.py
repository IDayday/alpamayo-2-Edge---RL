"""Deterministic per-case discovery. Logical priority is independent of completion order."""
from common import *
def schedule(a):
 c=a['case'];p=WORK/'cases'/(c+'.json');state=js(p)if p.exists()else dict(case=c,phase='G1',g1={})
 if state['phase']=='finished':return state
 grid=a['grid']
 def job(i):
  t,k=grid[i];return enqueue(c,'d',[[t,k,a['x']]])
 if not state['g1']:state['g1']['0']=job(0)
 indices=[0]
 if result(state['g1']['0']):
  r=outcome(result(state['g1']['0']))
  if r=='F':
   for i in (1,2):
    if str(i)not in state['g1']:state['g1'][str(i)]=job(i)
   indices=[0,1,2]
   if all(result(state['g1'][str(i)])for i in (1,2)) and all(outcome(result(state['g1'][str(i)]))=='F'for i in (1,2)):
    if '3'not in state['g1']:state['g1']['3']=job(3)
    indices.append(3)
 if all(result(state['g1'][str(i)])for i in indices):
  vals=[outcome(result(state['g1'][str(i)]))for i in indices]
  if 'invalid'not in vals:
   if 'Q'in vals:state.update(phase='finished',group='S',selected=state['g1'][str(indices[vals.index('Q')])])
   elif any(v!='F'for v in vals):state.update(phase='finished',group='other')
   elif indices==[0,1,2,3]:
    state['phase']='G2'
    if 'parent' not in state:
     for i in indices:
      r=result(state['g1'][str(i)]);t,k=grid[i];times=design.second_times(t+k,r['end'])
      if times and r['segments'][0]['actual_ticks']==k and r['segments'][0]['student_cycles_after']:
       state.update(parent=state['g1'][str(i)],t=t,k=k,times=times);break
     if 'parent'not in state:state.update(phase='finished',group='structure')
 if state['phase']=='G2':
  t,k=state['t'],state['k'];cells=state.setdefault('cells',[])
  if not cells:
   for g in state['times']:
    for z in [a['x'],a['y']]:cells.append(dict(g=g,z=z,task=enqueue(c,'d',[[t,k,a['x']],[g,15,z]])))
  for cell in cells:
   r=result(cell['task'])
   if not r or outcome(r)!='Q':continue
   g,z=cell['g'],cell['z'];s=cell.setdefault('controls',{})
   specs={'drop_first':[[g,15,z]],'continuous_xz':([[t,k+15,a['x']]]if z==a['x']else[[t,k,a['x']],[t+k,15,z]]),'continuous_xx':[[t,k+15,a['x']]]}
   if z!=a['x']:specs['yy']=[[t,k,a['y']],[g,15,a['y']]]
   for name,segments in specs.items():
    if name not in s:s[name]=enqueue(c,'d',segments)
   if z==a['x'] and 'continuous_xz'in s and 'continuous_xx'in s and s['continuous_xz']!=s['continuous_xx']:
    x,y=s['continuous_xz'],s['continuous_xx'];keep=x if result(x)else y if result(y)else min(x,y);other=y if keep==x else x
    with lock(WORK/'queue.lock',True):
     old=js(WORK/'tasks'/(other+'.json'))
     if old['state']in ('pending','retry'):
      old.update(state='alias',target=keep);put(WORK/'tasks'/(other+'.json'),old)
    s['continuous_xz']=s['continuous_xx']=keep
  if all(result(x['task'])for x in cells) and all(all(result(v)for v in x.get('controls',{}).values())for x in cells):
   valid=True;chosen=None
   for cell in cells:
    r=result(cell['task'])
    if outcome(r)=='invalid':valid=False
    if outcome(r)=='Q':
     rs=[result(v)for v in cell['controls'].values()]
     if any(outcome(r)=='invalid'for r in rs):valid=False
     if chosen is None and outcome(result(cell['controls']['drop_first']))=='F':chosen=cell
   if valid:
    if chosen:state.update(phase='finished',group='R',selected=chosen['task'],representative=chosen)
    else:state.update(phase='finished',group='no_repeat')
 put(p,state);return state
