"""Required fixed-input loss semantics and unchanged-slot contract exercise, CPU only."""
from math_runtime import *
from contract import materialize

def run():
 evidence={}
 for order in design.ORDERS:
  parts,meta=materialize(order,'C',{},{});original=[js(SV/'training'/f'S2_{order}_N'/f'partition{r}.json')for r in(0,1)]
  for new,old in zip(parts,original):
   for a,b in zip(new['batches'],old['batches']):
    if [new['rows'][k]for k in a]!=[old['rows'][k]for k in b]:raise ValueError('unchanged original N slots differ')
  evidence[order]=meta
 rows=original[0]['rows'];checks=[]
 for role in ['repair','retain']:
  r=next(r for r in rows if r['role']==role);o=feature(r['name']);u=o['native'].double();st=state(o).double()[None];ctx=torch.tensor([r['ctx']],dtype=torch.float64);xy,_=integrate(u,st);v=ctrl_residual(xy,ctx)[0];err=float((v-torch.tensor(r['base'],dtype=torch.float64)).abs().max())
  checks.append(dict(role=role,control_residual_vs_stored_base_max_abs=err,context_dimensions=len(r['ctx']),native_horizon=int(u.shape[1]),mask=r['ctx'][31:36]))
 put(WORK/'contract/unchanged_slots.json',evidence);put(WORK/'contract/original_loss_semantics.json',checks)
 print('paired original slots and two original role examples recorded')
if __name__=='__main__':run()
