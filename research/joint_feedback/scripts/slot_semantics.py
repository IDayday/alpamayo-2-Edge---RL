"""Scientific role, clock and paired-supervision denominators; no file integrity operations."""
from common import *
from contracts import original
from collections import Counter

def run():
 ns=js(WORK/'frozen/NS.json');cfg=js(WORK/'frozen/training.json');anchors=js(WORK/'inventory/anchors.json');tokens={a['token']:a['case'] for a in anchors};S=set(ns['S']);T=set(cfg.get('target',[]));allout={};rows=[]
 for order in rules.ORDERS:
  origin=original(order);C=[js(G/'training'/('C_'+order)/f'partition{r}.json') for r in (0,1)];Nshort=[js(WORK/'training'/('NS_'+order)/f'partition{r}.json') for r in (0,1)]
  joint=[]
  for arm in cfg['arms'][3:]:joint.append([js(WORK/'training'/(arm+'_'+order)/f'partition{r}.json') for r in (0,1)])
  target_slots=[{(r['step']-1,r['rank'],r['slot']):r for r in js(WORK/'training'/(arm+'_'+order)/'slots.json')} for arm in cfg['arms'][3:]]
  if joint and target_slots[0].keys()!=target_slots[1].keys():raise RuntimeError('Paired joint arms replace different slots')
  nseen=Counter();cc=Counter();kept=[Counter(),Counter()];weight_only=set()
  for k in range(3000):
   step=Counter()
   for rank in (0,1):
    oldb=origin[rank]['batches'][k];cb=C[rank]['batches'][k];sb=Nshort[rank]['batches'][k]
    if len(oldb)!=4 or len(cb)!=4 or len(sb)!=4:raise RuntimeError('Rank-local denominator changed')
    for pos,i in enumerate(oldb):
     old=origin[rank]['rows'][i];c=C[rank]['rows'][cb[pos]];short=Nshort[rank]['rows'][sb[pos]];key=(old['token'],old['role']);case=tokens.get(old['token']);step[old['role']]+=1
     if (c['token'],c['role'])!=key or (short['token'],short['role'])!=key:raise RuntimeError('N/C/NS role or scene moved at a training clock')
     cc['N_C_NS_role_token_positions']+=1
     if case in S and old['role']=='repair':
      pool=ns['pools'][order][case];expect=pool[nseen[case]%len(pool)];nseen[case]+=1
      if short!=expect:raise RuntimeError('NS did not use the locked original entry decision')
      cc['NS_target_positions']+=1
     elif old!=short or old!=c:raise RuntimeError('A non-target/prefix/retain N/C/NS input changed')
     for j,part in enumerate(joint):
      jr=part[rank]['rows'][part[rank]['batches'][k][pos]]
      if (jr['token'],jr['role'])!=key:raise RuntimeError('Joint role or scene changed')
      replacement=target_slots[j].get((k,rank,pos))
      if replacement:
       if old['role']!='repair' or case not in T:raise RuntimeError('Replacement outside permitted repair cases')
       if jr['name']!=replacement['replacement'] or jr['f']!=replacement['frame'] or not all(v==1 for v in jr['ctx'][31:36]):raise RuntimeError('Replacement clock or valid expert mask changed')
       cc['paired_replacement_positions_arm'+str(j)]+=1
      else:
       if jr!=old:raise RuntimeError('An unselected joint slot changed')
       if case in T and old['role']=='repair':kept[j][(old['owner'],old['name'],old['f'])]+=1
     if joint and (k,rank,pos) in target_slots[0]:
      lp=target_slots[0][k,rank,pos];rp=target_slots[1][k,rank,pos]
      if cfg['route']=='feedback' and lp['frame']!=rp['frame']:raise RuntimeError('P/J are not paired at the same absolute clock')
      step['joint_replaced']+=1
   if step['repair']+step['prefix']!=5 or step['retain']!=3:raise RuntimeError('Original global 5+3 pool schedule changed')
   rows.append(dict(order=order,step=k+1,repair=step['repair'],prefix=step['prefix'],retain=step['retain'],joint_replaced=step['joint_replaced']))
  allout[order]=dict(cc,paired_joint_mask_equal=not joint or target_slots[0].keys()==target_slots[1].keys(),original_joint_target_decisions_retained=[len(x) for x in kept] if joint else [],clock_steps=3000,global_denominator=8)
 put(PLAN/'results/slot_semantics.json',allout);write_csv(PLAN/'results/exposure_by_step.csv',rows)
 return allout
if __name__=='__main__':print(json.dumps(run(),ensure_ascii=False,indent=2))
