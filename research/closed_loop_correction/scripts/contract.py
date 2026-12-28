"""Pair every replacement with the original N scene, role, rank and update slot."""
from common import *
from collections import Counter

def materialize(order,arm,targets,labels):
 parts=[js(SV/'training'/f'S2_{order}_N'/f'partition{r}.json')for r in (0,1)]
 if any(len(p['batches'])!=3000 for p in parts):raise ValueError('original N clock unavailable')
 out=[dict(rows=[],batches=[])for _ in parts];seen=[{}for _ in parts];count=Counter();exposure=Counter();new=Counter()
 for k in range(3000):
  for rank in (0,1):
   batch=[]
   for pos,idx in enumerate(parts[rank]['batches'][k]):
    old=parts[rank]['rows'][idx];row=old
    c=targets.get(old['token']);role=old['role'];exposure[role]+=1
    if c and role=='repair':
     j=count[c];count[c]+=1
     label=labels[c];first=label['first']
     if arm=='C' or 'second'not in label:pool=first;at=j//2 if 'second'in label else j
     elif j%2==0:pool=first;at=j//2
     else:pool=label['ordinary'] if arm=='B' and label.get('ordinary')else label['second'];at=j//2
     row=dict(pool[at%len(pool)],token=old['token'],role=role)
     new[c,row['name']]+=1
    key=row['owner'],row['name'],role
    if key not in seen[rank]:seen[rank][key]=len(out[rank]['rows']);out[rank]['rows'].append(row)
    batch.append(seen[rank][key])
   out[rank]['batches'].append(batch)
 if sum(len(x)for p in out for x in p['batches'])!=24000:raise ValueError('global eight-slot denominator changed')
 return out,dict(order=order,arm=arm,clock_steps=3000,positions=dict(exposure),replacement_count=dict(count),unique_replacements=len(new),source='original N partition rows and batches')
