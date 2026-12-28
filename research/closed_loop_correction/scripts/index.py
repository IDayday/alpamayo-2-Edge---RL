"""Resolve frozen public anchors against original private ownership records."""
from common import *
def build():
 a,meta=design.anchors();tokens={f'c{i:03d}':t for i,t in enumerate(sorted(js(Y/'reports/root/rows.json')),1)}
 lib=js(Y/'study/main/library.json');out=[]
 for row in a:
  c=row['case'];token=tokens[c];owner=lib['groups'][token][row['candidate']];sample=lib['samples'][owner]
  f=row['grid'][0][0];path=Y/'bank/root/grid'/token/str(f)/row['program']/token/'plan_records.json'
  original=Y/'bank/root/orig'/token/'plan_records.json'
  if not path.exists() or not original.exists():raise FileNotFoundError('original branch or root plans missing for '+c)
  leaf=js(path.parent.parent/'leaf.json')
  actual=next(e[1]for e in leaf['events']if int(e[0])>=f)
  if actual not in design.OTHER:raise ValueError('unresolved executed expert identity')
  row=dict(row,x=actual,y=design.OTHER[actual])
  out.append(dict(row,token=token,owner=owner,plans=str(path),root_plans=str(original),decisions=sample['decisions']))
 put(WORK/'inventory/anchors.json',out);put(WORK/'inventory/summary.json',meta)
 # Existence provides an actionable dependency, never substitute a related head.
 for s in design.ORDERS:
  base=SV/'training'/f'S2_{s}_N'
  for n in ['3000.pt','partition0.json','partition1.json']:
   if not(base/n).exists():raise FileNotFoundError('original N training contract unavailable')
 put(WORK/'inventory/N.json',{s:str(SV/'training'/f'S2_{s}_N')for s in design.ORDERS})
 return out,meta
if __name__=='__main__':build()
