"""Scientific reconciliation with already published G aggregate arithmetic, no file audit."""
from common import *
import math

def run():
 z=js(PLAN/'results/H1/a/aggregate.json');old=js(PLAN.parent/'closed_loop_correction/results/effects.json');oldcounts=js(PLAN.parent/'closed_loop_correction/results/group_counts.json');oldflips=js(PLAN.parent/'closed_loop_correction/results/paired_flips.json');residuals={}
 for newg,oldg in [('S','T'),('K','K'),('U','U'),('full','full')]:
  n=z['groups'][newg];o=old['C-N'][oldg];diff={k:n['effect']['mean'][k]-o['mean'][k] for k in ['ds','success','strict','fault']}
  diff['interval']=[a-b for a,b in zip(n['effect']['interval'],o['interval'])];diff['delete_one']=[a-b for a,b in zip(n['effect']['delete_one'],o['delete_one'])];counts=[];flips=[]
  for order in rules.ORDERS:
   for arm in ['N','C']:
    for metric in ['success','strict','fault']:counts.append(n['orders'][order][arm][metric]-oldcounts[arm+'_'+order][oldg][metric])
   for metric in ['success','strict','fault']:
    v=n['orders'][order]['flips'][metric];p=oldflips['C-N'][oldg][order][metric];flips.extend([v['01']-p['left_only'],v['10']-p['right_only'],v['11']-p['both'],v['00']-p['neither']])
  diff.update(count_residual_max=max(abs(v) for v in counts),flip_residual_max=max(abs(v) for v in flips));residuals[newg]=diff
 z['K_diagnosis']='旧成功退化与责任接触同时增加：保持能力风险线索，不能唯一归因为遗忘' if all(z['groups']['K']['orders'][o]['C']['success']<z['groups']['K']['orders'][o]['N']['success'] and z['groups']['K']['orders'][o]['C']['fault']>z['groups']['K']['orders'][o]['N']['fault'] for o in rules.ORDERS) else '混合或未决'
 put(PLAN/'results/H1/a/aggregate.json',z);put(PLAN/'results/H1/a/reconciliation.json',dict(G_aggregate_arithmetic_residuals=residuals,contribution_residual=z['contribution_sum']-z['groups']['full']['effect']['mean']['ds']))
 with(PLAN/'results/H1/a/REPORT.md').open('a') as f:f.write('\n\n旧公开计数、双向翻转及来源区间的数值对照见 reconciliation.json。K 的独立判断：'+z['K_diagnosis']+'。\n')
if __name__=='__main__':run()
