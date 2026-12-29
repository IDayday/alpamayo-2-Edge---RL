"""Synthetic end-to-end decision tests. All artifacts stay in a temporary directory."""
import csv,json,sys,tempfile,shutil,unittest
from pathlib import Path
from unittest.mock import patch
from _test_environment import activate
activate()
sys.path.insert(0,str(Path(__file__).parent/'scripts'))
import analysis

class AnalysisTest(unittest.TestCase):
 def exercise(self,risk=False,missing=False):
  original=Path(__file__).parent
  with (original.parent/'student_value/results/S1/bank/panel.csv').open() as f:panel=list(csv.DictReader(f))
  M=[r['case'] for r in panel if int(r['bank'])];K={r['case'] for r in panel if int(r['K'])};bad=sorted(K)[0]
  cfg=dict(route='feedback',arms=['N','C','NS','P','J'],runs=[a+'_'+o for a in ['NS','P','J'] for o in analysis.rules.ORDERS],target=M[:15],budget=analysis.rules.budget('feedback'))
  records=[]
  for arm in cfg['arms']:
   for o in analysis.rules.ORDERS:
    for r in panel:
     c=r['case'];success=int(c in K or arm=='J');fault=int(risk and arm=='J' and c==bad)
     if fault:success=0
     records.append(dict(case=c,arm=arm,order=o,DS=50. if fault else 82. if arm=='J' else 80.,success=success,goal=bool(success),contacts=fault,fault=fault,status='done',scored=1,fallback=0))
  with tempfile.TemporaryDirectory() as root:
   root=Path(root);plan=root/'research/joint_feedback';work=root/'work';gold=root/'gold';(plan/'results').mkdir(parents=True)
   source=plan.parent/'student_value';(source/'results/S1/bank').mkdir(parents=True)
   shutil.copyfile(original.parent/'student_value/paired.py',source/'paired.py')
   shutil.copyfile(original.parent/'student_value/results/S1/bank/panel.csv',source/'results/S1/bank/panel.csv')
   def put(p,x):
    p.parent.mkdir(parents=True,exist_ok=True);p.write_text(json.dumps(x))
   put(work/'frozen/NS.json',dict(S=M[:29],delta=M[:13]));put(work/'inventory/anchors.json',[dict(case=c) for c in M]);put(gold/'evaluation/episodes.json',[r for r in records if r['arm'] in ['N','C']]);put(work/'frozen/H3_GATE.json',dict(confirmation_pass=True,coverage=True))
   with patch.object(analysis,'PLAN',plan),patch.object(analysis,'WORK',work),patch.object(analysis,'G',gold),patch.object(analysis,'tasks',lambda:{}),patch.object(analysis,'stage',lambda *a,**k:None),patch.object(analysis,'publish',lambda *a:None):
    if missing:
     with self.assertRaisesRegex(RuntimeError,'complete endpoint batch'):analysis.finalize(cfg,records[:-1])
     self.assertFalse((plan/'results/FINAL.json').exists());return
    analysis.finalize(cfg,records)
   final=json.loads((plan/'results/FINAL.json').read_text());effects=json.loads((plan/'results/effects.json').read_text())
   self.assertAlmostEqual(effects['J-N']['full']['mean']['ds'],-effects['N-J']['full']['mean']['ds'])
   self.assertAlmostEqual(sum(final['H3']['disjoint_contributions']['J-N'].values()),effects['J-N']['full']['mean']['ds'])
   with(plan/'results/drive_totals.csv').open() as f:rows=list(csv.DictReader(f))
   self.assertNotIn('case',rows[0]);self.assertEqual(sum(int(r['n']) for r in rows if r['comparison']=='J-N' and r['panel']=='full'),560)
   return final
 def test_positive_requires_independent_confirmation(self):
  z=self.exercise();self.assertEqual(z['decision'],'independent_confirmation_required');self.assertFalse(z['deployment_authorized'])
 def test_local_gain_cannot_override_K_safety(self):
  z=self.exercise(risk=True);self.assertTrue(z['H3']['checks']['J-P']['local']);self.assertTrue(z['H3']['checks']['J-N']['veto']);self.assertEqual(z['decision'],'retain_N_risk_or_reverse')
 def test_incomplete_batch_cannot_produce_final(self):self.exercise(missing=True)
if __name__=='__main__':unittest.main()
