"""Read-only progress and dependency entry point."""
import os,json,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).parent/'scripts'))
from common import WORK
p=WORK/'status.json'
if __name__=='__main__':
 if p.exists():
  state=json.loads(p.read_text())
  if (WORK/'FINAL.json').exists():ready=[]
  elif not(WORK/'LOCK0_PUBLISHED').exists():ready=['LOCK0']
  elif not(WORK/'DISCOVERY_COMPLETE').exists():ready=['G1_d','G2_d']
  elif not(WORK/'validation/gates.json').exists():ready=['G1_v','G2_v','PREP']
  elif not(WORK/'READY_PUBLISHED').exists():ready=['LABEL','LEARN']+(['B_LOCAL']if json.loads((WORK/'validation/gates.json').read_text())['R']['pass_gate']else[])
  elif not(WORK/'TRAIN_PUBLISHED').exists():ready=['TRAIN']
  elif not(WORK/'evaluation/episodes.json').exists():ready=['EVAL']
  else:ready=['DECIDE','FINAL']
  print(json.dumps(dict(state,ready=ready),ensure_ascii=False,indent=2))
 else:print(json.dumps(dict(ready=['INDEX','SIM','LEARN'],training_allowed=False)))
