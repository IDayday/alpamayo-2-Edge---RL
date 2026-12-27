"""Executed-only native EPDMS windows. Preserve each missing window as a bound."""
from jobs import *
import math
WE=P.parent.parent
os.chdir(Y/'cross')
sys.path.insert(0,str(WE))
import epdms
for arg in sys.argv[1:]:
    root=O/'native'/arg
    r=js(root/'rollout.json')
    result=epdms.score(r['trajectory'],js(root/'scene.json'),mode='executed')
    n=result['windows']
    total=math.fsum(x['score'] for x in result['rows'])
    write(root/'private_score.json',dict(executed=result,lower=total/13,upper=(total+13-n)/13))
