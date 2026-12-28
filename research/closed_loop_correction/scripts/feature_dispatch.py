"""Run only missing native-observation feature materialization on approved free capacity."""
from common import *
import dispatch,subprocess,shlex

def execute(requests,ordinary=False):
 path=WORK/'labels'/('ordinary_requests.json'if ordinary else'requests.json')
 remaining=[q for q in requests if not(WORK/'labels'/(q['name']+'.json')).exists()]
 if remaining:
  # A feature process reuses a frozen model across its assigned input partition.
  with lock(WORK/'feature.lock'):
   while remaining:
    guard();placed=False
    for host in dispatch.hosts():
     m=dispatch.sample(host)
     for line in m['gpu'].strip().splitlines():
      gpu,free,load=map(int,line.split(','))
      if free<26000:continue
      cmd='export G_DEADLINE='+str(dispatch.deadline_for(host))+';source '+shlex.quote(str(WORK/'env'))+';export CUDA_VISIBLE_DEVICES='+str(gpu)+';bash "$P/env.sh" "$CODE/feature_worker.py" '+shlex.quote(str(path))
      with open(WORK/'labels/feature.log','a')as log:
       rc=subprocess.run(dispatch.SSH+[host,cmd],stdout=log,stderr=subprocess.STDOUT).returncode
      if rc:raise RuntimeError('feature materialization failed; frozen observation inputs preserved')
      placed=True;break
     if placed:break
    if not placed:time.sleep(600)
    remaining=[q for q in remaining if not(WORK/'labels'/(q['name']+'.json')).exists()]
 return {q['name']:js(WORK/'labels'/(q['name']+'.json'))for q in requests}
