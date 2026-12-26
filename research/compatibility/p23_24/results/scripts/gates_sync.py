"""Run only ready training-capture gates in the established runtime."""
from jobs import *
import subprocess,shlex
name='gates_'+str(time.time_ns())
command='source '+shlex.quote(str(O/'env'))+'; bash '+shlex.quote(str(CODE/'worker.sh'))+' - gates'
with (O/'commands').open('a') as f:print('35e0',name,'- gates',file=f)
with (O/'logs'/name).open('w') as f:proc=subprocess.run(['ssh','-n','-o','BatchMode=yes','35e0',command],stdout=f,stderr=subprocess.STDOUT)
(O/'logs'/(name+'.rc')).write_text(str(proc.returncode))
if proc.returncode:raise SystemExit(proc.returncode)
