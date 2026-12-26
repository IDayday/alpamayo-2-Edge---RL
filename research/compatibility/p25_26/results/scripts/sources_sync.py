"""Run the actual CPU schedule preparation in the existing training environment."""
from jobs import *
import subprocess,shlex
name='sources_'+str(time.time_ns())
command='source '+shlex.quote(str(O/'env'))+'; bash '+shlex.quote(str(CODE/'worker.sh'))+' - sources'
with (O/'commands').open('a') as f:print('35e0',name,'- sources',file=f)
with (O/'logs'/name).open('w') as f:
    proc=subprocess.run(['ssh','-n','-o','BatchMode=yes','35e0',command],stdout=f,stderr=subprocess.STDOUT)
(O/'logs'/(name+'.rc')).write_text(str(proc.returncode))
if proc.returncode:raise SystemExit(proc.returncode)
