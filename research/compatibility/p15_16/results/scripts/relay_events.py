"""Receive completion events from current writers and wake the local coordinator."""
from jobs import *
import subprocess,shlex
from concurrent.futures import ThreadPoolExecutor

active={line.split()[0] for line in (O/'commands').read_text().splitlines()
        if line.split()[3]!='meter' and not (O/'logs'/(line.split()[1]+'.rc')).exists()}
active &= {'35e0','worker-1','worker-6','worker-7'}

def relay(host):
    command='source '+shlex.quote(str(O/'env'))+'; bash '+shlex.quote(str(Path(__file__).parent/'worker.sh'))+' - remote_events'
    process=subprocess.Popen(['ssh','-n','-o','BatchMode=yes',host,command],stdout=subprocess.PIPE,text=True)
    for line in process.stdout:
        print(line.strip(),flush=True)
        for directory in ('logs','native'):
            (O/directory/('relay-event-'+str(time.time_ns()))).touch()
    if process.wait()!=0:print('relay_disconnected',host,'600-second inspection remains active',flush=True)

with ThreadPoolExecutor(max(1,len(active))) as pool:
    list(pool.map(relay,sorted(active)))
# Also notify when all workers were already finished at subscription time.
for directory in ('logs','native'):
    (O/directory/('relay-event-'+str(time.time_ns()))).touch()
