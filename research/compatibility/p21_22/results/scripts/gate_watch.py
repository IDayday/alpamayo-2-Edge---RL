"""Training captures complete independently of evaluation and remaining heads."""
from jobs import *
import subprocess,threading,queue,shlex
gate_lock=O/'capture_controller';gate_lock.mkdir(exist_ok=True)
lease=(gate_lock/'lease').open('a');fcntl.flock(lease,fcntl.LOCK_EX);guard(gate_lock)
q=queue.Queue();workers=[]
def relay(host):
    command='source '+shlex.quote(str(O/'env'))+'; bash '+shlex.quote(str(CODE/'worker.sh'))+' - notifications'
    p=subprocess.Popen(['ssh','-n','-o','BatchMode=yes',host,command],stdout=subprocess.PIPE,text=True);workers.append(p)
    for line in p.stdout:
        try:q.put(json.loads(line))
        except json.JSONDecodeError:pass
threading.Thread(target=relay,args=('35e0',),daemon=True).start()
count=len(list((O/'logs').glob('gates_*.rc')))
while not all((O/'capture'/j['capture_id']/'gate.json').exists() for j in rows('capture')):
    count+=1
    tag='gates_'+str(count)
    command='source '+shlex.quote(str(O/'env'))+'; bash '+shlex.quote(str(CODE/'worker.sh'))+' - gates'
    with (O/'commands').open('a') as f:print('35e0',tag,'- gates',file=f)
    with (O/'logs'/tag).open('w') as f:
        result=subprocess.run(['ssh','-n','-o','BatchMode=yes','35e0',command],stdout=f,stderr=subprocess.STDOUT)
    (O/'logs'/(tag+'.rc')).write_text(str(result.returncode))
    if result.returncode:raise RuntimeError('Capture gate worker failed')
    if all((O/'capture'/j['capture_id']/'gate.json').exists() for j in rows('capture')):break
    try:
        while True:
            event=q.get(timeout=600)
            if event.get('event')=='episode_done':break
    except queue.Empty:pass
for p in workers:p.terminate()
print('all_capture_gates_saved',flush=True)
