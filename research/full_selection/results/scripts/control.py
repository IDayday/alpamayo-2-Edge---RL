"""Event-driven full-panel dispatch, paired block lanes and 600-second inspections."""
from dispatch import *
import threading,queue,shlex
from collections import Counter
q=queue.Queue();listeners={}
tasks=[(i,episode_record(r)) for i,r in enumerate(rows('episodes'),1)]
blocks={}
for i,r in tasks:blocks.setdefault(r['block'],[]).append((i,r))

def listen(host):
    cmd='source '+shlex.quote(str(O/'env'))+'; bash '+shlex.quote(str(CODE/'worker.sh'))+' - notifications'
    p=subprocess.Popen(['ssh','-n','-o','BatchMode=yes',host,cmd],stdout=subprocess.PIPE,text=True);listeners[host]=p
    for line in p.stdout:
        try:q.put(json.loads(line))
        except json.JSONDecodeError:print('listener_text',host,line.strip(),flush=True)
    q.put(dict(event='listener_exited',worker=host,rc=p.wait()))
def start_listeners():
    for host in active():
        if host in listeners and listeners[host] is not None and listeners[host].poll() is not None:listeners.pop(host,None)
        if host not in listeners:
            listeners[host]=None;threading.Thread(target=listen,args=(host,),daemon=True).start()

def dispatch(inspect=False):
    guard()
    train=[j for j in rows('train') if not complete(O/'training'/j['run']) and not blocked(j['run']) and not (O/'logs'/('fit_'+j['run']+'.pid')).exists()]
    fixed=[h for h in rows('heads') if ready(h['head']) and not (O/'logs'/('fixed_'+h['head']+'.pid')).exists()]
    native=[(b,jj) for b,jj in blocks.items() if not (O/'blocks'/b/'owner.json').exists() and all(ready(j['head']) for _,j in jj)]
    if not train and not fixed and not native and not inspect:return
    cards=capacity(list(HOSTS) if train or fixed or native else sorted(active()))
    for j in train:
        needs=[r['reserve_MiB'] for r in js(O/'training'/j['run']/'prepared.json')['ranks']]
        pair=fit_pair(cards,needs)
        if pair:launch(pair,'fit_'+j['run'],'train',[j['run']],needs)
    for h in fixed:
        c=card(cards,12000)
        if c is None:break
        launch([c],'fixed_'+h['head'],'fixed',[h['head']],[12000])
    for block,jj in native:
        c=card(cards,20000)
        if c is None:break
        d=O/'blocks'/block;d.mkdir(exist_ok=True)
        port=56000+4*len([p for p in (O/'allocations').glob('native_*.json') if 'retry' not in p.name])
        write(d/'owner.json',dict(worker=HOSTS[c['worker']]+'-worker-0',lane=port,device=str(c['gpu'])))
        write(d/'placement.json',dict(block=block,worker=c['worker'],device=c['gpu'],lane=port,time=time.time()))
        launch([c],'native_'+str(port),'native',['Native',port,1,*[i for i,j in jj]],[20000])
    start_listeners()

def finished():
    return (all(complete(O/'training'/j['run']) or blocked(j['run']) for j in rows('train'))
        and all((O/'native'/j['job']/'result.json').exists() for _,j in tasks)
        and all(complete(O/'fixed'/h['head']) or ((O/'fixed'/h['head']/'status.json').exists() and js(O/'fixed'/h['head']/'status.json')['state']=='blocked') for h in rows('heads'))
        and all((O/'logs'/(r[1]+'.rc')).exists() for r in commands()))

if __name__=='__main__':
    if not (O/'PREDICTIONS_COMMITTED').exists():raise RuntimeError('First prediction commit/push must finish before training or evaluation')
    with claim(O/'controller'):
        dispatch(inspect=True);start_listeners();last=time.time()
        while not finished():
            trigger=False
            try:
                event=q.get(timeout=max(.1,600-(time.time()-last)));events=[event]
                while not q.empty():events.append(q.get_nowait())
                with (O/'notifications.jsonl').open('a') as f:
                    for event in events:
                        print(json.dumps(event),file=f)
                        if event['event']!='subscribed':print(event,flush=True)
                        trigger|=event['event'] in ('head_done','snapshot_ready','worker_done','listener_exited')
                        if event['event']=='listener_exited':listeners.pop(event['worker'],None)
                if trigger:dispatch()
            except queue.Empty:
                dispatch(inspect=True);last=time.time()
                state=Counter(js(O/'native'/j['job']/'result.json')['status'] for _,j in tasks if (O/'native'/j['job']/'result.json').exists())
                print('inspection',dict(state),flush=True)
        (O/'DONE').write_text(str(time.time()))
        for p in listeners.values():
            if p:p.terminate()
        print('all_fixed_tasks_finished',flush=True)
