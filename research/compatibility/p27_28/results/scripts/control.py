"""Fixed-task event scheduler with a 600-second resource inspection boundary."""
from jobs import *
import subprocess,threading,queue,shlex
from collections import Counter

HOSTS={'35e0':'zhangt-tsinghua-35e0','worker-1':'zhangt-tsinghua-worker-1','worker-6':'zhangt-tsinghua-worker-6','worker-7':'zhangt-tsinghua-worker-7'}
ready_head=ready
q=queue.Queue();listeners={};scope=sys.argv[1] if len(sys.argv)>1 else 'all'
stages=('P27','P28','Risk','Reset','Root') if scope=='all' else (scope,)
tasks=[(i,j) for i,j in enumerate(rows('episodes'),1) if j['stage'] in stages]
train_jobs=rows('train')
measure_jobs=list(enumerate(rows('dense')))
initial={(r['worker'],r['device']):r['free_MiB'] for r in js(O/'dispatch/train/resources.json')}
fm_groups=sorted({(j['stage'],int(j['step'])) for j in rows('fm4')})


def command_rows():
    return [line.split() for line in (O/'commands').read_text().splitlines()]

def active():
    return {r[0] for r in command_rows() if r[3]!='meter' and not (O/'logs'/(r[1]+'.rc')).exists()}

def listen(host):
    cmd='source '+shlex.quote(str(O/'env'))+'; bash '+shlex.quote(str(CODE/'worker.sh'))+' - notifications'
    p=subprocess.Popen(['ssh','-n','-o','BatchMode=yes',host,cmd],stdout=subprocess.PIPE,text=True)
    listeners[host]=p
    for line in p.stdout:
        try:q.put(json.loads(line))
        except json.JSONDecodeError:print('listener_text',host,line.strip(),flush=True)
    q.put(dict(event='listener_exited',worker=host,rc=p.wait()))

def start_listeners():
    for host in active():
        if host not in listeners:
            listeners[host]=None;threading.Thread(target=listen,args=(host,),daemon=True).start()


def capacity(hosts):
    core=js(Path(os.environ['CORE_POLICY']));out=[]
    for alias in hosts:
        host=HOSTS[alias]
        if not core.get('withdrawn_container_hosts',{}).get(host,{}).get('allowed',True):continue
        text=subprocess.check_output(['ssh','-n','-o','BatchMode=yes',alias,
            'nvidia-smi --query-gpu=index,memory.used,memory.free,utilization.gpu --format=csv,noheader,nounits'],text=True,timeout=30)
        reserved={g:0 for g in range(8)}
        for alloc in (O/'allocations').glob('*.json'):
            row=js(alloc)
            if row['worker']==alias and not (O/'logs'/(row['tag']+'.rc')).exists():
                for g in row['devices']:reserved[int(g)]+=row['reserve']
        for alloc in (O/'dispatch/train').glob('p*.json'):
            row=js(alloc)
            if row['worker']==alias and not (O/'logs'/('fit_'+row['head']+'.rc')).exists():
                for g in row['devices'].split(','):reserved[int(g)]+=row['reserve_MiB_per_rank']
        for line in text.splitlines():
            gpu,used,free,u=map(int,line.split(','))
            out.append(dict(worker=alias,gpu=gpu,load=u,free=min(free,initial[alias,gpu]-reserved[gpu]),
                            actual_free=free,used=used,reserved=reserved[gpu],added=0))
    with (O/'resources.jsonl').open('a') as f:
        for r in out:print(json.dumps(dict(time=time.time(),**r)),file=f)
    return out


def launch(c,tag,mode,args,reserve):
    write(O/'allocations'/(tag+'.json'),dict(worker=c['worker'],devices=[c['gpu']],tag=tag,reserve=reserve,time=time.time()))
    subprocess.run(['bash',str(CODE/'send.sh'),c['worker'],tag,str(c['gpu']),mode,*map(str,args)],check=True)
    c['free']-=reserve;c['added']+=1
    print('launched',tag,c['worker'],c['gpu'],flush=True)


def next_card(cards,reserve,preferred=None):
    options=[c for c in cards if c['free']>=reserve]
    if not options:return None
    return min(options,key=lambda c:(0 if preferred==(c['worker'],str(c['gpu'])) else 1,c['load']+35*c['added'],-c['free']))


def dispatch(inspect=False):
    guard()
    # Read the current core instruction at each admission/inspection boundary.
    Path(os.environ['CORE_POLICY']).with_name('AGENTS.md').read_text().split('<!-- END CORE_DYNAMIC_DISPATCH_20261225 -->')[0]
    queued=[j for j in rows('train') if not blocked(j['run']) and not alias(j['run']) and not (O/'logs'/('fit_'+j['run']+'.pid')).exists() and (O/'schedules'/j['run']/'schedule.json').exists() and train_ready(j)]
    if queued:subprocess.run([sys.executable,str(CODE/'dispatch_train.py'),'all'],check=True)
    blocks={}
    for i,j in tasks:blocks.setdefault(j['block'],[]).append((i,j))
    ready=[]
    for block,jj in blocks.items():
        if (O/'blocks'/block/'owner.json').exists():continue
        if all((O/'native'/j['job']/'result.json').exists() for _,j in jj):continue
        if all(ready_head(j['head']) and ready_head(j['initial_head']) for _,j in jj):ready.append((block,jj))
    dense=[(i,j) for i,j in measure_jobs if ready_head(j['head']) and not (O/'logs'/('dense_'+str(i)+'.pid')).exists()]
    fm=[]
    for stage,step in fm_groups:
        names=[j['head'] for j in rows('fm4') if j['stage']==stage and int(j['step'])==step]
        if all(ready_head(h) for h in names):
            for shard in range(8):
                if not (O/'logs'/(f'fm_{stage}_k{step}_{shard}.pid')).exists():fm.append((stage,step,shard))
    alternates=[j['branch'] for j in rows('panel') if not (O/'logs'/('alternate_'+j['branch']+'.pid')).exists()]
    probes=[j['branch'] for j in rows('panel') if condition_path(j['branch']).with_suffix('.json').exists() and not (O/'logs'/('probe_'+j['branch']+'.pid')).exists()]
    if not ready and not dense and not fm and not alternates and not probes and not inspect:return
    hosts=list(HOSTS) if ready or dense or fm or alternates or probes else sorted(active())
    cards=capacity(hosts)
    ready.sort(key=lambda item:(item[1][0][1]['stage']!='P27',item[1][0][1]['group'],item[1][0][1]['case'],int(item[1][0][1]['action_offset']),item[1][0][1]['rep']))
    for branch in alternates:
        c=next_card(cards,16000)
        if c is None:break
        launch(c,'alternate_'+branch,'alternate',[branch],16000)
    for branch in probes:
        c=next_card(cards,16000)
        if c is None:break
        launch(c,'probe_'+branch,'probe',[branch],16000)
    for block,jj in ready:
        first=jj[0][1];preferred=None
        for path in (O/'blocks').glob('*/owner.json'):
            owner=js(path);old=next((j for _,j in tasks if j['block']==path.parent.name),None)
            if old and old['group']==first['group'] and old['case']==first['case'] and old['rep']==first['rep']:
                preferred=(next(a for a,h in HOSTS.items() if h+'-worker-0'==owner['worker']),owner['device']);break
        c=next_card(cards,20000,preferred)
        if c is None:break
        directory=O/'blocks'/block;directory.mkdir(parents=True,exist_ok=True)
        port=51000+len(list((O/'allocations').glob('native_*.json')))*4
        owner=dict(worker=HOSTS[c['worker']]+'-worker-0',alias=c['worker'],lane=port,device=str(c['gpu']))
        # native's lease owner contains only these three routing fields.
        write(directory/'owner.json',{k:owner[k] for k in ('worker','lane','device')})
        write(directory/'placement.json',owner)
        launch(c,'native_'+str(port),'native',[first['stage'],port,1,*[i for i,j in jj]],20000)
    for i,j in dense:
        c=next_card(cards,12000)
        if c is None:break
        launch(c,'dense_'+str(i),'dense',['rows',i],12000)
    for stage,step,shard in fm:
        c=next_card(cards,14000)
        if c is None:break
        launch(c,f'fm_{stage}_k{step}_{shard}','fm4',[stage,step,shard,8],14000)
    start_listeners()


def finished():
    return (all(complete(O/'train'/j['run']) or blocked(j['run']) or alias(j['run']) for j in train_jobs)
       and all((O/'native'/j['job']/'result.json').exists() for _,j in tasks)
       and all(complete(O/'dense/rows'/str(i)) or ((O/'dense/rows'/str(i)/'status.json').exists() and js(O/'dense/rows'/str(i)/'status.json')['state'] in ('blocked','referenced')) for i,j in measure_jobs)
       and all((O/'logs'/(f'fm_{stage}_k{step}_{s}.rc')).exists() and (O/'logs'/(f'fm_{stage}_k{step}_{s}.rc')).read_text().strip()=='0' for stage,step in fm_groups for s in range(8))
       and all((O/'probe/rows'/str(i)/'result.json').exists() for i,j in enumerate(rows('probe')))
       and all((O/'logs'/(r[1]+'.rc')).exists() for r in command_rows()))

if __name__=='__main__':
    (O/'allocations').mkdir(exist_ok=True)
    with claim(O/'controller'):
        start_listeners();dispatch(inspect=True);last=time.time()
        while not finished():
            try:
                event=q.get(timeout=max(.1,600-(time.time()-last)))
                with (O/'notifications.jsonl').open('a') as f:print(json.dumps(event),file=f)
                if event['event']!='subscribed':print(event,flush=True)
                if event.get('tag','').startswith('alternate_') and event['event']=='worker_done':
                    branch=event['tag'].removeprefix('alternate_')
                    for item in js(O/'cache_inputs'/(branch+'.json')):
                        meta=js(alternate_path(item['name']).with_suffix('.json'))
                        if meta['state']=='blocked':print('alternate_blocked',item['row'],meta['reason'],flush=True)
                if event['event'] in ('head_done','snapshot_ready','worker_done','condition_ready','episode_done'):dispatch()
            except queue.Empty:
                dispatch(inspect=True);last=time.time()
                completed=Counter(j['stage'] for _,j in tasks if (O/'native'/j['job']/'result.json').exists())
                print('inspection',dict(completed),flush=True)
        (O/'DONE').write_text(str(time.time()))
        for p in listeners.values():
            if p:p.terminate()
        print('all_fixed_tasks_finished',scope,flush=True)
