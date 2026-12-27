"""Persistent task identities, resource authorization and resumable atomic records."""
import os,sys,json,csv,time,socket,fcntl
from pathlib import Path
from contextlib import contextmanager
R,Y,P,O,CODE=(Path(os.environ[k]) for k in ('R','Y','P','O','CODE'))
sys.path.extend([str(R),str(Y),str(P.parent/'plugin')])

def js(p):return json.loads(p.read_text())
def write(p,value):
    p.parent.mkdir(parents=True,exist_ok=True)
    tmp=p.with_name(p.name+f'.{os.getpid()}.writing');tmp.write_text(json.dumps(value,allow_nan=False));tmp.replace(p)
def read(p):
    with p.open(newline='') as f:return list(csv.DictReader(f))
def rows(name):return read(O/'plan'/(name+'.csv'))
def savecsv(path,records):
    records=list(records);path.parent.mkdir(parents=True,exist_ok=True);tmp=path.with_suffix('.writing')
    with tmp.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for r in records for k in r)),lineterminator='\n');w.writeheader();w.writerows(records)
    tmp.replace(path)
def lines(path):
    with path.open() as f:
        for line in f:yield json.loads(line)
SV,OUT=(Path(os.environ[k]) for k in ('SV','OUT'))
sys.path.insert(1,str(SV))
def cases():return {f'c{i:03d}':v for i,v in enumerate(sorted(js(Y/'reports/root/rows.json')),1)}
def checkpoint(name,step=3000):
    if name=='A':return Path(js(P/'rcsd/rc102_long_1221/train/u10000/policy.json')['snapshot'])
    if name=='B':return Path(js(Y/'training/joint/result.json')['snapshot'])
    return O/'training'/name/f"{step}.pt"
def ready(name):
    return name in ('A','B') or (O/'training'/name/'snapshot_3000.json').exists()
def mark(d,job,mode,state,progress,devices):
    path=d/'status.json'
    start=js(path)['start'] if path.exists() else time.time()
    write(path,dict(job=job.get('job',job.get('run')),stage=job.get('stage',mode),mode=mode,state=state,progress=progress,start=start,end=time.time() if state!='running' else None,devices=devices))
def append(p,v):
    p.parent.mkdir(parents=True,exist_ok=True)
    with p.open('a') as f:
        fcntl.flock(f,fcntl.LOCK_EX)
        print(json.dumps(v,ensure_ascii=False,allow_nan=False),file=f,flush=True)
def physical(s):return 'A' if s=='RC102' else 'B' if s=='joint' else s
def complete(d):return (d/'status.json').exists() and js(d/'status.json')['state']=='done'
def guard(*dirs):
    for d in (O,*dirs):
        for flag in ('STOP','PAUSE','FAILED','USER_STOPPED','ABORT'):
            if (d/flag).exists():raise InterruptedError(flag)
def temporary_workers():
    path=O/'temporary_workers.json'
    return js(path) if path.exists() else {}

def binding_for(target):
    # Short-lived, explicitly granted pods are scoped to this study, never added to the global pool.
    for lease in temporary_workers().values():
        if lease['target']==target:
            if not lease['since']<=time.time()<lease['until']:raise PermissionError('Outside temporary worker window')
            return lease['binding']
    return js(Path(os.environ['POLICY']))['container_bindings'][target]

def authorize():
    host=socket.gethostname();target=host.removesuffix('-worker-0')
    binding=binding_for(target)
    if host!=binding['pod'] or binding['uid'] not in Path('/proc/self/cgroup').read_text():raise PermissionError('Unbound worker')
    guard()
    for lease in temporary_workers().values():
        if lease['target']==target:
            return lease
    return None
@contextmanager
def claim(d):
    d.mkdir(parents=True,exist_ok=True)
    with (d/'lease').open('a') as f:
        fcntl.flock(f,fcntl.LOCK_EX);guard(d);yield
