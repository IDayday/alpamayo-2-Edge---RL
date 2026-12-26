"""Persistent task identities, resource authorization and resumable atomic records."""
import os,sys,json,csv,time,socket,fcntl
from pathlib import Path
from contextlib import contextmanager
R,Y,P,O,CODE=(Path(os.environ[k]) for k in ('R','Y','P','O','CODE'))
sys.path.extend([str(R),str(Y),str(P.parent/'plugin')])

def js(p):return json.loads(p.read_text())
def write(p,value):
    p.parent.mkdir(parents=True,exist_ok=True)
    tmp=p.with_suffix('.writing');tmp.write_text(json.dumps(value,allow_nan=False));tmp.replace(p)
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
def cases():return {f'c{i:03d}':v for i,v in enumerate(sorted(js(P/'rcsd/rc240_1222/reports/j_protected_rep/rows.json')),1)}
def spec(name):
    if name=='root':return dict(head=name,run='j_protected',step=3000,source='Parent',stage='Reference')
    h=next((h for h in rows('heads') if h['head']==name),None)
    if h:return dict(h,stage='Native')
    j=next(j for j in rows('train') if j['run']==name)
    return dict(j,head=name,step=j['steps'],source='O',stage='Training')
def source(name):return spec(name)['source']
def checkpoint(name,step=None):
    h=spec(name)
    if h['source']=='Parent':return Path(js(Y/'parent.json')['snapshot'])
    if h['source']=='Y_C':return Path(js(Y/'training'/h['run']/'result.json')['snapshot'])
    return O/'training'/h['run']/f"{int(h['step'] if step is None else step)}.pt"
def blocked(name):
    h=spec(name);p=O/'training'/h['run']/'blocked.json'
    return p.exists() or (O/'heads'/h['head']/'blocked.json').exists()
def ready(name):
    h=spec(name)
    return blocked(name) or h['source']!='O' or (O/'training'/h['run']/f"snapshot_{h['step']}.json").exists()
def complete(d):return (d/'status.json').exists() and js(d/'status.json')['state']=='done'
def guard(*dirs):
    for d in (O,*dirs):
        for flag in ('STOP','PAUSE','FAILED','USER_STOPPED','ABORT'):
            if (d/flag).exists():raise InterruptedError(flag)
def authorize():
    host=socket.gethostname();binding=js(Path(os.environ['POLICY']))['container_bindings'][host.removesuffix('-worker-0')]
    if host!=binding['pod'] or binding['uid'] not in Path('/proc/self/cgroup').read_text():raise PermissionError('Unbound worker')
    guard()
@contextmanager
def claim(d):
    d.mkdir(parents=True,exist_ok=True)
    with (d/'lease').open('a') as f:
        fcntl.flock(f,fcntl.LOCK_EX);guard(d);yield

def mark(d,job,mode,state,progress,devices):
    name=job.get('head',job.get('run','joint'));path=d/'status.json'
    start=js(path)['start'] if path.exists() else time.time()
    write(path,dict(job=job.get('job',name),head=name,run=spec(name)['run'],stage=job.get('stage',mode),mode=mode,state=state,progress=progress,start=start,end=time.time() if state!='running' else None,devices=devices,source=source(name)))
def episode_record(r):
    h=spec(r['head'])
    return dict(r,stage='Native',group='C',initial_head=r['head'],swap_before_query='',switch_frame='',suffix_offset=0,capture_id='',step=h['step'],train_run=h['run'],purpose='full',assignment=r['arm'])
def alias(run):return None
def resolve_run(run):return run

def blocked_reason(name):
    h=spec(name)
    for f in (O/'training'/h['run']/'blocked.json',O/'heads'/h['head']/'blocked.json'):
        if f.exists():return js(f)['reason']
    return 'required head unavailable'
