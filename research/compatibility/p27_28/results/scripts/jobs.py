"""Private paths are injected by the server. Job status doubles as a restart cursor."""

import json, os, sys, socket, time, csv, fcntl
from pathlib import Path
from contextlib import contextmanager

R, OLD, P, Y, O = (Path(os.environ[k]) for k in ("R", "OLD", "P", "Y", "O"))
sys.path.extend([str(R), str(Y), str(P.parent / "plugin")])
from research.compatibility.p456.plan import read


def js(p):
    return json.loads(p.read_text())


def write(p, data):
    tmp = p.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, allow_nan=False))
    tmp.replace(p)


def rows(name):
    return read(O / "plan" / f"{name}.csv")


def cases():
    return {f"c{i:03d}": t for i, t in enumerate(sorted(js(Y / "reports/root/rows.json")), 1)}


OLD789 = Path(os.environ["OLD789"])


OLD1012 = Path(os.environ["OLD1012"])


OLD1314 = Path(os.environ["OLD1314"])
OLD1516 = Path(os.environ["OLD1516"])
OLD1718 = Path(os.environ["OLD1718"])
OLD1920 = Path(os.environ["OLD1920"])
OLD2122 = Path(os.environ["OLD2122"])
OLD2324 = Path(os.environ["OLD2324"])
OLD2526 = Path(os.environ["OLD2526"])


def spec(head):
    if head=='joint':return dict(head=head,run=head,step=0,source='multiple')
    match=next((j for j in rows('heads') if j['head']==head),None)
    if match is not None:return match
    return dict(next(j for j in rows('train') if j['run']==head),head=head,step=next(j['steps'] for j in rows('train') if j['run']==head))

def source(head):return spec(head)['source']

def checkpoint(head,step=None):
    j=spec(head)
    if j['source']=='RC102':return Path(js(OLD/'A/root.json')['snapshot'])
    k=int(j['step'] if step is None else step)
    run=resolve_run(j['run'])
    root={'OLD1920':OLD1920,'OLD2122':OLD2122,'OLD2324':OLD2324,'OLD2526':OLD2526,'new':O}[j['source']]
    if j['source']=='OLD2122':
        while (root/'train'/run/'alias.json').exists():run=js(root/'train'/run/'alias.json')['source_run']
    return root/'train'/run/f'{k}.pt'

def blocked(head):
    j=spec(head)
    path=O/'train'/resolve_run(j['run'])/'status.json'
    return path.exists() and js(path)['state']=='blocked'

def ready(head):
    j=spec(head)
    return blocked(head) or j['source']!='new' or (O/'train'/resolve_run(j['run'])/f"snapshot_{j['step']}.json").exists()



def guard(*dirs):
    for d in (O, *dirs):
        for flag in ("STOP", "PAUSE", "FAILED", "USER_STOPPED", "ABORT"):
            if (d / flag).exists():
                if flag == "STOP" and d != O:
                    route = (d / flag).read_text().strip()
                    expected = "P13_P14_REDIRECT:" + os.getenv("BLOCK_ROUTE", "") + ":worker-1"
                    if (
                        route == expected
                        and os.getenv("BLOCK_ROUTE")
                        and socket.gethostname() == "zhangt-tsinghua-worker-1-worker-0"
                    ):
                        continue
                raise InterruptedError(flag)


def authorize():
    host = socket.gethostname()
    binding = js(Path(os.environ["POLICY"]))["container_bindings"][host.removesuffix("-worker-0")]
    if host != binding["pod"] or binding["uid"] not in Path("/proc/self/cgroup").read_text():
        raise PermissionError("Unbound worker")
    if (
        "10001" in host
        and os.environ["CUDA_VISIBLE_DEVICES"]
        and not set(os.environ["CUDA_VISIBLE_DEVICES"].split(","))
        <= set(os.environ["TWO_GPUS"].split(",")[:2])
    ):
        raise PermissionError("Outside reserved pair")
    guard()


@contextmanager
def claim(d):
    d.mkdir(parents=True, exist_ok=True)
    with (d / "lease").open("a") as f:
        fcntl.flock(f, fcntl.LOCK_EX)
        guard(d)
        yield


def mark(d,job,mode,state,progress,devices):
    name=job.get('head',job.get('run','joint'))
    path=d/'status.json';start=js(path)['start'] if path.exists() else time.time()
    write(path,dict(job=job.get('job',name),stage=job['stage'],head=name,run=job.get('run',spec(name).get('run')),mode=mode,state=state,progress=progress,start=start,end=time.time() if state!='running' else None,devices=devices,source=source(name)))


def complete(d):
    return (d / "status.json").exists() and js(d / "status.json")["state"] == "done"


OLD456 = Path(os.environ["OLD456"])
S = Path(os.environ["S"])
D = Path(os.environ["D"])
CODE = Path(os.environ["CODE"])


def lines(p):
    with p.open() as f:
        for line in f:
            yield json.loads(line)


def savecsv(path, records):
    records = list(records)
    tmp = path.with_suffix(".writing")
    with tmp.open("w", newline="") as f:
        w = csv.DictWriter(
            f, fieldnames=list(dict.fromkeys(k for r in records for k in r)), lineterminator="\n"
        )
        w.writeheader()
        w.writerows(records)
    tmp.replace(path)


def oldpath(job):
    return next((OLD456 / "native" / job).glob("*/results")).parent

def runs_for(scope):
    if scope=='all':return rows('train')
    heads={j['head'] for name in ('episodes','dense','fm4') for j in rows(name) if j['stage']==scope}
    wanted={spec(h)['run'] for h in heads}
    return [j for j in rows('train') if j['run'] in wanted]


def alias(run):
    path=O/'train'/run/'alias.json'
    return js(path) if path.exists() else None

def resolve_run(run):
    seen=set()
    while alias(run):
        if run in seen:raise RuntimeError('Cyclic run alias')
        seen.add(run);run=alias(run)['source_run']
    return run


def alternate_path(name):return O/'alternate'/name/'460003.pt'

def condition_path(branch):return O/'conditions'/branch/'condition.pt'

def train_ready(job):
    if blocked(job['run']):return False
    if job['init_source']=='new':
        if blocked(job['init_run']):
            d=O/'train'/job['run'];d.mkdir(exist_ok=True)
            write(d/'blocked.json',dict(run=job['run'],reason='Blocked prefix '+job['init_run']))
            mark(d,job,'train','blocked',0,0);return False
        if not (O/'train'/job['init_run']/'snapshot_100.json').exists():return False
    if int(job['paired']):
        for item in js(O/'schedules'/job['run']/'requires.json'):
            path=alternate_path(item['name']).with_suffix('.json')
            if not path.exists():return False
            status=js(path)
            if status['state']=='blocked':
                d=O/'train'/job['run'];d.mkdir(exist_ok=True)
                write(d/'blocked.json',dict(run=job['run'],row=item['row'],reason=status['reason']))
                mark(d,job,'train','blocked',0,0);return False
    return True
