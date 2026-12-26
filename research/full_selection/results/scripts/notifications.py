"""Writer-local completion notifications; no GPU/progress polling."""
from jobs import *
import ctypes,select,struct,signal

authorize();libc=ctypes.CDLL(None,use_errno=True)
fd=libc.inotify_init1(os.O_NONBLOCK);watched={}
def add(path):
    wd=libc.inotify_add_watch(fd,str(path).encode(),0x100|0x80|0x8)
    if wd>=0:watched[wd]=path
for root in ('logs','training','native','fixed'):
    path=O/root;add(path)
    if root!='logs':
        for child in path.iterdir():
            if child.is_dir():add(child)
print(json.dumps(dict(event='subscribed',worker=socket.gethostname())),flush=True)
while not (O/'DONE').exists():
    ready,_,_=select.select([fd],[],[],600)
    if not ready:continue
    data=os.read(fd,65536);offset=0
    while offset<len(data):
        wd,mask,cookie,length=struct.unpack_from('iIII',data,offset);offset+=16
        name=data[offset:offset+length].split(b'\0')[0].decode();offset+=length
        parent=watched.get(wd)
        if parent is None:continue
        path=parent/name
        if parent in (O/'training',O/'native',O/'fixed') and path.is_dir():add(path)
        event=None
        if name=='condition.json' and path.exists():
            event=dict(event='condition_ready',branch=parent.name)
        elif name=='gate.json' and path.exists():
            event=dict(event='capture_gate_ready',capture_id=parent.name)
        elif name.startswith('snapshot_') and name.endswith('.json') and path.exists():
            r=js(path);event=dict(event='snapshot_ready',run=r['run'],step=r['step'])
        elif name=='status.json' and path.exists():
            r=js(path)
            if r['mode']=='train' and r['state']=='done':event=dict(event='head_done',head=r['head'])
        elif name=='result.json' and path.exists() and parent.parent==O/'native':
            r=js(path);event=dict(event='episode_done',job=r['job'],state=r['status'])
        elif parent==O/'logs' and name.endswith('.rc') and mask&(0x8|0x80):
            value=path.read_text().strip()
            if value:event=dict(event='worker_done',tag=path.stem,rc=int(value))
        if event:print(json.dumps(dict(event,worker=socket.gethostname(),time=time.time())),flush=True)
os.close(fd)
